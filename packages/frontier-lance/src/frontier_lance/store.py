# SPDX-License-Identifier: Apache-2.0
"""Export a Frontier dataset to Lance and read the same arrays back.

Layout of an export directory::

    <export>/samples.lance            one row per sample: id, split, parameters, meta, offsets
    <export>/arrays/<n>.lance         one dataset per array key, for example
                                      ``surface.zarr/points``; one row per element of the
                                      leading axis, all samples concatenated in manifest order

An array of shape ``(N, 3)`` is stored as ``N`` rows of a ``fixed_size_list<float32>[3]``
column. A point subset of one sample is then a row lookup (``take``), and a whole sample is a
contiguous row range. The start row and the row count of every array of every sample are in
``samples.lance``. The source manifest is kept as text in the schema metadata, so the export
holds everything the source directory held except the dataset version store and the quality
report files.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from ._deps import require_lance, require_pyarrow

FORMAT = "frontier-lance"
FORMAT_VERSION = 1
METADATA_KEY = b"frontier_lance"
SAMPLES = "samples.lance"
RESERVED = ("id", "split", "position", "meta", "forces", "entry", "arrays")
_PARAM_SOURCES = ("geometry_parameters", "geometry_params", "conditions", "parameters")

Rows = slice | Sequence[int] | np.ndarray | None


@dataclass
class ArrayInfo:
    """One array key of the export: its Lance dataset and the shape of one row."""

    key: str
    file: str
    dtype: str
    tail: list[int]
    rows: int = 0


@dataclass
class ExportReport:
    path: str
    samples: int
    arrays: dict[str, int]
    parameters: list[str]
    bytes: int


def column_name(name: str, taken: set[str]) -> str:
    """A parameter name as a column that an SQL filter can use without quoting."""
    base = re.sub(r"[^0-9A-Za-z_]", "_", name) or "parameter"
    if base[0].isdigit() or base in RESERVED:
        base = f"p_{base}"
    candidate, n = base, 2
    while candidate in taken:
        candidate, n = f"{base}_{n}", n + 1
    return candidate


def _numeric(values: Any) -> dict[str, float]:
    if not isinstance(values, dict):
        return {}
    return {
        str(k): float(v)
        for k, v in values.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    }


def sample_dir(root: Path, entry: dict[str, Any]) -> Path:
    rel = str(entry.get("path") or f"samples/{entry['id']}")
    pure = PurePosixPath(rel.replace("\\", "/"))
    if pure.is_absolute() or ".." in pure.parts or (pure.parts and ":" in pure.parts[0]):
        raise ValueError(f"sample {entry['id']!r}: path {rel!r} leaves the dataset directory")
    path = root / rel
    resolved, base = path.resolve(), root.resolve()
    if resolved != base and base not in resolved.parents:
        raise ValueError(f"sample {entry['id']!r}: {rel!r} resolves outside the dataset directory")
    return path


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def sample_parameters(entry: dict[str, Any], meta: dict[str, Any]) -> dict[str, float]:
    """Numeric parameters of one sample: the meta file first, the manifest entry on top."""
    found: dict[str, float] = {}
    for source in (meta, entry):
        for key in _PARAM_SOURCES:
            found.update(_numeric(source.get(key)))
    return found


def _walk(group: Any, prefix: str) -> Iterator[tuple[str, Any]]:
    """Every array below a zarr group, in sorted order, as (key, array)."""
    for name in sorted(group.array_keys()):
        yield f"{prefix}/{name}", group[name]
    for name in sorted(group.group_keys()):
        yield from _walk(group[name], f"{prefix}/{name}")


def sample_arrays(directory: Path) -> Iterator[tuple[str, Any]]:
    """Every array of every ``*.zarr`` store of a sample directory."""
    import zarr  # imported late: reading an export or an index does not need it

    for store in sorted(p for p in directory.glob("*.zarr") if p.is_dir()):
        yield from _walk(zarr.open_group(str(store), mode="r"), store.name)


def _arrow_values(pa: Any, values: np.ndarray, tail: list[int]) -> Any:
    flat = np.ascontiguousarray(values.astype(values.dtype.newbyteorder("="), copy=False))
    width = math.prod(tail)
    array = pa.array(flat.reshape(-1))
    return array if not tail else pa.FixedSizeListArray.from_arrays(array, width)


def _column_type(pa: Any, dtype: np.dtype, tail: list[int]) -> Any:
    if dtype.kind not in "biuf":
        raise TypeError(f"dtype {dtype} is not supported; export bool, integer or float arrays")
    item = pa.from_numpy_dtype(dtype.newbyteorder("="))
    return item if not tail else pa.list_(item, math.prod(tail))


def _directory_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def export_dataset(
    source: str | Path,
    destination: str | Path,
    *,
    keys: Sequence[str] | None = None,
    rows_per_batch: int = 1 << 20,
    data_storage_version: str | None = None,
) -> ExportReport:
    """Write a Frontier dataset directory as a Lance export. The source is only read.

    ``keys`` limits the export to some array keys (``surface.zarr/points``); the default is
    every array of every sample store. All samples must agree on the dtype and on the shape
    after the leading axis of a key. The destination must not exist. Lance stores these
    columns without compression, so an export is larger than a compressed source.
    """
    import zarr

    lance, pa = require_lance(), require_pyarrow()
    root, out = Path(source), Path(destination)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} not found: not a Frontier dataset directory")
    if out.exists():
        raise FileExistsError(f"{out} exists; export to a new directory")
    manifest_text = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    entries: list[dict[str, Any]] = list(manifest.get("samples") or [])
    ids = [str(e["id"]) for e in entries]
    if len(set(ids)) != len(ids):
        raise ValueError("The manifest lists a sample id more than once")
    dirs = [sample_dir(root, e) for e in entries]
    wanted = set(keys) if keys is not None else None

    # Pass 1: metadata only. Find every key, check that the samples agree, assign row ranges.
    infos: dict[str, ArrayInfo] = {}
    offsets: list[dict[str, list[int]]] = []
    for sid, sdir in zip(ids, dirs, strict=True):
        ranges: dict[str, list[int]] = {}
        for key, array in sample_arrays(sdir):
            if wanted is not None and key not in wanted:
                continue
            shape, dtype = tuple(int(n) for n in array.shape), np.dtype(array.dtype)
            count, tail = (shape[0], list(shape[1:])) if shape else (1, [])
            info = infos.get(key)
            if info is None:
                _column_type(pa, dtype, tail)
                info = infos[key] = ArrayInfo(
                    key, f"arrays/{len(infos):04d}.lance", dtype.newbyteorder("=").str, tail,
                )
            elif np.dtype(info.dtype) != dtype.newbyteorder("=") or info.tail != tail:
                raise ValueError(
                    f"{sid}: array {key} is {dtype}{tail}, other samples have "
                    f"{info.dtype}{info.tail}; an export needs one row shape per key"
                )
            ranges[key] = [info.rows, count]
            info.rows += count
        offsets.append(ranges)
    missing = sorted(wanted - set(infos)) if wanted is not None else []
    if missing:
        raise KeyError(f"No sample has the array keys {missing}")

    out.mkdir(parents=True)
    (out / "arrays").mkdir()

    # Pass 2: one Lance dataset per key, streamed sample by sample.
    for key, info in infos.items():
        dtype = np.dtype(info.dtype)
        column = pa.field("v", _column_type(pa, dtype, info.tail), nullable=False)
        schema = pa.schema([column])

        def batches(key: str = key, info: ArrayInfo = info, schema: Any = schema) -> Iterator[Any]:
            for sdir, ranges in zip(dirs, offsets, strict=True):
                if key not in ranges:
                    continue
                store, _, path = key.partition("/")
                # through the root group: a compact store has no file for the array
                array: Any = zarr.open_group(str(sdir / store), mode="r")[path]
                values = np.asarray(array[...]).reshape(-1, *info.tail)
                for start in range(0, len(values), rows_per_batch):
                    part = values[start:start + rows_per_batch]
                    yield pa.record_batch([_arrow_values(pa, part, info.tail)], schema=schema)

        reader = pa.RecordBatchReader.from_batches(schema, batches())
        lance.write_dataset(
            reader, str(out / info.file), schema=schema,
            data_storage_version=data_storage_version,
        )

    # The sample table: parameters as plain float columns so that filters can use them.
    split_of = {
        str(sid): str(name)
        for name, members in (manifest.get("splits") or {}).items()
        for sid in members
    }
    metas = [read_json(d / "meta.json") for d in dirs]
    forces = [read_json(d / "forces.json") for d in dirs]
    params = [sample_parameters(e, m) for e, m in zip(entries, metas, strict=True)]
    names = sorted({name for row in params for name in row})
    taken: set[str] = set(RESERVED)
    columns: dict[str, str] = {}
    for name in names:
        columns[name] = column_name(name, taken)
        taken.add(columns[name])
    data: dict[str, Any] = {
        "id": pa.array(ids, pa.string()),
        "split": pa.array([split_of.get(sid) for sid in ids], pa.string()),
        "position": pa.array(range(len(ids)), pa.int64()),
        "meta": pa.array([json.dumps(m) for m in metas], pa.large_string()),
        "forces": pa.array([json.dumps(f) for f in forces], pa.large_string()),
        "entry": pa.array([json.dumps(e) for e in entries], pa.large_string()),
        "arrays": pa.array([json.dumps(r) for r in offsets], pa.large_string()),
    }
    for name in names:
        data[columns[name]] = pa.array([row.get(name) for row in params], pa.float64())
    header = {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "name": manifest.get("name"),
        "parameters": columns,
        "arrays": {key: asdict(info) for key, info in infos.items()},
        "manifest": manifest_text,
    }
    table = pa.table(data).replace_schema_metadata({METADATA_KEY: json.dumps(header).encode()})
    lance.write_dataset(table, str(out / SAMPLES), data_storage_version=data_storage_version)
    return ExportReport(
        str(out), len(ids), {key: info.rows for key, info in infos.items()}, names,
        _directory_bytes(out),
    )


class LanceDatasetReader:
    """Read a Lance export: sample metadata, whole arrays and row subsets.

    Handles are opened on first use and are dropped when the reader is pickled, so a
    ``torch.utils.data.DataLoader`` worker opens its own. ``version`` pins the sample table to
    one Lance version; the array datasets of an export are written once and have one version.
    """

    def __init__(self, path: str | Path, *, version: int | None = None) -> None:
        self.path = Path(path)
        self.version = version
        if not (self.path / SAMPLES).exists():
            raise FileNotFoundError(f"{self.path / SAMPLES} not found: not a Lance export")
        self._handles: dict[str, Any] = {}
        table = self._open(SAMPLES).to_table(
            columns=["id", "split", "arrays"],
        )
        raw = (self._open(SAMPLES).schema.metadata or {}).get(METADATA_KEY)
        if raw is None:
            raise ValueError(f"{self.path} has no {FORMAT} header")
        header = json.loads(raw)
        if header.get("format") != FORMAT or header.get("version") != FORMAT_VERSION:
            raise ValueError(
                f"Unsupported export {header.get('format')!r} v{header.get('version')!r}"
            )
        self.name: str | None = header.get("name")
        self.parameter_columns: dict[str, str] = dict(header["parameters"])
        self.arrays: dict[str, ArrayInfo] = {
            key: ArrayInfo(**value) for key, value in header["arrays"].items()
        }
        self._manifest_text: str = header["manifest"]
        self.sample_ids: list[str] = table.column("id").to_pylist()
        self._position = {sid: i for i, sid in enumerate(self.sample_ids)}
        self._split: list[str | None] = table.column("split").to_pylist()
        self._ranges: list[dict[str, list[int]]] = [
            json.loads(text) for text in table.column("arrays").to_pylist()
        ]

    # -- handles ---------------------------------------------------------------------------

    def _open(self, file: str) -> Any:
        handle = self._handles.get(file)
        if handle is None:
            lance = require_lance()
            version = self.version if file == SAMPLES else None
            handle = self._handles[file] = lance.dataset(str(self.path / file), version=version)
        return handle

    def __getstate__(self) -> dict[str, Any]:
        return {**vars(self), "_handles": {}}

    def close(self) -> None:
        self._handles.clear()

    # -- metadata --------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.sample_ids)

    @property
    def keys(self) -> list[str]:
        return list(self.arrays)

    @property
    def manifest(self) -> dict[str, Any]:
        """The manifest of the source dataset, as it was at export."""
        return json.loads(self._manifest_text)

    def ids(self, split: str | None = None) -> list[str]:
        if split is None:
            return list(self.sample_ids)
        return [sid for sid, s in zip(self.sample_ids, self._split, strict=True) if s == split]

    def split(self, sample_id: str) -> str | None:
        return self._split[self._index(sample_id)]

    def _index(self, sample_id: str) -> int:
        try:
            return self._position[sample_id]
        except KeyError:
            raise KeyError(f"No sample {sample_id!r} in {self.path}") from None

    def _row(self, sample_id: str, columns: list[str]) -> dict[str, Any]:
        table = self._open(SAMPLES).take([self._index(sample_id)], columns=columns)
        return {name: table.column(name)[0].as_py() for name in columns}

    def meta(self, sample_id: str) -> dict[str, Any]:
        return json.loads(self._row(sample_id, ["meta"])["meta"])

    def forces(self, sample_id: str) -> dict[str, Any]:
        return json.loads(self._row(sample_id, ["forces"])["forces"])

    def parameters(self, sample_id: str) -> dict[str, float]:
        columns = list(self.parameter_columns.values())
        row = self._row(sample_id, columns) if columns else {}
        return {
            name: row[column]
            for name, column in self.parameter_columns.items()
            if row[column] is not None
        }

    def scan(
        self,
        where: str | None = None,
        columns: Sequence[str] | None = None,
        *,
        limit: int | None = None,
    ) -> Any:
        """Rows of the sample table as a ``pyarrow.Table``. ``where`` is an SQL filter over the
        columns ``id``, ``split``, ``position`` and the parameter columns."""
        default = ["id", "split", *self.parameter_columns.values()]
        return self._open(SAMPLES).to_table(
            columns=list(columns) if columns is not None else default, filter=where, limit=limit,
        )

    def versions(self) -> list[dict[str, Any]]:
        return list(self._open(SAMPLES).versions())

    # -- arrays ----------------------------------------------------------------------------

    def has(self, sample_id: str, key: str) -> bool:
        return key in self._ranges[self._index(sample_id)]

    def _range(self, sample_id: str, key: str) -> tuple[ArrayInfo, int, int]:
        info = self.arrays.get(key)
        if info is None:
            raise KeyError(f"No array {key!r} in {self.path} (have {sorted(self.arrays)})")
        found = self._ranges[self._index(sample_id)].get(key)
        if found is None:
            raise KeyError(f"Sample {sample_id!r} has no array {key!r}")
        return info, int(found[0]), int(found[1])

    def shape(self, sample_id: str, key: str) -> tuple[int, ...]:
        info, _, count = self._range(sample_id, key)
        return (count, *info.tail)

    def dtype(self, key: str) -> np.dtype:
        return np.dtype(self.arrays[key].dtype)

    def read(self, sample_id: str, key: str, rows: Rows = None) -> np.ndarray:
        """One array of one sample, or some rows of it, in the order asked for.

        ``rows`` is ``None`` (all), a slice, or integer row numbers inside the sample
        (negative numbers count from the end). The result owns its memory and is writable.
        """
        info, start, count = self._range(sample_id, key)
        dataset = self._open(info.file)
        if rows is None or isinstance(rows, slice):
            lo, hi, step = (rows or slice(None)).indices(count)
            if step == 1:
                table = dataset.to_table(offset=start + lo, limit=max(hi - lo, 0))
            else:
                table = dataset.take(np.arange(lo, hi, step, dtype=np.int64) + start)
        else:
            index = np.asarray(rows, dtype=np.int64).reshape(-1)
            index = np.where(index < 0, index + count, index)
            if index.size and (index.min() < 0 or index.max() >= count):
                raise IndexError(f"{sample_id}/{key}: row out of range for {count} rows")
            table = dataset.take(index + start)
        column = table.column("v").combine_chunks()
        flat = column.flatten() if info.tail else column
        values = flat.to_numpy(zero_copy_only=False).astype(np.dtype(info.dtype), copy=False)
        values = values.reshape(len(column), *info.tail)
        return values if values.flags.writeable else values.copy()

    def sample(self, sample_id: str, keys: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """All arrays of one sample, keyed as in the source (``surface.zarr/points``)."""
        present = self._ranges[self._index(sample_id)]
        chosen = list(keys) if keys is not None else list(present)
        return {key: self.read(sample_id, key) for key in chosen}


    def size_bytes(self) -> int:
        return _directory_bytes(self.path)
