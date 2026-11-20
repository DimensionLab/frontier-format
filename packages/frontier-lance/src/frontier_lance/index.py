# SPDX-License-Identifier: Apache-2.0
"""A search index over the cases of a dataset, kept in a LanceDB table.

One row per case. The row holds the id, the split, every numeric parameter as its own column
(so that filters can use it) and up to four vector columns:

``parameters``   the parameters, each scaled to zero mean and unit variance over the dataset
``geometry``     a 12-number descriptor of the point set, scaled the same way
``vector``       ``parameters`` and ``geometry`` joined; the default search column
``embedding``    optional, supplied by the caller (for example a model's latent per case)

Distances are Euclidean in the scaled space. The means and scales are stored in the table
metadata, so a query by raw parameter values is scaled the same way as the rows.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ._deps import require_lancedb, require_pyarrow
from .store import LanceDatasetReader, column_name, sample_arrays, sample_parameters

METADATA_KEY = b"frontier_case_index"
DEFAULT_TABLE = "cases"
VECTOR_COLUMNS = ("vector", "parameters", "geometry", "embedding")
RESERVED = ("id", "split", *VECTOR_COLUMNS, "_distance", "_rowid")
GEOMETRY_NAMES = (
    "extent_x", "extent_y", "extent_z",
    "centroid_x", "centroid_y", "centroid_z",
    "axis_1", "axis_2", "axis_3",
    "radius_mean", "radius_std", "log_points",
)


def geometry_descriptor(points: np.ndarray, *, max_points: int = 20_000) -> np.ndarray:
    """Twelve numbers that describe a point set: bounding-box extents, centroid, the three
    principal standard deviations, the mean and spread of the distance to the centroid, and
    the logarithm of the point count. It depends on position and scale and is not invariant to
    rotation; it separates cases whose geometry differs in size, place or proportions.
    """
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[0] == 0 or xyz.shape[1] not in (2, 3):
        raise ValueError("points must have shape (N, 2) or (N, 3) with N > 0")
    count = xyz.shape[0]
    if xyz.shape[1] == 2:
        xyz = np.concatenate([xyz, np.zeros((count, 1))], axis=1)
    if count > max_points:
        # A fixed stride keeps the descriptor a function of the stored points only.
        xyz = xyz[:: -(-count // max_points)]
    centroid = xyz.mean(axis=0)
    centred = xyz - centroid
    extent = xyz.max(axis=0) - xyz.min(axis=0)
    covariance = centred.T @ centred / max(len(xyz), 1)
    axes = np.sqrt(np.clip(np.linalg.eigvalsh(covariance)[::-1], 0.0, None))
    radius = np.linalg.norm(centred, axis=1)
    return np.concatenate(
        [extent, centroid, axes, [radius.mean(), radius.std(), np.log(count)]]
    ).astype(np.float64)


def _scale(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = matrix.mean(axis=0) if len(matrix) else np.zeros(matrix.shape[1])
    std = matrix.std(axis=0) if len(matrix) else np.ones(matrix.shape[1])
    scale = np.where(std > 1e-12, std, 1.0)
    return ((matrix - mean) / scale).astype(np.float32), mean, scale


def _vectors(pa: Any, matrix: np.ndarray) -> Any:
    flat = pa.array(np.ascontiguousarray(matrix, dtype=np.float32).reshape(-1))
    return pa.FixedSizeListArray.from_arrays(flat, matrix.shape[1])


def _points_key(keys: Sequence[str]) -> str | None:
    for key in keys:
        if key.endswith(".zarr/points"):
            return key
    return None


def _frontier_cases(root: Path) -> tuple[list[str], list[str | None], list[dict[str, float]], Any]:
    """Ids, splits, parameters and a point loader of a Frontier dataset directory."""
    from .store import read_json, sample_dir

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    entries = list(manifest.get("samples") or [])
    ids = [str(e["id"]) for e in entries]
    split_of = {
        str(sid): str(name)
        for name, members in (manifest.get("splits") or {}).items()
        for sid in members
    }
    dirs = {sid: sample_dir(root, e) for sid, e in zip(ids, entries, strict=True)}
    params = [
        sample_parameters(e, read_json(dirs[sid] / "meta.json"))
        for sid, e in zip(ids, entries, strict=True)
    ]

    def points(sid: str) -> np.ndarray | None:
        for key, array in sample_arrays(dirs[sid]):
            if key.endswith(".zarr/points"):
                return np.asarray(array[...])
        return None

    return ids, [split_of.get(sid) for sid in ids], params, points


def _lance_cases(
    reader: LanceDatasetReader,
) -> tuple[list[str], list[str | None], list[dict[str, float]], Any]:
    ids = reader.ids()
    table = reader.scan(columns=list(reader.parameter_columns.values()))
    named = reader.parameter_columns.items()
    columns = {name: table.column(col).to_pylist() for name, col in named}
    params = [
        {name: values[i] for name, values in columns.items() if values[i] is not None}
        for i in range(len(ids))
    ]
    key = _points_key(reader.keys)

    def points(sid: str) -> np.ndarray | None:
        return reader.read(sid, key) if key is not None and reader.has(sid, key) else None

    return ids, [reader.split(sid) for sid in ids], params, points


class CaseIndex:
    """Nearest cases by parameters, geometry descriptor or embedding, with an SQL filter."""

    def __init__(self, table: Any) -> None:
        self.table = table
        raw = (table.schema.metadata or {}).get(METADATA_KEY)
        if raw is None:
            raise ValueError("The table is not a case index (no frontier_case_index metadata)")
        header = json.loads(raw)
        self.parameter_columns: dict[str, str] = header["parameters"]
        self.parameter_names: list[str] = header["parameter_names"]
        self.scaling: dict[str, dict[str, list[float]]] = header["scaling"]
        self.vector_columns: list[str] = header["vector_columns"]

    # -- construction ----------------------------------------------------------------------

    @classmethod
    def open(cls, database: str | Path, table: str = DEFAULT_TABLE) -> CaseIndex:
        return cls(require_lancedb().connect(str(database)).open_table(table))

    @classmethod
    def build(
        cls,
        source: str | Path | LanceDatasetReader,
        database: str | Path,
        *,
        table: str = DEFAULT_TABLE,
        embeddings: Mapping[str, Sequence[float] | np.ndarray] | None = None,
        geometry: bool = True,
        overwrite: bool = False,
    ) -> CaseIndex:
        """Build the index from a Frontier dataset directory or from a Lance export.

        Parameters that some cases lack are kept as filter columns with nulls and are left
        out of the ``parameters`` vector. ``embeddings`` maps every case id to a vector of one
        length. With ``geometry=False``, or when the samples have no ``points`` array, the
        index has no ``geometry`` column.
        """
        if isinstance(source, LanceDatasetReader):
            ids, splits, params, points = _lance_cases(source)
        elif (Path(source) / "manifest.json").is_file():
            ids, splits, params, points = _frontier_cases(Path(source))
        else:
            ids, splits, params, points = _lance_cases(LanceDatasetReader(source))
        return cls.from_rows(
            ids, params, database, splits=splits, table=table, embeddings=embeddings,
            descriptors=_descriptors(ids, points) if geometry else None, overwrite=overwrite,
        )

    @classmethod
    def from_rows(
        cls,
        ids: Sequence[str],
        parameters: Sequence[Mapping[str, float]],
        database: str | Path,
        *,
        splits: Sequence[str | None] | None = None,
        descriptors: np.ndarray | None = None,
        embeddings: Mapping[str, Sequence[float] | np.ndarray] | None = None,
        table: str = DEFAULT_TABLE,
        overwrite: bool = False,
    ) -> CaseIndex:
        """Build the index from rows that are already in memory."""
        lancedb, pa = require_lancedb(), require_pyarrow()
        if not ids:
            raise ValueError("A case index needs at least one case")
        if len(parameters) != len(ids) or len(set(ids)) != len(ids):
            raise ValueError("ids must be unique and parameters must have one row per id")
        every = sorted({name for row in parameters for name in row})
        taken: set[str] = set(RESERVED)
        columns: dict[str, str] = {}
        for name in every:
            columns[name] = column_name(name, taken)
            taken.add(columns[name])
        data: dict[str, Any] = {
            "id": pa.array(list(ids), pa.string()),
            "split": pa.array(list(splits) if splits is not None else [None] * len(ids),
                              pa.string()),
        }
        for name in every:
            data[columns[name]] = pa.array([row.get(name) for row in parameters], pa.float64())
        shared = [name for name in every if all(name in row for row in parameters)]
        scaling: dict[str, dict[str, list[float]]] = {}
        parts: list[np.ndarray] = []
        if shared:
            raw = np.array([[row[name] for name in shared] for row in parameters], dtype=np.float64)
            scaled, mean, scale = _scale(raw)
            scaling["parameters"] = {"mean": mean.tolist(), "scale": scale.tolist()}
            data["parameters"] = _vectors(pa, scaled)
            parts.append(scaled)
        if descriptors is not None:
            if descriptors.shape != (len(ids), len(GEOMETRY_NAMES)):
                raise ValueError("descriptors must have one geometry_descriptor row per id")
            scaled, mean, scale = _scale(np.asarray(descriptors, dtype=np.float64))
            scaling["geometry"] = {"mean": mean.tolist(), "scale": scale.tolist()}
            data["geometry"] = _vectors(pa, scaled)
            parts.append(scaled)
        if parts:
            data["vector"] = _vectors(pa, np.concatenate(parts, axis=1))
        if embeddings is not None:
            missing = [sid for sid in ids if sid not in embeddings]
            if missing:
                raise KeyError(f"No embedding for {len(missing)} cases, first: {missing[0]!r}")
            matrix = np.array([np.asarray(embeddings[sid], dtype=np.float32) for sid in ids])
            if matrix.ndim != 2 or matrix.shape[1] == 0:
                raise ValueError("Embeddings must be vectors of one length")
            data["embedding"] = _vectors(pa, matrix)
        vector_columns = [name for name in VECTOR_COLUMNS if name in data]
        if not vector_columns:
            raise ValueError("The cases have no shared parameter, geometry or embedding to index")
        header = {
            "parameters": columns, "parameter_names": shared, "scaling": scaling,
            "vector_columns": vector_columns, "geometry_names": list(GEOMETRY_NAMES),
        }
        metadata = {METADATA_KEY: json.dumps(header).encode()}
        payload = pa.table(data).replace_schema_metadata(metadata)
        connection = lancedb.connect(str(database))
        created = connection.create_table(
            table, data=payload, mode="overwrite" if overwrite else "create",
        )
        return cls(created)

    # -- queries ---------------------------------------------------------------------------

    def __len__(self) -> int:
        return int(self.table.count_rows())

    def _column(self, by: str | None) -> str:
        column = by or self.vector_columns[0]
        if column not in self.vector_columns:
            raise KeyError(f"No vector column {column!r} (have {self.vector_columns})")
        return column

    def vector_of(self, case_id: str, by: str | None = None) -> np.ndarray:
        column = self._column(by)
        literal = case_id.replace("'", "''")
        rows = self.table.search().where(f"id = '{literal}'").select([column]).limit(1).to_arrow()
        if rows.num_rows == 0:
            raise KeyError(f"No case {case_id!r} in the index")
        return np.asarray(rows.column(column)[0].as_py(), dtype=np.float32)

    def scale_parameters(self, values: Mapping[str, float]) -> np.ndarray:
        """Raw parameter values as a query vector for the ``parameters`` column."""
        missing = [name for name in self.parameter_names if name not in values]
        if missing or "parameters" not in self.scaling:
            raise KeyError(f"A parameter query needs all of {self.parameter_names}")
        stats = self.scaling["parameters"]
        raw = np.array([values[name] for name in self.parameter_names], dtype=np.float64)
        return ((raw - np.array(stats["mean"])) / np.array(stats["scale"])).astype(np.float32)

    def nearest(
        self,
        case_id: str | None = None,
        *,
        parameters: Mapping[str, float] | None = None,
        vector: Sequence[float] | np.ndarray | None = None,
        by: str | None = None,
        k: int = 5,
        where: str | None = None,
        include_self: bool = False,
        nprobes: int | None = None,
        refine_factor: int | None = None,
    ) -> list[dict[str, Any]]:
        """The ``k`` nearest cases, nearest first.

        Give exactly one of ``case_id`` (a case in the index), ``parameters`` (raw values of
        every shared parameter; searches the ``parameters`` column) or ``vector`` (already in
        the space of the column ``by``). ``where`` is an SQL filter applied before the search,
        for example ``"split = 'train' AND inlet_velocity > 1.0"``. Each result has ``id``,
        ``split``, ``distance`` (Euclidean) and ``parameters``.
        """
        if sum(value is not None for value in (case_id, parameters, vector)) != 1:
            raise ValueError("Give exactly one of case_id, parameters or vector")
        if k < 1:
            raise ValueError("k must be at least 1")
        if parameters is not None:
            column, query = self._column("parameters"), self.scale_parameters(parameters)
        elif case_id is not None:
            column = self._column(by)
            query = self.vector_of(case_id, column)
        else:
            column, query = self._column(by), np.asarray(vector, dtype=np.float32)
        clauses = [f"({where})"] if where else []
        if case_id is not None and not include_self:
            literal = case_id.replace("'", "''")
            clauses.append(f"id != '{literal}'")
        search = self.table.search(query, vector_column_name=column).distance_type("l2").limit(k)
        if clauses:
            search = search.where(" AND ".join(clauses), prefilter=True)
        if nprobes is not None:
            search = search.nprobes(nprobes)
        if refine_factor is not None:
            search = search.refine_factor(refine_factor)
        names = list(self.parameter_columns.values())
        found = search.select(["id", "split", *names]).to_arrow().to_pylist()
        return [
            {
                "id": row["id"],
                "split": row["split"],
                # LanceDB reports the squared L2 distance.
                "distance": float(np.sqrt(max(row["_distance"], 0.0))),
                "parameters": {
                    name: row[column_]
                    for name, column_ in self.parameter_columns.items()
                    if row[column_] is not None
                },
            }
            for row in found
        ]

    def novelty(
        self,
        case_id: str | None = None,
        *,
        parameters: Mapping[str, float] | None = None,
        vector: Sequence[float] | np.ndarray | None = None,
        by: str | None = None,
        k: int = 5,
        where: str | None = "split = 'train'",
    ) -> float:
        """Mean distance to the ``k`` nearest cases that pass ``where`` (the training split by
        default). A large value means the case is far from the data a model was trained on.
        It is a distance, not a calibrated probability; compare it with the values of the
        training cases themselves.
        """
        found = self.nearest(case_id, parameters=parameters, vector=vector, by=by, k=k, where=where)
        if not found:
            raise ValueError("No case passes the filter")
        return float(np.mean([row["distance"] for row in found]))

    def filter(
        self, where: str, columns: Sequence[str] | None = None, *, limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Cases that pass an SQL filter, without a vector search."""
        chosen = list(columns) if columns else ["id", "split", *self.parameter_columns.values()]
        query = self.table.search().where(where).select(chosen)
        return query.limit(limit if limit is not None else len(self)).to_arrow().to_pylist()

    def create_vector_index(
        self, by: str | None = None, *, index_type: str = "IVF_FLAT", **options: Any,
    ) -> None:
        """Build an approximate index on a vector column. ``index_type`` is ``IVF_FLAT``,
        ``IVF_PQ`` or ``IVF_HNSW_SQ``; ``options`` go to the LanceDB index configuration (for
        example ``num_partitions``). Without an index a search compares against every row and
        is exact."""
        from lancedb import index as configs

        kinds = {"IVF_FLAT": configs.IvfFlat, "IVF_PQ": configs.IvfPq,
                 "IVF_HNSW_SQ": configs.HnswSq}
        if index_type not in kinds:
            raise ValueError(f"index_type must be one of {sorted(kinds)}")
        config = kinds[index_type](distance_type="l2", **options)
        self.table.create_index(self._column(by), config=config)

    def create_scalar_index(self, name: str) -> None:
        """Index a filter column: a parameter by its name, or ``id`` / ``split``."""
        from lancedb.index import BTree

        self.table.create_index(self.parameter_columns.get(name, name), config=BTree())


def _descriptors(ids: Sequence[str], points: Any) -> np.ndarray | None:
    rows = []
    for sid in ids:
        xyz = points(sid)
        if xyz is None:
            return None
        rows.append(geometry_descriptor(xyz))
    return np.stack(rows)
