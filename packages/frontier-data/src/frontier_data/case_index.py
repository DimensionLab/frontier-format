# SPDX-License-Identifier: Apache-2.0
"""A rebuildable index of the cases of a dataset, for a fast first listing or filter.

``manifest.json`` is the source of truth. A process that wants the cases whose parameter is
in a range has to parse the whole manifest first: 190 ms for 100,000 cases. This module keeps
the same information in a SQLite file beside the dataset's version store::

    <dataset>/.frontier/index/cases.sqlite

The file is a cache. It is built from the manifest, it records the size, modification time
and SHA-256 of the manifest it was built from, and it is rebuilt when they do not match.
It can be deleted at any time. The version store ignores the ``.frontier`` directory, so the
index is never part of a dataset version. Array data is not opened.

    with CaseIndex.open("/data/study") as index:
        ids = index.ids(where={"speed": (0.40, 0.45)}, split="train")

A dataset directory that cannot be written keeps its index in the cache directory of the
user (``FRONTIER_CACHE_DIR``, else ``XDG_CACHE_HOME/frontier``, else ``~/.cache/frontier``).

:class:`CaseCatalog` is what the readers use. It answers from the parsed manifest when the
manifest is small and from the index when it is large; see ``INDEX_MIN_BYTES``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # SQLite is imported where an index is opened or built: a small dataset is answered
    # from its manifest and does not pay for the import (4 ms).
    import sqlite3

SCHEMA_VERSION = 2
INDEX_PATH = Path(".frontier") / "index" / "cases.sqlite"
#: manifest keys of a sample entry whose numeric values can be filtered
PARAMETER_KEYS = ("parameters", "geometry_params")
#: A manifest smaller than this is parsed; a larger one is answered from the index.
#: The value is measured on manifests with five parameters per case: the first filter in
#: a new process costs about 5 ms through the index at every size (4 ms of that is the
#: import of SQLite), and that much through a parse at about 500 cases (235 kB).
INDEX_MIN_BYTES = 256 * 1024
#: environment variable that replaces ``INDEX_MIN_BYTES`` (0: always use the index)
INDEX_MIN_BYTES_ENV = "FRONTIER_CASE_INDEX_MIN_BYTES"
#: keys of the manifest that are not kept in the header of the index
_BULK_KEYS = ("samples", "splits")

Range = tuple[float | None, float | None]

_SCHEMA = (
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID",
    "CREATE TABLE cases (ordinal INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, "
    "entry TEXT NOT NULL)",
    "CREATE TABLE params (name TEXT NOT NULL, value REAL NOT NULL, ordinal INTEGER NOT NULL, "
    "PRIMARY KEY (name, value, ordinal)) WITHOUT ROWID",
    # one row per id of a split list, in the order of the list (repeats included)
    "CREATE TABLE splits (name TEXT NOT NULL, position INTEGER NOT NULL, "
    "ordinal INTEGER NOT NULL, PRIMARY KEY (name, position)) WITHOUT ROWID",
    "CREATE INDEX splits_member ON splits (name, ordinal)",
)


def index_min_bytes() -> int:
    """The manifest size from which the case index is used instead of a parse."""
    text = os.environ.get(INDEX_MIN_BYTES_ENV, "").strip()
    try:
        return max(0, int(text)) if text else INDEX_MIN_BYTES
    except ValueError:
        return INDEX_MIN_BYTES


def _stamp(manifest: Path) -> tuple[int, int]:
    info = manifest.stat()
    return info.st_size, info.st_mtime_ns


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_root() -> Path:
    """The cache directory of the user for indexes of datasets that cannot be written."""
    explicit = os.environ.get("FRONTIER_CACHE_DIR")
    if explicit:
        return Path(explicit)
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "frontier"


def cached_index_path(root: str | Path) -> Path:
    """Where the index of a dataset is kept when the dataset directory cannot be written."""
    key = hashlib.sha256(os.fsencode(Path(root).resolve())).hexdigest()[:32]
    return cache_root() / "case-index" / key / "cases.sqlite"


def _numbers(entry: Mapping[str, Any]) -> dict[str, float]:
    found: dict[str, float] = {}
    for key in PARAMETER_KEYS:
        values = entry.get(key)
        if not isinstance(values, dict):
            continue
        for name, value in values.items():
            if (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value)):
                found.setdefault(str(name), float(value))
    return found


def _fill(db: sqlite3.Connection, manifest: Path) -> int:
    """Write the tables from the manifest. The stamp is taken before the file is read, so a
    manifest that changes during the build leaves an index that is stale, not wrong."""
    size, mtime_ns = _stamp(manifest)
    raw = manifest.read_bytes()
    source = json.loads(raw)
    if not isinstance(source, dict):
        raise ValueError(f"{manifest}: not a JSON object")
    samples = source.get("samples") or []
    for statement in _SCHEMA:
        db.execute(statement)
    ordinals: dict[str, int] = {}
    cases, params = [], []
    for ordinal, entry in enumerate(samples):
        sid = entry["id"]
        if not isinstance(sid, str):
            raise ValueError(f"{manifest}: sample id {sid!r} is not a string")
        ordinals[sid] = ordinal
        cases.append((ordinal, sid, json.dumps(entry, separators=(",", ":"))))
        params += [(name, value, ordinal) for name, value in _numbers(entry).items()]
    if len(ordinals) != len(samples):
        raise ValueError(f"{manifest}: sample ids are not unique")
    db.executemany("INSERT INTO cases VALUES (?, ?, ?)", cases)
    db.executemany("INSERT INTO params VALUES (?, ?, ?)", params)
    splits = source.get("splits") or {}
    members = []
    for name, ids in splits.items():
        position = 0
        for sid in ids:
            if isinstance(sid, str) and sid in ordinals:
                members.append((str(name), position, ordinals[sid]))
                position += 1
    db.executemany("INSERT INTO splits VALUES (?, ?, ?)", members)
    meta = {
        "schema": SCHEMA_VERSION,
        "manifest_size": size,
        "manifest_mtime_ns": mtime_ns,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "cases": len(samples),
        "parameters": sorted({name for name, _, _ in params}),
        "splits": {str(k): len(v) for k, v in splits.items()},
        "split_order": [str(k) for k in splits],
        "header": {k: v for k, v in source.items() if k not in _BULK_KEYS},
    }
    db.executemany("INSERT INTO meta VALUES (?, ?)",
                   [(key, json.dumps(value)) for key, value in meta.items()])
    db.commit()
    return len(samples)


def _build_at(root: Path, target: Path) -> Path:
    import sqlite3

    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".cases.", suffix=".partial", dir=target.parent)
    os.close(handle)
    try:
        with closing(sqlite3.connect(temporary)) as db:
            # The file becomes visible only through the rename below, so a build that is
            # interrupted leaves nothing to recover: no journal and no sync are needed.
            db.execute("PRAGMA journal_mode = OFF")
            db.execute("PRAGMA synchronous = OFF")
            _fill(db, root / "manifest.json")
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return target


def build_case_index(root: str | Path, *, cache: bool = False) -> Path:
    """Build the index of a dataset from its manifest and publish it atomically.

    The file is written in the dataset directory. With ``cache`` it is written in the
    cache directory of the user when the dataset directory cannot be written.
    """
    root = Path(root)
    try:
        return _build_at(root, root / INDEX_PATH)
    except OSError:
        if not cache:
            raise
    return _build_at(root, cached_index_path(root))


def _meta(db: sqlite3.Connection) -> dict[str, Any]:
    return {key: json.loads(value) for key, value in db.execute("SELECT key, value FROM meta")}


def _locations(root: Path) -> list[Path]:
    return [root / INDEX_PATH, cached_index_path(root)]


def case_index_status(root: str | Path, *, verify: bool = False) -> str:
    """``fresh``, ``stale`` or ``missing``. ``verify`` compares the SHA-256 of the manifest;
    without it the size and modification time decide. The index in the cache directory
    counts when the dataset has none of its own."""
    import sqlite3

    root = Path(root)
    state = "missing"
    for path in _locations(root):
        if not path.is_file():
            continue
        try:
            with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
                meta = _meta(db)
        except (sqlite3.Error, ValueError):
            state = "stale"
            continue
        if _matches(meta, root / "manifest.json", verify):
            return "fresh"
        state = "stale"
    return state


def _matches(meta: Mapping[str, Any], manifest: Path, verify: bool | str) -> bool:
    """``verify`` may be the SHA-256 of the manifest when the caller has it already."""
    if meta.get("schema") != SCHEMA_VERSION:
        return False
    if isinstance(verify, str):
        return meta.get("manifest_sha256") == verify
    stamp = (meta.get("manifest_size"), meta.get("manifest_mtime_ns"))
    if not verify and stamp == _stamp(manifest):
        return True
    # A copied or restored dataset has a new modification time and the same content.
    return meta.get("manifest_size") == manifest.stat().st_size and (
        meta.get("manifest_sha256") == _sha256(manifest))


class CaseIndex:
    """Read access to the cases of a dataset by id, split and parameter range."""

    def __init__(self, db: sqlite3.Connection, *, path: Path | None, built: bool) -> None:
        self._db = db
        # One query at a time: a reader may be used from several threads, and not every
        # build of SQLite lets threads share a connection without this.
        self._lock = threading.Lock()
        #: the index file, or ``None`` for an index held in memory
        self.path = path
        #: whether this call built the index (it was missing or stale)
        self.built = built
        self._info = _meta(db)

    @classmethod
    def find(
        cls, root: str | Path, *, verify: bool | str = False, build: bool = True,
    ) -> CaseIndex | None:
        """The index of a dataset when a file that matches ``manifest.json`` exists or can
        be written, else ``None``.

        The dataset directory is looked at first, then the cache directory of the user.
        With ``build`` a missing or stale index is built, in the dataset directory when it
        can be written and in the cache directory otherwise. ``verify`` compares the
        SHA-256 of the manifest (``True``, or the digest when the caller has it); without
        it the size and modification time decide.
        """
        import sqlite3

        root = Path(root)
        manifest = root / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"{manifest} not found: not a frontier-dataset directory")
        built = False
        for _ in range(2):
            for path in _locations(root):
                if not path.is_file():
                    continue
                try:
                    db = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True,
                                         check_same_thread=False)
                    try:
                        if _matches(_meta(db), manifest, verify):
                            return cls(db, path=path, built=built)
                    except BaseException:
                        db.close()
                        raise
                    db.close()
                except (sqlite3.Error, ValueError):
                    pass  # a damaged cache file is replaced
            if built or not build:
                break  # the manifest changed again while the index was built
            try:
                build_case_index(root, cache=True)
            except (OSError, sqlite3.Error):
                break  # no place to write an index: the caller reads the manifest
            built = True
        return None

    @classmethod
    def open(cls, root: str | Path, *, verify: bool = False) -> CaseIndex:
        """Open the index of a dataset. It is built first when it is missing or does not
        match ``manifest.json``. When neither the dataset directory nor the cache directory
        can be written, the index is built in memory for this process."""
        import sqlite3

        found = cls.find(root, verify=verify)
        if found is not None:
            return found
        db = sqlite3.connect(":memory:", check_same_thread=False)
        _fill(db, Path(root) / "manifest.json")
        return cls(db, path=None, built=True)

    def _rows(self, sql: str, arguments: Sequence[Any] = ()) -> list[Any]:
        with self._lock:
            return self._db.execute(sql, arguments).fetchall()

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> CaseIndex:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return int(self._info["cases"])

    @property
    def parameters(self) -> list[str]:
        """Names of the numeric parameters that can be filtered."""
        return list(self._info["parameters"])

    @property
    def splits(self) -> dict[str, int]:
        """Split name to the length of its list in the manifest, in manifest order."""
        counts = self._info["splits"]
        return {name: counts[name] for name in self._info["split_order"]}

    @property
    def header(self) -> dict[str, Any]:
        """The manifest without its ``samples`` and ``splits``."""
        return self._info["header"]

    @property
    def manifest_sha256(self) -> str:
        return str(self._info["manifest_sha256"])

    def _query(
        self, where: Mapping[str, Range | float] | None, split: str | None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        arguments: list[Any] = []
        for name, wanted in (where or {}).items():
            if name not in self._info["parameters"]:
                raise KeyError(
                    f"no numeric parameter {name!r}; this dataset has {self.parameters}")
            low, high = wanted if isinstance(wanted, tuple) else (wanted, wanted)
            condition = "name = ?"
            arguments.append(name)
            if low is not None:
                condition += " AND value >= ?"
                arguments.append(float(low))
            if high is not None:
                condition += " AND value <= ?"
                arguments.append(float(high))
            clauses.append(f"ordinal IN (SELECT ordinal FROM params WHERE {condition})")
        if split is not None:
            if split not in self._info["splits"]:
                raise KeyError(f"no split {split!r}; this dataset has {sorted(self.splits)}")
            clauses.append("ordinal IN (SELECT ordinal FROM splits WHERE name = ?)")
            arguments.append(split)
        return (" WHERE " + " AND ".join(clauses) if clauses else ""), arguments

    def ids(
        self, *, where: Mapping[str, Range | float] | None = None, split: str | None = None,
        limit: int | None = None,
    ) -> list[str]:
        """Sample ids in manifest order. ``where`` maps a parameter to a value or to an
        inclusive ``(low, high)`` range; ``None`` leaves a side open. All conditions hold."""
        condition, arguments = self._query(where, split)
        sql = f"SELECT id FROM cases{condition} ORDER BY ordinal"
        if limit is not None:
            sql += " LIMIT ?"
            arguments.append(int(limit))
        return [row[0] for row in self._rows(sql, arguments)]

    def split_ids(self, split: str) -> list[str]:
        """The ids of a split in the order of its list in the manifest, repeats included;
        ids that are not samples of the dataset are left out."""
        if split not in self._info["splits"]:
            raise KeyError(f"no split {split!r}; this dataset has {sorted(self.splits)}")
        return [row[0] for row in self._rows(
            "SELECT c.id FROM splits s JOIN cases c ON c.ordinal = s.ordinal "
            "WHERE s.name = ? ORDER BY s.position", (split,))]

    def count(
        self, *, where: Mapping[str, Range | float] | None = None, split: str | None = None,
    ) -> int:
        condition, arguments = self._query(where, split)
        return int(self._rows(f"SELECT COUNT(*) FROM cases{condition}", arguments)[0][0])

    def has(self, sample_id: str) -> bool:
        return bool(self._rows("SELECT 1 FROM cases WHERE id = ?", (sample_id,)))

    def entry(self, sample_id: str) -> dict[str, Any]:
        rows = self._rows("SELECT entry FROM cases WHERE id = ?", (sample_id,))
        if not rows:
            raise KeyError(sample_id)
        return json.loads(rows[0][0])

    def entries(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        """The manifest entries of these samples, in the order asked for."""
        found: dict[str, dict[str, Any]] = {}
        for start in range(0, len(ids), 500):
            part = list(ids[start:start + 500])
            marks = ",".join("?" * len(part))
            for sid, entry in self._rows(
                    f"SELECT id, entry FROM cases WHERE id IN ({marks})", part):
                found[sid] = json.loads(entry)
        missing = [sid for sid in ids if sid not in found]
        if missing:
            raise KeyError(missing[0])
        return [found[sid] for sid in ids]


def _in_range(value: Any, wanted: Range | float) -> bool:
    low, high = wanted if isinstance(wanted, tuple) else (wanted, wanted)
    return (low is None or value >= float(low)) and (high is None or value <= float(high))


class _IndexedEntries(Mapping[str, dict[str, Any]]):
    """The sample entries of a manifest, read from the index when they are asked for."""

    def __init__(self, index: CaseIndex) -> None:
        self._index = index
        self._seen: dict[str, dict[str, Any]] = {}

    def __getitem__(self, sample_id: str) -> dict[str, Any]:
        found = self._seen.get(sample_id)
        if found is None:
            found = self._seen[sample_id] = self._index.entry(sample_id)
        return found

    def __contains__(self, sample_id: object) -> bool:
        return isinstance(sample_id, str) and (
            sample_id in self._seen or self._index.has(sample_id))

    def __iter__(self) -> Iterator[str]:
        return iter(self._index.ids())

    def __len__(self) -> int:
        return len(self._index)


class _IndexedSplits(Mapping[str, list[str]]):
    """The splits of a manifest; the ids of a split are read on its first use."""

    def __init__(self, index: CaseIndex) -> None:
        self._index = index
        self._names = list(index.splits)
        self._seen: dict[str, list[str]] = {}

    def __getitem__(self, name: str) -> list[str]:
        if name not in self._seen:
            if name not in self._names:
                raise KeyError(name)
            self._seen[name] = self._index.split_ids(name)
        return self._seen[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


class CaseCatalog:
    """The cases of a dataset for listing and filtering, from the manifest or the index.

    ``route`` is ``"manifest"`` when ``manifest.json`` was parsed and ``"index"`` when the
    answers come from the case index. A manifest below ``INDEX_MIN_BYTES`` is parsed: that
    is faster than opening the index. A larger one is answered from the index when a file
    that matches the manifest exists; with ``build`` a missing or stale index is built
    first (in the dataset directory, or in the cache directory of the user when the
    dataset cannot be written). When no index can be used, the manifest is parsed.

    Both routes give the same answers. ``samples`` maps a sample id to its manifest entry,
    in manifest order. ``splits`` maps a split name to its ids in the order of the
    manifest's list, without ids that are not samples. ``header`` is the manifest without
    ``samples`` and ``splits``. ``manifest`` is the whole document and parses the file
    when the route is the index.
    """

    def __init__(
        self, root: str | Path, *, build: bool = True, verify: bool | str = False,
        min_bytes: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.path = self.root / "manifest.json"
        if not self.path.is_file():
            raise FileNotFoundError(f"no manifest.json in {self.root}")
        self._manifest: dict[str, Any] | None = None
        self.index: CaseIndex | None = None
        limit = index_min_bytes() if min_bytes is None else min_bytes
        if self.path.stat().st_size >= limit:
            try:
                self.index = CaseIndex.find(self.root, verify=verify, build=build)
            except (ValueError, KeyError, TypeError):
                self.index = None  # a manifest the index cannot hold is read as it is
        self.samples: Mapping[str, dict[str, Any]]
        self.splits: Mapping[str, list[str]]
        if self.index is not None:
            self.samples = _IndexedEntries(self.index)
            self.splits = _IndexedSplits(self.index)
        else:
            manifest = self.manifest
            self.samples = {s["id"]: s for s in manifest.get("samples", [])}
            self.splits = {
                name: [sid for sid in ids if sid in self.samples]
                for name, ids in (manifest.get("splits") or {}).items()
            }

    @classmethod
    def over(cls, root: str | Path, index: CaseIndex) -> CaseCatalog:
        """A catalog that answers from an index the caller opened."""
        catalog = cls.__new__(cls)
        catalog.root = Path(root)
        catalog.path = catalog.root / "manifest.json"
        catalog._manifest = None
        catalog.index = index
        catalog.samples = _IndexedEntries(index)
        catalog.splits = _IndexedSplits(index)
        return catalog

    @property
    def route(self) -> str:
        return "index" if self.index is not None else "manifest"

    @property
    def manifest(self) -> dict[str, Any]:
        """The whole manifest. Parsed on the first use when the route is the index."""
        if self._manifest is None:
            self._manifest = json.loads(self.path.read_text(encoding="utf-8"))
        assert self._manifest is not None
        return self._manifest

    @property
    def header(self) -> dict[str, Any]:
        if self.index is not None and self._manifest is None:
            return self.index.header
        return self.manifest

    def __len__(self) -> int:
        return len(self.samples)

    def close(self) -> None:
        if self.index is not None:
            self.index.close()

    def ids(
        self, *, where: Mapping[str, Range | float] | None = None, split: str | None = None,
        limit: int | None = None,
    ) -> list[str]:
        """Sample ids in manifest order that are in ``split`` and match every condition of
        ``where`` (a value or an inclusive ``(low, high)`` range per numeric parameter)."""
        if self.index is not None:
            return self.index.ids(where=where, split=split, limit=limit)
        if split is not None and split not in self.splits:
            raise KeyError(f"no split {split!r}; this dataset has {sorted(self.splits)}")
        members = set(self.splits[split]) if split is not None else None
        wanted = dict(where or {})
        known = {name for entry in self.samples.values() for name in _numbers(entry)}
        for name in wanted:
            if name not in known:
                raise KeyError(f"no numeric parameter {name!r}; this dataset has {sorted(known)}")
        found: list[str] = []
        for sid, entry in self.samples.items():
            if members is not None and sid not in members:
                continue
            if wanted:
                numbers = _numbers(entry)
                if not all(name in numbers and _in_range(numbers[name], test)
                           for name, test in wanted.items()):
                    continue
            found.append(sid)
            if limit is not None and len(found) >= limit:
                break
        return found


def parse_where(expressions: Sequence[str]) -> dict[str, Range | float]:
    """``name=value`` or ``name=low:high`` (either side may be empty) from a command line."""
    out: dict[str, Range | float] = {}
    for expression in expressions:
        name, separator, text = expression.partition("=")
        if not separator or not name.strip():
            raise ValueError(f"expected name=value or name=low:high, got {expression!r}")
        if ":" in text:
            low, _, high = text.partition(":")
            out[name.strip()] = (float(low) if low.strip() else None,
                                 float(high) if high.strip() else None)
        else:
            out[name.strip()] = float(text)
    return out
