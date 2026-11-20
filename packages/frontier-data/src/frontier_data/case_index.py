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
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
INDEX_PATH = Path(".frontier") / "index" / "cases.sqlite"
#: manifest keys of a sample entry whose numeric values can be filtered
PARAMETER_KEYS = ("parameters", "geometry_params")

Range = tuple[float | None, float | None]

_SCHEMA = (
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID",
    "CREATE TABLE cases (ordinal INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, "
    "entry TEXT NOT NULL)",
    "CREATE TABLE params (name TEXT NOT NULL, value REAL NOT NULL, ordinal INTEGER NOT NULL, "
    "PRIMARY KEY (name, value, ordinal)) WITHOUT ROWID",
    "CREATE TABLE splits (name TEXT NOT NULL, ordinal INTEGER NOT NULL, "
    "PRIMARY KEY (name, ordinal)) WITHOUT ROWID",
)


def _stamp(manifest: Path) -> tuple[int, int]:
    info = manifest.stat()
    return info.st_size, info.st_mtime_ns


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
    samples = source.get("samples") or []
    for statement in _SCHEMA:
        db.execute(statement)
    ordinals: dict[str, int] = {}
    cases, params = [], []
    for ordinal, entry in enumerate(samples):
        sid = str(entry["id"])
        ordinals[sid] = ordinal
        cases.append((ordinal, sid, json.dumps(entry, separators=(",", ":"))))
        params += [(name, value, ordinal) for name, value in _numbers(entry).items()]
    if len(ordinals) != len(samples):
        raise ValueError(f"{manifest}: sample ids are not unique")
    db.executemany("INSERT INTO cases VALUES (?, ?, ?)", cases)
    db.executemany("INSERT INTO params VALUES (?, ?, ?)", params)
    members = [
        (str(name), ordinals[sid])
        for name, ids in (source.get("splits") or {}).items()
        for sid in dict.fromkeys(ids)
        if sid in ordinals
    ]
    db.executemany("INSERT INTO splits VALUES (?, ?)", members)
    meta = {
        "schema": SCHEMA_VERSION,
        "manifest_size": size,
        "manifest_mtime_ns": mtime_ns,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "cases": len(samples),
        "parameters": sorted({name for name, _, _ in params}),
        "splits": {str(k): len(v) for k, v in (source.get("splits") or {}).items()},
    }
    db.executemany("INSERT INTO meta VALUES (?, ?)",
                   [(key, json.dumps(value)) for key, value in meta.items()])
    db.commit()
    return len(samples)


def build_case_index(root: str | Path) -> Path:
    """Build the index of a dataset from its manifest and publish it atomically."""
    root = Path(root)
    target = root / INDEX_PATH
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


def _meta(db: sqlite3.Connection) -> dict[str, Any]:
    return {key: json.loads(value) for key, value in db.execute("SELECT key, value FROM meta")}


def case_index_status(root: str | Path, *, verify: bool = False) -> str:
    """``fresh``, ``stale`` or ``missing``. ``verify`` compares the SHA-256 of the manifest;
    without it the size and modification time decide."""
    root = Path(root)
    path = root / INDEX_PATH
    if not path.is_file():
        return "missing"
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
            meta = _meta(db)
    except (sqlite3.Error, ValueError):
        return "stale"
    return "fresh" if _matches(meta, root / "manifest.json", verify) else "stale"


def _matches(meta: Mapping[str, Any], manifest: Path, verify: bool) -> bool:
    if meta.get("schema") != SCHEMA_VERSION:
        return False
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
        #: the index file, or ``None`` for an index held in memory (read-only dataset)
        self.path = path
        #: whether this call built the index (it was missing or stale)
        self.built = built
        self._info = _meta(db)

    @classmethod
    def open(cls, root: str | Path, *, verify: bool = False) -> CaseIndex:
        """Open the index of a dataset. It is built first when it is missing or does not
        match ``manifest.json``. When the dataset directory cannot be written, the index is
        built in memory for this process."""
        root = Path(root)
        manifest = root / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"{manifest} not found: not a frontier-dataset directory")
        path = root / INDEX_PATH
        built = False
        for _ in range(2):
            if path.is_file():
                try:
                    db = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
                    try:
                        if _matches(_meta(db), manifest, verify):
                            return cls(db, path=path, built=built)
                    except BaseException:
                        db.close()
                        raise
                    db.close()
                except (sqlite3.Error, ValueError):
                    pass  # a damaged cache file is replaced
            if built:
                break  # the manifest changed again while the index was built
            try:
                build_case_index(root)
            except OSError:
                break
            built = True
        db = sqlite3.connect(":memory:")
        _fill(db, manifest)
        return cls(db, path=None, built=True)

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
        return dict(self._info["splits"])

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
        return [row[0] for row in self._db.execute(sql, arguments)]

    def count(
        self, *, where: Mapping[str, Range | float] | None = None, split: str | None = None,
    ) -> int:
        condition, arguments = self._query(where, split)
        return int(self._db.execute(f"SELECT COUNT(*) FROM cases{condition}", arguments)
                   .fetchone()[0])

    def entries(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        """The manifest entries of these samples, in the order asked for."""
        found: dict[str, dict[str, Any]] = {}
        for start in range(0, len(ids), 500):
            part = list(ids[start:start + 500])
            marks = ",".join("?" * len(part))
            for sid, entry in self._db.execute(
                    f"SELECT id, entry FROM cases WHERE id IN ({marks})", part):
                found[sid] = json.loads(entry)
        missing = [sid for sid in ids if sid not in found]
        if missing:
            raise KeyError(missing[0])
        return [found[sid] for sid in ids]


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
