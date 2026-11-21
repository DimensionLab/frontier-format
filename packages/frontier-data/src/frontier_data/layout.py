# SPDX-License-Identifier: Apache-2.0
"""The compact layout of a dataset: fewer files, the same arrays.

A sample store written by this package has one ``zarr.json`` per array and group. For the
48 steady surfaces of one measured dataset that is 672 metadata files beside 336 chunk
files. The compact layout (dataset format version 2, ``docs/spec/dataset-format.md``
section 9) keeps one metadata file per store:

- **Sample stores.** The root ``zarr.json`` of a store holds the document of every array
  and group as consolidated metadata (the inline convention of Zarr-Python). The node
  files are removed. Chunk files do not change: not their names, not their bytes.
- **Version store.** The sample trees of all versions are lines of one file,
  ``.frontier/trees.jsonl``, instead of one file per tree.

``compact_dataset`` and ``expand_dataset`` convert a dataset in place, in both directions.
Expanding a compacted store gives back the node files byte for byte. Every reader of this
repository reads both layouts; a store may also be mixed (some node files present): a node
file wins over the consolidated entry of the same path.

A program that changes a store in place (adds, renames or removes an array) must work on
an expanded store. ``writable_store`` and ``open_for_write`` are the one way to get there:
they expand the store first. A commit of a version 2 dataset compacts the store again.
A program that cannot work on a compact store calls ``require_expanded``, which fails
with one message that names ``frontier-data expand``. ``compact_store`` refuses a store
whose root file lists an array that is no longer there.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from arrayroute.consolidated import LAYOUT_ATTRIBUTE, StaleStoreLayout, clear_cache
from frontier_data.fsutil import replace_file

#: dataset format version of a dataset with expanded stores, and of one with compact parts
EXPANDED_VERSION = 1
COMPACT_VERSION = 2
LAYOUTS = ("expanded", "compact")
#: environment variable for the layout the writers of this package finish a dataset with
LAYOUT_ENV = "FRONTIER_DATASET_LAYOUT"
DEFAULT_LAYOUT = "expanded"
_EMPTY_BLOCK = {"kind": "inline", "must_understand": False, "metadata": {}}

ProgressFn = Callable[[int, int, str], None]


def default_layout() -> str:
    """The layout a writer finishes a dataset with when the caller names none."""
    value = os.environ.get(LAYOUT_ENV, "").strip().lower() or DEFAULT_LAYOUT
    if value not in LAYOUTS:
        raise ValueError(f"{LAYOUT_ENV} must be one of {LAYOUTS}, got {value!r}")
    return value


def _dump(document: dict[str, Any]) -> str:
    # the formatting of Zarr-Python, so that an expanded node file has its first bytes
    return json.dumps(document, indent=2, allow_nan=True)


def _write(path: Path, document: dict[str, Any]) -> None:
    """Write a metadata file through a temporary file: the old file may be a read-only
    hardlink into the version store, which must keep its bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".layout-tmp")
    temporary.write_text(_dump(document))
    replace_file(temporary, path)


def _read(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text())
    if not isinstance(document, dict):
        raise ValueError(f"{path}: not a JSON object")
    return document


def _node_files(store: Path) -> Iterator[tuple[str, Path]]:
    """``(node path, zarr.json)`` of every node below the root that has its own file."""
    for directory, names, files in os.walk(store):
        names.sort()
        current = Path(directory)
        if current == store:
            continue
        if ".zarray" in files or ".zgroup" in files:
            raise ValueError(f"{current}: a Zarr v2 node; only Zarr v3 stores can be compacted")
        if "zarr.json" in files:
            yield current.relative_to(store).as_posix(), current / "zarr.json"


def _root(store: Path) -> dict[str, Any]:
    path = store / "zarr.json"
    if not path.is_file():
        if (store / ".zgroup").is_file() or (store / ".zarray").is_file():
            raise ValueError(f"{store}: a Zarr v2 store; only Zarr v3 stores can be compacted")
        raise FileNotFoundError(f"{path} not found: not a Zarr v3 store")
    document = _read(path)
    if document.get("zarr_format") != 3 or document.get("node_type") != "group":
        raise ValueError(f"{store}: the root is not a Zarr v3 group")
    return document


def _consolidated(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    block = document.get("consolidated_metadata")
    if block is None:
        return {}
    if (not isinstance(block, dict) or block.get("kind") != "inline"
            or not isinstance(block.get("metadata"), dict)):
        raise ValueError("unsupported consolidated metadata (expected kind: inline)")
    return block["metadata"]


def store_layout(store: str | Path) -> str:
    """``expanded`` (no consolidated metadata), ``compact`` (no node files below the root)
    or ``mixed`` (consolidated metadata and node files)."""
    store = Path(store)
    document = _root(store)
    if not _consolidated(document):
        return "expanded"
    return "mixed" if any(True for _ in _node_files(store)) else "compact"


def _has_chunks(directory: Path) -> bool:
    try:
        with os.scandir(directory) as entries:
            return any(entry.name != "zarr.json" for entry in entries)
    except FileNotFoundError:
        return False


def _nodes(store: Path, document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every node below the root: the node files, then the consolidated entries of paths
    without a file. A consolidated array that is gone from the disk is an error."""
    nodes: dict[str, dict[str, Any]] = {}
    for path, file in _node_files(store):
        node = _read(file)
        if node.get("zarr_format") != 3 or node.get("node_type") not in ("array", "group"):
            raise ValueError(f"{file}: not a Zarr v3 array or group")
        if _consolidated(node) if node.get("node_type") == "group" else False:
            raise ValueError(f"{file}: a group with its own consolidated metadata is not "
                             "supported inside a sample store")
        nodes[path] = node
    layout = (document.get("attributes") or {}).get(LAYOUT_ATTRIBUTE)
    empty = set(layout.get("empty") or []) if isinstance(layout, dict) else None
    for path, node in _consolidated(document).items():
        if path in nodes:
            continue
        if (node.get("node_type") == "array" and empty is not None and path not in empty
                and not (store / path).is_dir()):
            raise StaleStoreLayout(
                f"{store / path}: the root zarr.json lists this array, but its directory is "
                "missing. The store was changed after it was compacted; the change did not "
                "update the root file. Restore the array or remove it from the root file.")
        nodes[path] = {k: v for k, v in node.items()
                       if not (k == "consolidated_metadata" and node.get("node_type") == "group")}
    return nodes


def compact_store(store: str | Path) -> dict[str, int]:
    """Move the metadata of every array and group of a store into its root ``zarr.json``
    and remove the node files. Chunk files are not touched. Safe to run again, and on a
    mixed store: node files win over the entries of the root file.

    Returns ``{"nodes", "removed_files", "removed_directories"}``.
    """
    store = Path(store)
    document = _root(store)
    nodes = _nodes(store, document)
    block: dict[str, Any] = {}
    empty: list[str] = []
    for path in sorted(nodes):
        node = dict(nodes[path])
        if node["node_type"] == "group":
            node["consolidated_metadata"] = dict(_EMPTY_BLOCK)
        elif not _has_chunks(store / path):
            empty.append(path)
        block[path] = node
    updated = {k: v for k, v in document.items() if k != "consolidated_metadata"}
    attributes = dict(updated.get("attributes") or {})
    attributes[LAYOUT_ATTRIBUTE] = {"metadata": "consolidated", "empty": empty}
    updated["attributes"] = attributes
    updated["consolidated_metadata"] = {**_EMPTY_BLOCK, "metadata": block}
    # The root file is published first. Until the node files are gone the store is
    # mixed, which every reader accepts, so an interrupted run leaves a readable store.
    _write(store / "zarr.json", updated)
    removed = 0
    for _, file in list(_node_files(store)):
        file.unlink()
        removed += 1
    directories = 0
    for directory, _, _ in os.walk(store, topdown=False):
        if Path(directory) != store:
            try:
                os.rmdir(directory)
                directories += 1
            except OSError:
                pass
    clear_cache()
    return {"nodes": len(block), "removed_files": removed, "removed_directories": directories}


def expand_store(store: str | Path) -> dict[str, int]:
    """Write a ``zarr.json`` for every array and group that the root file describes, and
    remove the consolidated metadata from the root file. The inverse of ``compact_store``:
    a store written by this package and compacted gets its first files back byte for byte.
    A store that is already expanded is left as it is.

    Returns ``{"nodes", "written_files"}``.
    """
    store = Path(store)
    document = _root(store)
    if "consolidated_metadata" not in document:
        return {"nodes": 0, "written_files": 0}
    nodes = _nodes(store, document)
    written = 0
    for path in sorted(nodes):
        file = store / path / "zarr.json"
        if not file.is_file():
            _write(file, nodes[path])
            written += 1
    restored = {k: v for k, v in document.items() if k != "consolidated_metadata"}
    attributes = {k: v for k, v in (restored.get("attributes") or {}).items()
                  if k != LAYOUT_ATTRIBUTE}
    if "attributes" in restored or attributes:
        restored["attributes"] = attributes
    _write(store / "zarr.json", restored)
    clear_cache()
    return {"nodes": len(nodes), "written_files": written}


def writable_store(store: str | Path) -> Path:
    """The path of a store that is safe to change in place: a compact store gets its node
    files back first (``expand_store``), an expanded store and a path without a store are
    left as they are.

    Every program of this repository that adds, replaces, renames or removes an array of an
    existing store goes through this function or ``open_for_write``. Zarr-Python answers
    from the consolidated metadata of a compact store, so a change that does not expand
    first is not seen by the next reader, and a removed directory makes the store stale.
    """
    store = Path(store)
    if (store / "zarr.json").is_file():
        expand_store(store)
    return store


def open_for_write(store: str | Path, *, mode: str = "r+") -> Any:
    """Open the root group of an existing store to change it in place (Zarr-Python,
    ``r+`` or ``a``), after ``writable_store``."""
    import zarr

    if mode not in ("r+", "a"):
        raise ValueError(f"open_for_write changes a store in place: mode r+ or a, got {mode!r}")
    return zarr.open_group(str(writable_store(store)), mode=mode)  # type: ignore[arg-type]


class CompactStoreError(ValueError):
    """An operation that needs one metadata file per array was given a compact store."""


def require_expanded(store: str | Path, operation: str) -> None:
    """Fail with one clear message when ``operation`` cannot work on a compact store."""
    store = Path(store)
    path = store / "zarr.json"
    if not path.is_file():
        return
    if _consolidated(_read(path)):
        raise CompactStoreError(
            f"{store}: {operation} needs the expanded layout, and this store is in the "
            "compact layout (format version 2). Run `frontier-data expand DATASET` first; "
            "`frontier-data compact DATASET` converts it back afterwards.")


def sample_stores(root: str | Path) -> list[Path]:
    """Every Zarr store of the samples of a dataset (``samples/<id>/*.zarr``), sorted."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    found: list[Path] = []
    for entry in manifest.get("samples") or []:
        directory = root / str(entry.get("path") or f"samples/{entry['id']}")
        resolved = directory.resolve()
        if root.resolve() not in (resolved, *resolved.parents):
            raise ValueError(f"sample {entry.get('id')!r}: its path leaves the dataset directory")
        if directory.is_dir():
            found += sorted(p for p in directory.iterdir()
                            if p.is_dir() and p.suffix == ".zarr" and not p.is_symlink())
    return found


def dataset_layout(root: str | Path) -> dict[str, Any]:
    """What a dataset is stored as: counts of stores by layout, the layout of the version
    store, the manifest version and the number of files."""
    root = Path(root)
    counts = {"expanded": 0, "compact": 0, "mixed": 0}
    for store in sample_stores(root):
        counts[store_layout(store)] += 1
    manifest = json.loads((root / "manifest.json").read_text())
    trees = root / ".frontier" / "trees"
    return {
        "version": manifest.get("version"),
        "stores": counts,
        "layout": ("compact" if counts["compact"] and not (counts["expanded"] or counts["mixed"])
                   else "expanded" if not (counts["compact"] or counts["mixed"]) else "mixed"),
        "version_store": (None if not (root / ".frontier" / "HEAD").is_file() else
                          "compact" if (root / ".frontier" / "trees.jsonl").is_file() else
                          "expanded"),
        "tree_files": len(list(trees.glob("*.json"))) if trees.is_dir() else 0,
        "files": sum(len(files) for _, _, files in os.walk(root)),
    }


def _set_manifest_version(root: Path, version: int) -> bool:
    path = root / "manifest.json"
    text = path.read_text()
    manifest = json.loads(text)
    if manifest.get("version") == version:
        return False
    wanted = {**manifest, "version": version}
    # Change the number where it stands, so that the rest of the file keeps its bytes and
    # expanding a compacted dataset gives back the first manifest. The result is parsed
    # to check it; a manifest this does not fit is written again whole.
    updated = re.sub(r'("version"\s*:\s*)-?\d+', rf"\g<1>{version}", text, count=1)
    try:
        exact = "version" in manifest and json.loads(updated) == wanted
    except ValueError:
        exact = False
    if not exact:
        # the formatting of `frontier_data.dataset.write_json`
        updated = json.dumps(wanted, indent=2, sort_keys=False)
    temporary = path.with_name("manifest.json.layout-tmp")
    temporary.write_text(updated)
    replace_file(temporary, path)
    return True


def _convert(
    root: Path, change: Callable[[Path], dict[str, int]], workers: int,
    progress: ProgressFn | None,
) -> list[dict[str, int]]:
    stores = sample_stores(root)
    results: list[dict[str, int]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for done, result in enumerate(pool.map(change, stores), start=1):
            results.append(result)
            if progress and (done == len(stores) or done % 64 == 0):
                progress(done, len(stores), "stores")
    return results


def compact_dataset(
    root: str | Path,
    *,
    workers: int = 8,
    commit: bool = True,
    progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Convert a dataset to the compact layout in place.

    Every sample store is compacted, ``manifest.json`` gets ``"version": 2`` and the
    version store, when the dataset has one, keeps its sample trees in one file. With
    ``commit`` and a version store whose working tree was clean, the result is recorded
    as a new version with a ``prep.layout`` provenance record; the ``train-ready`` tag
    moves to it, because no chunk changed. A dataset with uncommitted changes is
    converted and left uncommitted.

    Returns a report with the file counts before and after.
    """
    from frontier_data.versions import VersionStore

    root = Path(root)
    before = dataset_layout(root)
    store = VersionStore(root)
    clean = store.initialized and store.status().clean
    results = _convert(root, compact_store, workers, progress)
    changed = _set_manifest_version(root, COMPACT_VERSION)
    version: str | None = None
    if store.initialized:
        store.pack_trees()
        if commit and clean:
            version = store.commit_layout("compact")
    after = dataset_layout(root)
    return {
        "layout": "compact", "stores": len(results),
        "removed_files": sum(r["removed_files"] for r in results),
        "manifest_changed": changed, "version": version,
        "files_before": before["files"], "files_after": after["files"],
    }


def expand_dataset(
    root: str | Path,
    *,
    workers: int = 8,
    commit: bool = True,
    progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Convert a dataset back to one metadata file per array and group, in place: the
    inverse of ``compact_dataset``. ``manifest.json`` gets ``"version": 1`` again and the
    version store one file per sample tree."""
    from frontier_data.versions import VersionStore

    root = Path(root)
    before = dataset_layout(root)
    store = VersionStore(root)
    clean = store.initialized and store.status().clean
    results = _convert(root, expand_store, workers, progress)
    changed = _set_manifest_version(root, EXPANDED_VERSION)
    version: str | None = None
    if store.initialized:
        store.unpack_trees()
        if commit and clean:
            version = store.commit_layout("expanded")
    after = dataset_layout(root)
    return {
        "layout": "expanded", "stores": len(results),
        "written_files": sum(r["written_files"] for r in results),
        "manifest_changed": changed, "version": version,
        "files_before": before["files"], "files_after": after["files"],
    }


__all__ = [
    "COMPACT_VERSION", "DEFAULT_LAYOUT", "EXPANDED_VERSION", "LAYOUTS", "LAYOUT_ENV",
    "CompactStoreError", "compact_dataset", "compact_store", "dataset_layout",
    "default_layout", "expand_dataset", "expand_store", "open_for_write",
    "require_expanded", "sample_stores", "store_layout", "writable_store",
]
