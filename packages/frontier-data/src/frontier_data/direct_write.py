# SPDX-License-Identifier: Apache-2.0
"""Write the arrays and groups of a sample store as files, with the bytes Zarr-Python writes.

Creating an array through the Zarr library costs several milliseconds before a byte of
data is stored: every metadata file goes through the library's asynchronous store layer.
A sample store has tens of arrays and groups, so that cost was most of the time of a
dataset conversion once compression ran on threads.

This module writes the same files without those calls:

- the metadata document of an array or group is the one the library writes. A template
  is made by the library itself, once per data type, rank and compression level, and only
  the shape, the chunk shape and the attributes are filled in;
- a chunk is the little-endian bytes of the array, padded to the chunk shape with the fill
  value at the edges, compressed with the Blosc settings of the template. A chunk that
  holds only the fill value is not stored, as in the library.

The result is byte-identical to the library's (``tests/test_direct_write.py`` compares
every file). Anything this module does not cover is written by the library: shards, a
store that is not a local directory, data types other than booleans, integers and
floating-point numbers. ``FRONTIER_DIRECT_WRITES=0`` writes everything with the library.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

#: set to ``0`` to write every array and group through the Zarr library
DIRECT_ENV = "FRONTIER_DIRECT_WRITES"
_SHUFFLE = {"noshuffle": 0, "shuffle": 1, "bitshuffle": 2}
_BITS = {1: "u1", 2: "u2", 4: "u4", 8: "u8"}
_lock = threading.Lock()
_array_templates: dict[tuple[str, int, int], dict[str, Any]] = {}
_group_template: dict[str, Any] | None = None


def enabled() -> bool:
    return os.environ.get(DIRECT_ENV, "1").strip().lower() not in {"0", "false", "no", "off"}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _dump(document: dict[str, Any]) -> bytes:
    # the formatting of the Zarr library's metadata files
    return json.dumps(document, indent=2, allow_nan=True, default=_json_default).encode()


def _write_new(path: Path, data: bytes) -> None:
    """Create a file that must not exist yet. A node is written into a directory this
    process just made, so there is nothing to replace and no reader to protect."""
    with open(path, "xb") as stream:
        stream.write(data)


def supported(dtype: np.dtype, shards: Any) -> bool:
    """Whether an array of this type is written here; otherwise the library writes it."""
    little = dtype.byteorder == "<" or (dtype.byteorder == "=" and sys.byteorder == "little")
    return (shards is None and dtype.kind in "biuf" and dtype.itemsize in _BITS
            and (dtype.itemsize == 1 or little))


def local_directory(group: Any) -> Path | None:
    """The directory of a group when it is on a local file system, else ``None``."""
    if isinstance(group, DirectGroup):
        return group.directory
    store = getattr(group, "store", None)
    root = getattr(store, "root", None)
    if root is None or type(store).__name__ != "LocalStore":
        return None
    if getattr(store, "read_only", False):
        return None
    path = getattr(group, "path", "")
    return Path(root) / path if path else Path(root)


def _array_template(dtype: np.dtype, ndim: int, level: int) -> dict[str, Any]:
    key = (dtype.str, ndim, level)
    with _lock:
        found = _array_templates.get(key)
        if found is None:
            import zarr
            from zarr.codecs import BloscCodec

            with tempfile.TemporaryDirectory(prefix="frontier-template-") as scratch:
                zarr.create_array(
                    store=scratch, shape=(1,) * ndim, dtype=dtype, chunks=(1,) * ndim,
                    compressors=[BloscCodec(cname="zstd", clevel=level, shuffle="shuffle")],
                    chunk_key_encoding={"name": "default", "configuration": {"separator": "."}},
                    zarr_format=3,
                )
                found = json.loads((Path(scratch) / "zarr.json").read_text())
            grid = found.get("chunk_grid", {})
            names = [c.get("name") for c in found.get("codecs", []) if isinstance(c, dict)]
            if (found.get("shape") != [1] * ndim or grid.get("name") != "regular"
                    or grid.get("configuration", {}).get("chunk_shape") != [1] * ndim
                    or names != ["bytes", "blosc"] or "attributes" not in found
                    or found.get("fill_value") not in (0, 0.0, False)):
                raise RuntimeError("the Zarr library writes array metadata this writer "
                                   f"does not know; set {DIRECT_ENV}=0")
            _array_templates[key] = found
        return found


def _group_document(attributes: dict[str, Any]) -> dict[str, Any]:
    global _group_template
    with _lock:
        template = _group_template
        if template is None:
            import zarr

            with tempfile.TemporaryDirectory(prefix="frontier-template-") as scratch:
                zarr.open_group(scratch, mode="w", zarr_format=3)
                template = json.loads((Path(scratch) / "zarr.json").read_text())
            if (not isinstance(template, dict) or template.get("node_type") != "group"
                    or template.get("attributes") != {}):
                raise RuntimeError("the Zarr library writes group metadata this writer "
                                   f"does not know; set {DIRECT_ENV}=0")
            _group_template = template
    return {k: (dict(attributes) if k == "attributes" else v) for k, v in template.items()}


class DirectGroup:
    """A group of a local Zarr v3 store that is written as files.

    ``attributes`` are written with the group. ``update_attributes`` rewrites the
    metadata file; give the attributes when the group is made where they are known.
    """

    def __init__(self, directory: Path, attributes: dict[str, Any] | None = None) -> None:
        self.directory = Path(directory)
        self.attributes: dict[str, Any] = dict(attributes or {})
        self.directory.mkdir(parents=True, exist_ok=False)
        _write_new(self.directory / "zarr.json", _dump(_group_document(self.attributes)))

    def create_group(self, name: str, attributes: dict[str, Any] | None = None) -> DirectGroup:
        return DirectGroup(self.directory / name, attributes)

    def update_attributes(self, attributes: dict[str, Any]) -> None:
        self.attributes.update(attributes)
        temporary = self.directory / "zarr.json.tmp"
        temporary.write_bytes(_dump(_group_document(self.attributes)))
        os.replace(temporary, self.directory / "zarr.json")


class WrittenArray:
    """What ``create_array`` returns: the place of the array. ``open`` gives the library's
    array, after the chunks are stored."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def open(self) -> Any:
        import zarr

        return zarr.open_array(str(self.directory), mode="r")


def _is_fill(chunk: np.ndarray) -> bool:
    """Whether a chunk holds only the fill value (zero). Floating-point zeros are compared
    by their bits, as in the library: a negative zero is data."""
    if chunk.dtype.kind == "f":
        return not chunk.view(_BITS[chunk.dtype.itemsize]).any()
    return not chunk.any()


def create_array(
    directory: Path,
    data: np.ndarray,
    chunks: tuple[int, ...],
    *,
    level: int,
    attributes: dict[str, Any] | None = None,
) -> tuple[WrittenArray, Any]:
    """Write the metadata of an array now and return ``(handle, store)``. ``store()``
    compresses and writes the chunks; it may run on another thread."""
    from numcodecs import Blosc

    data = np.ascontiguousarray(data)
    template = _array_template(data.dtype, data.ndim, level)
    document = dict(template)
    document["shape"] = [int(n) for n in data.shape]
    document["chunk_grid"] = {
        **template["chunk_grid"], "configuration": {"chunk_shape": [int(c) for c in chunks]}}
    document["attributes"] = dict(attributes or {})
    blosc = next(c["configuration"] for c in template["codecs"] if c["name"] == "blosc")
    codec = Blosc(cname=blosc["cname"], clevel=blosc["clevel"],
                  shuffle=_SHUFFLE[blosc["shuffle"]], blocksize=blosc["blocksize"],
                  typesize=blosc["typesize"])
    directory.mkdir(parents=True, exist_ok=False)
    _write_new(directory / "zarr.json", _dump(document))

    def store() -> None:
        if not data.size:
            return
        counts = [-(-n // c) for n, c in zip(data.shape, chunks, strict=True)]
        for index in itertools.product(*(range(n) for n in counts)):
            region = tuple(slice(i * c, min((i + 1) * c, n))
                           for i, c, n in zip(index, chunks, data.shape, strict=True))
            chunk = data[region]
            if chunk.shape != tuple(chunks):
                padded = np.zeros(chunks, dtype=data.dtype)  # the fill value at the edges
                padded[tuple(slice(0, n) for n in chunk.shape)] = chunk
                chunk = padded
            if _is_fill(chunk):
                continue
            chunk = np.ascontiguousarray(chunk)
            encoded = codec.encode(chunk.view(np.uint8).reshape(-1))
            _write_new(directory / ("c." + ".".join(map(str, index))), encoded)

    return WrittenArray(directory), store
