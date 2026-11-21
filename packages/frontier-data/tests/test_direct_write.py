# SPDX-License-Identifier: Apache-2.0
"""Arrays and groups written as files are, byte for byte, what the Zarr library writes."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from zarr.storage import MemoryStore

from frontier_data import direct_write
from frontier_data.dataset import (
    DatasetWriter,
    _write_array,
    compression,
    parallel_array_writes,
    write_surface,
)
from frontier_data.mesh import make_box_mesh
from frontier_data.synthetic import write_synthetic_dataset


def files(root: Path, skip: tuple[str, ...] = ()) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file() and path.name not in skip
    }


def both(tmp_path: Path, monkeypatch, write) -> tuple[dict[str, str], dict[str, str]]:
    """Run ``write(directory)`` with the library and with the direct writer."""
    out = []
    for name, setting in (("library", "0"), ("direct", "1")):
        monkeypatch.setenv(direct_write.DIRECT_ENV, setting)
        write(tmp_path / name)
        out.append(files(tmp_path / name, skip=("manifest.json", "meta.json")))
    return out[0], out[1]


RNG = np.random.default_rng(5)
ARRAYS: dict[str, tuple[np.ndarray, tuple[int, ...] | None, list[str] | None]] = {
    "f4": (RNG.normal(size=(700, 3)).astype("f4"), None, ["point", "space"]),
    "f8": (RNG.normal(size=(50, 1)), None, ["point", "component"]),
    "f2": (RNG.normal(size=(40, 2)).astype("f2"), None, None),
    "i4": (RNG.integers(-9, 9, size=(300, 3)).astype("i4"), None, ["cell", "cell_node"]),
    "i8": (RNG.integers(-9, 9, size=(30,)).astype("i8"), None, ["cell"]),
    "i2": (RNG.integers(-9, 9, size=(30, 4)).astype("i2"), None, None),
    "u1": (RNG.integers(0, 255, size=(64,)).astype("u1"), None, None),
    "u4": (RNG.integers(0, 9, size=(8, 2)).astype("u4"), None, None),
    "bool": (RNG.random(90) > 0.5, None, ["cell"]),
    "empty": (np.zeros((0, 3), "f4"), None, ["point", "space"]),
    "one": (np.asarray([4.5], "f8"), None, None),
    "zeros": (np.zeros((40, 3), "f4"), None, None),
    "negative-zeros": (np.full((40, 3), -0.0, "f4"), None, None),
    "nan": (np.full((12, 2), np.nan, "f8"), None, None),
    "false": (np.zeros(33, bool), None, None),
    # several chunks: a partial chunk at the edge, and one that holds only zeros
    "chunked": (np.concatenate([RNG.normal(size=(2000, 3)), np.zeros((1000, 3)),
                                RNG.normal(size=(417, 3))]).astype("f4"), (1000, 3), None),
    "chunked-2d": (RNG.normal(size=(50, 7)).astype("f8"), (16, 4), ["time", "component"]),
    "three-d": (RNG.integers(0, 5, size=(5, 6, 7)).astype("i4"), (2, 6, 7), ["time", "y", "x"]),
    "non-contiguous": (RNG.normal(size=(60, 6)).astype("f4")[::2, ::3], None, None),
    "unicode-dims": (RNG.normal(size=(6, 2)).astype("f4"), None, ["bod", "zložka"]),
}


@pytest.mark.parametrize("level", [0, 1, 5, 9])
def test_arrays_have_the_bytes_of_the_library(tmp_path, monkeypatch, level):
    def write(directory: Path) -> None:
        group: Any = zarr.open_group(str(directory / "s.zarr"), mode="w", zarr_format=3)
        fields = group.create_group("fields")
        with compression(level), parallel_array_writes():
            for name, (data, chunks, dims) in ARRAYS.items():
                _write_array(fields if dims else group, name, data, dims=dims, chunks=chunks)

    library, direct = both(tmp_path, monkeypatch, write)
    assert len(library) > 2 * len(ARRAYS) - 8
    assert direct == library
    # the library reads what was written directly
    group: Any = zarr.open_group(str(tmp_path / "direct/s.zarr"), mode="r")
    for name, (data, _chunks, dims) in ARRAYS.items():
        stored = group["fields"][name] if dims else group[name]
        assert stored.dtype == data.dtype and stored.shape == data.shape
        assert np.asarray(stored[...]).tobytes() == np.ascontiguousarray(data).tobytes()
        assert dict(stored.attrs) == ({"dims": dims} if dims else {})


def test_a_surface_store_has_the_bytes_of_the_library(tmp_path, monkeypatch):
    def surface(subdivisions: int):
        mesh = make_box_mesh(subdivisions=subdivisions)
        mesh.point_fields["p"] = np.linspace(-1, 1, mesh.n_points, dtype=np.float32)[:, None]
        mesh.cell_fields["wss"] = np.ones((mesh.n_faces, 3), np.float32) * subdivisions
        mesh.cell_fields["zero"] = np.zeros((mesh.n_faces, 1), np.float32)
        return mesh

    lods = {0: surface(8), 1: surface(4), 3: surface(2)}
    library, direct = both(tmp_path, monkeypatch,
                           lambda directory: write_surface(directory / "surface.zarr", lods))
    assert len(library) > 30 and direct == library
    # an existing store is replaced, as before
    monkeypatch.setenv(direct_write.DIRECT_ENV, "1")
    write_surface(tmp_path / "direct/surface.zarr", {0: surface(2)})
    assert zarr.open_group(str(tmp_path / "direct/surface.zarr"), mode="r").attrs[
        "lod_levels"] == [0]


@pytest.mark.parametrize("kind", ["grid", "mesh", "point_cloud", "surface"])
def test_datasets_of_every_writer_are_the_same_files(tmp_path, monkeypatch, kind):
    def write(directory: Path) -> None:
        write_synthetic_dataset(directory, kind, n_samples=2, n_steps=4,
                                size=6 if kind == "surface" else 12 if kind == "grid" else 40)

    library, direct = both(tmp_path, monkeypatch, write)
    assert len(library) > 10 and direct == library


def test_steady_surface_samples_with_static_arrays_are_the_same_files(tmp_path, monkeypatch):
    def write(directory: Path) -> None:
        writer = DatasetWriter(directory, "boxes")
        for subdivisions in (2, 3):
            mesh = make_box_mesh(subdivisions=subdivisions)
            mesh.point_fields["p"] = np.ones((mesh.n_points, 1), np.float32)
            writer.write_surface_sample(
                f"box_{subdivisions}", {0: mesh, 1: make_box_mesh(subdivisions=1)},
                static={"face_parent": np.arange(mesh.n_faces, dtype=np.int32)},
                attrs={"note": "x", "values": np.arange(3)},
                parameters={"n": float(subdivisions)})
        writer.finalize()

    library, direct = both(tmp_path, monkeypatch, write)
    assert any("static/face_parent" in name for name in library)
    assert direct == library


def test_what_the_direct_writer_does_not_cover_is_written_by_the_library(tmp_path, monkeypatch):
    monkeypatch.setenv(direct_write.DIRECT_ENV, "1")
    calls: list[str] = []
    original = direct_write.create_array

    def spy(directory, *args, **kwargs):
        calls.append(directory.name)
        return original(directory, *args, **kwargs)

    monkeypatch.setattr(direct_write, "create_array", spy)
    group: Any = zarr.open_group(str(tmp_path / "s.zarr"), mode="w", zarr_format=3)
    values = np.arange(48, dtype=np.float32).reshape(16, 3)
    _write_array(group, "plain", values)
    _write_array(group, "sharded", values, chunks=(4, 3), shards=(8, 3))
    _write_array(group, "big-endian", values.astype(">f4"))
    _write_array(group, "complex", values.astype("c8"))
    assert calls == ["plain"]
    for name in ("plain", "sharded", "big-endian", "complex"):
        assert np.array_equal(group[name][...], values.astype(group[name].dtype)), name
    assert not direct_write.supported(np.dtype(">f4"), None)
    assert not direct_write.supported(np.dtype("f4"), (8, 3))
    assert direct_write.supported(np.dtype("bool"), None)
    # a name that exists is the library's error, not a second array
    with pytest.raises(Exception, match="plain|exists|contains"):  # noqa: B017, PT011
        _write_array(group, "plain", values)
    # a store in memory has no directory
    memory: Any = zarr.open_group(MemoryStore(), mode="w", zarr_format=3)
    _write_array(memory, "a", values)
    assert calls == ["plain"] and np.array_equal(memory["a"][...], values)

    monkeypatch.setenv(direct_write.DIRECT_ENV, "0")
    assert not direct_write.enabled()
    _write_array(group, "library", values)
    assert calls == ["plain"]


def test_a_direct_group_keeps_its_attributes(tmp_path):
    group = direct_write.DirectGroup(tmp_path / "g.zarr", {"a": 1})
    child = group.create_group("fields", {"unit": "Pa"})
    child.update_attributes({"n": np.int64(3), "bounds": [np.float32(0.5), 2.0]})
    root = zarr.open_group(str(tmp_path / "g.zarr"), mode="r")
    assert dict(root.attrs) == {"a": 1}
    assert dict(root["fields"].attrs) == {"unit": "Pa", "n": 3, "bounds": [0.5, 2.0]}
    with pytest.raises(FileExistsError):
        direct_write.DirectGroup(tmp_path / "g.zarr")
    assert direct_write.local_directory(child) == tmp_path / "g.zarr/fields"
    assert direct_write.local_directory(root) is None  # opened read-only
    writable = zarr.open_group(str(tmp_path / "g.zarr"), mode="r+")
    assert direct_write.local_directory(writable) == tmp_path / "g.zarr"
    assert direct_write.local_directory(writable["fields"]) == tmp_path / "g.zarr/fields"
