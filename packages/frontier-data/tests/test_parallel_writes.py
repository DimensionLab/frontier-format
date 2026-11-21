# SPDX-License-Identifier: Apache-2.0
"""Arrays of a sample are stored by a thread pool. The files are those of a sequential write."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from frontier_data import dataset as dataset_module
from frontier_data.dataset import _write_array, parallel_array_writes, write_surface
from frontier_data.mesh import make_box_mesh
from frontier_data.synthetic import write_synthetic_dataset


def _files(root: Path) -> dict[str, str]:
    """Hash of every stored file. Metadata that holds a creation time is left out."""
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in {"manifest.json", "meta.json"}
    }


def _surface(subdivisions: int):
    mesh = make_box_mesh(subdivisions=subdivisions)
    mesh.point_fields["p"] = np.linspace(-1, 1, mesh.n_points, dtype=np.float32)[:, None]
    mesh.cell_fields["wss"] = np.ones((mesh.n_faces, 3), np.float32) * subdivisions
    return mesh


def test_parallel_and_sequential_writes_store_the_same_files(tmp_path, monkeypatch):
    assert dataset_module.WRITE_THREADS >= 1
    monkeypatch.setattr(dataset_module, "WRITE_THREADS", 4)
    lods = {0: _surface(8), 1: _surface(4), 2: _surface(2)}
    write_surface(tmp_path / "parallel.zarr", lods)
    write_synthetic_dataset(tmp_path / "parallel-mesh", "mesh", n_samples=2, n_steps=4, size=60)
    monkeypatch.setattr(dataset_module, "WRITE_THREADS", 1)
    write_surface(tmp_path / "sequential.zarr", lods)
    write_synthetic_dataset(tmp_path / "sequential-mesh", "mesh", n_samples=2, n_steps=4, size=60)
    stored = _files(tmp_path / "parallel.zarr")
    assert len(stored) > 30 and stored == _files(tmp_path / "sequential.zarr")
    assert _files(tmp_path / "parallel-mesh") == _files(tmp_path / "sequential-mesh")


@pytest.mark.parametrize("direct", ["1", "0"])
def test_the_block_waits_for_every_array_and_raises_the_first_failure(
        tmp_path, monkeypatch, direct):
    from frontier_data import direct_write

    monkeypatch.setenv(direct_write.DIRECT_ENV, direct)  # both ways of storing an array
    monkeypatch.setattr(dataset_module, "WRITE_THREADS", 4)
    group: Any = zarr.open_group(str(tmp_path / "a.zarr"), mode="w", zarr_format=3)
    values = np.arange(3000, dtype=np.float32).reshape(1000, 3)
    with parallel_array_writes():
        for index in range(12):
            _write_array(group, f"a{index}", values + index, dims=["point", "space"])
        with parallel_array_writes():  # a nested block joins the outer one
            _write_array(group, "nested", values)
    for index in range(12):
        assert np.array_equal(group[f"a{index}"][...], values + index)
        assert group[f"a{index}"].attrs["dims"] == ["point", "space"]
    assert np.array_equal(group["nested"][...], values)

    class RefusedError(RuntimeError):
        pass

    def refuse(*_args, **_kwargs):
        raise RefusedError

    with pytest.raises(RefusedError), parallel_array_writes():
        array = _write_array(group, "ok", values)
        if direct == "1":
            monkeypatch.setattr(direct_write, "_is_fill", refuse)
        else:
            monkeypatch.setattr(type(array), "__setitem__", refuse)
        _write_array(group, "bad", values)
    monkeypatch.undo()
    # the next write outside a block is sequential and complete on return
    _write_array(group, "after", values)
    assert np.array_equal(group["after"][...], values)
