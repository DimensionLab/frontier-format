# SPDX-License-Identifier: Apache-2.0
"""Every kind of dataset the writers of this package produce reads the same with each engine.

The default engine is ``auto``. It must read every array these writers store with
Zarrista (no fallback) and return the values Zarr-Python returns.
"""
from __future__ import annotations

import numpy as np
import pytest

from arrayroute.engine_check import check_tree
from arrayroute.session import LocalReadSession
from frontier_data import Dataset, DatasetWriter
from frontier_data.arrays import GridLayoutPolicy, Sample
from frontier_data.mesh import make_box_mesh
from frontier_data.synthetic import write_synthetic_dataset

pytest.importorskip("zarrista")

ENGINES = ("zarrista", "auto", "tensorstore")


def assert_engines_agree(root, *, minimum: int = 1) -> dict:
    report = check_tree(root, engines=ENGINES)
    assert report["arrays"] >= minimum
    for array in report["results"]:
        for engine, entry in array["engines"].items():
            assert entry["status"] == "same", (array["path"], engine, entry)
        assert array["engines"]["auto"]["used"] == "zarrista", array["path"]
    return report


@pytest.mark.parametrize("kind", ["grid", "grid_advection", "mesh", "point_cloud", "surface"])
def test_transient_datasets_read_the_same(tmp_path, kind):
    write_synthetic_dataset(tmp_path, kind, n_samples=2, n_steps=5, size=6 if kind == "surface"
                            else 12 if kind.startswith("grid") else 60)
    report = assert_engines_agree(tmp_path, minimum=6)
    dtypes = {array["dtype"] for array in report["results"]}
    assert "<f4" in dtypes and "<f8" in dtypes  # fields and the time axis


def test_steady_surfaces_with_lods_and_ragged_samples_read_the_same(tmp_path):
    def surface(subdivisions: int):
        mesh = make_box_mesh(subdivisions=subdivisions)
        mesh.point_fields["p"] = np.linspace(-1, 1, mesh.n_points, dtype=np.float32)[:, None]
        mesh.cell_fields["wss"] = np.ones((mesh.n_faces, 3), np.float32) * subdivisions
        return mesh

    writer = DatasetWriter(tmp_path, "ragged")
    sizes = {}
    for subdivisions in (2, 3, 8):  # a different point and face count per sample
        sid = f"box_{subdivisions}"
        levels = {0: surface(subdivisions), 1: surface(subdivisions - 1)}
        writer.write_surface_sample(sid, levels, parameters={"n": float(subdivisions)})
        sizes[sid] = levels[0].n_points
    writer.finalize()
    assert len(set(sizes.values())) == 3
    report = assert_engines_agree(tmp_path, minimum=15)
    assert any("/lod/" in array["path"] for array in report["results"])
    assert {"|b1", "<i4", "<f4"} & {array["dtype"] for array in report["results"]}
    for engine in ("zarr-python", "auto"):
        dataset = Dataset(tmp_path)
        for sid, n_points in sizes.items():
            stored = dataset.sample(sid, session=LocalReadSession(engine)).surface()
            assert stored.n_points == n_points


def test_sharded_grid_arrays_read_the_same(tmp_path):
    values = np.random.default_rng(3).normal(size=(6, 16, 12, 10, 2)).astype(np.float32)
    writer = DatasetWriter(tmp_path, "sharded")
    writer.write_grid_sample(
        "volume", fields={"velocity": values}, times=np.arange(6.0), spacing=[1.0, 1.0, 1.0],
        static={"wet": np.ones((16, 12, 10), bool)},
        signals={"force": np.arange(18.0, dtype=np.float32).reshape(6, 3)},
        storage_layout=GridLayoutPolicy(chunk_bytes=4096, shard_bytes=32768),
    )
    writer.finalize()
    report = assert_engines_agree(tmp_path, minimum=4)
    velocity = next(a for a in report["results"] if a["path"].endswith("fields/velocity"))
    assert "sharding_indexed" in velocity["codecs"] and "shard:blosc" in velocity["codecs"]
    reference = Sample.open(tmp_path / "samples/volume",
                            session=LocalReadSession("zarr-python"))
    default = Sample.open(tmp_path / "samples/volume")
    assert default.read_session.engine == "auto"
    for t in (None, 0, -1, slice(1, 6, 2), [5, 0, 0, 2]):
        expected, actual = reference.field("velocity", t), default.field("velocity", t)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
