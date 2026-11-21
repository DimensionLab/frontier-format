# SPDX-License-Identifier: Apache-2.0
import json
import pickle

import numpy as np
import pytest

pytest.importorskip("lance", reason="pylance is not installed: pip install 'frontier-lance[lance]'")

from frontier_lance.loader import PointSubsetDataset  # noqa: E402
from frontier_lance.store import LanceDatasetReader, export_dataset  # noqa: E402


@pytest.fixture
def exported(surface_dataset, tmp_path):
    root, truth = surface_dataset
    report = export_dataset(root, tmp_path / "export")
    return LanceDatasetReader(tmp_path / "export"), truth, report, root


def test_round_trip_arrays_are_equal(exported):
    reader, truth, report, _ = exported
    assert report.samples == len(truth) and reader.sample_ids == list(truth)
    assert set(reader.keys) == set(next(iter(truth.values()))["arrays"])
    for sid, expected in truth.items():
        got = reader.sample(sid)
        assert set(got) == set(expected["arrays"])
        for key, values in expected["arrays"].items():
            assert got[key].dtype == values.dtype and got[key].shape == values.shape
            np.testing.assert_array_equal(got[key], values)
            assert got[key].flags.writeable
        assert reader.parameters(sid) == expected["parameters"]
        assert reader.forces(sid)["cd"] == pytest.approx(0.3 + 0.01 * int(sid[-2:]))


def test_source_is_not_modified(surface_dataset, tmp_path):
    root, _ = surface_dataset

    def state() -> dict:
        return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*")}

    before = state()
    export_dataset(root, tmp_path / "export")
    LanceDatasetReader(tmp_path / "export").sample("case_00")
    assert state() == before


def test_row_subsets_keep_the_requested_order(exported):
    reader, truth, _, _ = exported
    sid = "case_03"
    points = truth[sid]["arrays"]["surface.zarr/points"]
    rows = np.random.default_rng(1).permutation(len(points))[:17]
    np.testing.assert_array_equal(reader.read(sid, "surface.zarr/points", rows), points[rows])
    np.testing.assert_array_equal(reader.read(sid, "surface.zarr/points", [-1, 0, -1]),
                                  points[[-1, 0, -1]])
    np.testing.assert_array_equal(reader.read(sid, "surface.zarr/points", slice(3, 30, 4)),
                                  points[3:30:4])
    np.testing.assert_array_equal(reader.read(sid, "surface.zarr/points", slice(5, 9)),
                                  points[5:9])
    with pytest.raises(IndexError):
        reader.read(sid, "surface.zarr/points", [len(points)])
    with pytest.raises(KeyError):
        reader.read(sid, "surface.zarr/nothing")
    with pytest.raises(KeyError):
        reader.read("no_such_case", "surface.zarr/points")


def test_manifest_splits_and_filter(exported):
    reader, truth, _, root = exported
    assert reader.manifest == json.loads((root / "manifest.json").read_text())
    assert reader.ids("train") == list(truth)[:-2] and reader.split("case_05") == "test"
    fast = reader.scan("inlet_velocity >= 1.0 AND split = 'train'").column("id").to_pylist()
    assert fast == ["case_02", "case_03"]
    assert reader.versions()[0]["version"] == 1


def test_export_refuses_an_existing_directory_and_mixed_shapes(surface_dataset, tmp_path):
    from frontier_data.layout import open_for_write

    root, _ = surface_dataset
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        export_dataset(root, tmp_path / "taken")
    # a change in place: a store in the compact layout gets its node files back first
    group = open_for_write(root / "samples" / "case_01" / "surface.zarr")
    del group["points"]
    group.create_array("points", data=np.zeros((5, 2), dtype="float32"))
    with pytest.raises(ValueError, match="one row shape per key"):
        export_dataset(root, tmp_path / "mixed")
    only = export_dataset(root, tmp_path / "some", keys=["surface.zarr/faces"])
    assert list(only.arrays) == ["surface.zarr/faces"]
    with pytest.raises(KeyError):
        export_dataset(root, tmp_path / "none", keys=["surface.zarr/absent"])


def test_transient_synthetic_dataset_round_trips(tmp_path):
    from frontier_data.synthetic import write_synthetic_dataset
    from frontier_lance.store import sample_arrays

    dataset = write_synthetic_dataset(tmp_path / "grid", kind="grid", n_samples=3, n_steps=4,
                                      size=16)
    export_dataset(dataset.root, tmp_path / "grid.lance")
    reader = LanceDatasetReader(tmp_path / "grid.lance")
    checked = 0
    for sid in dataset.sample_ids:
        for key, array in sample_arrays(dataset.sample_dir(sid)):
            source = np.asarray(array[...])
            expected = source.reshape(1) if source.ndim == 0 else source
            np.testing.assert_array_equal(reader.read(sid, key), expected)
            checked += 1
    assert checked >= 3


def test_reader_survives_pickling(exported):
    reader, truth, _, _ = exported
    reader.read("case_00", "surface.zarr/points")
    clone = pickle.loads(pickle.dumps(reader))
    np.testing.assert_array_equal(clone.read("case_04", "surface.zarr/faces"),
                                  truth["case_04"]["arrays"]["surface.zarr/faces"])


def test_point_subset_dataset_matches_the_source(exported):
    reader, truth, _, _ = exported
    data = PointSubsetDataset(
        reader, reader.ids("train"), points_key="surface.zarr/points",
        field_key="surface.zarr/cell_fields/p", cells_key="surface.zarr/faces", num_points=32,
    )
    item = data[2]
    arrays = truth[item["id"]]["arrays"]
    faces = arrays["surface.zarr/faces"][item["rows"]]
    centres = arrays["surface.zarr/points"][faces].astype("float64").mean(axis=1)
    np.testing.assert_allclose(item["points"], centres.astype("float32"), rtol=1e-6)
    pressure = arrays["surface.zarr/cell_fields/p"]
    np.testing.assert_array_equal(item["values"], pressure[item["rows"]])
    assert item["mask"].all() and len(set(item["rows"].tolist())) == 32
    first = data[2]["rows"]
    data.set_epoch(1)
    assert not np.array_equal(first, data[2]["rows"])

    padded = PointSubsetDataset(
        reader, ["case_00"], points_key="surface.zarr/points",
        field_key="surface.zarr/fields/temperature", num_points=64,
    )[0]
    assert padded["points"].shape == (64, 3) and padded["mask"].sum() == 40
    np.testing.assert_array_equal(
        padded["values"][:40], truth["case_00"]["arrays"]["surface.zarr/fields/temperature"],
    )
