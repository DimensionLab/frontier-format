# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from frontier_lance.index import GEOMETRY_NAMES, geometry_descriptor

pytest.importorskip(
    "lancedb", reason="lancedb is not installed: pip install 'frontier-lance[lance]'",
)

from frontier_lance.index import CaseIndex  # noqa: E402
from frontier_lance.store import LanceDatasetReader, export_dataset  # noqa: E402
from frontier_lance.tables import ResultStore  # noqa: E402


def test_geometry_descriptor_separates_size_and_place():
    rng = np.random.default_rng(0)
    cloud = rng.normal(size=(500, 3)) * [3.0, 1.0, 0.2]
    base = geometry_descriptor(cloud)
    assert base.shape == (len(GEOMETRY_NAMES),)
    assert base[6] > base[7] > base[8] > 0  # principal axes, largest first
    np.testing.assert_allclose(geometry_descriptor(cloud * 2)[:3], base[:3] * 2)
    np.testing.assert_allclose(geometry_descriptor(cloud + 5)[3:6], base[3:6] + 5)
    assert geometry_descriptor(cloud[:, :2]).shape == base.shape
    with pytest.raises(ValueError):
        geometry_descriptor(np.zeros((0, 3)))


def _brute_force(matrix: np.ndarray, query: np.ndarray, k: int) -> list[int]:
    return np.argsort(np.linalg.norm(matrix - query, axis=1), kind="stable")[:k].tolist()


def test_nearest_matches_brute_force_and_respects_the_filter(surface_dataset, tmp_path):
    root, truth = surface_dataset
    index = CaseIndex.build(root, tmp_path / "db")
    assert len(index) == len(truth)
    assert index.vector_columns == ["vector", "parameters", "geometry"]
    ids = list(truth)
    raw = np.array([[truth[s]["parameters"][n] for n in index.parameter_names] for s in ids])
    scaled = (raw - raw.mean(axis=0)) / raw.std(axis=0)

    found = index.nearest("case_02", by="parameters", k=3)
    expected = [i for i in _brute_force(scaled, scaled[2], 4) if i != 2][:3]
    assert [row["id"] for row in found] == [ids[i] for i in expected]
    assert found[0]["distance"] == pytest.approx(np.linalg.norm(scaled[expected[0]] - scaled[2]),
                                                 rel=1e-5)
    assert found[0]["parameters"] == truth[found[0]["id"]]["parameters"]

    with_self = index.nearest("case_02", by="parameters", k=1, include_self=True)
    assert with_self[0]["id"] == "case_02"
    assert with_self[0]["distance"] == pytest.approx(0, abs=1e-6)

    by_value = index.nearest(parameters=truth["case_04"]["parameters"], k=1)
    assert by_value[0]["id"] == "case_04"

    filtered = index.nearest("case_05", k=10, where="split = 'train' AND inlet_velocity < 1.2")
    assert {row["id"] for row in filtered} == {"case_00", "case_01", "case_02"}
    assert [row["distance"] for row in filtered] == sorted(row["distance"] for row in filtered)

    assert index.novelty("case_05", k=2) > index.novelty("case_02", k=2)
    assert [r["id"] for r in index.filter("inlet_temperature <= 260")] == ["case_04", "case_05"]
    with pytest.raises(ValueError):
        index.nearest("case_01", parameters=truth["case_01"]["parameters"])
    with pytest.raises(KeyError):
        index.nearest("absent")


def test_index_from_a_lance_export_equals_the_one_from_the_dataset(surface_dataset, tmp_path):
    root, _ = surface_dataset
    export_dataset(root, tmp_path / "export")
    direct = CaseIndex.build(root, tmp_path / "db_a")
    from_export = CaseIndex.build(LanceDatasetReader(tmp_path / "export"), tmp_path / "db_b")
    for case in ("case_00", "case_03"):
        a, b = direct.nearest(case, k=4), from_export.nearest(case, k=4)
        assert [row["id"] for row in a] == [row["id"] for row in b]
        np.testing.assert_allclose([row["distance"] for row in a],
                                   [row["distance"] for row in b], rtol=1e-5)
    reopened = CaseIndex.open(tmp_path / "db_a")
    assert reopened.nearest("case_00", k=1) == direct.nearest("case_00", k=1)


def test_embeddings_and_an_approximate_index(tmp_path):
    rng = np.random.default_rng(3)
    count, dim = 600, 16
    vectors = rng.normal(size=(count, dim)).astype("float32")
    ids = [f"c{i}" for i in range(count)]
    index = CaseIndex.from_rows(
        ids, [{"speed": float(i % 7)} for i in range(count)], tmp_path / "db",
        embeddings=dict(zip(ids, vectors, strict=True)),
    )
    exact = index.nearest(vector=vectors[10], by="embedding", k=10)
    assert [row["id"] for row in exact] == [ids[i] for i in _brute_force(vectors, vectors[10], 10)]
    only = index.nearest(vector=vectors[10], by="embedding", k=5, where="speed = 3")
    assert all(row["parameters"]["speed"] == 3 for row in only) and len(only) == 5

    index.create_vector_index("embedding", index_type="IVF_FLAT", num_partitions=4)
    index.create_scalar_index("speed")
    approximate = index.nearest(vector=vectors[10], by="embedding", k=10, nprobes=4)
    assert [row["id"] for row in approximate] == [row["id"] for row in exact]
    with pytest.raises(KeyError):
        CaseIndex.from_rows(ids, [{} for _ in ids], tmp_path / "db2", embeddings={"c0": [1.0]})


def test_result_tables_filter_and_keep_versions(tmp_path):
    store = ResultStore(tmp_path / "results")
    first = store.append("errors", [
        {"run": "r1", "sample": f"case_{i:02d}", "rel_l2": 0.01 * i} for i in range(10)
    ])
    second = store.append("errors", [
        {"run": "r2", "sample": f"case_{i:02d}", "rel_l2": 0.02 * i} for i in range(10)
    ])
    assert second > first and store.tables() == ["errors"]
    worst = store.scan("errors", "run = 'r2' AND rel_l2 > 0.15", columns=["sample", "rel_l2"])
    assert worst.column("sample").to_pylist() == ["case_08", "case_09"]
    assert store.scan("errors").num_rows == 20
    assert store.scan("errors", version=first).num_rows == 10
    assert len(store.versions("errors")) == 2
