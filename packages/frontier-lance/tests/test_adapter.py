# SPDX-License-Identifier: Apache-2.0
import tomllib
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lance", reason="pylance is not installed: pip install 'frontier-lance[lance]'")

from arrayroute.reader import ArrayReader  # noqa: E402
from frontier_lance import adapter  # noqa: E402
from frontier_lance.store import export_dataset  # noqa: E402


@pytest.fixture
def export(surface_dataset, tmp_path):
    root, truth = surface_dataset
    export_dataset(root, tmp_path / "export")
    return str(tmp_path / "export"), truth


def test_backend_reads_planned_selections(export):
    store, truth = export
    points = truth["case_02"]["arrays"]["surface.zarr/points"]
    backend = adapter.lance({"store": store, "array_path": "case_02/surface.zarr/points"})
    assert backend.spec.shape == points.shape and backend.dtype == points.dtype
    reader = ArrayReader(backend, buffer_bytes=1 << 20)
    np.testing.assert_array_equal(reader.read((slice(None), slice(None))), points)
    np.testing.assert_array_equal(reader.read((slice(4, 40, 3), slice(0, 2))), points[4:40:3, 0:2])
    np.testing.assert_array_equal(reader.read((7, slice(None))), points[7])
    np.testing.assert_array_equal(reader.read((slice(10, 20), 1)), points[10:20, 1])
    with pytest.raises(MemoryError):
        ArrayReader(backend, buffer_bytes=points.nbytes // 2).read((slice(None), slice(None)))
    backend.close()


def test_source_must_name_store_sample_and_key(export):
    store, _ = export
    with pytest.raises(ValueError):
        adapter.lance({"store": store})
    with pytest.raises(ValueError):
        adapter.lance({"store": store, "array_path": "case_02"})
    with pytest.raises(KeyError):
        adapter.lance({"store": store, "array_path": "case_02/surface.zarr/absent"})


def test_adapter_is_registered_and_opens_through_the_plugin_contract(export):
    from frontier_data.query import ArrayFieldReader
    from frontier_plugins import data_adapters

    store, truth = export
    entries = [e for e in metadata.entry_points(group=data_adapters.GROUP) if e.name == "lance"]
    if not entries:
        pytest.skip("frontier-lance is not installed as a distribution in this environment")
    manifest = tomllib.loads((Path(adapter.__file__).parent / "plugin.toml").read_text())
    assert entries[0].value == "frontier_lance.adapter:lance"
    dist = entries[0].dist
    assert dist is not None and manifest["version"] == dist.version
    row, = [r for r in data_adapters.catalog() if r["plugin"] == "frontier-lance"]
    assert row["available"], row["problems"]
    faces = truth["case_01"]["arrays"]["surface.zarr/faces"]
    with ArrayFieldReader.from_plugin(
        "frontier-lance", "lance", {"store": store, "array_path": "case_01/surface.zarr/faces"},
        dimensions=("cell", "corner"), units="1", association="cell",
    ) as reader:
        result = reader.read_rows([5, 0, -1])
        np.testing.assert_array_equal(result.values, faces[[5, 0, -1]])
        info = reader.adapter_info
        assert info is not None and info["plugin"] == "frontier-lance"
