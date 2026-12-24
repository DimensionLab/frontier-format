# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")

from frontier_data.surface_ipc import write_surface_ipc  # noqa: E402


def test_surface_ipc_preserves_geometry_association_components_and_units(tmp_path):
    points = np.eye(3, dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    path = write_surface_ipc(
        tmp_path / "fields.arrow",
        points=points,
        faces=faces,
        fields={"pressure": np.array([120.0]), "velocity": np.array([[1.0, 2.0, 3.0]])},
        sample_id="case",
        location="cell",
        units={"pressure": "Pa", "velocity": "m/s"},
    )
    batch = pa.ipc.open_stream(path).read_next_batch()
    assert batch.schema.metadata[b"sample_id"] == b"case"
    assert batch.schema.field("field:velocity").metadata == {
        b"location": b"cell",
        b"components": b"3",
        b"units": b"m/s",
    }
    assert batch.column("field:pressure")[0].as_py() == [120.0]
    assert batch.column("points")[0].as_py() == points.tolist()
    assert batch.column("faces")[0].as_py() == faces.tolist()
    with pytest.raises(ValueError, match="association"):
        write_surface_ipc(
            tmp_path / "invalid.arrow",
            points=points,
            faces=faces,
            fields={"pressure": np.ones(2)},
            sample_id="case",
        )
    assert not (tmp_path / "invalid.arrow").exists()
