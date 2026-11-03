# SPDX-License-Identifier: Apache-2.0
"""Surface field interchange without a dependency on a training framework."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pyarrow as pa


def write_surface_ipc(
    path: str | Path,
    *,
    points: np.ndarray,
    faces: np.ndarray,
    fields: Mapping[str, np.ndarray],
    sample_id: str,
    location: str = "point",
    source_location: str | None = None,
    lod: int = 0,
    units: Mapping[str, str] | None = None,
) -> Path:
    """Write the surface prediction IPC contract consumed by Frontier viewers.

    Coordinates and fields use float32, connectivity int32. Scalar and vector fields
    retain their association, component count and optional physical unit metadata.
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Surface points must have shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("Surface faces must be integer triangles of shape (M, 3)")
    if faces.size and (faces.min() < 0 or faces.max() >= len(points)):
        raise ValueError("Face indices must reference existing vertices")
    if len(points) > np.iinfo(np.int32).max:
        raise ValueError("Surface exceeds IPC viewer index capacity; partition it first")
    if location not in {"point", "cell"}:
        raise ValueError("Field location must be point or cell")
    size = len(points) if location == "point" else len(faces)

    def nested(value: np.ndarray, dtype: pa.DataType, width: int) -> pa.Array:
        flat = pa.array(np.ascontiguousarray(value).reshape(-1), type=dtype)
        items = pa.FixedSizeListArray.from_arrays(flat, width)
        return pa.ListArray.from_arrays(pa.array([0, len(items)], type=pa.int32()), items)

    columns: list[pa.Array] = [nested(points, pa.float32(), 3), nested(faces, pa.int32(), 3)]
    schema_fields = [pa.field("points", columns[0].type), pa.field("faces", columns[1].type)]
    for name, values in fields.items():
        if values.ndim not in {1, 2} or len(values) != size:
            raise ValueError(
                f"Field {name!r} must match its {location} association ({size} values)"
            )
        components = 1 if values.ndim == 1 else values.shape[1]
        if components < 1:
            raise ValueError(f"Field {name!r} has no components")
        flat = pa.array(np.asarray(values, dtype=np.float32).reshape(-1), type=pa.float32())
        col = pa.ListArray.from_arrays(pa.array([0, len(flat)], type=pa.int32()), flat)
        metadata = {"location": location, "components": str(components)}
        if units is not None and name in units:
            metadata["units"] = units[name]
        columns.append(col)
        schema_fields.append(pa.field(f"field:{name}", col.type, metadata=metadata))
    schema = pa.schema(
        schema_fields,
        metadata={
            "sample_id": sample_id,
            "lod": str(lod),
            "n_points": str(len(points)),
            "n_faces": str(len(faces)),
            "kind": "frontier-predictions",
            "source_location": source_location or location,
        },
    )
    path = Path(path)
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
        writer.write_batch(pa.record_batch(columns, schema=schema))
    return path
