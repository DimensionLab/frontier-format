# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import numpy as np
import pytest
import zarr


def write_surface_dataset(root: Path, n_samples: int = 6, seed: int = 0) -> dict[str, dict]:
    """A small steady surface dataset in the Frontier layout, with a different point count per
    sample, a cell field, a point field and two parameters. Returns the arrays by sample id."""
    rng = np.random.default_rng(seed)
    truth: dict[str, dict] = {}
    entries = []
    for i in range(n_samples):
        sid = f"case_{i:02d}"
        n_points, n_faces = 40 + 7 * i, 60 + 5 * i
        arrays = {
            "surface.zarr/points": (rng.normal(size=(n_points, 3)) * (1 + i)).astype("float32"),
            "surface.zarr/faces": rng.integers(0, n_points, size=(n_faces, 3)).astype("int32"),
            "surface.zarr/cell_area": rng.random(n_faces).astype("float32"),
            "surface.zarr/cell_fields/p": rng.normal(size=(n_faces, 1)).astype("float32"),
            "surface.zarr/fields/temperature": rng.normal(size=(n_points, 1)).astype("float64"),
        }
        sample = root / "samples" / sid
        sample.mkdir(parents=True)
        group = zarr.open_group(str(sample / "surface.zarr"), mode="w")
        for key, values in arrays.items():
            group.create_array(key.split("/", 1)[1], data=values)
        parameters = {"inlet_velocity": 0.5 + 0.25 * i, "inlet_temperature": 300.0 - 10.0 * i}
        (sample / "meta.json").write_text(json.dumps({"id": sid, "conditions": {}}))
        (sample / "forces.json").write_text(json.dumps({"cd": 0.3 + 0.01 * i}))
        entries.append({"id": sid, "path": f"samples/{sid}", "n_points": n_points,
                        "n_faces": n_faces, "parameters": parameters})
        truth[sid] = {"arrays": arrays, "parameters": parameters}
    ids = [e["id"] for e in entries]
    manifest = {
        "format": "frontier-dataset", "version": 1, "minor": 1, "name": "bend-test",
        "parameters": ["inlet_velocity", "inlet_temperature"], "samples": entries,
        "splits": {"train": ids[:-2], "val": ids[-2:-1], "test": ids[-1:]},
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return truth


@pytest.fixture(params=["expanded", "compact"])
def surface_dataset(request, tmp_path):
    """The dataset in both layouts of the format: one metadata file per array (version 1),
    and one per sample store (version 2)."""
    root = tmp_path / "dataset"
    truth = write_surface_dataset(root)
    if request.param == "compact":
        from frontier_data.layout import compact_dataset, dataset_layout

        compact_dataset(root)
        assert dataset_layout(root)["layout"] == "compact"
    return root, truth
