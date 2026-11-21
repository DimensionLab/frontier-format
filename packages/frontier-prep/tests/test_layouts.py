# SPDX-License-Identifier: Apache-2.0
"""Every op of the registry gives the same dataset in both layouts of the format.

Each op is run on a dataset in the expanded layout (format version 1) and on the same
dataset in the compact layout (version 2). The arrays, the sample metadata and the manifest
after the run must be equal, and so must the changes the op reports. The compact dataset
must validate and must be compact again after the commit of the op.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from arrayroute.consolidated import clear_cache
from arrayroute.engine_check import zarr_arrays
from arrayroute.session import LocalReadSession
from frontier_data import validate_dataset
from frontier_data.layout import LAYOUT_ENV, LAYOUTS, compact_dataset, dataset_layout
from frontier_prep.base import DatasetRef
from frontier_prep.benchmarks import make_case
from frontier_prep.op import REGISTRY, Actor, Context, Result, Selection, get_op

#: the parameters of the ops that need some
PARAMS: dict[str, dict[str, Any]] = {
    "prep.fields.rename": {"map": {"pressure": "p_static"}},
    "prep.fields.cast_location": {"fields": ["pressure"], "to": "point"},
    "prep.fields.components": {"field": "wall_shear_stress"},
    "prep.fields.smooth": {"fields": ["pressure"], "justification": "a test of the layouts"},
    "prep.dataset.balance": {"parameter": "angle"},
    "prep.mesh.resample": {"n_points": 64},
    "prep.mesh.transform": {"scale": 2.0},
    "prep.units.convert": {"conversions": {"pressure": "kPa"}, "from_units": {"pressure": "Pa"}},
    "prep.params.set": {"values": {"mach": 0.3}},
}
#: the ops that are tried on the transient case
TRANSIENT = {
    "prep.time.align",
    "prep.time.continuity_check",
    "prep.time.drop_duplicate_frames",
    "prep.time.subsample",
    "prep.time.trim",
    "prep.time.window_average",
}
#: the steps a recipe has in front of an op that needs them
BEFORE: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "prep.fields.normalize": [("prep.dataset.split", {"fractions": [1.0, 0.0, 0.0]})],
    "prep.quality.gate": [("prep.quality.check", {"html": False})],
}
VERSION_ID = re.compile(r"\bv_[0-9a-f]{16}\b")
CONTEXT = Context(actor=Actor(kind="system", name="layout-matrix"))


def _arrays(root: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    """Every array of every sample store, read whole: path to (dtype, shape, bytes)."""
    clear_cache()
    session = LocalReadSession("zarr-python", buffer_bytes=1 << 30)
    out = {}
    for store in sorted(root.glob("samples/*/*.zarr")):
        for key in sorted(path.relative_to(store).as_posix() for path, _ in zarr_arrays(store)):
            reader = session.open(store, key)
            value = np.asarray(reader.read(tuple(slice(None) for _ in reader.backend.spec.shape)))
            out[f"{store.relative_to(root).as_posix()}/{key}"] = (
                value.dtype.str, value.shape, value.tobytes())
    return out


def _documents(root: Path) -> dict[str, Any]:
    """The manifest without its format version, and the JSON files of every sample."""
    manifest = json.loads((root / "manifest.json").read_text())
    manifest.pop("version")
    out: dict[str, Any] = {"manifest.json": manifest}
    for path in sorted(root.glob("samples/*/*.json")):
        out[path.relative_to(root).as_posix()] = json.loads(path.read_text())
    return out


def _in_layout(written: Path, root: Path, layout: str) -> Path:
    """A copy of a dataset that was written in the expanded layout, in ``layout``. The two
    copies of a test hold the same files, so nothing but the layout differs."""
    shutil.copytree(written, root)
    if layout == "compact":
        compact_dataset(root)
    assert dataset_layout(root)["layout"] == layout
    return root


def _run(written: Path, tmp_path: Path, op_id: str, layout: str) -> dict:
    """Run one op on a copy of ``written`` in ``layout`` and return everything that must
    not depend on the layout."""
    work = tmp_path / layout
    root = _in_layout(written / "dataset", work / "dataset", layout)
    params = dict(PARAMS.get(op_id, {}))
    if op_id in ("prep.dataset.merge", "prep.dataset.merge_fields"):
        # a second dataset in the same layout, with one field the first does not have
        source = _in_layout(written / "source", work / "source", layout)
        get_op("prep.fields.rename").run(
            DatasetRef(source), {"map": {"pressure": "p_other"}}, ctx=CONTEXT)
        params["source"] = str(source)
    for step, step_params in BEFORE.get(op_id, []):
        get_op(step).run(DatasetRef(root), step_params, ctx=CONTEXT)
    op = get_op(op_id)
    preview = op.preview(DatasetRef(root), params, sample=Selection(renders=False))
    result = op.run(DatasetRef(root), params, ctx=CONTEXT)
    assert isinstance(result, Result)
    report = validate_dataset(root, deep=True)
    assert report.ok, (op_id, layout, report.errors)
    after = dataset_layout(root)
    if layout == "compact":
        # the commit of the op folds the node files it wrote back into the root files
        assert after["stores"]["mixed"] == 0, (op_id, after)
        if result.output_version != result.input_version:
            assert after["layout"] == "compact" and after["version"] == 2, (op_id, after)
    else:
        assert after["layout"] == "expanded" and after["version"] == 1, (op_id, after)
    return {
        "noop": result.noop,
        "changes": sorted(
            json.dumps(c.model_dump(mode="json"), sort_keys=True).replace(str(work), "WORK")
            for c in result.changes),
        "assertions": sorted((a.check, a.target, a.status) for a in result.assertions),
        "preview": (preview.unavailable or "").replace(str(work), "WORK")
        or [n.replace(str(work), "WORK") for n in preview.notes if "Error" in n],
        "arrays": _arrays(root),
        # A version id is a hash of the files of a version. The metadata files differ
        # between the layouts by design, so the ids do too.
        "documents": json.loads(VERSION_ID.sub(
            "VERSION", json.dumps(_documents(root)).replace(str(work), "WORK"))),
    }


def test_the_matrix_names_every_op() -> None:
    assert len(REGISTRY.ids()) >= 36
    assert set(PARAMS) | TRANSIENT | set(BEFORE) <= set(REGISTRY.ids())


@pytest.mark.parametrize("op_id", REGISTRY.ids())
def test_an_op_gives_the_same_dataset_in_both_layouts(
    op_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(LAYOUT_ENV, raising=False)
    written = tmp_path / "written"
    make_case("duplicate_frames" if op_id in TRANSIENT else "leakage", written / "dataset")
    make_case("leakage", written / "source")
    expanded, compact = (_run(written, tmp_path, op_id, layout) for layout in LAYOUTS)
    assert expanded["arrays"], op_id
    assert set(compact["arrays"]) == set(expanded["arrays"]), op_id
    different = [k for k, v in expanded["arrays"].items() if compact["arrays"][k] != v]
    assert not different, (op_id, different)
    for key in ("noop", "changes", "assertions", "preview", "documents"):
        assert compact[key] == expanded[key], (op_id, key)


def test_ops_in_a_row_keep_a_compact_dataset_compact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rename, a geometry change and a deletion in a row: each one changes the node files
    of a store, and each commit leaves a store that every reader accepts."""
    steps = [
        ("prep.fields.rename", {"map": {"pressure": "p_static"}}),
        ("prep.mesh.transform", {"scale": 0.5}),
        ("prep.fields.cast_location", {"fields": ["p_static"], "to": "point"}),
        ("prep.mesh.decimate", {}),
        ("prep.fields.rename", {"map": {"p_static": "pressure"}}),
    ]
    monkeypatch.delenv(LAYOUT_ENV, raising=False)
    make_case("leakage", tmp_path / "written")
    found = {}
    for layout in LAYOUTS:
        root = _in_layout(tmp_path / "written", tmp_path / layout, layout)
        for op_id, params in steps:
            get_op(op_id).run(DatasetRef(root), params, ctx=CONTEXT)
            assert dataset_layout(root)["layout"] == layout, op_id
            assert validate_dataset(root, deep=True).ok, (layout, op_id)
        found[layout] = (_arrays(root), _documents(root))
    assert found["compact"] == found["expanded"]


@pytest.mark.parametrize("op_id", ["prep.dataset.merge", "prep.dataset.merge_fields"])
@pytest.mark.parametrize(("target", "source"), [("expanded", "compact"), ("compact", "expanded")])
def test_a_merge_takes_a_source_in_the_other_layout(
    op_id: str, target: str, source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The merged dataset keeps the layout of the target, validates, and holds the arrays
    that a merge of two expanded datasets holds."""
    monkeypatch.delenv(LAYOUT_ENV, raising=False)
    written = tmp_path / "written"
    make_case("leakage", written / "dataset")
    make_case("leakage", written / "source")
    found = {}
    for name, layouts in (("same", ("expanded", "expanded")), ("mixed", (target, source))):
        root = _in_layout(written / "dataset", tmp_path / name / "dataset", layouts[0])
        other = _in_layout(written / "source", tmp_path / name / "source", layouts[1])
        get_op("prep.fields.rename").run(
            DatasetRef(other), {"map": {"pressure": "p_other"}}, ctx=CONTEXT)
        result = get_op(op_id).run(DatasetRef(root), {"source": str(other)}, ctx=CONTEXT)
        assert not result.noop
        report = validate_dataset(root, deep=True)
        assert report.ok, report.errors
        assert dataset_layout(root)["layout"] == layouts[0]
        assert dataset_layout(other)["layout"] == layouts[1]  # the source is only read
        found[name] = _arrays(root)
    assert found["mixed"] == found["same"]
