# SPDX-License-Identifier: Apache-2.0
"""A branch of a dataset is independent of its source, and a merge joins branches with a
rule for everything both sides have."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from frontier_data.dataset import Dataset
from frontier_data.versions import VersionStore
from frontier_prep.base import DatasetRef
from frontier_prep.branches import branch, branch_info
from frontier_prep.op import get_op

#: every test of this module runs on a dataset in each layout of the format
pytestmark = pytest.mark.usefixtures("dataset_layout")


def _run(root: Path, op: str, params: dict) -> object:
    return get_op(op).run(DatasetRef(root), params)


def _files(root: Path) -> dict[str, int]:
    return {
        p.relative_to(root).as_posix(): p.stat().st_ino
        for p in root.rglob("*")
        if p.is_file() and ".frontier" not in p.parts
    }


def test_a_branch_shares_files_and_history_and_changes_nothing_in_its_source(case) -> None:
    root = case("vertex_vs_cell")
    out = root.parent / "left"
    info = branch(root, out, step="board/left")
    source = VersionStore(root)
    name = Dataset(root).manifest.name
    assert info["from"] == {
        "dataset": name, "path": str(root.resolve()), "version": source.head,
    }  # fmt: skip
    assert info["name"] == f"{name}-board/left" and branch_info(out) == info
    assert branch_info(root) is None
    before = _files(root)
    own = VersionStore(out)
    # the arrays are the same files: a branch costs directory entries, not bytes
    shared = {p for p, ino in _files(out).items() if before.get(p) == ino}
    assert len(shared) >= len(before) - 1 and "manifest.json" not in shared
    # its first version follows the version of the source it was made from
    assert own.version("HEAD").parent == source.head and own.head == info["version"]
    record = own.record(str(own.version("HEAD").op_record))
    assert record is not None and record["op"] == "prep.dataset.branch"
    assert record["input_version"] == source.head

    head = source.head
    _run(out, "prep.fields.rename", {"map": {"pressure": "p_static"}})
    _run(out, "prep.mesh.transform", {"scale": 3.0})
    assert source.head == head and source.status().clean and _files(root) == before
    assert "pressure" in Dataset(root).sample("case_0").field_names()
    assert "p_static" in Dataset(out).sample("case_0").field_names()
    assert len(own.log()) == len(source.log()) + 3


def test_a_branch_is_replaced_only_by_the_step_that_made_it(case, tmp_path: Path) -> None:
    root = case("vertex_vs_cell")
    out = tmp_path / "branch"
    first = branch(root, out, name="mine", step="board/a")
    _run(out, "prep.mesh.transform", {"scale": 3.0})
    with pytest.raises(FileExistsError, match="not a branch of step board/b"):
        branch(root, out, step="board/b", replace=True)
    with pytest.raises(FileExistsError):
        branch(root, out, step="board/a")
    again = branch(root, out, name="mine", step="board/a", replace=True)
    # it starts from the source again: the same content gives the same version
    assert again["version"] == first["version"]
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(FileExistsError):
        branch(root, plain, step="board/a", replace=True)
    with pytest.raises(ValueError, match="own source"):
        branch(root, root)
    # a source with changes that are in no version is refused, so a branch has a parent
    (root / "notes.txt").write_text("a file that is in no version")
    with pytest.raises(RuntimeError, match="not in a version"):
        branch(root, tmp_path / "other")


def _two_branches(case) -> tuple[Path, Path, Path]:
    root = case("vertex_vs_cell")
    left, right = root.parent / "left", root.parent / "right"
    branch(root, left, name="left", step="b/left")
    branch(root, right, name="right", step="b/right")
    _run(left, "prep.mesh.transform", {"scale": 2.0})
    _run(right, "prep.scalars.derive", {"derive": ["cp"], "pressure_kind": "dynamic"})
    _run(right, "prep.units.convert", {"conversions": {"pressure": "kPa"}})
    return root, left, right


def test_fields_are_taken_from_another_branch_with_a_rule_for_conflicts(case) -> None:
    _, left, right = _two_branches(case)
    op = get_op("prep.dataset.merge_fields")
    sid = "case_0"
    theirs = Dataset(right).sample(sid)
    # by default: the fields the other branch has and this one lacks
    plan = op.plan(DatasetRef(left), {"source": str(right)})
    assert {c.target.split("/")[-1] for c in plan.changes if c.action == "add"} == {
        "pressure_coefficient"
    }
    res = op.run(DatasetRef(left), {"source": str(right)})
    mine = Dataset(left).sample(sid)
    assert "pressure_coefficient" in mine.field_names()
    np.testing.assert_array_equal(
        mine.field("pressure_coefficient"), theirs.field("pressure_coefficient")
    )
    # the field both have stays as it is here (Pa), and the geometry of this branch stays
    assert mine.meta.fields and {f.name: f.units for f in mine.meta.fields}["pressure"] == "Pa"
    np.testing.assert_allclose(mine.points(), 2.0 * theirs.points())
    assert res.stats["source"] == {
        "dataset": "right", "path": str(right), "version": VersionStore(right).head,
    }  # fmt: skip
    assert res.stats["fields"] == ["pressure_coefficient"] and res.stats["samples"] == 2

    # a named field that both have needs a rule
    named = {"source": str(right), "fields": ["pressure"]}
    with pytest.raises(RuntimeError, match="in both datasets"):
        op.run(DatasetRef(left), named)
    # the op stopped at the first sample: nothing was written
    assert VersionStore(left).status().clean
    kept = op.run(DatasetRef(left), {**named, "on_conflict": "ours"})
    assert kept.noop or not kept.changes
    renamed = op.run(DatasetRef(left), {**named, "on_conflict": "rename", "suffix": "_kpa"})
    assert {c.target.split("/")[-1] for c in renamed.changes} == {"pressure_kpa"}
    both = Dataset(left).sample(sid)
    np.testing.assert_allclose(
        both.field("pressure_kpa", location="cell") * 1000.0,
        both.field("pressure", location="cell"),
        rtol=1e-5,
    )
    op.run(DatasetRef(left), {**named, "on_conflict": "theirs"})
    units = {f.name: f.units for f in Dataset(left).sample(sid).meta.fields}
    assert units["pressure"] == "kPa"


def test_a_field_that_does_not_fit_and_a_sample_that_is_missing(case) -> None:
    _, left, right = _two_branches(case)
    op = get_op("prep.dataset.merge_fields")
    # the other branch gets another mesh for one sample, and loses the other sample
    _run(right, "prep.dataset.select", {"ids": ["case_0"]})
    _run(right, "prep.mesh.decimate", {"levels": [1], "targets": {"1": 100}})
    pv = op.preview(DatasetRef(left), {"source": str(right)})
    assert [w.code for w in pv.warnings] == ["missing-sample"]
    assert any(d.target.endswith("/pressure_coefficient") for d in pv.diffs)
    plan = op.plan(DatasetRef(left), {"source": str(right), "on_missing_sample": "fail"})
    assert [w.code for w in plan.blocking] == ["missing-sample"]
    done = op.run(DatasetRef(left), {"source": str(right)})
    assert "missing-sample" in {w.code for w in done.warnings}
    assert "pressure_coefficient" in Dataset(left).sample("case_0").field_names()
    assert "pressure_coefficient" not in Dataset(left).sample("case_1").field_names()

    # a field of another size does not fit the mesh of this sample
    from frontier_prep.io import SampleEditor

    ed = SampleEditor(left / "samples" / "case_0", "case_0")
    faces = int(ed.sample.group["faces"].shape[0])
    points = int(ed.sample.group["points"].shape[0])
    fits = type(op)._fits  # noqa: SLF001
    assert fits(ed, "cell", ["cell", "component"], (faces, 1)) is None
    assert fits(ed, "point", ["time", "point", "component"], (4, points, 3)) is None
    why = fits(ed, "cell", ["cell", "component"], (faces + 5, 1))
    assert why == f"it has {faces + 5} cell values, this sample has {faces}"
    assert "point values" in str(fits(ed, "point", ["point"], (points - 1,)))


def test_samples_are_merged_with_a_rule_for_ids_that_both_have(case) -> None:
    _, left, right = _two_branches(case)
    op = get_op("prep.dataset.merge")
    same = {"source": str(right), "prefix": "", "require_same_units": False}
    with pytest.raises(RuntimeError, match="exists in both datasets"):
        op.run(DatasetRef(left), same)
    VersionStore(left).checkout("HEAD")
    skipped = op.run(DatasetRef(left), {**same, "on_conflict": "skip"})
    assert skipped.stats["added"] == 0 and skipped.stats["skipped"] == ["case_0", "case_1"]
    renamed = op.run(DatasetRef(left), {**same, "on_conflict": "rename"})
    assert set(Dataset(left).sample_ids) == {"case_0", "case_1", "case_0~right", "case_1~right"}
    assert renamed.stats["source"]["version"] == VersionStore(right).head
    replaced = op.run(DatasetRef(left), {**same, "on_conflict": "replace"})
    assert {c.action for c in replaced.changes if c.target.startswith("samples/")} == {"modify"}
    taken = Dataset(left).sample("case_0")
    assert "pressure_coefficient" in taken.field_names()
    np.testing.assert_array_equal(taken.points(), Dataset(right).sample("case_0").points())
    manifest = json.loads((left / "manifest.json").read_text())
    assert [m["version"] for m in manifest["stats"]["merged"]] == [VersionStore(right).head] * 3
