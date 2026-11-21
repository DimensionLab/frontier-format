# SPDX-License-Identifier: Apache-2.0
"""The preview of an op: one mechanism for every op, on a bounded temporary copy that is
always removed, after the steps of the recipe in front of it, on chosen samples, with the
distributions of what changes and the place of each sample against the limits of a check."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pytest

from frontier_prep.base import DatasetRef
from frontier_prep.op import REGISTRY, Preview, Selection, get_op

#: parameters for the ops that need some, and the case each op is tried on
PARAMS: dict[str, dict] = {
    "prep.fields.rename": {"map": {"pressure": "p_static"}},
    "prep.fields.cast_location": {"fields": ["pressure"], "to": "point"},
    "prep.fields.components": {"field": "wall_shear_stress"},
    "prep.fields.smooth": {"fields": ["pressure"], "justification": "a test of the preview"},
    "prep.dataset.balance": {"parameter": "angle"},
    "prep.mesh.resample": {"n_points": 64},
    "prep.units.convert": {"conversions": {"pressure": "kPa"}, "from_units": {"pressure": "Pa"}},
    "prep.params.set": {"values": {"mach": 0.3}},
}
TRANSIENT = {
    "prep.time.align",
    "prep.time.continuity_check",
    "prep.time.drop_duplicate_frames",
    "prep.time.subsample",
    "prep.time.trim",
    "prep.time.window_average",
}


def _state(root: Path) -> list[tuple[str, int, int, int]]:
    """Every file of a dataset with its size, its time of change and its mode."""
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            out.append((p.relative_to(root).as_posix(), st.st_size, st.st_mtime_ns, st.st_mode))
    return out


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Where the temporary copies of this test go, so the test can see that none stays."""
    d = tmp_path / "scratch"
    d.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(d))
    return d


def test_every_op_previews_through_one_mechanism_or_says_why(case, scratch: Path) -> None:
    steady, transient = case("leakage"), case("duplicate_frames")
    params = {
        **PARAMS,
        "prep.dataset.merge": {"source": str(steady)},
        "prep.dataset.merge_fields": {"source": str(steady)},
    }
    before = {root: _state(root) for root in (steady, transient)}
    said_why = []
    for op_id in REGISTRY.ids():
        op = get_op(op_id)
        root = transient if op_id in TRANSIENT else steady
        if op_id == "prep.fields.normalize":
            # it needs a training split: the step before it in a recipe makes one
            pv = op.preview(
                DatasetRef(root),
                {},
                sample=Selection(renders=False),
                before=[("prep.dataset.split", {"fractions": [1.0, 0.0, 0.0]})],
            )
        else:
            sel = Selection(renders=False)
            pv = op.preview(DatasetRef(root), params.get(op_id, {}), sample=sel)
        assert isinstance(pv, Preview), op_id
        if pv.unavailable:
            said_why.append(op_id)
            assert len(pv.unavailable) > 20 and not pv.samples and not pv.diffs
            continue
        # the op ran on the copy: no step of the preview raised
        failed = [n for n in pv.notes if "Error" in n]
        assert not failed, (op_id, failed)
        assert pv.samples, op_id
        assert pv.bounds["max_samples"] == 3 and pv.bounds["bytes"] > 0
        assert list(scratch.iterdir()) == [], f"{op_id} left its temporary copy"
    assert sorted(said_why) == ["prep.dataset.merge", "prep.quality.gate"]
    for root, was in before.items():
        assert _state(root) == was, f"a preview changed {root.name}"


def test_a_failing_preview_removes_its_copy(case, scratch: Path) -> None:
    root = case("duplicate_frames")
    was = _state(root)
    # the unit of the pressure is not known, so every sample fails
    op = get_op("prep.units.convert")
    pv = op.preview(DatasetRef(root), {"conversions": {"pressure": "kPa"}})
    assert pv.truncated and len(pv.notes) == 3 and "source unit unknown" in pv.notes[0]
    assert list(scratch.iterdir()) == [] and _state(root) == was


def test_a_change_of_values_has_a_histogram_before_and_after(case) -> None:
    root = case("vertex_vs_cell")
    pv = get_op("prep.units.convert").preview(
        DatasetRef(root), {"conversions": {"pressure": "kPa"}}, sample=Selection(renders=False)
    )
    diff = next(d for d in pv.diffs if d.target.endswith("/pressure"))
    dist = diff.distribution
    assert dist is not None and dist.before is not None and dist.after is not None
    # the unit changed: each side has its own range, a thousand times apart
    assert not dist.shared and dist.of == "value"
    assert dist.before.edges[-1] == pytest.approx(1000.0 * dist.after.edges[-1], rel=1e-5)
    for side in (dist.before, dist.after):
        assert len(side.counts) == 24 and len(side.edges) == 25
        assert sum(side.counts) == side.n > 0 and side.n_not_finite == 0
        assert len(side.box) == 7 and side.box == sorted(side.box)
        assert side.box[0] == pytest.approx(side.edges[0]) and side.box[-1] == side.edges[-1]
    assert dist.before.counts == dist.after.counts  # a change of unit keeps the shape

    # values that change in place share one range, so the bars compare
    smooth = get_op("prep.fields.smooth").preview(
        DatasetRef(root),
        {"fields": ["pressure"], "justification": "a test of the preview"},
        sample=Selection(renders=False, histogram_bins=8),
    )
    d = next(x.distribution for x in smooth.diffs if x.target.endswith("/pressure"))
    assert d is not None and d.shared and d.before is not None and d.after is not None
    assert d.before.edges == d.after.edges and len(d.before.counts) == 8
    assert d.before.counts != d.after.counts

    # a field that the op adds has the side after only; a vector is its magnitude
    derived = get_op("prep.scalars.derive").preview(
        DatasetRef(root),
        {"derive": ["cp"], "pressure_kind": "dynamic"},
        sample=Selection(renders=False),
    )
    added = [x.distribution for x in derived.diffs if x.distribution is not None]
    assert added and all(x.before is None and x.after is not None for x in added)
    moved = get_op("prep.mesh.transform").preview(
        DatasetRef(root), {"scale": 2.0}, sample=Selection(renders=False)
    )
    pts = next(x.distribution for x in moved.diffs if x.target.endswith("/points"))
    assert pts is not None and pts.of == "magnitude"
    assert Preview.model_validate(json.loads(pv.model_dump_json())).diffs[0].distribution


def test_a_histogram_reads_a_bounded_part_of_a_large_array(case) -> None:
    root = case("vertex_vs_cell")
    pv = get_op("prep.units.convert").preview(
        DatasetRef(root),
        {"conversions": {"pressure": "kPa"}},
        sample=Selection(renders=False, max_samples=1, histogram_values=1000),
    )
    dist = next(d.distribution for d in pv.diffs if d.target.endswith("/pressure"))
    assert dist is not None and dist.before is not None
    assert dist.before.n <= 1000 and dist.read_fraction <= 1.0
    if dist.read_fraction < 1.0:
        assert dist.before.n == pytest.approx(dist.read_fraction * pv.diffs[0].n_before, rel=0.1)


def test_a_step_is_previewed_after_the_steps_before_it(case, scratch: Path) -> None:
    root = case("vertex_vs_cell")
    was = _state(root)
    op = get_op("prep.scalars.derive")
    params = {"pressure": "p_static", "derive": ["cd"], "pressure_kind": "dynamic"}
    # on the dataset as it is, the field the step reads does not exist yet
    alone = op.preview(DatasetRef(root), params, sample=Selection(renders=False))
    assert alone.prior_steps == [] and not alone.assertions and not alone.stats.get("case_0")
    # after the rename in front of it, it does
    after = op.preview(
        DatasetRef(root),
        params,
        sample=Selection(renders=False),
        before=[
            ("prep.quality.check", {}),
            ("prep.fields.rename", {"map": {"pressure": "p_static"}}),
        ],
    )
    assert [(s.index, s.op, s.status) for s in after.prior_steps] == [
        (0, "prep.quality.check", "skipped"),
        (1, "prep.fields.rename", "applied"),
    ]
    assert after.samples == ["case_0", "case_1"]
    assert {a.check for a in after.assertions} == {"force_closure"}
    assert after.stats["case_0"]["derived"]["cd"] == pytest.approx(
        op.preview(
            DatasetRef(root), {"derive": ["cd"], "pressure_kind": "dynamic"}
        ).stats["case_0"]["derived"]["cd"]
    )
    # the comparison starts from the data after the steps before: a unit change in front
    # of a second one shows as its "before"
    twice = get_op("prep.units.convert").preview(
        DatasetRef(root),
        {"conversions": {"pressure": "MPa"}},
        sample=Selection(renders=False, max_samples=1),
        before=[("prep.units.convert", {"conversions": {"pressure": "kPa"}})],
    )
    diff = next(d for d in twice.diffs if d.target.endswith("/pressure"))
    assert (diff.units_before, diff.units_after) == ("kPa", "MPa")
    assert list(scratch.iterdir()) == [] and _state(root) == was


def test_an_op_on_the_manifest_is_previewed_after_steps_on_samples(case, scratch: Path) -> None:
    """A selection or a split sees the manifest of every sample; the steps before it that
    work on samples are applied to the few samples the copy holds."""
    root = case("leakage")
    ref = DatasetRef(root)
    ids = ref.sample_ids()
    was = _state(root)
    select = get_op("prep.dataset.select")
    pv = select.preview(
        ref,
        {"ids": ids[:2]},
        sample=Selection(renders=False, max_samples=2),
        before=[
            ("prep.fields.rename", {"map": {"pressure": "p_static"}}),
            ("prep.mesh.transform", {"scale": 2.0}),
        ],
    )
    assert [(s.op, s.status, s.detail) for s in pv.prior_steps] == [
        ("prep.fields.rename", "applied", ""),
        ("prep.mesh.transform", "applied", ""),
    ]
    # the selection is shown for the whole dataset, not for the two samples of the copy
    assert pv.samples_total == len(ids) and pv.samples == ids[:2]
    removed = sorted(c.target for c in pv.manifest_changes if c.action == "remove")
    assert removed == sorted(f"samples/{sid}" for sid in ids[2:])
    assert not [n for n in pv.notes if "Error" in n]
    # a split after a step on samples keeps the splits of every sample
    split = get_op("prep.dataset.split").preview(
        ref,
        {"fractions": [0.5, 0.25, 0.25]},
        sample=Selection(renders=False, max_samples=1),
        before=[("prep.mesh.transform", {"scale": 2.0})],
    )
    assert split.prior_steps[0].status == "applied"
    assert split.manifest_changes and not [n for n in split.notes if "Error" in n]
    # a step before that fails leaves the manifest of every sample in place
    broken = select.preview(
        ref,
        {"ids": ids[:1]},
        sample=Selection(renders=False, max_samples=1),
        before=[("prep.units.convert", {"conversions": {"no_such_field": "kPa"}})],
    )
    assert broken.prior_steps[0].status == "failed"
    assert len([c for c in broken.manifest_changes if c.action == "remove"]) == len(ids) - 1
    assert list(scratch.iterdir()) == [] and _state(root) == was


def test_a_step_before_that_fails_is_named_and_the_preview_goes_on(case, scratch: Path) -> None:
    root = case("vertex_vs_cell")
    was = _state(root)
    pv = get_op("prep.fields.rename").preview(
        DatasetRef(root),
        {"map": {"pressure": "p_static"}},
        sample=Selection(renders=False),
        before=[
            ("prep.units.convert", {"conversions": {"no_such_field": "kPa"}}),
            ("prep.no.such_op", {}),
            ("prep.dataset.merge", {"source": str(root)}),
            ("prep.mesh.transform", {"scale": 2.0}),
        ],
    )
    by_op = {s.op: s for s in pv.prior_steps}
    assert by_op["prep.no.such_op"].status == "failed"
    assert by_op["prep.no.such_op"].detail == "unknown op"
    # a merge reads a second dataset: it is not applied, and the preview says so
    assert by_op["prep.dataset.merge"].status == "failed"
    assert "second dataset" in by_op["prep.dataset.merge"].detail
    assert by_op["prep.mesh.transform"].status == "applied"
    assert len(pv.diffs) == 2 and not pv.truncated
    assert list(scratch.iterdir()) == [] and _state(root) == was


def test_the_samples_of_a_preview_are_chosen(case, tmp_path: Path) -> None:
    root = case("leakage")
    ref = DatasetRef(root)
    ids = ref.sample_ids()
    assert len(ids) >= 5
    op = get_op("prep.mesh.transform")

    def chosen(**sel: Any) -> Preview:
        return op.preview(ref, {"scale": 2.0}, sample=Selection(renders=False, **sel))

    first = chosen(max_samples=2)
    assert first.samples == ids[:2] and first.selection["choose"] == "first"
    assert first.samples_total == len(ids)
    by_id = chosen(samples=[ids[3], "nope", ids[1]])
    assert by_id.samples == [ids[3], ids[1]]
    assert by_id.selection["choose"] == "ids" and "nope" in by_id.selection["note"]
    one, same = (chosen(choose="random", seed=7, max_samples=3) for _ in range(2))
    assert one.samples == same.samples and len(one.samples) == 3
    assert one.selection == {"choose": "random", "seed": 7, "requested": None, "note": ""}
    assert set(one.samples) <= set(ids)
    draws = {tuple(chosen(choose="random", seed=s, max_samples=3).samples) for s in range(6)}
    assert len(draws) > 1

    # no quality result is recorded: the first ones, and the preview says why
    none = chosen(choose="worst", max_samples=2)
    assert none.samples == ids[:2] and none.selection["choose"] == "first"
    assert "no recorded quality results" in none.selection["note"]
    # the report of a quality check ranks the samples: most failed, then most warned
    (root / "quality").mkdir(exist_ok=True)
    rows = [{"id": i, "checks": [{"check": "nan_inf", "status": "pass"}]} for i in ids]
    rows[4]["checks"] = [{"check": "a", "status": "fail"}, {"check": "b", "status": "warn"}]
    rows[2]["checks"] = [{"check": "a", "status": "fail"}]
    rows[3]["checks"] = [{"check": "a", "status": "warn"}, {"check": "b", "status": "warn"}]
    (root / "quality" / "report.json").write_text(json.dumps({"samples": rows}))
    worst = chosen(choose="worst", max_samples=3)
    assert worst.samples == [ids[4], ids[2], ids[3]]
    assert worst.selection["choose"] == "worst" and not worst.selection["note"]


def test_recorded_assertions_rank_the_worst_samples(case) -> None:
    """The results a run of a check recorded on the current version decide `worst`."""
    root = case("unit_mismatch")
    ref = DatasetRef(root)
    ids = ref.sample_ids()
    # one sample gets the right reference value, so only the others fail the closure
    forces = root / "samples" / ids[0] / "forces.json"
    derive = get_op("prep.scalars.derive")
    good = derive.preview(ref, {"derive": ["cd"], "pressure_kind": "dynamic"}).stats[ids[0]]
    doc = json.loads(forces.read_text())
    doc["cd"] = good["derived"]["cd"]
    forces.write_text(json.dumps(doc))
    derive.run(DatasetRef(root), {"derive": ["cd"], "pressure_kind": "dynamic"})
    pv = get_op("prep.mesh.transform").preview(
        DatasetRef(root), {"scale": 2.0}, sample=Selection(choose="worst", max_samples=len(ids))
    )
    assert pv.selection["choose"] == "worst"
    assert pv.samples[-1] == ids[0] and set(pv.samples) == set(ids)


def test_a_preview_is_bounded_in_bytes_and_in_time(case, scratch: Path) -> None:
    root = case("leakage")
    ref = DatasetRef(root)
    ids = ref.sample_ids()
    size = sum(p.stat().st_size for p in (root / "samples" / ids[0]).rglob("*") if p.is_file())
    op = get_op("prep.mesh.transform")
    small = op.preview(
        ref, {"scale": 2.0}, sample=Selection(renders=False, max_samples=4, max_bytes=size + 10)
    )
    assert small.samples == ids[:1] and small.bounds["bytes"] == size
    assert small.bounds["max_bytes"] == size + 10
    assert "left out" in small.notes[0] and ids[1] in small.notes[0]
    none = op.preview(ref, {"scale": 2.0}, sample=Selection(renders=False, max_bytes=1))
    assert none.samples == [] and none.diffs == [] and "left out" in none.notes[0]
    late = op.preview(
        ref,
        {"scale": 2.0},
        sample=Selection(renders=False, time_budget_s=1e-9),
        before=[("prep.mesh.transform", {"scale": 3.0})],
    )
    assert late.truncated and late.diffs == []
    assert late.prior_steps[0].status == "failed" and "time limit" in late.prior_steps[0].detail
    assert list(scratch.iterdir()) == []
    with pytest.raises(ValueError, match="max_samples"):
        Selection(max_samples=65)


def test_a_check_says_where_each_sample_lies_against_its_limits(case) -> None:
    root = case("vertex_vs_cell")
    op = get_op("prep.quality.check")
    sel = Selection(renders=False)
    pv = op.preview(DatasetRef(root), {}, sample=sel)
    scores = [m for m in pv.measures if m.check == "field_outliers"]
    assert [m.target for m in scores] == ["samples/case_0", "samples/case_1"]
    m = scores[0]
    assert m.warn == 3.5 and m.fail is None and m.status == "pass" and 0 < m.value < 3.5
    assert m.warn_from == {"param": "thresholds.z_warn", "factor": 1.0}
    assert "z-score" in m.quantity

    def status(thresholds: dict) -> list[str]:
        moved = op.preview(DatasetRef(root), {"thresholds": thresholds}, sample=sel)
        found = [
            a["status"]
            for a in moved.stats["manifest"]["assertions"]
            if a["check"] == "field_outliers"
        ]
        assert found == [x.status for x in moved.measures if x.check == "field_outliers"]
        assert all(x.warn == thresholds["z_warn"] for x in moved.measures)
        return found

    # a limit below the value of the sample turns its result
    assert status({"z_warn": m.value / 2}) == ["warn", "warn"]
    assert status({"z_warn": m.value * 2}) == ["pass", "pass"]

    derive = get_op("prep.scalars.derive")
    closure = derive.preview(DatasetRef(root), {"tolerance": 0.04}, sample=sel).measures
    assert closure and all(x.check == "force_closure" for x in closure)
    assert (closure[0].warn, closure[0].fail) == (0.04, pytest.approx(0.1))
    assert closure[0].fail_from == {"param": "tolerance", "factor": 2.5}
    # the limit of the op moves the result of the same number
    off = DatasetRef(case("unit_mismatch"))
    value = derive.preview(off, {}, sample=sel).measures[0].value
    assert value > 0.5
    for tolerance, wanted in ((value * 2, "pass"), (value / 2, "warn"), (value / 3, "fail")):
        moved = derive.preview(off, {"tolerance": tolerance}, sample=sel).measures[0]
        assert (moved.value, moved.status) == (value, wanted)


def test_the_limits_of_a_run_are_recorded_and_the_defaults_change_nothing(case) -> None:
    from frontier_data.quality import Thresholds
    from frontier_prep.ops.quality import QualityThresholds

    # the defaults of the parameters are the limits the checks always had
    assert Thresholds(**QualityThresholds().model_dump()) == Thresholds()
    root = case("vertex_vs_cell")
    op = get_op("prep.quality.check")
    usual = op.run(DatasetRef(root), {})
    report = json.loads((root / "quality" / "report.json").read_text())
    assert "thresholds" not in report
    strict = op.run(DatasetRef(root), {"thresholds": {"z_warn": 0.1}})

    def by_check(res: object) -> dict:
        return {(a.check, a.target): a.status for a in res.assertions}  # type: ignore[attr-defined]

    a, b = by_check(usual), by_check(strict)
    changed = {k for k in a if a[k] != b[k]}
    assert changed == {("field_outliers", "samples/case_0"), ("field_outliers", "samples/case_1")}
    assert all(b[k] == "warn" for k in changed)
    report = json.loads((root / "quality" / "report.json").read_text())
    assert report["thresholds"]["z_warn"] == 0.1 and report["thresholds"]["force_fail"] == 0.05
    assert strict.params["thresholds"]["z_warn"] == 0.1


def test_the_cli_previews_a_step_of_a_recipe(case, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from frontier_prep.cli import app

    root = case("vertex_vs_cell")
    was = _state(root)
    before = [{"op": "prep.fields.rename", "params": {"map": {"pressure": "p_static"}}}]
    args = [
        "preview", "prep.scalars.derive", "--dataset", str(root), "--json", "--no-renders",
        "--params", json.dumps({"pressure": "p_static", "pressure_kind": "dynamic"}),
        "--choose", "random", "--choose-seed", "3", "--max-samples", "1",
    ]  # fmt: skip
    env = {**os.environ, "NO_COLOR": "1"}
    out = CliRunner().invoke(app, [*args, "--before", json.dumps(before)], env=env)
    assert out.exit_code == 0, out.output
    doc = json.loads(out.output)
    assert doc["prior_steps"] == [
        {"index": 0, "op": "prep.fields.rename", "status": "applied", "detail": ""}
    ]
    assert doc["selection"]["choose"] == "random" and doc["selection"]["seed"] == 3
    assert len(doc["samples"]) == 1 and doc["measures"][0]["check"] == "force_closure"
    # the same steps from a recipe file
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"name": "r", "steps": before}))
    again = CliRunner().invoke(app, [*args, "--before", str(recipe)], env=env)
    assert json.loads(again.output)["samples"] == doc["samples"]
    bad = CliRunner().invoke(app, [*args, "--before", "[1]"], env=env)
    assert bad.exit_code == 1
    assert _state(root) == was
