# SPDX-License-Identifier: Apache-2.0
"""ArrayRoute comparisons for preparation previews, with physical metadata and time limits,
the choice of the samples a preview takes, and the distributions of what an op changes."""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Callable, Iterator
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import numpy as np

from arrayroute.difference import compare_array_readers
from arrayroute.plan import Selection as ArraySelection
from arrayroute.reader import ArrayReader
from arrayroute.session import LocalReadSession
from frontier_data.arrays import array_names

from .io import SampleEditor
from .op import Change, Distribution, FieldDiff, Selection, Side


def _expand_changes(
    before: SampleEditor,
    after: SampleEditor,
    changes: list[Change],
) -> Iterator[Change]:
    for change in changes:
        if change.action == "assert":
            continue
        rel = change.target.removeprefix(f"samples/{before.id}/")
        prefix, sep, name = rel.partition(":")
        if sep and prefix in ("point", "cell", "grid"):
            rel = ("cell_fields/" if prefix == "cell" else "fields/") + name
        if any(c in rel for c in "*?["):
            group, _, pattern = rel.partition("/")
            ed = before if change.action == "remove" else after
            for name in array_names(ed.sample.group[group]):
                if fnmatchcase(name, pattern):
                    yield change.model_copy(update={"target": f"samples/{ed.id}/{group}/{name}"})
        else:
            yield change.model_copy(update={"target": f"samples/{before.id}/{rel}"})


def compare_changes(
    before: SampleEditor,
    after: SampleEditor,
    changes: list[Change],
    sel: Selection,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> list[FieldDiff]:
    """Statistical diffs for every array a change names (``…/fields/<name>``, ``…/points``)."""
    out: list[FieldDiff] = []
    seen: set[str] = set()
    session = LocalReadSession(sel.read_engine, buffer_bytes=sel.read_buffer_bytes)
    try:
        for ch in _expand_changes(before, after, changes):
            target = ch.target
            rel = target.split(f"samples/{before.id}/", 1)[-1] if "samples/" in target else target
            if rel in seen:
                continue
            seen.add(rel)
            old_rel = rel
            if ch.action == "rename" and ch.before and "name" in ch.before:
                old_rel = rel.split("/", 1)[0] + "/" + ch.before["name"]
            a, sa, ua = (
                _read_target(before, old_rel, sel, session)
                if ch.action != "add"
                else (None, None, None)
            )
            b, sb, ub = (
                _read_target(after, rel, sel, session)
                if ch.action != "remove"
                else (None, None, None)
            )
            if a is None and b is None:
                continue
            st = compare_array_readers(
                a,
                b,
                before_selection=sa,
                after_selection=sb,
                percentile_samples=sel.percentile_samples,
                cancelled=cancelled,
            )
            units_changed = a is not None and b is not None and ua != ub
            note = st.get("note")
            if units_changed:
                note = "; ".join(
                    filter(
                        None,
                        [
                            note,
                            "Units changed; physical differences not computed.",
                        ],
                    )
                )
            out.append(
                FieldDiff(
                    target=target,
                    n_before=st.get("n_before"),
                    n_after=st.get("n_after"),
                    n_changed=st.get("n_changed"),
                    n_bitwise_changed=st.get("n_bitwise_changed"),
                    frac_changed=st.get("frac_changed"),
                    max_abs_diff=None if units_changed else st.get("max_abs_diff"),
                    rel_l2_diff=None if units_changed else st.get("rel_l2_diff"),
                    before=st.get("before"),
                    after=st.get("after"),
                    comparison_scope=st["comparison_scope"],
                    selection_before=st.get("selection_before"),
                    selection_after=st.get("selection_after"),
                    source_shape_before=st.get("source_shape_before"),
                    source_shape_after=st.get("source_shape_after"),
                    units_before=ua,
                    units_after=ub,
                    difference_units=ua if not units_changed else None,
                    algorithm=st["algorithm"],
                    metric_precision=st.get("metric_precision"),
                    read_before=st.get("read_before"),
                    read_after=st.get("read_after"),
                    note=note,
                    distribution=_distribution_of(
                        before if ch.action != "add" else None,
                        old_rel,
                        after if ch.action != "remove" else None,
                        rel,
                        sel,
                        shared=not units_changed,
                    ),
                )
            )
        return out
    finally:
        session.clear()


def _read_target(
    ed: SampleEditor,
    rel: str,
    sel: Selection,
    session: LocalReadSession,
) -> tuple[ArrayReader | None, ArraySelection | None, str | None]:
    """Open numeric targets without materialization; metadata/group changes have no diff."""
    s = ed.reopen()
    prefixes = ("fields/", "cell_fields/", "static/", "signals/", "coords/")
    geometry = ("points", "points_t", "faces", "cells", "times", "cell_area", "cell_types")
    if not rel.startswith(prefixes) and rel not in geometry:
        return None, None, None
    # Missing expected arrays must fail, rather than turn corrupt input into an empty diff.
    array = s.group[rel]
    if not hasattr(array, "shape"):
        return None, None, None
    dims = array.attrs.get("dims", [])
    if rel.startswith(("fields/", "cell_fields/")):
        dims = s.dims(rel)
    time_dependent = (
        dims[:1] == ["time"]
        or rel in ("times", "points_t")
        or (rel.startswith("signals/") and array.ndim >= 2)
    )
    selection = (
        (slice(0, sel.max_steps),) + (slice(None),) * (array.ndim - 1) if time_dependent else None
    )
    units = array.attrs.get("units")
    if units is None and rel == "times" and s.meta.time is not None:
        units = s.meta.time.units
    if units is None and rel.startswith(("fields/", "cell_fields/", "static/", "signals/")):
        name = rel.split("/", 1)[1]
        units = next((f.units for f in s.meta.fields if f.name == name), None)
    return session.open(s.store_path, rel), selection, units


# -- which samples -----------------------------------------------------------------------------


def _natural(text: str) -> tuple[Any, ...]:
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text))


def quality_rank(ref: Any) -> dict[str, tuple[int, int]]:
    """``{sample: (failed, warned)}`` from the quality results the dataset has: the
    assertions recorded on its current version, else its quality report. Empty when it has
    neither."""
    out: dict[str, list[int]] = {}

    def count(sid: str, status: str) -> None:
        row = out.setdefault(sid, [0, 0])
        if status == "fail":
            row[0] += 1
        elif status == "warn":
            row[1] += 1

    try:
        if ref.store.initialized:
            for rec in ref.store.effective_assertions("HEAD"):
                target = str(rec.get("target", ""))
                if target.startswith("samples/"):
                    count(target.split("/")[1], str(rec.get("status", "pass")))
    except (OSError, ValueError, KeyError):
        out = {}
    if not out:
        try:
            report = json.loads((Path(ref.root) / "quality" / "report.json").read_text())
        except (OSError, ValueError):
            report = {}
        for row in report.get("samples", []) if isinstance(report, dict) else []:
            sid = str(row.get("id") or row.get("sample_id") or "")
            for check in row.get("checks", []):
                count(sid, str(check.get("status", "pass")))
    return {sid: (row[0], row[1]) for sid, row in out.items()}


def choose_samples(
    ref: Any, candidates: list[str], sel: Selection
) -> tuple[list[str], dict[str, Any]]:
    """The samples a preview takes out of ``candidates``, and how they were chosen:
    the ids ``sel.samples`` names, else the first ones, a seeded random draw, or the ones
    with the worst recorded quality results (``sel.choose``). At most ``sel.max_samples``."""
    n = sel.max_samples
    how: dict[str, Any] = {"choose": sel.choose, "seed": None, "requested": None, "note": ""}
    if sel.samples:
        known = set(candidates)
        wanted = list(dict.fromkeys(s.strip() for s in sel.samples if s.strip()))
        missing = [s for s in wanted if s not in known]
        how.update(choose="ids", requested=wanted)
        if missing:
            how["note"] = "Not in the dataset, or the op does not take them: " + ", ".join(
                missing[:5]
            )
        return [s for s in wanted if s in known][:n], how
    if sel.choose == "random":
        how["seed"] = sel.seed
        pool = sorted(candidates, key=_natural)
        picked = random.Random(sel.seed).sample(pool, min(n, len(pool)))  # noqa: S311
        return sorted(picked, key=_natural), how
    if sel.choose == "worst":
        rank = quality_rank(ref)
        if not rank:
            how.update(
                choose="first",
                note=(
                    "The dataset has no recorded quality results, so the first samples were "
                    "taken. Run prep.quality.check to rank the samples."
                ),
            )
            return candidates[:n], how
        order = sorted(
            candidates,
            key=lambda s: (-rank.get(s, (0, 0))[0], -rank.get(s, (0, 0))[1], _natural(s)),
        )
        return order[:n], how
    return candidates[:n], how


def _tree_bytes(directory: Path) -> int:
    total = 0
    for path in directory.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def within_bytes(ref: Any, sids: list[str], max_bytes: int) -> tuple[list[str], int, list[str]]:
    """``(kept, bytes of kept, left out)``: the samples in order while their files stay
    within ``max_bytes``. An op rewrites what it changes, so the files of the chosen samples
    bound what a preview writes."""
    kept: list[str] = []
    left: list[str] = []
    used = 0
    for sid in sids:
        size = _tree_bytes(Path(ref.ds.sample_dir(sid)))
        if used + size > max_bytes:
            left.append(sid)
            continue
        kept.append(sid)
        used += size
    return kept, used, left


# -- distributions -----------------------------------------------------------------------------

_DISTRIBUTED = ("fields/", "cell_fields/", "static/", "signals/")


def _values(ed: SampleEditor, rel: str, sel: Selection) -> tuple[np.ndarray, float, str] | None:
    """Up to ``sel.histogram_values`` evenly spaced values of an array (a vector field as
    its magnitude), the part of the array they are, and what they are."""
    if not rel.startswith(_DISTRIBUTED) and rel != "points":
        return None
    try:
        array = ed.reopen().group[rel]
    except KeyError:
        return None
    shape = tuple(getattr(array, "shape", ()))
    if not shape or 0 in shape or array.dtype.kind not in "fiu":
        return None
    dims = list(array.attrs.get("dims", []))
    timed = dims[:1] == ["time"] and len(shape) >= 2
    vector = len(shape) >= 2 and shape[-1] in (2, 3) and (dims[-1:] != ["time"])
    lead = shape[0] if not timed else min(shape[0], sel.max_steps)
    # the axis that is thinned: the points (after the time steps of a transient array)
    axis = 1 if timed else 0
    per_row = math.prod(shape[axis + 1 :]) or 1
    rows = shape[axis]
    budget = max(1, sel.histogram_values // (per_row * (lead if timed else 1)))
    stride = max(1, math.ceil(rows / budget))
    index: list[Any] = [slice(None)] * len(shape)
    index[axis] = slice(0, rows, stride)
    if timed:
        index[0] = slice(0, lead)
    data = np.asarray(array[tuple(index)], dtype=np.float64)
    total = math.prod(shape)
    if vector:
        data = np.linalg.norm(data.reshape(-1, shape[-1]), axis=1)
        return data, min(1.0, data.size * shape[-1] / total), "magnitude"
    data = data.reshape(-1)
    return data, min(1.0, data.size / total), "value"


def _side(values: np.ndarray, lo: float, hi: float, bins: int) -> Side:
    finite = values[np.isfinite(values)]
    if hi <= lo:
        hi = lo + (abs(lo) * 1e-6 or 1.0)
    counts, edges = np.histogram(finite, bins=bins, range=(lo, hi))
    box = (
        [float(v) for v in np.quantile(finite, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])]
        if finite.size
        else []
    )
    return Side(
        edges=[float(e) for e in edges],
        counts=[int(c) for c in counts],
        box=box,
        n=int(finite.size),
        n_not_finite=int(values.size - finite.size),
    )


def _distribution_of(
    before: SampleEditor | None,
    old_rel: str,
    after: SampleEditor | None,
    rel: str,
    sel: Selection,
    *,
    shared: bool,
) -> Distribution | None:
    """Histograms and box summaries of an array before and after. With ``shared`` both
    sides use one range; when the unit changed each side has its own."""
    try:
        a = _values(before, old_rel, sel) if before is not None else None
        b = _values(after, rel, sel) if after is not None else None
    except Exception:  # noqa: BLE001 - a distribution is an extra; the diff stays
        return None
    if a is None and b is None:
        return None

    def span(values: np.ndarray) -> tuple[float, float] | None:
        finite = values[np.isfinite(values)]
        return (float(finite.min()), float(finite.max())) if finite.size else None

    spans = [s for s in (span(a[0]) if a else None, span(b[0]) if b else None) if s]
    if not spans:
        return None
    lo, hi = min(s[0] for s in spans), max(s[1] for s in spans)

    def side(got: tuple[np.ndarray, float, str] | None) -> Side | None:
        if got is None:
            return None
        own = span(got[0]) or (lo, hi)
        return _side(got[0], *((lo, hi) if shared else own), sel.histogram_bins)

    return Distribution(
        of="magnitude" if any(got[2] == "magnitude" for got in (a, b) if got) else "value",
        shared=shared,
        before=side(a),
        after=side(b),
        read_fraction=min(got[1] for got in (a, b) if got is not None),
    )
