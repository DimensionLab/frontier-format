# SPDX-License-Identifier: Apache-2.0
"""The limits of the measured quality checks can be set; the defaults are the limits the
checks always had."""

from __future__ import annotations

import pytest

from frontier_data import quality as q


def test_the_default_limits_are_the_constants() -> None:
    th = q.Thresholds()
    assert (th.area_warn, th.area_fail) == (q.AREA_WARN, q.AREA_FAIL)
    assert (th.force_warn, th.force_fail) == (q.FORCE_WARN, q.FORCE_FAIL)
    assert (th.freestream_warn, th.freestream_fail) == (q.FREESTREAM_WARN, q.FREESTREAM_FAIL)
    assert (th.bounds_warn, th.bounds_fail) == (q.BOUNDS_WARN, q.BOUNDS_FAIL)
    assert (th.z_warn, th.z_fail) == (q.Z_WARN, q.Z_FAIL)
    assert q.limits("area_sum", th) == (q.AREA_WARN, q.AREA_FAIL)
    assert q.limits("nan_inf", th) is None


@pytest.mark.parametrize(
    ("check", "detail", "value"),
    [
        ("area_sum", {"rel_diff_vs_stl": 0.03, "rel_diff_vs_native": 0.01}, 0.03),
        ("area_sum", {"triangle_area_sum": 1.0}, None),
        ("force_consistency", {"rel_err": 0.03, "viscous_included": True}, 0.03),
        # without the viscous part the check does not compare the error with the limits
        ("force_consistency", {"rel_err": 0.03, "viscous_included": False}, None),
        ("freestream_consistency", {"rel_err": 0.1}, 0.1),
        ("field_bounds", {"T": {"outside_frac": 2e-4}, "c": {"outside_frac": 5e-4}}, 5e-4),
        ("nan_inf", {"non_finite_counts": {}}, None),
    ],
)
def test_the_number_a_check_compares(check: str, detail: dict, value: float | None) -> None:
    assert q.measured(check, detail) == value


def test_a_status_is_decided_again_with_other_limits() -> None:
    def status(check: str, detail: dict, was: str, **limits: float) -> str:
        result = q.CheckResult(check, was, detail)
        q.restate(result, q.Thresholds(**limits))
        return result.status

    area = {"rel_diff_vs_stl": 0.03}
    # the default limits give what the check itself gave
    assert status("area_sum", area, "warn") == "warn"
    assert status("area_sum", area, "warn", area_warn=0.05) == "pass"
    assert status("area_sum", area, "warn", area_warn=0.01, area_fail=0.03) == "fail"
    force = {"rel_err": 0.03, "viscous_included": True}
    assert status("force_consistency", force, "warn", force_warn=0.04) == "pass"
    assert status("force_consistency", force, "warn", force_fail=0.02) == "fail"
    # a skipped check and a check without its number keep their status
    assert status("area_sum", {"reason": "no reference area"}, "skip", area_warn=0.0) == "skip"
    pressure_only = {"rel_err": 0.9, "viscous_included": False}
    assert status("force_consistency", pressure_only, "pass", force_fail=0.0) == "pass"
    assert status("nan_inf", {}, "fail", area_fail=1.0) == "fail"
