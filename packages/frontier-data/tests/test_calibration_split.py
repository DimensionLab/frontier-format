# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from frontier_data.splits import find_leakage, make_split


@pytest.mark.parametrize("strategy", ["random", "group", "parameter_holdout"])
def test_calibration_preserves_holdouts_and_complete_membership(strategy):
    ids = [f"case_{i}" for i in range(120)]
    groups = {sid: f"group_{i // 3}" for i, sid in enumerate(ids)}
    params = {sid: {"angle": float(i)} for i, sid in enumerate(ids)}
    options: dict[str, Any] = {"groups": groups} if strategy == "group" else {}
    if strategy == "parameter_holdout":
        options = {"parameter": "angle"}
    baseline = make_split(strategy, ids, params, seed=3, **options)
    result = make_split(strategy, ids, params, seed=3, calibration_fraction=0.225, **options)
    repeated = make_split(strategy, ids, params, seed=3, calibration_fraction=0.225, **options)
    assert result == repeated
    assert result.splits["val"] == baseline.splits["val"]
    assert result.splits["test"] == baseline.splits["test"]
    assert set(result.splits["calibration"]) <= set(baseline.splits["train"])
    assert len(result.splits["calibration"]) == 27
    assert not find_leakage(result.splits)
    assert sorted(sid for split in result.splits.values() for sid in split) == sorted(ids)
    assert result.strategy["calibration"]["fraction"] == 0.225
    if strategy == "group":
        membership = {}
        for split, members in result.splits.items():
            for sid in members:
                assert membership.setdefault(groups[sid], split) == split
        assert result.strategy["groups_per_split"]["calibration"] == 9


def test_customer_size_calibration_reservation():
    result = make_split("random", map(str, range(40)), calibration_fraction=0.225)
    assert {name: len(ids) for name, ids in result.splits.items()} == {
        "train": 23, "val": 4, "test": 4, "calibration": 9,
    }


@pytest.mark.parametrize("fraction", [-0.1, 1, float("nan"), float("inf"), 0.99])
def test_impossible_calibration_reservation_is_rejected(fraction):
    with pytest.raises(ValueError, match="calibration"):
        make_split("random", map(str, range(40)), calibration_fraction=fraction)


def test_extra_fraction_is_not_silently_ignored():
    with pytest.raises(ValueError, match="fractions must contain"):
        make_split("random", map(str, range(40)), fractions=(0.5, 0.1, 0.1, 0.3))


def test_calibration_preserves_empty_and_sample_like_group_names():
    ids = [str(i) for i in range(40)]
    groups = {"0": "", "1": "", "2": "sample:3", "4": "sample:3"}
    for seed in range(20):
        result = make_split(
            "group", ids, groups=groups, seed=seed, calibration_fraction=0.2,
        )
        membership = {sample: name for name, members in result.splits.items() for sample in members}
        assert membership["0"] == membership["1"]
        assert membership["2"] == membership["4"]
        assert sum(result.strategy["groups_per_split"].values()) == 38
        assert result.strategy["groups_per_split"]["calibration"] == 8
