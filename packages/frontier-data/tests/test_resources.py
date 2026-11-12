# SPDX-License-Identifier: Apache-2.0
import os
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest

from frontier_data import resources
from frontier_data.pipeline import PipelineRunner


def cgroup_v2(root: Path, cpu: str, memory: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "cpu.max").write_text(cpu + "\n")
    (root / "memory.max").write_text(memory + "\n")
    return root


def cgroup_v1(root: Path, quota: int, period: int, memory: int) -> Path:
    (root / "cpu").mkdir(parents=True)
    (root / "memory").mkdir(parents=True)
    (root / "cpu/cpu.cfs_quota_us").write_text(f"{quota}\n")
    (root / "cpu/cpu.cfs_period_us").write_text(f"{period}\n")
    (root / "memory/memory.limit_in_bytes").write_text(f"{memory}\n")
    return root


def visible() -> int:
    affinity = getattr(os, "sched_getaffinity", None)
    return len(affinity(0)) if affinity is not None else os.cpu_count() or 1


def test_quota_of_a_container_bounds_the_cpus(tmp_path: Path) -> None:
    # the RunPod host of 2026-11-12: 96 processors visible, a quota of 10.2 CPUs, 31 GB
    v1 = cgroup_v1(tmp_path / "v1", 1_020_000, 100_000, 30_999_998_464)
    assert resources.cpu_quota(v1) == pytest.approx(10.2)
    assert resources.available_cpus(v1) == min(visible(), 10)
    assert resources.memory_limit_bytes(v1) == 30_999_998_464
    v2 = cgroup_v2(tmp_path / "v2", "250000 100000", "8589934592")
    assert resources.cpu_quota(v2) == 2.5
    assert resources.available_cpus(v2) == min(visible(), 2)
    assert resources.memory_limit_bytes(v2) == 8 << 30


def test_no_limits_means_the_visible_cpus(tmp_path: Path) -> None:
    v2 = cgroup_v2(tmp_path / "v2", "max 100000", "max")
    assert resources.cpu_quota(v2) is None and resources.memory_limit_bytes(v2) is None
    assert resources.available_cpus(v2) == visible()
    v1 = cgroup_v1(tmp_path / "v1", -1, 100_000, 9_223_372_036_854_771_712)
    assert resources.cpu_quota(v1) is None and resources.memory_limit_bytes(v1) is None
    assert resources.available_cpus(tmp_path / "missing") == visible()


def test_workers_fit_the_quota_and_say_so(tmp_path: Path) -> None:
    root = cgroup_v2(tmp_path / "v2", "100000 100000", "max")
    assert resources.fit_workers(1, root) == (1, None)
    workers, notice = resources.fit_workers(48, root)
    assert workers == 1 and notice is not None and "48 workers requested" in notice
    hint = resources.killed_worker_hint(48, cgroup_v2(tmp_path / "m", "max 100000", "33285996544"))
    assert "31 GiB" in hint and "fewer than 48 workers" in hint


def test_runner_lowers_process_workers_to_the_quota(monkeypatch, caplog) -> None:
    monkeypatch.setattr("frontier_data.pipeline.fit_workers", lambda n: (3, "lowered to 3"))
    with caplog.at_level("WARNING"):
        assert PipelineRunner(workers=48).workers == 3
    assert "lowered to 3" in caplog.text
    assert PipelineRunner(workers=48, executor="thread").workers == 48


def test_killed_worker_is_one_clear_error() -> None:
    assert issubclass(BrokenProcessPool, Exception)
    assert "running out of memory" in resources.killed_worker_hint(8, Path("/nonexistent"))
