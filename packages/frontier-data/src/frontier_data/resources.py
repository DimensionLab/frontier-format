# SPDX-License-Identifier: Apache-2.0
"""CPU and memory this process may use, which in a container is less than the machine has.

`os.cpu_count()` reports the host's processors. Under a Kubernetes or Docker CPU limit the
kernel still gives the process only its quota: on a host with 96 processors and a quota of
10, 48 worker processes run slower than 10 and spend their time throttled, and 48 meshes held
at once can pass the container's memory limit, which kills workers.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")
_UNLIMITED_BYTES = 1 << 60  # cgroup v1 reports "no limit" as a huge page-aligned number


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def cpu_quota(root: Path = CGROUP) -> float | None:
    """CPUs granted by the cgroup quota (v2 `cpu.max`, v1 `cfs_quota_us`), or None if unlimited."""
    text = _read(root / "cpu.max")
    if text:
        quota, _, period = text.partition(" ")
        if quota != "max" and period.strip().isdigit() and int(period) > 0:
            return int(quota) / int(period)
        return None
    quota_us = _read(root / "cpu/cpu.cfs_quota_us")
    period_us = _read(root / "cpu/cpu.cfs_period_us")
    if quota_us and period_us and int(quota_us) > 0 and int(period_us) > 0:
        return int(quota_us) / int(period_us)
    return None


def available_cpus(root: Path = CGROUP) -> int:
    """Whole CPUs this process can keep busy: its affinity mask, capped by the cgroup quota."""
    affinity = getattr(os, "sched_getaffinity", None)  # Linux only
    visible = len(affinity(0)) if affinity is not None else os.cpu_count() or 1
    quota = cpu_quota(root)
    if quota is not None:
        visible = min(visible, max(1, math.floor(quota)))
    return max(1, visible)


def memory_limit_bytes(root: Path = CGROUP) -> int | None:
    """The cgroup memory limit (v2 `memory.max`, v1 `limit_in_bytes`), or None if unlimited."""
    text = _read(root / "memory.max")
    if text is None:
        text = _read(root / "memory/memory.limit_in_bytes")
    if text is None or text == "max" or not text.isdigit():
        return None
    limit = int(text)
    return None if limit >= _UNLIMITED_BYTES else limit


def fit_workers(requested: int, root: Path = CGROUP) -> tuple[int, str | None]:
    """The worker count to use for CPU-bound work, and a notice when it was lowered."""
    usable = available_cpus(root)
    if requested <= usable:
        return max(1, requested), None
    return usable, (
        f"{requested} workers requested, but this process may use {usable} CPUs "
        f"(the machine reports {os.cpu_count()}); using {usable} workers"
    )


def killed_worker_hint(workers: int, root: Path = CGROUP) -> str:
    """What to tell the user when the operating system killed a worker process."""
    limit = memory_limit_bytes(root)
    where = f" (this container's memory limit is {limit / 2**30:.0f} GiB)" if limit else ""
    return (
        f"a worker process was killed, most likely for running out of memory{where}; "
        f"every worker holds one sample at a time, so run again with fewer than {workers} workers"
    )
