# SPDX-License-Identifier: Apache-2.0
"""Which version of each extension this Python loads, and from where.

The same extension can be on the module path twice: in the code a server sends and as the
package a project installed. What counts is the copy Python finds first, so this asks the
import system for it (nothing is imported) and takes the version from the metadata beside it.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from frontier_plugins import extension_set, needs


def _folder(module: str) -> Path | None:
    """The folder on the module path a package is loaded from."""
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations))).resolve().parent
    return Path(spec.origin).resolve().parent if spec.origin else None


def _beside(dist: Any, folder: Path) -> bool:
    try:
        return Path(str(dist.locate_file(""))).resolve() == folder
    except (OSError, TypeError):
        return False


def extensions(distributions: Iterable[Any] | None = None) -> list[dict[str, str]]:
    """``id``, ``dist``, ``version`` and ``path`` of every extension this job may use, as an
    import would find it, sorted by id; ``problem`` when the code here cannot run it."""
    from importlib import metadata

    found: dict[str, list[tuple[Any, Any]]] = {}
    for dist in metadata.distributions() if distributions is None else distributions:
        for ep in dist.entry_points:
            if ep.group == "frontier.plugins":
                found.setdefault(ep.name, []).append((dist, ep))
    rows = []
    for name, copies in sorted(found.items()):
        first = copies[0][1]
        if extension_set.refusal(first) is not None:
            continue
        folder = _folder(first.value.split(":", 1)[0].split(".", 1)[0])
        if folder is None:
            continue
        # an editable install has its metadata elsewhere: then the first copy names the version
        dist = next((d for d, _ in copies if _beside(d, folder)), copies[0][0])
        row = {
            "id": name,
            "dist": str(dist.metadata["Name"]),
            "version": str(dist.version),
            "path": str(folder),
        }
        if problem := needs.of_distribution(dist)["problem"]:
            row["problem"] = problem
        rows.append(row)
    return rows


def lines(rows: Iterable[dict[str, str]]) -> list[str]:
    """The rows as log lines."""
    out = []
    for r in rows:
        out.append(f"extension {r['id']} {r['version']} from {r['path']}")
        if r.get("problem"):
            out.append(f"  not usable here: {r['problem']}")
    return out
