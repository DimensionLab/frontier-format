# SPDX-License-Identifier: Apache-2.0
"""Branches of a dataset: an independent copy that a preparation step writes into, so two
steps that read one dataset do not change the same directory.

A branch is a clone of the version store (``frontier_data.versions.clone``): the working
tree, the objects and the trees are hard links, so it costs directory entries and not
bytes. The history of the source comes with it, and the first version of the branch has
the source's current version as its parent. What the branch came from is in three places:
the op record ``prep.dataset.branch`` in its provenance, ``stats.branch`` of its manifest,
and ``.frontier/branch.json`` (which also marks the directory as one a later run of the
same step may replace)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from frontier_data.versions import STORE_DIR, VersionStore, clone, now_iso
from frontier_prep.io import read_manifest, save_manifest

BRANCH_OP = "prep.dataset.branch"
BRANCH_FILE = "branch.json"


def branch_info(dataset: str | Path) -> dict[str, Any] | None:
    """What ``dataset`` is a branch of, or ``None`` when it is not a branch."""
    try:
        doc = json.loads((Path(dataset) / STORE_DIR / BRANCH_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def branch(
    source: str | Path,
    out: str | Path,
    *,
    name: str | None = None,
    step: str = "",
    replace: bool = False,
) -> dict[str, Any]:
    """Make ``out`` a branch of the dataset ``source`` at its current version and return
    what was recorded. ``step`` names the board step the branch belongs to. With
    ``replace`` a directory that is a branch of the same step is removed first (a step that
    runs again starts from its source again); any other existing directory is an error."""
    src, dst = Path(source).resolve(), Path(out).resolve()
    if src == dst:
        raise ValueError("a branch cannot be written into its own source")
    store = VersionStore(src)
    if not store.initialized:
        store.init("baseline (before a branch)")
    status = store.status()
    if not status.clean:
        raise RuntimeError(
            f"{src} has changes that are not in a version; commit them with "
            "`python -m frontier_data versions commit` before a branch"
        )
    if dst.exists():
        old = branch_info(dst)
        if not (replace and old is not None and old.get("step") == step):
            raise FileExistsError(
                f"{dst} exists and is not a branch of step {step or '(none)'}; "
                "choose another name for the new dataset"
            )
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    clone(src, dst)
    parent = read_manifest(src)
    origin = {"dataset": parent.name, "path": str(src), "version": store.head}
    info = {"from": origin, "step": step, "created_at": now_iso()}
    manifest = read_manifest(dst)
    manifest.name = name or f"{parent.name}-{step or 'branch'}"
    manifest.stats["branch"] = {"from": origin, "step": step}
    save_manifest(dst, manifest)
    own = VersionStore(dst)
    rec = own.append_provenance(
        {
            "kind": "op",
            "op": BRANCH_OP,
            "op_version": "1.0.0",
            "params": {"source": str(src), "name": manifest.name, "step": step},
            "dataset": manifest.name,
            "input_version": store.head,
            "determinism": "bitwise",
            "summary": f"branch of {parent.name} at {store.head}",
            "actor": {"kind": "system", "name": "frontier_prep.branch"},
            "n_changes": 1,
            "stats": {"source": origin},
        }
    )
    version = own.commit(
        f"branch of {parent.name} at {store.head}",
        op_record=rec,
        actor={"kind": "system", "name": "frontier_prep.branch"},
        allow_empty=True,
    )
    info["version"] = version.id if version is not None else own.head
    info["name"] = manifest.name
    own.append_provenance(
        {"kind": "note", "ref": rec, "output_version": info["version"], "note": "output"}
    )
    (dst / STORE_DIR / BRANCH_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


__all__ = ["BRANCH_FILE", "BRANCH_OP", "branch", "branch_info"]
