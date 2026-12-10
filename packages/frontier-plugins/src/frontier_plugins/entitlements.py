# SPDX-License-Identifier: Apache-2.0
"""What the organization that started this process may use.

A server that enforces plans names the organization's capabilities in ``FRONTIER_ENTITLEMENTS``
(comma-separated keys such as ``inference,studies.field.rom``) for every job it hands out. The
server checks requests before they become jobs; tools check again here, so a job cannot reach
a capability its organization does not have. Without the variable (desktop, self-hosted,
scripts) everything is allowed.
"""

from __future__ import annotations

import os

ENV = "FRONTIER_ENTITLEMENTS"

LABELS = {
    "inference": "inference",
    "workflows": "workflows",
    "datasets.public": "public datasets",
    "datasets.upload": "dataset uploads",
    "prep": "data preparation",
    "connectors": "solver connectors",
    "studies.tabular": "tabular surrogate studies",
    "studies.field.rom": "reduced-order field studies",
    "studies.field.neural": "neural field studies",
    "training.surrogate": "surrogate training",
    "optimise.geometry": "geometry optimisation",
    "export.fmu": "FMU export",
    "export.onnx": "ONNX export",
    "serving": "model services",
    "benchmarks": "benchmarks",
    "dashboards": "dashboards",
    "compute.cloud": "cloud compute",
    "org.sso": "single sign-on",
    "jobs.custom": "custom job commands",
}


class NotEntitledError(PermissionError):
    """The organization's plan does not include a capability."""

    def __init__(self, capability: str) -> None:
        self.capability = capability
        self.hint = "An administrator of the organization can change the plan."
        super().__init__(
            f"your organization's plan does not include {LABELS.get(capability, capability)}"
        )


def allowed_set() -> frozenset[str] | None:
    """The capabilities named by the server, or ``None`` when nothing is enforced."""
    raw = os.environ.get(ENV)
    if raw is None:
        return None
    return frozenset(k.strip() for k in raw.split(",") if k.strip())


def allows(capability: str) -> bool:
    caps = allowed_set()
    return caps is None or capability in caps


def require(*capabilities: str) -> None:
    """Raise :class:`NotEntitledError` for the first capability that is not allowed."""
    for capability in capabilities:
        if not allows(capability):
            raise NotEntitledError(capability)
