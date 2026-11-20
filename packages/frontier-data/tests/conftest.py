# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os

import pytest

# CLI tests compare plain text. Rich reads these when a Console is created, which happens
# at import time, so they are set before any test module is imported: a colour-forcing
# parent (Nx, a terminal) must not make Typer and Rich emit escape codes.
os.environ.pop("FORCE_COLOR", None)
os.environ["NO_COLOR"] = "1"
os.environ["TERM"] = "dumb"

from frontier_data.mesh import SurfaceMesh, make_box_mesh


@pytest.fixture(autouse=True)
def _drop_command_log_handlers():
    """A command line installs a root log handler bound to the stream of its own run. Remove
    it after the test, so a later test does not log to a closed stream."""
    import logging

    yield
    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, "_frontier_joblog", False)]:
        root.removeHandler(handler)


@pytest.fixture
def box() -> SurfaceMesh:
    return make_box_mesh(subdivisions=8)
