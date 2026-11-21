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


@pytest.fixture(autouse=True)
def _cache_directory(tmp_path_factory, monkeypatch):
    """An index of a dataset that cannot be written goes to the cache directory of the user.
    Tests get a directory of their own."""
    monkeypatch.setenv("FRONTIER_CACHE_DIR", str(tmp_path_factory.mktemp("frontier-cache")))
    monkeypatch.delenv("FRONTIER_CASE_INDEX_MIN_BYTES", raising=False)
    monkeypatch.delenv("FRONTIER_DATASET_LAYOUT", raising=False)
    monkeypatch.delenv("FRONTIER_COMPRESSION_LEVEL", raising=False)


@pytest.fixture
def box() -> SurfaceMesh:
    return make_box_mesh(subdivisions=8)
