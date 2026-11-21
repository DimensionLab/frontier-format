# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

import pytest

from frontier_data.layout import LAYOUT_ENV, LAYOUTS
from frontier_prep.benchmarks import make_case


@pytest.fixture
def case(tmp_path: Path):
    def _make(name: str) -> Path:
        root = tmp_path / name
        make_case(name, root)
        return root

    return _make


@pytest.fixture(params=LAYOUTS)
def dataset_layout(request, monkeypatch: pytest.MonkeyPatch) -> str:
    """Both layouts of the dataset format: every dataset that a test writes while it uses
    this fixture is expanded (format version 1) or compact (version 2). A test module asks
    for it with ``pytestmark = pytest.mark.usefixtures("dataset_layout")``."""
    monkeypatch.setenv(LAYOUT_ENV, request.param)
    return request.param
