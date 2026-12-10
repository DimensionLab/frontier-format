# SPDX-License-Identifier: Apache-2.0
import pytest

from frontier_plugins.entitlements import ENV, NotEntitledError, allowed_set, allows, require


def test_unrestricted_without_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV, raising=False)
    assert allowed_set() is None
    assert allows("training.surrogate")
    require("optimise.geometry", "training.surrogate")


def test_only_named_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "studies.field.rom, export.fmu")
    assert allows("export.fmu")
    assert not allows("training.surrogate")
    require("studies.field.rom")
    with pytest.raises(NotEntitledError, match="does not include surrogate training") as e:
        require("studies.field.rom", "training.surrogate")
    assert e.value.capability == "training.surrogate"


def test_empty_variable_allows_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "")
    assert allowed_set() == frozenset()
    assert not allows("inference")
