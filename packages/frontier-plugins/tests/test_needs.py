# SPDX-License-Identifier: Apache-2.0
"""An extension states the Frontier it needs in ``[api]``; the code that would run decides."""

import json
import subprocess
import sys
import zipfile
from importlib import metadata
from pathlib import Path

import pytest

import frontier_plugins
from frontier_plugins import check_requirement, host_apis, load_entry_point, needs, sdk_level


def sdk(root: Path, source: str) -> Path:
    """A module path that holds a Frontier SDK with this ``_version.py``."""
    (root / "frontier").mkdir(parents=True)
    (root / "frontier/__init__.py").write_text("raise RuntimeError('the SDK is not imported')\n")
    (root / "frontier/_version.py").write_text(source)
    return root


def extension(root: Path, api: str, kind: str = "solver", version: str = "1.0") -> Path:
    module, info = root / "acme", root / f"acme-{version}.dist-info"
    module.mkdir(parents=True)
    info.mkdir()
    (module / "__init__.py").write_text("raise RuntimeError('an extension is not imported')\n")
    (module / "plugin.toml").write_text(
        f'id = "acme"\nkind = "{kind}"\nversion = "{version}"\n{api}\n'
    )
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: acme\nVersion: {version}\n")
    (info / "entry_points.txt").write_text(
        "[frontier.plugins]\nacme = acme\n\n[frontier_train.tasks]\nacme_study = acme.study:run\n"
        "\n[frontier.problems]\nAcme = acme.problems:ALL\n"
    )
    return root


def test_the_number_is_the_one_of_the_code_not_of_the_metadata(tmp_path, monkeypatch):
    assert sdk_level() == host_apis()["sdk"]
    # newer sources in front of the installed package, whose metadata stays as it was
    monkeypatch.syspath_prepend(
        str(sdk(tmp_path / "a", '__version__ = "0.9.6"\nSDK_API = "1.7"\n'))
    )
    sys.path_importer_cache.clear()
    monkeypatch.delitem(sys.modules, "frontier", raising=False)
    assert sdk_level() == "1.7"
    # a Frontier from before the number
    monkeypatch.syspath_prepend(str(sdk(tmp_path / "b", '__version__ = "0.9.6"\n')))
    monkeypatch.delitem(sys.modules, "frontier", raising=False)
    assert sdk_level() == "1.0"


def level(monkeypatch, value: str | None) -> None:
    monkeypatch.setattr(frontier_plugins, "sdk_level", lambda: value)


def test_the_sentence_says_what_is_needed_what_is_there_and_what_to_do(monkeypatch):
    doc = {"id": "acme", "version": "1.0", "kind": "solver", "api": {"sdk": ">=1.3,<2"}}
    level(monkeypatch, "1.1")
    assert needs.of_manifest(doc)["problem"] == (
        "acme 1.0: It needs the Frontier SDK >=1.3,<2, and this environment runs 1.1. Update "
        "Frontier where the extension runs, or install an older version of the extension."
    )
    level(monkeypatch, "2.0")
    assert "Install a newer version of the extension." in needs.of_manifest(doc)["problem"]
    level(monkeypatch, None)
    assert "there is none in this environment" in needs.of_manifest(doc)["problem"]
    level(monkeypatch, "1.3")
    assert needs.of_manifest(doc) == {"needs": {"sdk": ">=1.3,<2"}, "problem": None, "note": None}


def test_an_extension_without_a_statement_works_with_a_note(monkeypatch):
    level(monkeypatch, "1.1")
    said = needs.of_manifest({"id": "a", "kind": "solver", "api": {"solvers": ">=1,<2"}})
    assert said["problem"] is None and said["note"] == needs.UNSTATED
    assert needs.of_manifest({"id": "a", "kind": "solver"})["problem"] is None
    # a file reader does not build on the SDK
    assert needs.of_manifest({"id": "a", "kind": "connector"})["note"] is None


def test_a_wheel_and_its_folder_say_the_same(tmp_path):
    site = extension(tmp_path / "site", '[api]\nsdk = ">=99"')
    wheel = tmp_path / "acme-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        for path in site.rglob("*"):
            if path.is_file():
                z.write(path, path.relative_to(site).as_posix())
    assert needs.read_wheel(wheel) == needs.read_site(site)
    doc, groups = needs.read_site(site)
    assert groups["frontier.problems"] == {"Acme": "acme.problems:ALL"}
    assert needs.read_site(site / "acme/plugin.toml") == (doc, {})
    with pytest.raises(ValueError, match="holds no Frontier extension"):
        needs.read_site(tmp_path)


@pytest.mark.parametrize(
    "config,argv,used",
    [
        ({"task": "acme_study"}, [], True),
        ({"scenarios": [{"problem": "Acme/beam", "weight": 1}]}, [], True),
        ({"problem": {"name": "Acme/beam"}}, [], True),
        ({"task": "learned_solver", "name": "acme_study"}, [], False),
        (None, ["python", "-m", "acme.tool", "--fast"], True),
        (None, ["python", "-m", "frontier_train", "--config", "acme.yaml"], False),
        ({"task": ["not", "a", "name"]}, ["-m"], False),
    ],
)
def test_what_a_run_asks_for(tmp_path, config, argv, used):
    _, groups = needs.read_site(extension(tmp_path, ""))
    assert needs.uses(needs.named(config, argv), groups) is used


def test_the_command_answers_for_packages_without_importing_them(tmp_path):
    site = extension(tmp_path / "site", '[api]\nsdk = ">=99"')
    done = subprocess.run(
        [sys.executable, "-m", "frontier_plugins.needs", str(site), str(tmp_path / "gone")]
        + ["--job", json.dumps({"config": {"task": "acme_study"}}), "--json", "--compact"],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout)
    assert answer["apis"]["sdk"] == sdk_level()
    row, missing = answer["extensions"]
    assert row["used"] and "It needs the Frontier SDK >=99" in row["problem"]
    assert missing["error"]


def test_an_entry_point_is_refused_before_its_code_is_imported(tmp_path, monkeypatch):
    from frontier import _extensions

    monkeypatch.syspath_prepend(str(extension(tmp_path, '[api]\nsdk = ">=99"')))
    needs._of_installed.cache_clear()
    ep = next(
        e for e in metadata.entry_points(group="frontier_train.tasks") if e.name == "acme_study"
    )
    assert "It needs the Frontier SDK >=99" in str(_extensions.refusal(ep))
    assert _extensions.applicable([ep]) == []
    with pytest.raises(frontier_plugins.IncompatiblePluginError, match="Frontier SDK >=99"):
        load_entry_point(ep)
    assert "acme" not in sys.modules
    needs._of_installed.cache_clear()


def test_a_requirement_on_frontier_is_held_against_the_code(tmp_path, monkeypatch):
    """The image has frontier-data 0.9.6 installed; newer sources run in front of it."""
    site, tree = tmp_path / "site", tmp_path / "packages/frontier-data"
    for folder in (site / "frontier_data", tree / "src/frontier_data"):
        folder.mkdir(parents=True)
        (folder / "__init__.py").write_text("")
    info = site / "frontier_data-0.9.6.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: frontier-data\nVersion: 0.9.6\n")
    (tree / "pyproject.toml").write_text('[project]\nname = "frontier-data"\nversion = "0.9.25"\n')
    monkeypatch.delitem(sys.modules, "frontier_data", raising=False)
    monkeypatch.syspath_prepend(str(site))
    assert not check_requirement("frontier-data>=0.9.25")["ok"]
    monkeypatch.syspath_prepend(str(tree / "src"))
    row = check_requirement("frontier-data>=0.9.25")
    assert row["ok"] and row["installed"] == "0.9.25"
