# SPDX-License-Identifier: Apache-2.0
"""What a job may use: the set a server hands it in ``FRONTIER_EXTENSIONS``."""

import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest

from frontier_plugins import IncompatiblePluginError, extension_set, load_entry_point

GROUP = "frontier.solvers"


def install(folder: Path, dist: str, version: str, *, extension: bool = True) -> None:
    """An installed distribution with one solver; importing it is recorded."""
    module = dist.replace("-", "_")
    package = folder / module
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        f"VERSION = {version!r}\n\n\ndef make():\n    return VERSION\n"
    )
    (package / "plugin.toml").write_text(f'id = "{dist}"\nversion = "{version}"\n')
    info = folder / f"{module}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
    entry = f"[frontier.plugins]\n{dist} = {module}\n" if extension else ""
    (info / "entry_points.txt").write_text(f"{entry}[{GROUP}]\n{dist} = {module}:make\n")


def document(*rows: tuple[str, str, str], **can_install) -> str:
    return json.dumps(
        {
            "schema": "frontier-extensions/1",
            "included": ["frontier-data"],
            "extensions": [
                {"id": d, "dist": d, "version": v, "digest": "0" * 64, "scope": s}
                for d, v, s in rows
            ],
            "can_install": can_install,
        }
    )


def entry(name: str):
    return next(ep for ep in metadata.entry_points(group=GROUP) if ep.name == name)


def test_without_a_set_every_installed_extension_applies(tmp_path, monkeypatch):
    install(tmp_path, "acme-one", "1.0")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv(extension_set.ENV, raising=False)
    assert load_entry_point(entry("acme-one"))() == "1.0"


def test_an_extension_outside_the_set_is_refused_before_it_is_imported(tmp_path, monkeypatch):
    install(tmp_path, "acme-two", "1.0")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(
        extension_set.ENV,
        document(user=True, team=["Aero: grace"], org=["ada", "linus"]),
    )
    with pytest.raises(IncompatiblePluginError) as refused:
        load_entry_point(entry("acme-two"))
    said = str(refused.value)
    assert "The extension acme-two is not installed for you" in said
    assert "frontier plugins install acme-two --for me" in said
    assert "ask: Aero: grace" in said and "ask: ada, linus" in said
    assert "acme_two" not in sys.modules


def test_an_organisation_on_the_shared_list_uses_what_the_server_brings():
    """Also an extension of the server's source tree, which its environment does not list."""
    listed = {"id": "acme", "dist": "acme", "version": "1", "digest": None, "scope": "server"}
    doc = {"schema": extension_set.SCHEMA, "included": [], "extensions": [listed]}
    # a server that does not say `shared` yet marks what it brings by the scope of its rows
    for shared in (doc, {**doc, "extensions": [], "shared": True}):
        assert extension_set.parse(json.dumps(shared)).refusal("acme-tree", "1.0") is None
    given = extension_set.parse(json.dumps({**doc, "shared": True, "hidden": ["acme-secret"]}))
    assert given.refusal("acme-tree", "1.0") is None
    assert "not installed for you" in str(given.refusal("frontier-x", "1.0", "acme-secret"))
    assert extension_set.parse(extension_set.dump(given)) == given
    # a listed extension still has to be the listed version
    assert "installed for you as version 1" in str(given.refusal("acme", "2"))
    own = extension_set.parse(json.dumps({**doc, "shared": False}))
    assert "not installed for you" in str(own.refusal("acme-tree", "1.0"))


def test_advice_without_anybody_named_points_to_an_administrator():
    advice = extension_set.ExtensionSet().advice("acme")
    assert advice == "Ask an administrator of your organisation to install it."


@pytest.mark.parametrize("scope", ["user", "team", "org"])
def test_an_extension_of_any_scope_applies_in_its_version_only(tmp_path, monkeypatch, scope):
    install(tmp_path, "acme-three", "1.0")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(extension_set.ENV, document(("Acme_Three", "1.0", scope)))
    assert extension_set.refusal(entry("acme-three")) is None
    monkeypatch.setenv(extension_set.ENV, document(("acme-three", "2.0", scope)))
    reason = extension_set.refusal(entry("acme-three"))
    assert reason and "version 2.0" in reason and "holds version 1.0" in reason


def test_included_and_environment_packages_need_no_install(tmp_path, monkeypatch):
    install(tmp_path, "frontier-data", "9.9")
    install(tmp_path, "acme-environment", "1.0", extension=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(extension_set.ENV, document())
    assert extension_set.refusal(entry("frontier-data")) is None
    assert extension_set.refusal(entry("acme-environment")) is None


@pytest.mark.parametrize("text", ["", "{", "[]", '{"schema": "other/1", "extensions": []}'])
def test_a_damaged_set_refuses_instead_of_allowing_everything(tmp_path, monkeypatch, text):
    install(tmp_path, "acme-four", "1.0")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(extension_set.ENV, text)
    with pytest.raises(extension_set.ExtensionSetError):
        load_entry_point(entry("acme-four"))


def test_a_set_survives_dump_and_parse():
    given = extension_set.parse(document(("acme", "1.0", "team"), org=["ada"]))
    assert extension_set.parse(extension_set.dump(given)) == given


def test_two_jobs_use_two_versions_side_by_side(tmp_path):
    """Each job has the folder of its own version in front of the environment's packages."""
    install(tmp_path / "environment", "acme-five", "0.9")
    code = (
        "from importlib.metadata import entry_points\n"
        "from frontier_plugins import load_entry_point\n"
        f"ep = next(e for e in entry_points(group={GROUP!r}) if e.name == 'acme-five')\n"
        "print(load_entry_point(ep)())\n"
    )
    for version, scope in (("1.0", "org"), ("2.0", "user")):
        install(tmp_path / version, "acme-five", version)
        path = os.pathsep.join([str(tmp_path / version), str(tmp_path / "environment")])
        env = os.environ | {
            "PYTHONPATH": path,
            extension_set.ENV: document(("acme-five", version, scope)),
        }
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert out.stdout.strip() == version, out.stderr
