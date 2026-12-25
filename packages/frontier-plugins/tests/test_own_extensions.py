# SPDX-License-Identifier: Apache-2.0
"""The extensions in this repository state the Frontier SDK they import, and state it right."""

import ast
import json
import tomllib
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version

PACKAGES = Path(__file__).resolve().parents[2]
SDK = PACKAGES / "frontier/src/frontier"
MANIFESTS = sorted(PACKAGES.glob("*/src/*/plugin.toml")) + sorted(
    PACKAGES.glob("connectors/*/src/*/plugin.toml")
)
if not (SDK / "sdk_api.json").is_file():
    pytest.skip("the SDK is not beside this package", allow_module_level=True)

#: part of Frontier itself: they travel with the SDK and are not installed as extensions
CORE = {"frontier_data", "frontier_prep"}
MANIFESTS = [m for m in MANIFESTS if m.parent.name not in CORE]

#: name -> the number it came with
SINCE = {
    name: Version(level)
    for file in (SDK / "sdk_api.json", SDK / "sdk_api_closed.json")
    if file.is_file()
    for level, names in json.loads(file.read_text()).items()
    if level != "about"
    for name in names
}


def imported(package: Path) -> set[str]:
    """What the code of a package imports from `frontier`, as `module` or `module:name`."""
    out: set[str] = set()
    for file in package.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                if (node.module or "").split(".")[0] == "frontier":
                    out |= {f"{node.module}:{a.name}" for a in node.names}
            elif isinstance(node, ast.Import):
                out |= {a.name for a in node.names if a.name.split(".")[0] == "frontier"}
    return out


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda p: p.parent.name)
def test_an_extension_states_the_sdk_it_imports(manifest: Path):
    names = imported(manifest.parent)
    stated = tomllib.loads(manifest.read_text(encoding="utf-8")).get("api", {}).get("sdk")
    if not names:
        assert stated is None, "it imports nothing of the SDK"
        return
    unknown = sorted(names - set(SINCE))
    assert not unknown, (
        "list these in frontier/sdk_api.json under a new number, raise SDK_API in "
        "frontier/_version.py to it and `sdk` in this plugin.toml"
    )
    assert stated, 'state `sdk = ">=<number>,<2"` under [api] in plugin.toml'
    needed = max(SINCE[n] for n in names)
    older = [v for v in set(SINCE.values()) if v < needed]
    accepted = SpecifierSet(stated)
    assert accepted.contains(needed) and not any(accepted.contains(v) for v in older)
    assert not accepted.contains("1.0"), "a Frontier without the number is older than these names"
    assert not accepted.contains(f"{needed.major + 1}.0"), "the next major number may break it"
