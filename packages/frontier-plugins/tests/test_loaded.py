# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from frontier_plugins import extension_set, loaded


def install(folder: Path, version: str, package: str = "acme_twice") -> Path:
    """An extension on the module path, the way a wheel or the sent code puts it there."""
    module = folder / package
    module.mkdir(parents=True)
    (module / "__init__.py").write_text(f"raise RuntimeError('imported {version}')\n")
    info = folder / f"{package}-{version}.dist-info"
    info.mkdir()
    name = package.replace("_", "-")
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (info / "entry_points.txt").write_text(f"[frontier.plugins]\n{name} = {package}\n")
    return folder


def ask(paths: list[Path], **env: str) -> list[dict[str, str]]:
    code = (
        "import json; from frontier_plugins import loaded; print(json.dumps(loaded.extensions()))"
    )
    here = Path(loaded.__file__).parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, [*paths, here])), **env},
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return [row for row in json.loads(done.stdout) if row["id"].startswith("acme")]


def test_the_copy_python_finds_first_is_the_one_reported(tmp_path: Path) -> None:
    old, new = install(tmp_path / "old", "0.1.0"), install(tmp_path / "new", "0.2.0")
    for paths, version in (([old, new], "0.1.0"), ([new, old], "0.2.0")):
        (row,) = ask(paths)
        assert row["version"] == version and Path(row["path"]) == paths[0].resolve()
        assert loaded.lines([row])[0].startswith(f"extension acme-twice {version} from ")


def test_an_extension_the_job_may_not_use_is_not_listed(tmp_path: Path) -> None:
    folder = install(tmp_path / "one", "1.0.0")
    empty = extension_set.dump(extension_set.ExtensionSet())
    assert ask([folder], **{extension_set.ENV: empty}) == []


@pytest.mark.parametrize("module", ["acme_not_there", "acme.not.there"])
def test_a_missing_package_is_no_error(module: str) -> None:
    assert loaded._folder(module) is None
