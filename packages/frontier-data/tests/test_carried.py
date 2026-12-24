# SPDX-License-Identifier: Apache-2.0
"""A job carries the extensions of its set, in their versions, and no others."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from frontier_data import carried, remote
from frontier_plugins import extension_set


def build_wheel(folder: Path, name: str, version: str) -> tuple[str, Path]:
    module = name.replace("-", "_")
    info = f"{module}-{version}.dist-info"
    folder.mkdir(parents=True, exist_ok=True)
    wheel = folder / f"{module}-{version}-py3-none-any.whl"
    files = {
        f"{module}/__init__.py": f"VERSION = {version!r}\n",
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/entry_points.txt": f"[frontier.plugins]\n{name} = {module}\n",
    }
    with zipfile.ZipFile(wheel, "w") as z:
        for path, text in files.items():
            z.writestr(path, text)
        z.writestr(f"{info}/RECORD", "".join(f"{f},,\n" for f in [*files, f"{info}/RECORD"]))
    return hashlib.sha256(wheel.read_bytes()).hexdigest(), wheel


def keep(home: Path, name: str, version: str) -> dict:
    """A package in the store of a server, and its row in a job's set."""
    digest, wheel = build_wheel(home / "built", name, version)
    folder = home / "extensions" / digest
    folder.mkdir(parents=True)
    shutil.copyfile(wheel, folder / wheel.name)
    return {"id": name, "dist": name, "version": version, "digest": digest, "file": wheel.name}


def use(monkeypatch, *rows: dict) -> None:
    document = {
        "schema": extension_set.SCHEMA,
        "included": ["frontier-data", "frontier-prep"],
        "extensions": list(rows),
    }
    monkeypatch.setenv(extension_set.ENV, json.dumps(document))


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("FRONTIER_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def test_a_package_comes_from_the_store_or_the_server_and_is_checked(home, tmp_path, monkeypatch):
    row = keep(home, "acme", "1.0")
    use(monkeypatch, row)
    here = carried.wheels(tmp_path / "a", fetch=lambda *_: pytest.fail("it is on this machine"))
    assert here == [(row["digest"], tmp_path / "a" / row["digest"] / row["file"])]

    held = (home / "extensions" / row["digest"] / row["file"]).read_bytes()
    shutil.rmtree(home / "extensions")
    asked = []

    def fetch(digest: str, path: Path) -> None:
        asked.append(digest)
        path.write_bytes(held)

    assert carried.wheels(tmp_path / "b", fetch) and asked == [row["digest"]]
    with pytest.raises(ValueError, match="acme did not arrive intact"):
        carried.wheels(tmp_path / "c", lambda _, path: path.write_bytes(b"something else"))
    assert not list((tmp_path / "c").rglob("*.whl"))


@pytest.mark.parametrize("change", [{"digest": "../../etc"}, {"file": "../x.whl"}, {"file": ""}])
def test_a_package_cannot_name_a_path(home, tmp_path, monkeypatch, change):
    use(monkeypatch, keep(home, "acme", "1.0") | change)
    with pytest.raises(ValueError, match="not named correctly"):
        carried.wheels(tmp_path / "cache")


def test_no_set_and_a_set_without_packages_prepare_nothing(home, tmp_path, monkeypatch):
    monkeypatch.delenv(extension_set.ENV, raising=False)
    assert carried.wheels(tmp_path) is None and carried.prepare(tmp_path) is None
    use(monkeypatch, {"id": "acme", "dist": "acme", "version": "1.0", "digest": None})
    assert carried.wheels(tmp_path) == [] and carried.prepare(tmp_path) is None


@pytest.mark.skipif(not shutil.which("uv"), reason="installing needs uv")
def test_two_jobs_get_folders_with_their_own_version(home, tmp_path, monkeypatch):
    monkeypatch.setenv("UV_OFFLINE", "1")
    rows = {v: keep(home, "acme", v) for v in ("1.0", "2.0")}
    folders = {}
    for version, row in rows.items():
        use(monkeypatch, row)
        done = subprocess.run(
            [sys.executable, "-m", "frontier_data.carried", "prepare", "--root", str(tmp_path)],
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
        folders[version] = done.stdout.strip().splitlines()[-1]
    assert folders["1.0"] != folders["2.0"]
    for version, folder in folders.items():
        out = subprocess.run(
            [sys.executable, "-c", "import acme; print(acme.VERSION)"],
            env=os.environ | {"PYTHONPATH": folder},
            capture_output=True,
            text=True,
        )
        assert out.stdout.strip() == version, out.stderr


def installed(site: Path, name: str, direct: dict) -> None:
    info = site / f"{name}-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(f"[frontier.plugins]\n{name} = {name}\n")
    (info / "direct_url.json").write_text(json.dumps(direct))


def test_a_cloud_job_carries_its_own_set_only(home, tmp_path, monkeypatch):
    """The server's environment holds two extensions from git; the job's set names one of
    them, and a stored package."""
    commit = "0123456789" * 4
    for name in ("mine", "theirs"):
        url = f"https://example.org/acme/{name}"
        installed(
            tmp_path / "site", name, {"url": url, "vcs_info": {"vcs": "git", "commit_id": commit}}
        )
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    row = keep(home, "acme", "2.0")
    use(monkeypatch, row, {"id": "mine", "dist": "mine", "version": "1.0", "digest": None})

    result = tmp_path / "result"
    result.mkdir()
    (result / "summary.json").write_text("{}")
    archive = tmp_path / "result.tar"
    digest = remote.pack(result, archive)
    sent, uploads = [], []

    class Transport:
        def __init__(self, http):
            pass

        def info(self, digest):
            return {"protocol": 1, "digest": digest, "exists": False, "runtime_contract": 2}

        def upload(self, digest, path):
            uploads.append((digest, path.name))

        def submit(self, payload):
            sent.append(payload)
            return "remote-job-1"

        def status(self, job):
            return {"finished": True, "result": {"protocol": 1, "digest": digest, "exit_code": 0}}

        def download(self, digest, path):
            path.write_bytes(archive.read_bytes())

    monkeypatch.setattr(remote, "Dedicated", Transport)
    connection = {"url": "http://127.0.0.1:9", "token": "test-token", "overlay": False}
    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"gpu": connection | {"extras": ["articulated"]}}),
    )
    request = {
        "target": "gpu",
        "output": str(tmp_path / "output"),
        "argv": ["python", "-m", "frontier_data", "--help"],
        "step": "train",
    }
    assert remote.client(request) == 0
    assert sent[0]["extras"] == [
        "articulated",
        f"mine @ git+https://example.org/acme/mine.git@{commit}",
        f"wheel:{row['digest']}:{row['file']}",
    ]
    assert uploads == [(row["digest"], row["file"])]
    assert json.loads(sent[0]["extensions"])["extensions"][0]["version"] == "2.0"


def test_the_sent_code_leaves_out_extensions_outside_the_set(tmp_path, monkeypatch):
    packages = tmp_path / "packages"
    for name, plugin in (
        ("frontier-core-lib", False),
        ("frontier-data", True),
        ("acme-here", True),
        ("acme-stored", True),
        ("acme-other", True),
    ):
        source = packages / name / "src" / name.replace("-", "_")
        source.mkdir(parents=True)
        (source / "__init__.py").write_text("")
        text = f'[project]\nname = "{name}"\nversion = "1.0"\n'
        if plugin:
            text += f'[project.entry-points."frontier.plugins"]\n{name} = "x"\n'
        (packages / name / "pyproject.toml").write_text(text)

    def sent() -> set[str]:
        remote.pack_code(packages, tmp_path / "code.tar")
        with tarfile.open(tmp_path / "code.tar") as tar:
            return {name.split("/")[0] for name in tar.getnames()}

    monkeypatch.delenv(extension_set.ENV, raising=False)
    assert len(sent()) == 5
    use(
        monkeypatch,
        {"id": "acme-here", "dist": "acme-here", "version": "1.0", "digest": None},
        {"id": "acme-stored", "dist": "acme-stored", "version": "2.0", "digest": "0" * 64},
    )
    assert sent() == {"frontier-core-lib", "frontier-data", "acme-here"}
    # an organisation that shares what the server brings also gets what only its source has
    use(
        monkeypatch,
        {"id": "acme-here", "dist": "acme-here", "version": "1.0", "digest": None}
        | {"scope": "server"},
        {"id": "acme-stored", "dist": "acme-stored", "version": "2.0", "digest": "0" * 64},
    )
    assert sent() == {"frontier-core-lib", "frontier-data", "acme-here", "acme-other"}


def test_the_tool_on_the_environment_gets_the_set_of_the_job(tmp_path, monkeypatch):
    (tmp_path / "tool").mkdir()
    (tmp_path / "tool" / "frontier_probe.py").write_text(
        "import os; print('set:', os.environ.get('FRONTIER_EXTENSIONS'))\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / "tool"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "tool"))
    monkeypatch.setenv(extension_set.ENV, "the environment's own")
    monkeypatch.setattr(remote, "REMOTE_TOOLS", frozenset({"frontier_probe"}))
    request = {
        "protocol": 1,
        "inputs": [],
        "argv": ["python", "-m", "frontier_probe"],
        "output": "/original/output",
        "step": "train",
    }
    for document, expected in (("the job's", "set: the job's"), (None, "set: None")):
        root = tmp_path / f"root-{expected[-4:]}".replace(" ", "")
        given = request | ({"extensions": document} if document else {})
        result = remote.execute(given, root)
        remote.unpack(root / result["digest"], root / "out")
        # the tool's own line; the extensions it loads are listed before it
        said = (root / "out" / "remote-tool.log").read_text().splitlines()
        assert said[-1] == expected


def test_an_extension_from_git_wins_over_the_copy_in_the_sent_code(tmp_path, monkeypatch):
    """The checkout holds a newer copy of an extension the server's environment has from a
    repository: the job gets the installed commit and not the copy, which would come first
    on the module path. An extension installed from the checkout itself stays in the code."""
    commit = "0123456789" * 4
    url = "https://example.org/acme/solver"
    direct = {"url": url, "vcs_info": {"vcs": "git", "commit_id": commit}}
    installed(tmp_path / "site", "acme-solver", direct)
    here = tmp_path / "packages" / "acme-here"
    installed(
        tmp_path / "site", "acme-here", {"url": here.as_uri(), "dir_info": {"editable": True}}
    )
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    for name in ("acme-solver", "acme-here"):
        source = tmp_path / "packages" / name / "src" / name.replace("-", "_")
        source.mkdir(parents=True)
        (source / "__init__.py").write_text("NEWER = True\n")
        (source.parents[1] / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "9.0"\n'
            f'[project.entry-points."frontier.plugins"]\n{name} = "x"\n'
        )

    def sent() -> set[str]:
        remote.pack_code(tmp_path / "packages", tmp_path / "code.tar")
        with tarfile.open(tmp_path / "code.tar") as tar:
            return {name.split("/")[0] for name in tar.getnames()}

    rows = [
        {"id": name, "dist": name, "version": "1.0", "digest": None}
        for name in ("acme-solver", "acme-here")
    ]
    use(monkeypatch, *rows)
    assert sent() == {"acme-here"}
    pinned = [e for e in remote.installed_extensions() if e.startswith("acme")]
    assert pinned == [f"acme-solver @ git+{url}.git@{commit}"]


def stating(home: Path, sdk: str) -> dict:
    """A stored package that states the Frontier SDK it needs and brings a task."""
    row = keep(home, "acme", "1.0")
    wheel = home / "extensions" / row["digest"] / row["file"]
    with zipfile.ZipFile(wheel) as z:
        files = {n: z.read(n).decode() for n in z.namelist()}
    files["acme/plugin.toml"] = (
        f'id = "acme"\nkind = "solver"\nversion = "1.0"\n[api]\nsdk = "{sdk}"\n'
    )
    files["acme-1.0.dist-info/entry_points.txt"] += "\n[frontier_train.tasks]\nstudy = acme:run\n"
    with zipfile.ZipFile(wheel, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    wheel.parent.rename(wheel.parent.with_name(digest))
    return row | {"digest": digest}


def ask(root: Path, config: Path) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", "frontier_train", "train", "--config", str(config)]
    return subprocess.run(
        [sys.executable, "-m", "frontier_data.carried", "prepare", "--root", str(root)],
        env=os.environ | {carried.COMMAND_ENV: json.dumps(command), "UV_OFFLINE": "1"},
        capture_output=True,
        text=True,
    )


@pytest.mark.skipif(not shutil.which("uv"), reason="installing needs uv")
def test_a_job_that_asks_for_an_extension_of_a_newer_frontier_ends_at_once(
    home, tmp_path, monkeypatch
):
    use(monkeypatch, stating(home, ">=99"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"task": "study"}))
    done = ask(tmp_path / "a", config)
    assert done.returncode == 1
    last = done.stderr.strip().splitlines()[-1]
    assert last.startswith("acme 1.0: It needs the Frontier SDK >=99, and this environment runs ")
    assert not list(tmp_path.glob("a/extras-*")), "nothing is installed"
    # a run that does not ask for it goes on, and its log says so
    config.write_text(json.dumps({"task": "surface"}))
    done = ask(tmp_path / "b", config)
    assert done.returncode == 0, done.stderr
    assert "Not usable in this job: acme 1.0" in done.stderr


def test_a_cloud_job_is_not_sent_when_its_extension_needs_a_newer_frontier(
    home, tmp_path, monkeypatch
):
    use(monkeypatch, stating(home, ">=99"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"task": "study"}))
    asked, others = carried.unusable(["python", "--config", str(config)], tmp_path / "cache")
    assert len(asked) == 1 and not others
    use(monkeypatch, stating(tmp_path / "home2", ">=1,<99"))
    monkeypatch.setenv("FRONTIER_HOME", str(tmp_path / "home2"))
    assert carried.unusable(["--config", str(config)], tmp_path / "cache") == ([], [])


def test_the_machine_says_which_extension_the_command_cannot_have(tmp_path, monkeypatch):
    site = tmp_path / "site"
    installed(site, "acme", {})
    (site / "acme-1.0.dist-info/entry_points.txt").write_text(
        "[frontier.plugins]\nacme = acme\n[frontier_train.tasks]\nstudy = acme:run\n"
    )
    (site / "acme").mkdir()
    (site / "acme/__init__.py").write_text("")
    (site / "acme/plugin.toml").write_text(
        'id = "acme"\nkind = "solver"\nversion = "1.0"\n[api]\nsdk = ">=99"\n'
    )
    path = f"{site}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    env = {k: v for k, v in os.environ.items() if k != extension_set.ENV} | {"PYTHONPATH": path}
    config = tmp_path / "config.json"
    for task, used in (("study", True), ("surface", False)):
        config.write_text(json.dumps({"task": task}))
        rows = remote.extensions_in_use(env, ["python", "-m", "x", "--config", str(config)])
        row = next(r for r in rows if r["id"] == "acme")
        assert "It needs the Frontier SDK >=99" in row["problem"] and row["asked"] is used
