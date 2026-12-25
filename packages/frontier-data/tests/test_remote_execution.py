# SPDX-License-Identifier: Apache-2.0

import io
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontier_data.remote import digest_file, execute, pack, paths_in, unpack


def test_content_address_changes_with_checkpoint_not_mtime(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    checkpoint = model / "last.pt"
    checkpoint.write_bytes(b"checkpoint one")
    first = pack(model, tmp_path / "one.tar")
    checkpoint.touch()
    assert pack(model, tmp_path / "two.tar") == first
    checkpoint.write_bytes(b"checkpoint two")
    assert pack(model, tmp_path / "three.tar") != first


@pytest.mark.parametrize(
    "name,kind",
    [("../outside", "file"), ("/outside", "file"), ("link", "link"), ("device", "device")],
)
def test_archive_rejects_unsafe_members_before_writing(tmp_path, name, kind):
    archive = tmp_path / "unsafe.tar"
    with tarfile.open(archive, "w") as tar:
        entry = tarfile.TarInfo(name)
        entry.type = {"file": tarfile.REGTYPE, "link": tarfile.SYMTYPE, "device": tarfile.CHRTYPE}[
            kind
        ]
        entry.linkname = "/tmp"
        tar.addfile(entry, io.BytesIO())
    root = tmp_path / "extract"
    with pytest.raises(ValueError, match="Unsafe transfer"):
        unpack(archive, root)
    assert not root.exists()


def test_worker_executes_tool_and_returns_verifiable_archive(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "manifest.json").write_text(json.dumps({"path": str(source)}))
    archive = tmp_path / "source.tar"
    digest = pack(source, archive)
    archive.rename(tmp_path / digest)
    request = {
        "protocol": 1,
        "inputs": [{"path": str(source), "digest": digest, "file": False}],
        "argv": ["python", "-m", "frontier_data", "--help"],
        "output": "/original/output",
        "step": "infer",
    }
    result = execute(request, tmp_path)
    assert result["exit_code"] == 0
    assert digest_file(tmp_path / result["digest"]) == result["digest"]
    unpack(tmp_path / result["digest"], tmp_path / "result")
    assert "Usage" in (tmp_path / "result/remote-tool.log").read_text()
    assert json.loads((source / "manifest.json").read_text())["path"] == str(source)


def test_a_run_whose_extension_needs_a_newer_frontier_ends_before_its_tool(tmp_path, monkeypatch):
    site = tmp_path / "site"
    info = site / "acme-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: acme\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(
        "[frontier.plugins]\nacme = acme\n[frontier_train.tasks]\nstudy = acme:run\n"
    )
    (site / "acme").mkdir()
    (site / "acme/__init__.py").write_text("raise RuntimeError('loaded')\n")
    (site / "acme/plugin.toml").write_text(
        'id = "acme"\nkind = "solver"\nversion = "1.0"\n[api]\nsdk = ">=99"\n'
    )
    monkeypatch.setenv("PYTHONPATH", f"{site}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"task": "study"}))
    archive = tmp_path / "config.tar"
    digest = pack(config, archive)
    archive.rename(tmp_path / digest)
    request = {
        "protocol": 1,
        "inputs": [{"path": str(config), "digest": digest, "file": True}],
        "argv": ["python", "-m", "frontier_train", "train", "--config", str(config)],
        "output": "/original/output",
        "step": "train",
    }
    # a result like any failed tool's, so the relay does not start the job again
    result = execute(request, tmp_path)
    assert result["exit_code"] == 1
    unpack(tmp_path / result["digest"], tmp_path / "result")
    log = (tmp_path / "result/remote-tool.log").read_text().strip().splitlines()
    assert log[-1].startswith("acme 1.0: It needs the Frontier SDK >=99, and this environment runs")
    assert "loaded" not in "".join(log)


def test_input_discovery_includes_nested_json_and_overrides(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    assert paths_in(
        [json.dumps({"model": str(checkpoint)}), "model=" + json.dumps(str(checkpoint))]
    ) == {checkpoint}


def test_no_writes_to_preexisting_extraction_root(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    archive = tmp_path / "empty.tar"
    pack(source, archive)
    with pytest.raises(FileExistsError):
        unpack(archive, source)


def test_client_synchronizes_before_returning_and_cancels_on_signal(tmp_path, monkeypatch):
    import signal

    from frontier_data import remote

    result_dir = tmp_path / "remote-output"
    result_dir.mkdir()
    (result_dir / "predictions.json").write_text('{"pressure": 3.5}')
    archive = tmp_path / "result.tar"
    digest = pack(result_dir, archive)
    cancelled = []
    handlers = {}
    interrupt = False

    class Transport:
        def __init__(self, http):
            pass

        def info(self, digest):
            return {"protocol": 1, "digest": digest, "exists": True, "runtime_contract": 2}

        def submit(self, payload):
            assert payload["output"] == str(tmp_path / "local-output")
            return "remote-job-1"

        def status(self, job):
            if interrupt:
                handlers[signal.SIGTERM](signal.SIGTERM, None)
            return {"finished": True, "result": {"protocol": 1, "digest": digest, "exit_code": 0}}

        def cancel(self, job):
            cancelled.append(job)

        def download(self, digest, path):
            path.write_bytes(archive.read_bytes())

    monkeypatch.setattr(remote, "Dedicated", Transport)
    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps(
            {"gpu": {"url": "http://127.0.0.1:9999", "token": "test-token", "overlay": False}}
        ),
    )
    monkeypatch.setattr(signal, "signal", lambda sig, fn: handlers.setdefault(sig, fn))
    request = {
        "target": "gpu",
        "output": str(tmp_path / "local-output"),
        "argv": ["python", "-m", "frontier_data", "--help"],
        "step": "infer",
    }
    assert remote.client(request) == 0
    assert (tmp_path / "local-output/predictions.json").read_text() == '{"pressure": 3.5}'
    (tmp_path / "local-output/predictions.json").unlink()
    interrupt = True
    handlers.clear()
    with pytest.raises(KeyboardInterrupt, match="cancelled"):
        remote.client(request)
    assert cancelled == ["remote-job-1"]


def test_a_command_no_environment_runs_is_refused_before_it_is_sent(tmp_path, monkeypatch):
    from frontier_data import remote

    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"env_1": {"url": "http://127.0.0.1:9", "token": "t"}}),  # nobody answers
    )
    request = {
        "target": "env_1",
        "step": "study",
        "argv": ["python", "-m", "acme_study.tables", "--out", str(tmp_path / "out")],
        "output": str(tmp_path / "out"),
        "context": [],
    }
    with pytest.raises(ValueError, match="does not run 'acme_study.tables'.*with `task:"):
        remote.client(request)
    assert not (tmp_path / "out").exists()


def test_a_run_without_a_connection_says_why(tmp_path, monkeypatch):
    from frontier_data import remote

    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"env_1": {"refused": "the compute environment env_1 is terminated"}}),
    )
    request = {
        "target": "env_1",
        "step": "train",
        "argv": ["python", "-m", "frontier_train", "train"],
        "output": str(tmp_path / "out"),
        "context": [],
    }
    with pytest.raises(ValueError, match="env_1 is terminated. Start it again"):
        remote.client(request)


def test_client_rides_out_a_proxy_5xx_and_fails_on_a_client_error(tmp_path, monkeypatch):
    import httpx

    from frontier_data import remote

    result_dir = tmp_path / "remote-output"
    result_dir.mkdir()
    (result_dir / "model.pt").write_bytes(b"weights")
    archive = tmp_path / "result.tar"
    digest = pack(result_dir, archive)
    failures = {"status": [502, 502], "download": [503]}

    def fail(kind):
        code = failures[kind].pop(0)
        request = httpx.Request("GET", "http://runtime/x")
        raise httpx.HTTPStatusError("bad", request=request, response=httpx.Response(code))

    class Transport:
        def __init__(self, http):
            pass

        def info(self, digest):
            return {"protocol": 1, "digest": digest, "exists": True, "runtime_contract": 2}

        def submit(self, payload):
            return "remote-job-1"

        def status(self, job):
            if failures["status"]:
                fail("status")
            return {"finished": True, "result": {"protocol": 1, "digest": digest, "exit_code": 0}}

        def cancel(self, job):
            pass

        def download(self, digest, path):
            if failures["download"]:
                fail("download")
            path.write_bytes(archive.read_bytes())

    monkeypatch.setattr(remote, "Dedicated", Transport)
    monkeypatch.setattr(remote, "RECONNECT_SECS", 0.0)
    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"gpu": {"url": "http://127.0.0.1:9999", "token": "t", "overlay": False}}),
    )
    request = {
        "target": "gpu",
        "output": str(tmp_path / "local-output"),
        "argv": ["python", "-m", "frontier_data", "--help"],
        "step": "train",
    }
    assert remote.client(request) == 0
    assert (tmp_path / "local-output/model.pt").read_bytes() == b"weights"
    assert failures == {"status": [], "download": []}

    # a client error is not passing: it ends the run at once
    failures["status"] = [403]
    (tmp_path / "local-output/model.pt").unlink()
    (tmp_path / "local-output/.remote-job.json").unlink(missing_ok=True)
    with pytest.raises(httpx.HTTPStatusError):
        remote.client(request)


def test_transient_errors_are_connection_drops_and_passing_statuses():
    import httpx

    from frontier_data.remote import transient

    request = httpx.Request("GET", "http://runtime/x")

    def status(code):
        return httpx.HTTPStatusError("x", request=request, response=httpx.Response(code))

    assert transient(httpx.ConnectError("refused"))
    assert all(transient(status(c)) for c in (429, 500, 502, 503, 504))
    assert not any(transient(status(c)) for c in (400, 401, 403, 404, 409))
    assert not transient(ValueError("x"))


def test_serverless_cancellation_terminates_tool_process(tmp_path):
    import threading

    cancelled = threading.Event()
    cancelled.set()
    result = execute(
        {
            "protocol": 1,
            "inputs": [],
            "output": "/output",
            "step": "infer",
            "argv": ["python", "-m", "frontier_data", "--help"],
        },
        tmp_path,
        cancelled,
    )
    assert result["exit_code"] != 0


def test_path_mapping_respects_boundaries_and_does_not_remap_replacements():
    from frontier_data.remote import replace

    mapping = {"/local/data": "/remote/data", "/remote": "/elsewhere"}
    assert replace("/local/database/file", mapping) == "/local/database/file"
    assert replace('path="/local/data/file"', mapping) == 'path="/remote/data/file"'
    assert replace(["/local/data", "/remote/x"], mapping) == ["/remote/data", "/elsewhere/x"]


def test_input_discovery_preserves_path_alias_used_in_command(tmp_path):
    data = tmp_path / "actual"
    data.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(data, target_is_directory=True)
    assert paths_in(str(alias)) == {alias}


def test_result_restoration_crosses_filesystems_atomically(tmp_path, monkeypatch):
    import errno
    import os

    from frontier_data.remote import restore_file

    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.write_bytes(b"verified prediction")
    destination.write_bytes(b"old prediction")
    original = os.replace

    def different_filesystem(src, dst):
        if src == source:
            raise OSError(errno.EXDEV, "different filesystem")
        return original(src, dst)

    monkeypatch.setattr(os, "replace", different_filesystem)
    restore_file(source, destination)
    assert destination.read_bytes() == b"verified prediction"
    assert not source.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["destination"]


def test_code_overlay_is_content_addressed_and_leaves_caches_out(tmp_path):
    from frontier_data.remote import code_root, pack_code

    packages = tmp_path / "packages"
    source = packages / "alpha" / "src" / "alpha"
    (source / "__pycache__").mkdir(parents=True)
    (source / "__init__.py").write_text("VALUE = 1\n")
    (source / "__pycache__" / "x.pyc").write_bytes(b"cache")
    (packages / "alpha" / "tests").mkdir()
    (packages / "alpha" / "tests" / "test_x.py").write_text("")
    first = pack_code(packages, tmp_path / "a.tar")
    (source / "__init__.py").touch()  # a new time, the same content
    assert pack_code(packages, tmp_path / "b.tar") == first
    with tarfile.open(tmp_path / "a.tar") as tar:
        # no pyproject.toml: no distribution info
        assert tar.getnames() == ["alpha/src/alpha", "alpha/src/alpha/__init__.py"]
    (source / "__init__.py").write_text("VALUE = 2\n")
    assert pack_code(packages, tmp_path / "c.tar") != first
    # this test runs from a source checkout: the overlay root is its packages folder
    here = code_root()
    assert here is not None
    assert (here / "frontier-data" / "src" / "frontier_data" / "remote.py").is_file()


def test_worker_command_puts_the_sent_code_in_front_of_the_image(tmp_path):
    import subprocess
    import sys

    from frontier_data.remote import pack_code, worker_command

    payload = {"protocol": 1, "step": "s", "argv": ["python", "-m", "frontier_train"]}
    plain = worker_command("/data/transfers", payload, None, [])
    assert plain[:4] == ["python", "-m", "frontier_data.remote", "worker"]

    packages = tmp_path / "packages"
    module = packages / "alpha" / "src" / "frontier_data"
    module.mkdir(parents=True)
    (module / "__init__.py").write_text("")
    (module / "remote.py").write_text("import sys; print('overlay', sys.argv[1:3])\n")
    root = tmp_path / "transfers"
    root.mkdir()
    digest = pack_code(packages, tmp_path / "code.tar")
    (tmp_path / "code.tar").rename(root / digest)
    command = worker_command(str(root), payload, digest, [])
    assert command[:2] == ["bash", "-c"] and "extras" not in command[2]
    # run it with this interpreter in place of the image's
    script = (
        command[2]
        .replace("py=/opt/venv/bin/python;", f"py={sys.executable};", 1)
        .replace('[ -x "$py" ] || py=$(command -v python3 || command -v python)', "true")
    )
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "overlay ['worker', '--root']"
    assert (root / f"code-{digest}" / "alpha" / "src" / "frontier_data" / "remote.py").is_file()
    assert (
        "frontier_data.remote extras"
        in worker_command(str(root), payload, digest, ["physicsnemo"])[2]
    )


def _acme(folder, version, name="frontier-acme"):
    """A tiny extension as source: ``src/<package>`` and its project file."""
    package = name.replace("-", "_")
    module = folder / "src" / package
    module.mkdir(parents=True)
    (module / "__init__.py").write_text(f"VERSION = {version!r}\n")
    (folder / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "{version}"\n'
        f'[project.entry-points."frontier.plugins"]\n{name} = "{package}"\n'
    )
    return folder


def _acme_wheel(tmp_path, version, name="frontier-acme"):
    package = name.replace("-", "_")
    info = f"{package}-{version}.dist-info"
    path = tmp_path / f"{package}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{package}/__init__.py", f"VERSION = {version!r}\n")
        archive.writestr(
            f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        )
        archive.writestr(f"{info}/entry_points.txt", f"[frontier.plugins]\n{name} = {package}\n")
        archive.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n")
    return path


@pytest.mark.parametrize("named_set", [False, True], ids=["no set", "extension set"])
@pytest.mark.parametrize(
    ("name", "installable", "expected"),
    [
        ("frontier-acme", True, "0.2.0+dev1"),  # the project's own version runs
        ("frontier-acme", False, "0.1.0"),  # left out here: the server's copy runs
        ("frontier-hub", True, "0.1.0"),  # the runtime itself always comes from the server
    ],
)
def test_an_uploaded_wheel_wins_over_the_servers_copy(
    tmp_path, monkeypatch, name, installable, expected, named_set
):
    """The worker's real command in a real shell: the same package in the server's code and
    in a wheel of the job, in different versions."""
    from frontier_data import remote
    from frontier_plugins import extension_set

    if named_set and name in remote.RUNTIME_PACKAGES:
        pytest.skip("a runtime package is never in a job's set")
    package = name.replace("-", "_")
    wheel = _acme_wheel(tmp_path, "0.2.0+dev1", name)
    digest = remote.digest_file(wheel)
    extras = [f"wheel:{digest}:{wheel.name}"]
    if named_set:
        # the server names the job's extensions: the sent code already leaves the stored
        # package out, and what runs is the same
        row = extension_set.Extension(name, name, "", digest if installable else None, wheel.name)
        given = extension_set.dump(extension_set.ExtensionSet((row,), remote.RUNTIME_PACKAGES))
        monkeypatch.setenv(extension_set.ENV, given)
    packages = tmp_path / "packages"
    _acme(packages / name, "0.1.0", name)
    # the runtime's own code travels too, so the pod-side commands are the ones under test
    here = remote.code_root()
    assert here is not None
    if not (here / "frontier").is_dir():
        pytest.skip("the SDK's source is not beside this package")
    for own in ("frontier-data", "frontier-plugins", "frontier"):
        shutil.copytree(
            here / own, packages / own, ignore=shutil.ignore_patterns("tests", "__pycache__")
        )
    root = tmp_path / "volume" / "transfers"
    root.mkdir(parents=True)
    code = remote.pack_code(packages, tmp_path / "code.tar")
    (tmp_path / "code.tar").rename(root / code)
    # what install_extras leaves behind; the installer itself is tested above
    extra = root.parent / "extras-test"
    extra.mkdir()
    if installable:
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(extra)
    (extra / ".frontier-extras.json").write_text(
        json.dumps({"extras": extras if installable else [], "installed": []})
    )

    command = remote.worker_command(str(root), {"argv": []}, code, extras)[2]
    install, worker = "frontier_data.remote extras", 'exec "$py"'
    assert install in command and worker in command
    lines = [
        f"extra={extra}" if install in line else line
        for line in command.splitlines()
        if not line.startswith(worker)
    ]
    ask = (
        f"import json, {package} as p; from frontier_plugins import loaded; "
        "print(json.dumps([p.VERSION, loaded.extensions()]))"
    )
    script = "\n".join([*lines, f"exec {sys.executable} -c {shlex.quote(ask)}"]).replace(
        "py=/opt/venv/bin/python;", f"py={sys.executable};", 1
    )
    script = script.replace('[ -x "$py" ] || py=$(command -v python3 || command -v python)', "true")
    done = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ""}
    )
    assert done.returncode == 0, done.stderr
    version, rows = json.loads(done.stdout.strip().splitlines()[-1])
    assert version == expected
    listed = {row["dist"]: row for row in rows}
    if name in listed:  # reported as it runs
        assert listed[name]["version"] == expected
        assert ("extras-test" in listed[name]["path"]) == (expected != "0.1.0")
    said = "this job's own package is used" in done.stderr
    assert said == (expected != "0.1.0" and not named_set)


def test_extensions_from_git_keep_their_place(tmp_path):
    from frontier_data import remote

    source = tmp_path / "frontier-nedo" / "src"
    source.mkdir(parents=True)
    git = "frontier-nedo @ git+https://github.com/DimensionLab/frontier-nedo.git@" + "a" * 40
    extra = tmp_path / "extras-1"
    extra.mkdir()
    (extra / ".frontier-extras.json").write_text(json.dumps({"extras": [git]}))
    assert remote.module_path([str(source)], extra) == ([str(source), str(extra)], [])


def test_a_job_reports_the_extensions_it_ran(tmp_path, monkeypatch):
    from frontier_data import cloud_run, remote

    rows = [{"id": "acme", "dist": "frontier-acme", "version": "0.2.0", "path": "/x"}]
    (tmp_path / remote.EXTENSIONS_FILE).write_text(json.dumps(rows))
    summary = cloud_run._summary(tmp_path, {"target": "env"}, 0, "")
    assert summary["extensions"] == rows
    assert remote._extension_lines(rows) == ["extension acme 0.2.0 from /x\n"]
    monkeypatch.setattr(remote.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="old"))
    assert remote.extensions_in_use({}) == []  # a runtime that cannot say stops nothing


def test_extras_are_named_never_free_text(tmp_path):
    from frontier_data.remote import EXTRAS, install_extras

    assert "physicsnemo" in EXTRAS
    with pytest.raises(ValueError, match="Unknown extra"):
        install_extras(tmp_path / "transfers", ["requests; import os"])


def test_extensions_are_pinned_git_links_and_reach_the_runtime_without_an_overlay(
    tmp_path, monkeypatch
):
    from frontier_data import remote

    nedo = (
        "frontier-nedo @ git+https://github.com/DimensionLab/frontier-nedo.git@"
        + "9ecf1dc5996a43d190683192b5e4bceee23d3d59"
    )
    assert remote._EXTENSION.fullmatch(nedo)
    assert remote._EXTENSION.fullmatch(nedo.replace("frontier-nedo @", "frontier-nedo[x,y] @"))
    for bad in (
        "frontier-nedo @ git+https://github.com/DimensionLab/frontier-nedo.git@main",
        "frontier-nedo @ git+http://github.com/x/y.git@" + "0" * 40,
        "frontier-nedo @ git+https://github.com/x/y.git@" + "0" * 40 + "; rm -rf /",
    ):
        assert not remote._EXTENSION.fullmatch(bad), bad
        with pytest.raises(ValueError, match="Unknown extra"):
            remote.install_extras(tmp_path / "transfers", [bad])
    assert "articulated" in remote.EXTRAS
    # a server installed from wheels sends no code: the extras still run first
    payload = {"protocol": 1, "step": "s", "argv": ["python"]}
    command = remote.worker_command("/data/transfers", payload, None, ["articulated", nedo])
    assert command[:2] == ["bash", "-c"]
    assert "frontier_data.remote extras" in command[2] and "code-" not in command[2]
    # the installer's plan: index packages and git packages are both pinned
    plan = " + idna==3.22\n + six @ git+https://github.com/benjaminp/six.git@65486e43\n"
    assert remote._PLANNED.findall(plan) == [
        "idna==3.22",
        "six @ git+https://github.com/benjaminp/six.git@65486e43",
    ]


def test_installed_extensions_lists_git_installs_pinned_to_their_commit(tmp_path, monkeypatch):
    import json as _json

    from frontier_data import remote

    def dist(name, direct):
        info = tmp_path / f"{name.replace('-', '_')}-0.1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1.0\n")
        (info / "entry_points.txt").write_text(f"[frontier.plugins]\n{name} = x\n")
        if direct is not None:
            (info / "direct_url.json").write_text(_json.dumps(direct))

    commit = "9ecf1dc5996a43d190683192b5e4bceee23d3d59"
    dist(
        "acme-solver",
        {"url": "https://github.com/acme/solver", "vcs_info": {"vcs": "git", "commit_id": commit}},
    )
    dist("acme-editable", {"url": "file:///src/acme", "dir_info": {"editable": True}})
    dist("acme-index", None)
    monkeypatch.syspath_prepend(str(tmp_path))
    found = [e for e in remote.installed_extensions() if e.startswith("acme")]
    assert found == [f"acme-solver @ git+https://github.com/acme/solver.git@{commit}"]


def test_uploaded_extension_wheels_are_listed_and_installed_by_digest(tmp_path, monkeypatch):
    import hashlib
    import json as _json
    import shutil
    import subprocess
    import zipfile

    from frontier_data import remote

    # a minimal wheel of an extension, installed here from that file
    wheels = tmp_path / "uploads"
    wheels.mkdir()
    wheel = wheels / "acme_upload-0.1.0+dev7-py3-none-any.whl"
    info = "acme_upload-0.1.0+dev7.dist-info"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("acme_upload/__init__.py", "VALUE = 7\n")
        z.writestr(
            f"{info}/METADATA", "Metadata-Version: 2.1\nName: acme-upload\nVersion: 0.1.0+dev7\n"
        )
        z.writestr(
            f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        z.writestr(f"{info}/entry_points.txt", "[frontier.plugins]\nacme-upload = acme_upload\n")
        z.writestr(f"{info}/RECORD", "")
    site = tmp_path / "site"
    meta = site / info
    meta.mkdir(parents=True)
    (meta / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: acme-upload\nVersion: 0.1.0+dev7\n"
    )
    (meta / "entry_points.txt").write_text("[frontier.plugins]\nacme-upload = acme_upload\n")
    (meta / "direct_url.json").write_text(_json.dumps({"url": wheel.as_uri(), "archive_info": {}}))
    monkeypatch.syspath_prepend(str(site))
    assert wheel in remote.uploaded_extensions()
    assert not [m for m in remote.missing_wheels() if "acme-upload" in m]
    # gone: the job says so, unless another wheel brings the package
    kept = wheel.rename(tmp_path / "kept.whl")
    assert wheel not in remote.uploaded_extensions()
    (said,) = [m for m in remote.missing_wheels() if "acme-upload" in m]
    assert "acme-upload 0.1.0+dev7 is installed on this server" in said and str(wheel) in said
    other = Path("elsewhere/acme_upload-0.2.0-py3-none-any.whl")
    assert not [m for m in remote.missing_wheels([other]) if "acme-upload" in m]
    kept.rename(wheel)
    # a wheel in a folder this account cannot open is left out instead of failing the run
    wheels.chmod(0)
    try:
        if not os.access(wheel.parent, os.X_OK):
            assert wheel not in remote.uploaded_extensions()
    finally:
        wheels.chmod(0o755)

    # on the environment: the wheel arrived as a transfer named by its digest
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    name = f"wheel:{digest}:{wheel.name}"
    assert remote._WHEEL.fullmatch(name)
    for bad in (f"wheel:{digest}:../x.whl", f"wheel:{digest[:10]}:{wheel.name}", "wheel:x:y.whl"):
        assert not remote._WHEEL.fullmatch(bad)
    transfers = tmp_path / "env" / "transfers"
    transfers.mkdir(parents=True)
    with pytest.raises(ValueError, match="did not arrive intact"):
        remote.install_extras(transfers, [name])
    shutil.copyfile(wheel, transfers / digest)
    if not shutil.which("uv"):
        pytest.skip("installing needs uv")
    target = remote.install_extras(transfers, [name])
    found = subprocess.run(
        [sys.executable, "-c", "import acme_upload; print(acme_upload.VALUE)"],
        env={**os.environ, "PYTHONPATH": str(target)},
        capture_output=True,
        text=True,
    )
    assert found.stdout.strip() == "7", found.stderr


def _extension_wheel(folder: Path, name: str, requires: list[str]) -> Path:
    import zipfile

    module, info = name.replace("-", "_"), f"{name.replace('-', '_')}-0.1.0.dist-info"
    folder.mkdir(parents=True, exist_ok=True)
    wheel = folder / f"{module}-0.1.0-py3-none-any.whl"
    needs = "".join(f"Requires-Dist: {r}\n" for r in requires)
    files = {
        f"{module}/__init__.py": "VALUE = 7\n",
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1.0\n{needs}",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    with zipfile.ZipFile(wheel, "w") as z:
        for path, text in files.items():
            z.writestr(path, text)
        z.writestr(f"{info}/RECORD", "".join(f"{f},,\n" for f in [*files, f"{info}/RECORD"]))
    return wheel


def test_an_extension_the_environment_cannot_install_does_not_stop_the_job(
    tmp_path, monkeypatch, capsys
):
    """A job carries all extensions of its server. One that this image cannot satisfy is left
    out and named; the others, also one that needs another extension, are installed."""
    import hashlib
    import shutil

    from frontier_data import remote

    if not shutil.which("uv"):
        pytest.skip("installing needs uv")
    monkeypatch.setenv("UV_OFFLINE", "1")
    transfers = tmp_path / "env" / "transfers"
    transfers.mkdir(parents=True)

    def carried(name: str, requires: list[str]) -> str:
        wheel = _extension_wheel(tmp_path / "wheels", name, requires)
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        shutil.copyfile(wheel, transfers / digest)
        return f"wheel:{digest}:{wheel.name}"

    child = carried("acme-child", ["acme-parent"])
    parent = carried("acme-parent", [])
    newer = carried("acme-newer", ["packaging>=9999"])
    target = remote.install_extras(transfers, [child, newer, parent])
    assert (target / "acme_child").is_dir()
    assert (target / "acme_parent").is_dir()
    assert not (target / "acme_newer").exists()
    out = capsys.readouterr()
    assert "acme_newer-0.1.0-py3-none-any.whl is left out" in out.err
    assert "9999" in out.err
    assert "left out" not in out.out
    # without the extension that does not fit, the same folder serves the job
    assert remote.install_extras(transfers, [child, parent]) == target


def test_a_failure_that_is_no_conflict_still_stops_the_job(tmp_path, monkeypatch):
    """An unreachable index or git host says nothing about the extension, so no extension is
    dropped for it."""
    import subprocess

    from frontier_data import remote

    failed = subprocess.CompletedProcess([], 1, "", "error: Failed to fetch: connection reset")
    monkeypatch.setattr(remote.shutil, "which", lambda _: "uv")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: failed)
    name = f"acme @ git+https://example.org/acme/acme.git@{'0' * 40}"
    (tmp_path / "transfers").mkdir()
    with pytest.raises(ValueError, match="connection reset"):
        remote.install_extras(tmp_path / "transfers", [name])


def test_results_are_unpacked_beside_the_output_and_leftovers_are_removed(tmp_path):
    """Not in the system's temporary folder, which may be a small one in memory."""
    import subprocess

    from frontier_data.remote import working_folder

    output = tmp_path / "runs" / "abc"
    output.mkdir(parents=True)
    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait()
    leftover = output.parent / f".abc.transfer-{ended.pid}-x"
    in_use = output.parent / f".abc.transfer-{os.getpid()}-x"
    other_run = output.parent / f".abcd.transfer-{ended.pid}-x"
    for folder in (leftover, in_use, other_run):
        folder.mkdir()
        (folder / "result.tar").write_bytes(b"x")
    with working_folder(output) as folder:
        assert Path(folder).parent == output.parent
        assert not Path(folder).is_relative_to(output)
    assert not Path(folder).exists()
    assert not leftover.exists() or os.name != "posix"
    assert in_use.exists() and other_run.exists()


def test_remote_tools_include_the_showcase_pipeline():
    from frontier_data.remote import REMOTE_TOOLS

    assert "frontier_showcase.pipeline" in REMOTE_TOOLS
    assert "frontier_showcase" not in REMOTE_TOOLS


def test_a_tool_extra_is_checked_and_linked_into_bin(tmp_path, monkeypatch):
    import hashlib
    import tarfile

    from frontier_data import remote

    payload = tmp_path / "src" / "tool-1.0" / "tool"
    payload.parent.mkdir(parents=True)
    payload.write_text("#!/bin/sh\necho tool\n")
    archive = tmp_path / "tool-1.0.tar.xz"
    with tarfile.open(archive, "w:xz") as tar:
        tar.add(payload.parent, arcname="tool-1.0")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    tool = {"name": "tool", "url": archive.as_uri(), "sha256": sha, "binary": "tool-1.0/tool"}
    monkeypatch.setitem(remote.EXTRAS, "test-tool", [])
    monkeypatch.setitem(remote.TOOLS, "test-tool", tool)
    target = remote.install_extras(tmp_path / "transfers", ["test-tool"])
    assert (target / "bin" / "tool").resolve().read_text().startswith("#!/bin/sh")
    # a second call reuses the folder
    assert remote.install_extras(tmp_path / "transfers", ["test-tool"]) == target

    bad = {**tool, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="Checksum mismatch"):
        remote.install_tool(tmp_path / "other", bad)
    assert not (tmp_path / "other").exists()


def test_render_extra_pins_blender():
    from frontier_data.remote import EXTRAS, TOOLS, worker_command

    assert "render" in EXTRAS
    blender = TOOLS["render"]
    assert blender["url"].startswith("https://download.blender.org/")
    assert len(blender["sha256"]) == 64
    command = worker_command("/r", {"argv": []}, "abc", ["render"])[2]
    assert 'export PATH="$extra/bin:$PATH"' in command


def test_video_extra_is_a_library_without_a_renderer():
    from frontier_data.remote import EXTRAS, TOOLS

    assert [spec.split(">")[0] for spec in EXTRAS["video"]] == ["imageio-ffmpeg"]
    assert "video" not in TOOLS  # the renderer's folder keeps its key and stays baked


def test_hard_links_of_a_versioned_dataset_travel_as_regular_files(tmp_path):
    import os

    source = tmp_path / "dataset"
    (source / ".frontier" / "v1").mkdir(parents=True)
    (source / "manifest.json").write_text('{"name": "d"}')
    os.link(source / "manifest.json", source / ".frontier" / "v1" / "manifest.json")
    pack(source, tmp_path / "d.tar")
    unpack(tmp_path / "d.tar", tmp_path / "restored")
    assert (
        tmp_path / "restored" / ".frontier" / "v1" / "manifest.json"
    ).read_text() == '{"name": "d"}'


def test_the_remote_log_is_printed_as_it_is_written(capsys):
    from frontier_data.remote import Dedicated

    pages = [
        {
            "lines": [{"text": "epoch 1"}, {"text": "epoch 2 (partial"}],
            "offset": 0,
            "running": True,
        },
        {
            "lines": [
                {"text": "epoch 2", "more": ["  detail"]},
                {"text": '{"protocol": 1, "digest": "x"}'},
            ],
            "offset": 1,
            "running": False,
        },
    ]
    asked = []

    class Http:
        def request(self, method, path, **kwargs):
            asked.append(kwargs["params"]["offset"])
            page = pages.pop(0)

            class Response:
                def raise_for_status(self):
                    pass

                def json(self):
                    return page

            return Response()

    transport = Dedicated(Http())
    transport.stream("job-1")
    transport.stream("job-1")
    # the record still being written is held back; the result line is not output
    assert asked == [0, 1]
    assert capsys.readouterr().out.splitlines() == ["epoch 1", "epoch 2", "  detail"]
    assert transport.streamed


def test_model_file_input_keeps_its_name_and_changes_come_back(tmp_path):
    # The model-file check reads the suffix; a file input used to arrive named "file".
    pytest.importorskip("frontier_train")
    source = tmp_path / "source" / "extras.py"
    source.parent.mkdir()
    source.write_text(
        "import pathlib\n"
        "print('loaded ' + pathlib.Path(__file__).name)\n"
        "pathlib.Path(__file__).with_name('extras.py').write_text('# changed\\n')\n"
    )
    archive = tmp_path / "file.tar"
    digest = pack(source, archive)
    archive.rename(tmp_path / digest)
    request = {
        "protocol": 1,
        "inputs": [{"path": str(source), "digest": digest, "file": True}],
        "argv": ["python", "-m", "frontier_train", "--model-file", str(source), "models"],
        "output": "/original/output",
        "step": "train",
    }
    result = execute(request, tmp_path)
    unpack(tmp_path / result["digest"], tmp_path / "result")
    log = (tmp_path / "result/remote-tool.log").read_text()
    assert result["exit_code"] == 0, log
    assert "loaded extras.py" in log
    changed = tmp_path / "result/.frontier-input-changes/0/file"
    assert changed.read_text() == "# changed\n"


def test_sent_code_announces_its_entry_points(tmp_path):
    import subprocess
    import sys

    from frontier_data.remote import pack_code, unpack

    packages = tmp_path / "packages"
    module = packages / "alpha-plugin" / "src" / "alpha_plugin"
    module.mkdir(parents=True)
    (module / "__init__.py").write_text("class Solver:\n    pass\n")
    (packages / "alpha-plugin" / "pyproject.toml").write_text(
        '[project]\nname = "alpha-plugin"\nversion = "1.2.3"\n\n'
        '[project.entry-points."frontier.solvers"]\nalpha = "alpha_plugin:Solver"\n'
    )
    first = pack_code(packages, tmp_path / "a.tar")
    assert pack_code(packages, tmp_path / "b.tar") == first
    unpack(tmp_path / "a.tar", tmp_path / "code")
    src = tmp_path / "code" / "alpha-plugin" / "src"
    assert (src / "alpha_plugin-1.2.3.dist-info" / "entry_points.txt").is_file()
    # a fresh interpreter with only the sent code on its path finds the entry point
    found = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from importlib.metadata import entry_points, version; "
            "(ep,) = entry_points(group='frontier.solvers', name='alpha'); "
            "print(ep.load().__name__, version('alpha-plugin'))",
            str(src),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert found.stdout.split() == ["Solver", "1.2.3"]


def test_an_extra_baked_into_the_image_is_used_as_it_is(tmp_path, monkeypatch):
    from frontier_data import remote

    monkeypatch.setitem(remote.EXTRAS, "tiny", [])
    baked = tmp_path / "image-extras"
    monkeypatch.setattr(remote, "BAKED_EXTRAS", baked)
    (tmp_path / "build" / "store").mkdir(parents=True)
    (tmp_path / "volume" / "transfers").mkdir(parents=True)
    # the image build runs the installer once: its folder name is the job start's key
    built = remote.install_extras(tmp_path / "build" / "store", ["tiny"])
    assert built.name.startswith("extras-")
    baked.mkdir()
    built.rename(baked / built.name)
    # a job on that image asks for the same extra: nothing is installed on the volume
    found = remote.install_extras(tmp_path / "volume" / "transfers", ["tiny"])
    assert found == baked / built.name
    assert not (tmp_path / "volume" / built.name).exists()
    assert remote.RUNTIME_CONTRACT >= 2


def test_an_image_too_old_for_extensions_is_refused_before_the_job_starts():
    from frontier_data.remote import RUNTIME_CONTRACT, stale_image

    nedo = (
        "frontier-nedo @ git+https://github.com/DimensionLab/frontier-nedo.git@"
        + "9ecf1dc5996a43d190683192b5e4bceee23d3d59"
    )
    why = stale_image(1, False, ["physicsnemo", nedo])
    assert why and "frontier-nedo" in why and "runtime image" in why
    # the server's own code travels with the job: its installer runs instead of the image's
    assert stale_image(1, True, [nedo]) is None
    # named extras are what every image installs
    assert stale_image(1, False, ["physicsnemo"]) is None
    assert stale_image(RUNTIME_CONTRACT, False, [nedo]) is None


def test_snapshots_hold_the_output_with_owner_paths_and_the_two_newest_are_kept(tmp_path, capsys):
    from frontier_data.remote import Snapshots

    output = tmp_path / "work/output"
    output.mkdir(parents=True)
    root = tmp_path / "transfers"
    root.mkdir()
    (output / "last.pt").write_bytes(b"step 1")
    (output / "card.json").write_text(json.dumps({"path": str(output / "last.pt")}))
    (output / "remote-tool.log").write_text("log")
    snapshots = Snapshots(output, root, {str(output): "/owner/output"})
    first = snapshots.take()
    assert first is not None
    unpack(root / first, tmp_path / "first")
    assert sorted(p.name for p in (tmp_path / "first").iterdir()) == ["card.json", "last.pt"]
    assert json.loads((tmp_path / "first/card.json").read_text()) == {
        "path": "/owner/output/last.pt"
    }
    assert snapshots.take(force=False) is None  # nothing changed
    digests: list[str | None] = [first]
    for step in (2, 3):
        (output / "last.pt").write_bytes(f"step {step}".encode())
        digests.append(snapshots.take())
    assert not (root / digests[0]).exists()
    assert (root / digests[1]).exists() and (root / digests[2]).exists()
    announced = [
        json.loads(line)["snapshot"]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith('{"protocol"')
    ]
    assert announced == digests
    snapshots.close()  # the job's result replaces them
    assert not any(p.name in digests for p in root.iterdir())


def test_a_checkpoint_event_asks_for_a_snapshot(tmp_path, monkeypatch):
    from frontier_data import remote

    monkeypatch.setattr(remote, "SNAPSHOT_MIN_SECS", 0.0)
    output = tmp_path / "output"
    output.mkdir()
    (output / "last.pt").write_bytes(b"weights")
    snapshots = remote.Snapshots(output, tmp_path, {})
    snapshots.after("epoch 1 done\n")
    assert not snapshots.wanted.is_set()
    snapshots.after('frontier-event: {"type":"step.checkpoint","data":{"name":"last.pt"}}\n')
    for _ in range(200):
        if snapshots.kept:
            break
        import time

        time.sleep(0.01)
    assert len(snapshots.kept) == 1
    snapshots.close()


def _dying_remote(tmp_path, polls_before_loss, loss):
    """A remote runtime whose job writes ``last.pt`` twice, announcing a snapshot after
    each, and is then lost (``loss`` is raised by every later status call)."""
    from frontier_data.remote import pack

    archives = {}
    for step in (1, 2):
        source = tmp_path / f"remote-snapshot-{step}"
        source.mkdir()
        (source / "last.pt").write_bytes(f"weights after step {step}".encode())
        (source / "metrics.jsonl").write_text(f'{{"step": {step}}}\n')
        archive = tmp_path / f"snapshot-{step}.tar"
        archives[pack(source, archive)] = archive
    digests = list(archives)
    seen = {"polls": 0, "submitted": 0}

    class Transport:
        def __init__(self, http):
            self.snapshot = ""

        def info(self, digest):
            return {"protocol": 1, "digest": digest, "exists": True, "runtime_contract": 2}

        def submit(self, payload):
            seen["submitted"] += 1
            return "remote-job-1"

        def status(self, job):
            seen["polls"] += 1
            if seen["polls"] > polls_before_loss:
                raise loss()
            return {"finished": False, "state": "running"}

        def stream(self, job):
            self.snapshot = digests[min(seen["polls"], len(digests)) - 1]

        def cancel(self, job):
            pass

        def download(self, digest, path):
            path.write_bytes(archives[digest].read_bytes())

    return Transport, seen


def test_a_lost_remote_job_leaves_the_files_of_its_last_snapshot(tmp_path, monkeypatch):
    import httpx

    from frontier_data import remote

    def gone():
        request = httpx.Request("GET", "http://runtime/api/v1/jobs/remote-job-1")
        return httpx.HTTPStatusError("gone", request=request, response=httpx.Response(404))

    fake, seen = _dying_remote(tmp_path, 2, gone)
    monkeypatch.setattr(remote, "Dedicated", fake)
    monkeypatch.setattr(remote.time, "sleep", lambda _s: None)
    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"gpu": {"url": "http://127.0.0.1:9999", "token": "t", "overlay": False}}),
    )
    output = tmp_path / "local-output"
    request = {
        "target": "gpu",
        "output": str(output),
        "argv": ["python", "-m", "frontier_train", "learned_solver"],
        "step": "train",
    }
    with pytest.raises(httpx.HTTPStatusError):
        remote.client(request)
    assert (output / "last.pt").read_bytes() == b"weights after step 2"
    assert (output / "metrics.jsonl").read_text() == '{"step": 2}\n'


def test_a_restarted_relay_follows_its_job_despite_the_snapshot_files(tmp_path, monkeypatch):
    from frontier_data import remote

    fake, seen = _dying_remote(tmp_path, 1, lambda: RuntimeError("relay stopped"))
    monkeypatch.setattr(remote, "Dedicated", fake)
    monkeypatch.setattr(remote.time, "sleep", lambda _s: None)
    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"gpu": {"url": "http://127.0.0.1:9999", "token": "t", "overlay": False}}),
    )
    output = tmp_path / "local-output"
    request = {
        "target": "gpu",
        "output": str(output),
        "argv": ["python", "-m", "frontier_train", "learned_solver"],
        "step": "train",
    }
    with pytest.raises(RuntimeError, match="relay stopped"):
        remote.client(request)
    assert (output / "last.pt").exists()
    seen["polls"] = 0
    with pytest.raises(RuntimeError, match="relay stopped"):
        remote.client(request)
    # the snapshot files are not staged as inputs: the same job is followed, not resubmitted
    assert seen["submitted"] == 1


def _stoppable_remote(tmp_path, result_comes: bool):
    """A remote runtime whose job announces a snapshot of ``last.pt``, is stopped by a
    signal while it runs, and then (``result_comes``) packs its output as its result."""
    import signal

    from frontier_data.remote import pack

    def archive_of(name, files):
        source = tmp_path / name
        source.mkdir()
        for path, text in files.items():
            (source / path).write_text(text)
        archive = tmp_path / f"{name}.tar"
        return pack(source, archive), archive

    snapshot, snapshot_tar = archive_of("snapshot", {"last.pt": "weights at epoch 3"})
    result, result_tar = archive_of(
        "result", {"last.pt": "weights at epoch 4", "metrics.jsonl": '{"epoch": 4}\n'}
    )
    archives = {snapshot: snapshot_tar, result: result_tar}
    seen = {"polls": 0, "cancelled": [], "handlers": {}}

    class Transport:
        def __init__(self, http):
            self.snapshot = ""

        def info(self, digest):
            return {"protocol": 1, "digest": digest, "exists": True, "runtime_contract": 2}

        def submit(self, payload):
            return "remote-job-1"

        def status(self, job):
            seen["polls"] += 1
            if not seen["cancelled"]:
                if seen["polls"] == 2:  # `frontier runs stop` reaches the relay
                    seen["handlers"][signal.SIGTERM](signal.SIGTERM, None)
                return {"finished": False, "state": "running"}
            if result_comes and seen["polls"] >= 4:
                return {
                    "finished": True,
                    "result": {"protocol": 1, "digest": result, "exit_code": -15},
                }
            raise RuntimeError("Remote job remote-job-1 ended without results: cancelled")

        def stream(self, job):
            self.snapshot = snapshot

        def exited(self, job):
            return not result_comes and seen["polls"] >= 4

        def cancel(self, job):
            seen["cancelled"].append(job)

        def download(self, digest, path):
            path.write_bytes(archives[digest].read_bytes())

    return Transport, seen


@pytest.mark.parametrize("result_comes", [True, False])
def test_a_stopped_job_brings_back_what_it_wrote(tmp_path, monkeypatch, result_comes):
    import signal

    from frontier_data import remote

    fake, seen = _stoppable_remote(tmp_path, result_comes)
    monkeypatch.setattr(remote, "Dedicated", fake)
    monkeypatch.setattr(remote.time, "sleep", lambda _s: None)
    monkeypatch.setattr(signal, "signal", lambda sig, fn: seen["handlers"].setdefault(sig, fn))
    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"gpu": {"url": "http://127.0.0.1:9999", "token": "t", "overlay": False}}),
    )
    output = tmp_path / "local-output"
    request = {
        "target": "gpu",
        "output": str(output),
        "argv": ["python", "-m", "frontier_train", "learned_solver"],
        "step": "train",
    }
    with pytest.raises(remote.Stopped):
        remote.client(request)
    assert seen["cancelled"] == ["remote-job-1"]
    if result_comes:
        # the job's runtime stopped the tool and packed the output: the newest files come back
        assert (output / "last.pt").read_text() == "weights at epoch 4"
        assert (output / "metrics.jsonl").exists()
    else:
        # a runtime that returns nothing leaves the newest snapshot
        assert (output / "last.pt").read_text() == "weights at epoch 3"
    assert not (output / ".remote-job.json").exists()


def test_a_cancelled_remote_worker_still_returns_its_output(tmp_path, monkeypatch, capsys):
    import signal

    from frontier_data import remote

    handlers = {}
    events = []

    def execute(request, root, cancel_event=None):
        assert cancel_event is not None
        handlers[signal.SIGTERM](signal.SIGTERM, None)  # the job is cancelled on the pod
        events.append(cancel_event.is_set())
        return {"protocol": 1, "digest": "0" * 64, "exit_code": -15}

    monkeypatch.setattr(remote, "execute", execute)
    monkeypatch.setattr(signal, "signal", lambda sig, fn: handlers.setdefault(sig, fn))
    monkeypatch.setattr(sys, "argv", ["remote", "worker", "--root", str(tmp_path), "--json", "{}"])
    with pytest.raises(SystemExit):
        remote.main()
    assert events == [True]
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["digest"] == "0" * 64


def test_snapshots_and_results_are_readable_by_a_server_of_another_user(tmp_path):
    """frontier-standalone runs the server as `frontier` and jobs as root: a snapshot the
    job stored private to itself could not be served, and every download of it failed."""
    import stat

    from frontier_data import remote

    previous = os.umask(0o077)
    try:
        output = tmp_path / "output"
        output.mkdir()
        (output / "last.pt").write_bytes(b"weights")
        snapshots = remote.Snapshots(output, tmp_path, {})
        digest = snapshots.take()
        assert digest is not None
        assert stat.S_IMODE((tmp_path / digest).stat().st_mode) & 0o044 == 0o044
        snapshots.close()
        result = execute(
            {
                "protocol": 1,
                "inputs": [],
                "output": "/output",
                "step": "infer",
                "argv": ["python", "-m", "frontier_data", "--help"],
            },
            tmp_path,
        )
        assert stat.S_IMODE((tmp_path / result["digest"]).stat().st_mode) & 0o044 == 0o044
    finally:
        os.umask(previous)


def test_a_snapshot_that_cannot_be_downloaded_is_reported_once(tmp_path, monkeypatch, capsys):
    import httpx

    from frontier_data import remote

    fake, seen = _dying_remote(tmp_path, 5, lambda: RuntimeError("relay stopped"))

    class Unreadable(fake):
        def download(self, digest, path):
            request = httpx.Request("GET", f"http://runtime/api/v1/compute/transfers/{digest}")
            raise httpx.HTTPStatusError(
                "denied", request=request, response=httpx.Response(500, request=request)
            )

    monkeypatch.setattr(remote, "Dedicated", Unreadable)
    monkeypatch.setattr(remote.time, "sleep", lambda _s: None)
    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"gpu": {"url": "http://127.0.0.1:9999", "token": "t", "overlay": False}}),
    )
    request = {
        "target": "gpu",
        "output": str(tmp_path / "local-output"),
        "argv": ["python", "-m", "frontier_train", "learned_solver"],
        "step": "train",
    }
    with pytest.raises(RuntimeError, match="relay stopped"):
        remote.client(request)
    out = capsys.readouterr().out
    # two snapshots were announced: each failure is said once, then the final attempt
    assert out.count("A snapshot could not be downloaded yet") == 2
    assert "The last snapshot could not be kept" in out


def test_a_lost_job_leaves_the_environments_diagnostics_in_its_output(tmp_path, monkeypatch):
    import httpx

    from frontier_data import remote

    def gone():
        request = httpx.Request("GET", "http://runtime/api/v1/jobs/remote-job-1")
        return httpx.HTTPStatusError("gone", request=request, response=httpx.Response(404))

    fake, _ = _dying_remote(tmp_path, 2, gone)
    submitted = []

    class Restarted(fake):
        """The environment's server answers, but no longer knows the job: it restarted."""

        def __init__(self, http):
            super().__init__(http)
            self.http = self

        def call(self, method, path, **kwargs):
            if method == "POST":
                submitted.append(kwargs["json"]["command"])
                return {"id": "probe-1"}
            if path == "/server":
                return {"started_at": "2026-12-22T21:50:00Z"}
            if path == "/jobs/remote-job-1":
                raise gone()
            if path == "/jobs":
                return []
            return {"state": "succeeded"}

        def get(self, path):
            assert path == "/api/v1/jobs/probe-1/log"
            line = json.dumps({"container_started_s_ago": 240, "memory_events": "oom_kill 1"})
            request = httpx.Request("GET", "http://runtime" + path)
            return httpx.Response(200, text=f"frontier-diagnostics: {line}\n", request=request)

    monkeypatch.setattr(remote, "Dedicated", Restarted)
    monkeypatch.setattr(remote.time, "sleep", lambda _s: None)
    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"gpu": {"url": "http://127.0.0.1:9999", "token": "t", "overlay": False}}),
    )
    output = tmp_path / "local-output"
    request = {
        "target": "gpu",
        "output": str(output),
        "argv": ["python", "-m", "frontier_train", "learned_solver"],
        "step": "train",
    }
    with pytest.raises(httpx.HTTPStatusError):
        remote.client(request)
    found = json.loads((output / remote.DIAGNOSTICS_FILE).read_text())
    assert found["server"] == {"started_at": "2026-12-22T21:50:00Z"}
    assert "404" in found["job"]["error"] or "gone" in found["job"]["error"]
    assert found["container"] == {"container_started_s_ago": 240, "memory_events": "oom_kill 1"}
    assert "gone" in found["reason"]
    # the probe uses the image's interpreter, not the sent code a restart may have lost
    assert submitted[0][:2] == ["bash", "-c"] and "frontier-diagnostics" in submitted[0][-1]
    # the snapshot is kept as before
    assert (output / "last.pt").read_bytes() == b"weights after step 2"


def test_an_environment_that_is_gone_still_leaves_what_could_be_learned(tmp_path):
    import httpx

    from frontier_data import remote

    class Gone:
        def call(self, method, path, **kwargs):
            request = httpx.Request(method, "http://runtime" + path)
            raise httpx.ConnectError("no route", request=request)

    remote.record_diagnostics(Gone(), "remote-job-1", tmp_path, "lost")
    found = json.loads((tmp_path / remote.DIAGNOSTICS_FILE).read_text())
    assert "ConnectError" in found["server"]["error"]
    assert "container" not in found  # no probe without a server


def _restarting_remote(tmp_path, down_polls: int, back: bool = True):
    """A dedicated runtime whose server stops answering anything after the first poll (the
    pod's proxy answers 404 for every path) for ``down_polls`` polls, then answers again
    with the exit its supervisor recorded, and the job finishes."""
    import httpx

    from frontier_data.remote import pack

    result_dir = tmp_path / "remote-result"
    result_dir.mkdir()
    (result_dir / "last.pt").write_bytes(b"final weights")
    archive = tmp_path / "result.tar"
    digest = pack(result_dir, archive)
    seen = {"polls": 0, "server_asks": 0}
    import time as clock

    exit_event = {
        "at": clock.strftime("%Y-%m-%dT%H:%M:%SZ", clock.gmtime()),
        "process": "server",
        "status": 137,
        "signal": 9,
        "uptime_s": 13000,
        "memory": {"events": {"oom": 1, "oom_kill": 1}},
    }

    old_event = {**exit_event, "at": "2026-12-01T00:00:00Z", "status": 1, "signal": None}

    def proxy_404(path):
        request = httpx.Request("GET", "https://pod.example/api/v1" + path)
        return httpx.HTTPStatusError("404", request=request, response=httpx.Response(404))

    class Transport:
        def __init__(self, http):
            self.snapshot = ""
            self.http = self

        def down(self):
            return 1 < seen["polls"] <= 1 + down_polls or (not back and seen["polls"] > 1)

        def info(self, digest_):
            return {"protocol": 1, "digest": digest_, "exists": True, "runtime_contract": 2}

        def submit(self, payload):
            return "remote-job-1"

        def call(self, method, path, **kwargs):
            if path == "/server":
                seen["server_asks"] += 1
                if self.down():
                    raise proxy_404(path)
                # an exit from a day before does not belong to this outage
                return {"boot_id": "b2", "supervisor": [old_event, exit_event]}
            if method == "POST":
                return {"id": "probe-1"}
            raise proxy_404(path)

        def get(self, path):
            raise proxy_404(path)

        def status(self, job):
            seen["polls"] += 1
            if self.down():
                raise proxy_404(f"/jobs/{job}")
            if seen["polls"] < 3 + down_polls:
                return {"finished": False, "state": "running"}
            return {
                "finished": True,
                "result": {"protocol": 1, "digest": digest, "exit_code": 0},
            }

        def cancel(self, job):
            pass

        def download(self, digest_, path):
            path.write_bytes(archive.read_bytes())

    return Transport, seen


def _relay_request(tmp_path, monkeypatch, fake):
    from frontier_data import remote

    monkeypatch.setattr(remote, "Dedicated", fake)
    monkeypatch.setattr(remote.time, "sleep", lambda _s: None)
    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"gpu": {"url": "http://127.0.0.1:9999", "token": "t", "overlay": False}}),
    )
    return {
        "target": "gpu",
        "output": str(tmp_path / "local-output"),
        "argv": ["python", "-m", "frontier_train", "learned_solver"],
        "step": "train",
    }


def test_a_job_outlives_its_server_being_down_and_the_exit_is_kept(tmp_path, monkeypatch, capsys):
    from frontier_data import remote

    fake, seen = _restarting_remote(tmp_path, down_polls=5)
    request = _relay_request(tmp_path, monkeypatch, fake)
    assert remote.client(request) == 0
    output = Path(request["output"])
    assert (output / "last.pt").read_bytes() == b"final weights"
    out = capsys.readouterr().out
    assert "The environment's server answered again after" in out
    assert "the server exited with status 137 (signal 9) after 13000 s" in out
    assert "out-of-memory kills in the container: 1" in out
    assert "status 1 " not in out
    [outage] = json.loads((output / remote.EVENTS_FILE).read_text())["outages"]
    assert outage["server"]["supervisor"][-1]["signal"] == 9
    # a lost-job diagnosis was not needed: the job was never lost
    assert not (output / remote.DIAGNOSTICS_FILE).exists()


def test_a_server_that_does_not_come_back_loses_the_job_after_the_outage_limit(
    tmp_path, monkeypatch
):
    import httpx

    from frontier_data import remote

    clock = {"now": 0.0}
    monkeypatch.setattr(remote.time, "monotonic", lambda: clock["now"])

    fake, seen = _restarting_remote(tmp_path, down_polls=0, back=False)
    request = _relay_request(tmp_path, monkeypatch, fake)

    def sleep(seconds):
        clock["now"] += 60

    monkeypatch.setattr(remote.time, "sleep", sleep)
    with pytest.raises(httpx.HTTPStatusError):
        remote.client(request)
    # it waited out the limit, polling, and no longer
    assert remote.OUTAGE_SECS / 60 <= seen["polls"] <= remote.OUTAGE_SECS / 60 + 3
    assert (Path(request["output"]) / remote.DIAGNOSTICS_FILE).exists()


def test_a_single_stray_404_for_the_job_does_not_lose_it(tmp_path, monkeypatch):
    """The pod's proxy once answered 404 for the job while the server behind it answered
    the next request: one such answer is not a lost job."""
    import httpx

    from frontier_data import remote

    fake, seen = _restarting_remote(tmp_path, down_polls=0)

    class Flaky(fake):
        def status(self, job):
            if seen["polls"] == 1:
                seen["polls"] += 1
                request = httpx.Request("GET", "https://pod.example/api/v1/x")
                raise httpx.HTTPStatusError("404", request=request, response=httpx.Response(404))
            return super().status(job)

    request = _relay_request(tmp_path, monkeypatch, Flaky)
    assert remote.client(request) == 0
    assert (Path(request["output"]) / "last.pt").read_bytes() == b"final weights"


def _losing_remote(tmp_path, losses: int, state: str = "failed"):
    """An environment that loses the job ``losses`` times after a snapshot, then finishes it."""
    from frontier_data import remote

    def packed(name: str, text: str) -> tuple[str, Path]:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "last.pt").write_text(text)
        archive = tmp_path / f"{name}.tar"
        return remote.pack(folder, archive), archive

    snapshot, result = packed("snapshot", "step 100"), packed("result", "step 200")
    held = {snapshot[0]: snapshot[1], result[0]: result[1]}
    seen: dict = {"submitted": [], "uploaded": {}}

    class Transport:
        def __init__(self, _http):
            self.step, self.snapshot, self.log_offset, self.metrics = "", "", 0, None

        def call(self, method, path, **_kwargs):
            return {"id": "probe", "state": "succeeded"} if "jobs" in path else {"supervisor": []}

        def info(self, digest):
            return {"exists": digest in seen["uploaded"], "protocol": 1, "runtime_contract": 9}

        def upload(self, digest, path):
            seen["uploaded"][digest] = path.read_bytes()

        def submit(self, payload):
            seen["submitted"].append(payload)
            return f"job-{len(seen['submitted'])}"

        def status(self, job):
            self.snapshot = snapshot[0]
            if len(seen["submitted"]) <= losses:
                raise remote.NoResultError(job, state, "worker lost: no heartbeat", "tick 100")
            digest = result[0]
            return {"finished": True, "result": {"protocol": 1, "digest": digest, "exit_code": 0}}

        def cancel(self, job):
            pass

        def download(self, digest, path):
            path.write_bytes(held[digest].read_bytes())

    return Transport, seen


def test_a_job_its_environment_lost_starts_again_from_the_last_checkpoint(
    tmp_path, monkeypatch, capsys
):
    from frontier_data import remote

    fake, seen = _losing_remote(tmp_path, losses=2)
    request = _relay_request(tmp_path, monkeypatch, fake)
    assert remote.client(request) == 0
    output = Path(request["output"])
    assert (output / "last.pt").read_text() == "step 200"
    first, second, third = seen["submitted"]
    assert not any(i["path"] == request["output"] for i in first["inputs"])
    for again in (second, third):
        # the output kept here is what the new attempt starts from
        [staged] = [i for i in again["inputs"] if i["path"] == request["output"]]
        with tarfile.open(fileobj=io.BytesIO(seen["uploaded"][staged["digest"]])) as tar:
            assert any(name.endswith("last.pt") for name in tar.getnames())
        assert again["argv"] == first["argv"]
    out = capsys.readouterr().out
    assert "The environment lost the job (worker lost: no heartbeat)" in out
    assert "from the last checkpoint as remote job job-3, attempt 3 of 4" in out
    # why it was lost stays with the run
    assert "worker lost" in json.loads((output / remote.DIAGNOSTICS_FILE).read_text())["reason"]


@pytest.mark.parametrize(("state", "submitted"), [("failed", 4), ("cancelled", 1)])
def test_a_job_that_is_lost_again_and_again_or_cancelled_ends(
    tmp_path, monkeypatch, state, submitted
):
    from frontier_data import remote

    fake, seen = _losing_remote(tmp_path, 99, state)
    request = _relay_request(tmp_path, monkeypatch, fake)
    with pytest.raises(remote.NoResultError, match="ended without results"):
        remote.client(request)
    assert len(seen["submitted"]) == submitted
    assert (Path(request["output"]) / "last.pt").read_text() == "step 100"


def test_the_record_of_an_outage_is_asked_for_until_the_server_answers(
    tmp_path, monkeypatch, capsys
):
    from frontier_data import remote

    monkeypatch.setattr(remote.time, "sleep", lambda _s: None)
    answers = [OSError("404"), OSError("404"), {"supervisor": [], "free_disk_bytes": 1.5e9}]

    class Transport:
        def call(self, *_args):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    remote.note_outage(Transport(), tmp_path, 340)
    assert not answers
    assert "1.5 GB of its disk are free" in capsys.readouterr().out
    [outage] = json.loads((tmp_path / remote.EVENTS_FILE).read_text())["outages"]
    assert outage["server"]["free_disk_bytes"] == 1.5e9
    note = {"process": "postgres", "note": "started again after it had stopped"}
    assert remote.describe_exit(note) == "the postgres started again after it had stopped"


@pytest.mark.skipif(os.name != "posix", reason="process groups")
def test_leftovers_of_killed_runners_and_old_transfers_are_removed(tmp_path):
    from frontier_data import remote

    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait()
    tool = subprocess.Popen(["sleep", "60"], start_new_session=True)
    dead, alive = tmp_path / f"execute-{ended.pid}-a", tmp_path / f"execute-{os.getpid()}-b"
    for folder in (dead, alive):
        folder.mkdir()
    (dead / "tool.pid").write_text(str(tool.pid))
    names = {name: tmp_path / (name * 64) for name in "abc"}
    for path in names.values():
        path.write_bytes(b"x")
    for name in "ab":
        os.utime(names[name], (1, 1))
    remote.tidy(tmp_path, {"a" * 64}, low=0)
    assert tool.wait(timeout=10) == -signal.SIGKILL
    assert not dead.exists() and alive.exists()
    assert all(path.exists() for path in names.values()), "enough space: nothing is evicted"
    remote.tidy(tmp_path, {"a" * 64}, low=1 << 62)
    # what this job uses and what is recent stay
    assert names["a"].exists() and names["c"].exists() and not names["b"].exists()


def _install_native(site: Path, tag: str, *, direct: dict | None = None) -> Path:
    """A `frontier-native` as an installer leaves it, without its wheel file."""
    import base64
    import hashlib

    info = "frontier_native-9.9.9.dist-info"
    files = {
        "frontier_native/__init__.py": b"BUILD = 'server'\n",
        "frontier_native/frontier_native.abi3.so": b"\x7fELF not really",
        f"{info}/METADATA": b"Metadata-Version: 2.1\nName: frontier-native\nVersion: 9.9.9\n",
        f"{info}/WHEEL": f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {tag}\n".encode(),
    }
    rows = []
    for name, data in files.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_bytes(data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rows.append(f"{name},sha256={digest},{len(data)}")
    rows += [f"{info}/INSTALLER,,", f"{info}/RECORD,,"]
    (site / info / "INSTALLER").write_text("uv")
    (site / info / "RECORD").write_text("\n".join(rows) + "\n")
    if direct is not None:
        (site / info / "direct_url.json").write_text(json.dumps(direct))
    return site / info


@pytest.fixture
def native_site(tmp_path, monkeypatch):
    """A folder in front of the module path, so that its `frontier-native` is the one found."""
    site = tmp_path / "native-site"
    site.mkdir()
    monkeypatch.syspath_prepend(str(site))
    _send_kernels(monkeypatch, "true")
    return site


def _send_kernels(monkeypatch, value: str | None) -> None:
    """A server whose only setting is this variable, whatever this machine has set."""
    from frontier import config

    loaded = config.load(env={} if value is None else {"FRONTIER_COMPUTE__SEND_KERNELS": value})
    monkeypatch.setattr(config, "get_config", lambda: loaded)


def test_no_native_kernels_leave_the_server_unless_it_is_set_so(native_site, tmp_path, monkeypatch):
    """Off by default, whatever is installed: also with the wheel file still there."""
    from importlib import metadata

    from frontier_data import remote

    wheel = tmp_path / "frontier_native-9.9.9-cp311-abi3-manylinux_2_34_x86_64.whl"
    wheel.write_bytes(b"the original")
    _install_native(native_site, "cp311-abi3-manylinux_2_34_x86_64", direct={"url": wheel.as_uri()})
    assert remote.native_wheel(tmp_path / "on")[0] == wheel

    def unread(name: str) -> None:
        raise AssertionError("the package was looked at although the setting is off")

    monkeypatch.setattr(metadata, "distribution", unread)
    for value in (None, "false"):
        _send_kernels(monkeypatch, value)
        sent, said = remote.native_wheel(tmp_path / "off")
        assert sent is None and not (tmp_path / "off").exists()
        assert "is not sent with this job: the setting compute.send_kernels is off" in said


def test_the_servers_native_kernels_travel_as_the_wheel_they_were(native_site, tmp_path):
    import hashlib
    import zipfile

    from frontier_data import remote

    _install_native(native_site, "cp311-abi3-manylinux_2_34_x86_64")
    wheel, said = remote.native_wheel(tmp_path / "a")
    assert wheel is not None and wheel.name == (
        "frontier_native-9.9.9-cp311-abi3-manylinux_2_34_x86_64.whl"
    )
    assert "Sending frontier-native 9.9.9" in said
    assert remote._WHEEL.fullmatch(f"wheel:{'0' * 64}:{wheel.name}")
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        assert not [n for n in names if n.endswith(("INSTALLER", "direct_url.json"))]
        record = z.read("frontier_native-9.9.9.dist-info/RECORD").decode()
        assert all(f"{n}," in record for n in names)
    # the same installation gives the same digest: it is uploaded once
    again, _ = remote.native_wheel(tmp_path / "b")
    assert again is not None and again.read_bytes() == wheel.read_bytes()
    # the original file is taken when it is still there
    original = tmp_path / "kept" / wheel.name
    original.parent.mkdir()
    original.write_bytes(b"the original")
    _install_native(
        native_site, "cp311-abi3-manylinux_2_34_x86_64", direct={"url": original.as_uri()}
    )
    assert remote.native_wheel(tmp_path / "c")[0] == original
    assert hashlib.sha256(original.read_bytes()).hexdigest() == remote.digest_file(original)


def test_a_job_says_why_it_sends_no_native_kernels(native_site, tmp_path, monkeypatch):
    from importlib import metadata

    from frontier_data import remote

    _install_native(native_site, "cp311-abi3-macosx_11_0_arm64")
    wheel, said = remote.native_wheel(tmp_path)
    assert wheel is None and "is not sent" in said and "macosx_11_0_arm64" in said
    assert "slower paths" in said
    # a file changed since the installation is not passed on
    _install_native(native_site, "cp311-abi3-manylinux_2_34_x86_64")
    (native_site / "frontier_native" / "frontier_native.abi3.so").write_bytes(b"other")
    wheel, said = remote.native_wheel(tmp_path)
    assert wheel is None and "was changed after the installation" in said
    editable = {"url": "file:///src/crates/frontier-py", "dir_info": {"editable": True}}
    _install_native(native_site, "cp311-abi3-manylinux_2_34_x86_64", direct=editable)
    assert "source checkout" in remote.native_wheel(tmp_path)[1]

    def nowhere(name: str) -> None:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "distribution", nowhere)
    assert "not installed on this server" in remote.native_wheel(tmp_path)[1]


def test_native_kernels_for_another_platform_are_left_out_by_name(
    native_site, tmp_path, monkeypatch, capsys
):
    """An image with an older glibc: the job runs without the wheel and names it."""
    import shutil

    from frontier_data import remote

    if not shutil.which("uv"):
        pytest.skip("installing needs uv")
    monkeypatch.setenv("UV_OFFLINE", "1")
    transfers = tmp_path / "env" / "transfers"
    transfers.mkdir(parents=True)
    _install_native(native_site, "cp311-abi3-manylinux_2_99_x86_64")
    wheel, _ = remote.native_wheel(tmp_path)
    assert wheel is not None
    digest = remote.digest_file(wheel)
    shutil.copyfile(wheel, transfers / digest)
    other = _extension_wheel(tmp_path / "wheels", "acme-fits", [])
    fits = f"wheel:{remote.digest_file(other)}:{other.name}"
    shutil.copyfile(other, transfers / remote.digest_file(other))
    target = remote.install_extras(transfers, [f"wheel:{digest}:{wheel.name}", fits])
    assert (target / "acme_fits").is_dir() and not (target / "frontier_native").exists()
    err = capsys.readouterr().err
    assert f"{wheel.name} is left out of this job" in err
    assert "current platform" in err
