# SPDX-License-Identifier: Apache-2.0
import json
import sys
from typing import Any

from frontier_data import cloud_run


def test_trainer_command_names_server_files_and_the_run(tmp_path):
    argv = cloud_run.trainer_argv(
        {
            "config": str(tmp_path / "input/config.json"),
            "output": str(tmp_path / "output"),
            "data": "/srv/datasets/wing",
            "name": "wing-0101",
        }
    )
    assert argv[:4] == [sys.executable, "-m", "frontier_train", "train"]
    assert argv[argv.index("--config") + 1] == str(tmp_path / "input/config.json")
    assert argv[argv.index("--data") + 1] == "/srv/datasets/wing"
    assert f"train.out_dir={json.dumps(str(tmp_path / 'output'))}" in argv
    assert 'logging.run_name="wing-0101"' in argv
    assert "--smoke" not in argv


def test_results_are_attached_and_the_run_is_closed(tmp_path, monkeypatch):
    from frontier import _server
    from frontier_data import remote

    calls: list[tuple[str, Any]] = []

    class Client:
        def __init__(self, base):
            assert base == "http://server"

        def patch_run(self, run_id, **fields):
            calls.append(("patch", fields))

        def upload_artifact(self, run_id, path, name):
            calls.append(("upload", name))

    def train(request, **_):
        out = tmp_path / "output"
        assert request["output"] == str(out)
        assert request["target"] == "env_1"
        (out / "best.pt").write_bytes(b"weights")
        (out / "summary.json").write_text(json.dumps({"best_val": 0.1}))
        (out / ".remote-job.json").write_text("{}")
        return 0

    monkeypatch.setattr(_server, "ServerClient", Client)
    monkeypatch.setattr(remote, "client", train)
    monkeypatch.setenv("FRONTIER_SERVER", "http://server")
    code = cloud_run.run(
        {
            "run_id": "r1",
            "target": "env_1",
            "config": str(tmp_path / "config.json"),
            "output": str(tmp_path / "output"),
            "usd_per_hour": 0.25,
        }
    )
    assert code == 0
    assert calls[0] == ("patch", {"state": "running"})
    assert sorted(n for k, n in calls if k == "upload") == ["best.pt", "summary.json"]
    kind, last = calls[-1]
    assert kind == "patch" and last["state"] == "finished"
    assert last["summary"]["best_val"] == 0.1
    assert last["summary"]["execution_target"] == "env_1"
    assert last["summary"]["usd_per_hour"] == 0.25


def test_a_failed_remote_run_is_marked_failed(tmp_path, monkeypatch):
    from frontier import _server
    from frontier_data import remote

    closed = {}

    class Client:
        def __init__(self, base):
            pass

        def patch_run(self, run_id, **fields):
            closed.update(fields)

        def upload_artifact(self, run_id, path, name):
            pass

    def broken(request, **_):
        raise RuntimeError("Remote job job-1 ended without results: failed")

    monkeypatch.setattr(_server, "ServerClient", Client)
    monkeypatch.setattr(remote, "client", broken)
    monkeypatch.setenv("FRONTIER_SERVER", "http://server")
    code = cloud_run.run(
        {"run_id": "r1", "target": "env_1", "config": "c.json", "output": str(tmp_path / "o")}
    )
    assert code == 1
    assert closed["state"] == "failed"
    assert "ended without results" in closed["summary"]["error"]


def test_a_run_whose_environment_ends_keeps_the_checkpoints_it_had(tmp_path, monkeypatch):
    import httpx

    from frontier import _server
    from frontier_data import remote
    from frontier_data.remote import pack

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "last.pt").write_bytes(b"trained weights")
    (snapshot / "last.model_card.json").write_text("{}")
    archive = tmp_path / "snapshot.tar"
    digest = pack(snapshot, archive)
    polls = []
    closed: dict[str, Any] = {}
    uploaded: list[str] = []

    class Client:
        def __init__(self, base):
            pass

        def patch_run(self, run_id, **fields):
            closed.update(fields)

        def upload_artifact(self, run_id, path, name):
            uploaded.append(name)

    class Pod:
        """Trains, announces a snapshot after its checkpoint, then its lifetime ends."""

        def __init__(self, http):
            self.snapshot = ""

        def info(self, digest):
            return {"protocol": 1, "digest": digest, "exists": True, "runtime_contract": 2}

        def submit(self, payload):
            return "job-1"

        def status(self, job):
            polls.append(job)
            if len(polls) > 3:  # the environment is gone: its proxy answers 404
                request = httpx.Request("GET", "http://pod/api/v1/jobs/job-1")
                raise httpx.HTTPStatusError("gone", request=request, response=httpx.Response(404))
            return {"finished": False, "state": "running"}

        def stream(self, job):
            if len(polls) >= 2:
                self.snapshot = digest

        def cancel(self, job):
            pass

        def download(self, wanted, path):
            assert wanted == digest
            path.write_bytes(archive.read_bytes())

    monkeypatch.setattr(_server, "ServerClient", Client)
    monkeypatch.setattr(remote, "Dedicated", Pod)
    monkeypatch.setattr(remote.time, "sleep", lambda _s: None)
    monkeypatch.setenv("FRONTIER_SERVER", "http://server")
    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"env_1": {"url": "http://pod", "token": "t", "overlay": False}}),
    )
    config = tmp_path / "config.json"
    config.write_text("{}")
    code = cloud_run.run(
        {
            "run_id": "r1",
            "target": "env_1",
            "task": "learned_solver",
            "config": str(config),
            "output": str(tmp_path / "output"),
        }
    )
    assert code == 1
    assert closed["state"] == "failed"
    assert closed["summary"]["error"] == "gone"
    # the checkpoints, and what the environment could say about itself
    assert sorted(uploaded) == [
        "environment-diagnostics.json",
        "last.model_card.json",
        "last.pt",
    ]
    assert closed["summary"]["files_kept"] == 3


def test_a_stopped_run_keeps_its_files_and_ends_killed(tmp_path, monkeypatch):
    from frontier import _server
    from frontier_data import remote

    closed: dict[str, Any] = {}
    uploaded: list[str] = []

    class Client:
        def __init__(self, base):
            pass

        def patch_run(self, run_id, **fields):
            closed.update(fields)

        def upload_artifact(self, run_id, path, name):
            uploaded.append(name)

    def stopped(request, **_):
        # the relay stopped the remote job and brought back its checkpoint
        (tmp_path / "output" / "last.pt").write_bytes(b"weights")
        raise remote.Stopped("Remote execution cancelled")

    monkeypatch.setattr(_server, "ServerClient", Client)
    monkeypatch.setattr(remote, "client", stopped)
    monkeypatch.setenv("FRONTIER_SERVER", "http://server")
    code = cloud_run.run(
        {"run_id": "r1", "target": "env_1", "config": "c.json", "output": str(tmp_path / "output")}
    )
    assert code == 1
    assert uploaded == ["last.pt"]
    assert closed["state"] == "killed"
    assert closed["summary"]["files_kept"] == 1
    assert "stopped" in closed["summary"]["error"]


def test_a_model_package_gets_the_name_the_registry_reads(tmp_path):
    import tarfile

    output = tmp_path / "output"
    package = output / "package"
    (package / "solver" / "__pycache__").mkdir(parents=True)
    (package / "model.json").write_text("{}")
    (package / "solver" / "run.py").write_text("")
    (package / "solver" / "__pycache__" / "run.cpython-312.pyc").write_bytes(b"")
    for name, first in (("chain-0.1a2b.tar", "model.json"), ("case0.tar", "points.0")):
        with tarfile.open(output / name, "w") as tar:
            tar.add(package / "model.json", arcname=first)
            tar.add(package / "solver" / "run.py", arcname="solver/run.py")
    (output / "broken.tar").write_bytes(b"no archive")
    assert sorted(name for _, name in cloud_run.result_files(output)) == [
        "broken.tar",
        "case0.tar",
        "model/chain-0.1a2b.tar",
        "package/model.json",
        "package/solver/run.py",
    ]


def test_a_rollout_store_travels_as_its_archive_and_the_index_comes_last(tmp_path):
    import threading

    output = tmp_path / "output"
    store = output / "predictions" / "case0.zarr"
    for k in range(300):
        (store / "points").mkdir(parents=True, exist_ok=True)
        (store / "points" / f"{k}.0").write_bytes(b"chunk")
    (output / "predictions" / "case0.zarr.tar").write_bytes(b"archive")
    (output / "predictions" / "case0.scene.json").write_text("{}")
    (output / "predictions" / "summary.json").write_text("{}")
    (output / "last.pt").write_bytes(b"weights")
    (output / "unpacked").mkdir()
    (output / "unpacked" / "kept.txt").write_text("no archive beside it")
    files = cloud_run.result_files(output)
    assert sorted(name for _, name in files) == [
        "last.pt",
        "predictions/case0.scene.json",
        "predictions/case0.zarr.tar",
        "predictions/summary.json",
        "unpacked/kept.txt",
    ]

    order: list[str] = []
    lock = threading.Lock()

    class Client:
        def upload_artifact(self, run_id, path, name):
            with lock:
                order.append(name)

    done = cloud_run.attach(Client(), "r1", files)
    assert sorted(done) == sorted(name for _, name in files)
    assert order[-1] == "predictions/summary.json"
