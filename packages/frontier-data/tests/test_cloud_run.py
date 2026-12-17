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

    def train(request):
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

    def broken(request):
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
