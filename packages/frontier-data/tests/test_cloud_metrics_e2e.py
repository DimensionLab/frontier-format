# SPDX-License-Identifier: Apache-2.0
"""A cloud run's metrics, end to end on this machine: the real learned-solver trainer runs
as a remote job (`remote.execute`, as on an environment), and the relay that `cloud_run`
builds posts what it logged, read from the job's log, to the run.

Regression: the relay posted through `ServerClient.post_metrics(..., idempotency_key=)`,
which a server whose Python carries an older SDK does not have. Every post failed with a
TypeError, was retried forever, and no metric of a cloud run ever arrived."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from frontier_data import cloud_run, remote  # noqa: E402
from frontier_data.remote import Dedicated, execute, pack  # noqa: E402


class OldClient:
    """A `ServerClient` as an SDK from before the relay: `post_metrics` takes no key."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any, dict[str, str]]] = []
        self.kept: dict[str, Any] = {}

    def post_metrics(self, run_id: str, records: list[dict[str, Any]]) -> None:
        raise AssertionError("the relay must not depend on this signature")

    def _request(self, method: str, path: str, **kw: Any) -> Any:
        headers = kw.get("headers") or {}
        self.requests.append((method, path, kw.get("json"), headers))
        key = headers.get("Idempotency-Key")
        assert key, "every batch carries an Idempotency-Key"
        if key in self.kept:  # the server keeps a batch once per key
            assert self.kept[key] == kw.get("json")
        self.kept[key] = kw.get("json")


def job_log(stdout: str) -> Any:
    """The remote server's log route over the job's captured output."""
    lines = stdout.splitlines()

    class Http:
        def request(self, method: str, path: str, **kwargs: Any) -> Any:
            offset, limit = kwargs["params"]["offset"], kwargs["params"]["limit"]
            page = {
                "lines": [{"text": t} for t in lines[offset : offset + limit]],
                "offset": offset,
                "running": False,
            }

            class Response:
                def raise_for_status(self) -> None:
                    pass

                def json(self) -> dict[str, Any]:
                    return page

            return Response()

    return Http()


def test_a_cloud_learned_solver_run_streams_its_metrics(tmp_path, monkeypatch, capfd):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "task": "learned_solver",
                "name": "tiny",
                # by import path: the subprocess has no extension registering examples
                "solver": {
                    "name": "frontier.solvers.examples:GradientMLP",
                    "params": {"width": 4},
                },
                "scenarios": [{"name": "frontier.solvers.examples:PROBLEMS/spring_chain"}],
                "train": {
                    "steps": 12,
                    "batch_size": 2,
                    "pool_size": 3,
                    "device": "cpu",
                    "optimizer": "adamw",
                    "lr": 1e-2,
                    "warmup_steps": 2,
                    "log_every": 5,
                    "eval_every": 1000,
                    "iteration_budgets": [3],
                    "horizons": [1, 2],
                },
                "eval": {"cases": []},
            }
        )
    )
    inputs = tmp_path / "input"
    inputs.mkdir()
    staged = inputs / "config.json"
    staged.write_text(config.read_text())
    archive = tmp_path / "in.tar"
    digest = pack(staged, archive)
    root = tmp_path / "root"
    root.mkdir()
    archive.rename(root / digest)
    output = tmp_path / "output"
    request = {"config": str(staged), "output": str(output), "name": "tiny"}
    # the environment's side: no server reachable, FRONTIER_* dropped, metrics echoed
    for name in ("FRONTIER_SERVER", "FRONTIER_METRICS_ECHO", "FRONTIER_RUN_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FRONTIER_SYSTEM_METRICS_INTERVAL", "0.2")
    result = execute(
        {
            "protocol": 1,
            "inputs": [{"path": str(staged), "digest": digest, "file": True}],
            "argv": cloud_run.trainer_argv(request),
            "output": str(output),
            "step": "train",
        },
        root,
    )
    stdout = capfd.readouterr().out
    assert result["exit_code"] == 0, stdout[-3000:]
    assert remote.METRICS_PREFIX in stdout

    # the owner's side: the relay cloud_run builds, reading the job's log
    client = OldClient()
    saved: dict[str, Any] = {}
    relay = remote.MetricsRelay(
        lambda records, key: cloud_run.post_metrics(client, "run-1", records, key),
        "run-1",
        {},
        saved.update,
    )
    transport = Dedicated(job_log(stdout))
    transport.metrics = relay
    transport.drain("job")
    assert relay.failures == 0 and relay.sent > 0
    posted = [r for _, path, records, _ in client.requests for r in records]
    assert {p for _, p, _, _ in client.requests} == {"/api/v1/runs/run-1/metrics"}
    keys = {k for r in posted for k in r["values"]}
    assert {"train/loss", "train/lr", "train/grad_norm", "train/ms_per_step"} <= keys
    assert {r["step"] for r in posted if "train/loss" in r["values"]} >= {1, 6, 11}
    assert saved["pending"] is None
    # nothing twice
    numbered = [json.dumps(r, sort_keys=True) for r in posted]
    assert len(numbered) == len(set(numbered))
    # the job's log the owner keeps holds no metric lines
    assert (
        remote.METRICS_PREFIX not in (Path(output) / "remote-tool.log").read_text(errors="replace")
        if (Path(output) / "remote-tool.log").exists()
        else True
    )


def test_the_relay_of_a_cloud_run_posts_through_an_older_sdk(tmp_path, monkeypatch):
    """`cloud_run.run` with the server's SDK from before the relay."""
    from frontier import _server

    client = OldClient()

    class Client(OldClient):
        def __new__(cls, base: str) -> OldClient:  # type: ignore[misc]
            return client

        def patch_run(self, run_id: str, **fields: Any) -> None:
            pass

    OldClient.patch_run = lambda self, run_id, **fields: None  # type: ignore[attr-defined]
    OldClient.upload_artifact = lambda self, *a: {}  # type: ignore[attr-defined]

    def train(request: dict[str, Any], metrics: Any = None) -> int:
        relay = metrics({}, lambda state: None)
        records = [{"step": 0, "timestamp": "t", "values": {"train/loss": 1.0}}]
        line = remote.METRICS_PREFIX + json.dumps({"s": "a", "seq": 0, "records": records})
        relay.feed(line)
        relay.flush(1)
        assert relay.failures == 0
        return 0

    monkeypatch.setattr(_server, "ServerClient", Client)
    monkeypatch.setattr(remote, "client", train)
    monkeypatch.setenv("FRONTIER_SERVER", "http://server")
    code = cloud_run.run(
        {"run_id": "r1", "target": "env", "config": "c.json", "output": str(tmp_path / "o")}
    )
    assert code == 0
    assert [(m, p) for m, p, _, _ in client.requests] == [("POST", "/api/v1/runs/r1/metrics")]
