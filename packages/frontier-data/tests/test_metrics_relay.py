# SPDX-License-Identifier: Apache-2.0
"""The relay that posts a cloud job's metrics to its run while the job runs."""

from __future__ import annotations

import json
from typing import Any

import pytest

from frontier_data import remote
from frontier_data.remote import METRICS_PREFIX, Dedicated, MetricsRelay


def line(stream: str, first: int, steps: list[int]) -> str:
    records = [
        {"step": s, "timestamp": f"t{s}", "values": {"train/loss": 1.0 / (s + 1)}} for s in steps
    ]
    return METRICS_PREFIX + json.dumps({"s": stream, "seq": first, "records": records})


class Server:
    """The run's metrics route: keeps a batch once per Idempotency-Key, like the server."""

    def __init__(self) -> None:
        self.rows: list[tuple[int, float]] = []
        self.keys: dict[str, str] = {}
        self.posts = 0
        self.fail = 0

    def post(self, records: list[dict[str, Any]], key: str) -> None:
        self.posts += 1
        if self.fail:
            self.fail -= 1
            raise ConnectionError("server restarting")
        body = json.dumps(records, sort_keys=True)
        if key in self.keys:
            assert self.keys[key] == body, "same key, different payload"
            return
        self.keys[key] = body
        self.rows += [(r["step"], r["values"]["train/loss"]) for r in records]


class Log:
    """A remote job's log as pages of records (`GET /jobs/{id}/log?format=json`)."""

    def __init__(self, lines: list[str], running: bool = True) -> None:
        self.lines = lines
        self.running = running

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        offset, limit = kwargs["params"]["offset"], kwargs["params"]["limit"]
        rows = [{"text": t} for t in self.lines[offset : offset + limit]]
        page = {"lines": rows, "offset": offset, "running": self.running}

        class Response:
            def raise_for_status(self) -> None:
                pass

            def json(self) -> dict[str, Any]:
                return page

        return Response()


def relay(server: Server, saved: dict[str, Any]) -> MetricsRelay:
    return MetricsRelay(server.post, "run-1", dict(saved), lambda s: saved.update(s))


def test_metrics_are_posted_incrementally_as_the_log_grows(capsys):
    server, saved = Server(), {}
    log = Log(["epoch 1", line("a", 0, [0, 1]), "epoch 2"])
    transport = Dedicated(log)
    transport.metrics = relay(server, saved)
    transport.stream("job")
    # the last record is held back while the job runs; the metric line before it is posted
    assert server.rows == [(0, 1.0), (1, 0.5)]
    log.lines += [line("a", 2, [2]), "epoch 3"]
    transport.stream("job")
    assert [s for s, _ in server.rows] == [0, 1, 2]
    assert saved["posted"] == {"a": 2}
    # metric lines are not printed into the relay's own log
    assert "frontier-metrics" not in capsys.readouterr().out


def test_a_restarted_relay_posts_nothing_twice():
    server, saved = Server(), {}
    lines = [line("a", 0, [0, 1]), "x", line("a", 2, [2, 3]), "y"]
    first = Dedicated(Log(lines))
    first.metrics = relay(server, saved)
    first.stream("job")
    assert len(server.rows) == 4
    # a new relay process: same job, cursor from the record; the log is read again
    lines += [line("a", 4, [4]), "z"]
    second = Dedicated(Log(lines))
    second.metrics = relay(server, saved)
    second.log_offset = second.metrics.log_offset
    second.stream("job")
    assert [s for s, _ in server.rows] == [0, 1, 2, 3, 4]


def test_a_relay_that_died_mid_post_resends_the_same_batch():
    server, saved = Server(), {}
    lines = [line("a", 0, [0, 1, 2]), "x"]

    def dies(records, key):
        server.post(records, key)  # the server took it; the relay dies before saving
        raise SystemExit

    crashed = MetricsRelay(dies, "run-1", {}, lambda s: saved.update(s))
    transport = Dedicated(Log(lines))
    transport.metrics = crashed
    with pytest.raises(SystemExit):
        transport.stream("job")
    assert saved["pending"] == ["a", 0, 2] and saved["posted"] == {}
    lines += [line("a", 3, [3]), "y"]
    restarted = Dedicated(Log(lines))
    restarted.metrics = relay(server, saved)
    restarted.stream("job")
    # the pending batch is posted again with the same key (kept once), then the rest
    assert [s for s, _ in server.rows] == [0, 1, 2, 3]
    assert saved["pending"] is None


def test_a_failed_post_is_tried_again_and_a_rejected_one_is_dropped():
    server, saved = Server(), {}
    server.fail = 1
    lines = [line("a", 0, [0]), "x"]
    transport = Dedicated(Log(lines))
    transport.metrics = relay(server, saved)
    transport.stream("job")
    assert server.rows == [] and saved["posted"] == {}
    lines += ["y"]
    transport.stream("job")
    assert [s for s, _ in server.rows] == [0]

    class RejectedError(Exception):
        status = 404

    def reject(records, key):
        raise RejectedError("run deleted")

    gone = MetricsRelay(reject, "run-1")
    gone.feed(line("a", 0, [0, 1]))
    gone.flush(10)
    assert gone.posted == {"a": 1} and gone.skipped == 2


def test_batches_are_bounded_and_a_restarted_process_is_a_new_stream():
    server, saved = Server(), {}
    r = MetricsRelay(server.post, "run-1", {}, lambda s: saved.update(s), batch=2)
    r.feed(line("a", 0, [0, 1, 2, 3, 4]))
    r.feed(line("b", 0, [5, 6]))  # the training restarted on the environment
    r.flush(3)
    assert server.posts == 4
    assert [s for s, _ in server.rows] == [0, 1, 2, 3, 4, 5, 6]
    assert saved["posted"] == {"a": 4, "b": 1} and saved["log_offset"] == 3


def test_a_damaged_line_does_not_stall_the_stream():
    server = Server()
    r = MetricsRelay(server.post, "run-1")
    r.feed(line("a", 0, [0]))
    assert r.feed(METRICS_PREFIX + '{"s": "a", "seq": 1, "rec')  # cut off
    r.feed(line("a", 2, [2]))
    r.flush()
    assert [s for s, _ in server.rows] == [0, 2] and r.skipped == 1


def test_a_finished_job_is_read_to_its_end():
    server = Server()
    lines = [line("a", i, [i]) for i in range(1200)] + ['{"protocol": 1, "digest": "d"}']
    transport = Dedicated(Log(lines, running=False))
    transport.metrics = MetricsRelay(server.post, "run-1")
    transport.drain("job")
    assert len(server.rows) == 1200


def test_the_client_resumes_its_cursor_from_the_job_record(tmp_path, monkeypatch):
    """`remote.client` hands the relay the cursor a relay before it saved with the job."""
    output = tmp_path / "output"
    output.mkdir()
    seen: list[dict[str, Any]] = []
    server = Server()

    class Pod(Dedicated):
        def __init__(self, http):
            super().__init__(Log([line("a", 0, [0, 1]), line("a", 2, [2]), "end"], False))

        def info(self, digest):
            return {"protocol": 1, "digest": digest, "exists": True, "runtime_contract": 2}

        def submit(self, payload):
            return "job-1"

        def status(self, job):
            return {"finished": True, "result": {"protocol": 1, "digest": "d", "exit_code": 0}}

    def make(state, save):
        seen.append(state)
        return MetricsRelay(server.post, "run-1", state, save)

    monkeypatch.setattr(remote, "Dedicated", Pod)
    monkeypatch.setattr(remote, "fetch_result", lambda *a: tmp_path / "none")
    monkeypatch.setattr(remote, "restore_result", lambda *a: 0)
    monkeypatch.setenv(
        "FRONTIER_REMOTE_ENVIRONMENTS",
        json.dumps({"env": {"url": "http://pod", "token": "t", "overlay": False}}),
    )
    argv = ["python", "-m", "frontier_train"]
    request = {"target": "env", "step": "train", "argv": argv, "output": str(output)}
    # a relay before this one posted record 0..1 of the same job
    payload = {"protocol": 1, "inputs": [], "output": str(output), "argv": argv}
    payload["step"] = "train"
    import hashlib

    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    (output / ".remote-job.json").write_text(
        json.dumps(
            {
                "job": "job-1",
                "target": "env",
                "fingerprint": fingerprint,
                "output_staged": False,
                "metrics": {"posted": {"a": 1}, "pending": None, "log_offset": 1},
            }
        )
    )
    assert remote.client(request, metrics=make) == 0
    assert seen == [{"posted": {"a": 1}, "pending": None, "log_offset": 1}]
    assert [s for s, _ in server.rows] == [2]


def test_what_the_sdk_echoes_is_what_the_relay_posts(tmp_path, monkeypatch, capfd):
    """A run on an environment (no server, `FRONTIER_METRICS_ECHO=1`) prints its metrics;
    the relay reading that output posts every record once, in order."""
    import frontier

    monkeypatch.setenv("FRONTIER_METRICS_ECHO", "1")
    monkeypatch.delenv("FRONTIER_SERVER", raising=False)
    run = frontier.init(
        "p", "echo", directory=tmp_path, server=None, system_metrics=False, capture_console=False
    )
    for step in range(250):
        run.log({"train/loss": 1.0 / (step + 1), "train/nan": float("nan")}, step=step)
    run.finish()
    out = capfd.readouterr().out
    assert out.count(METRICS_PREFIX) >= 1
    server = Server()
    r = MetricsRelay(server.post, "run-1")
    for text in out.splitlines():
        r.feed(text)
    r.flush(final=True)
    assert [s for s, _ in server.rows] == list(range(250))
    assert all(len(t) <= 17 * 1024 for t in out.splitlines())
