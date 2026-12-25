# SPDX-License-Identifier: Apache-2.0
"""A training run on a cloud environment, as a job of the server that owns the run.

The server writes the client's effective config next to the job and queues
``python -m frontier_data.cloud_run --json <request>``. This module trains on the
environment through :mod:`frontier_data.remote`, attaches every file the training wrote to
the run, and marks the run finished or failed. The remote job's output is copied here while
it runs (after each checkpoint), so a run whose environment ends early is failed with the
files it had written by then; a stopped run (a cancelled job) stops the remote job, keeps
what it wrote and ends as killed. The metrics the training logs there reach the run while
it trains (:class:`frontier_data.remote.MetricsRelay`). The environment's connection reaches this
process only when a trusted worker claims the job (``FRONTIER_REMOTE_ENVIRONMENTS``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Any

from frontier_data.board_run import _upload, one_line
from frontier_data.remote import EXTENSIONS_FILE

#: files attached to the run at the same time: an attachment is one small request each, and
#: the environment's billing may wait on the last of them
UPLOAD_WORKERS = 8
#: attached after every other file: a viewer reads them as the index of what is there
INDEX_FILES = frozenset({"manifest.json", "summary.json"})


def trainer_argv(request: dict[str, Any]) -> list[str]:
    """The trainer command the environment runs. Paths in it name this server's files;
    the remote runtime maps them to its staged copies."""
    output = str(Path(request["output"]).absolute())
    argv = [sys.executable, "-m", "frontier_train", request.get("task") or "train"]
    argv += ["--config", str(request["config"])]
    if request.get("data"):
        argv += ["--data", str(request["data"])]
    if request.get("smoke"):
        argv.append("--smoke")
    argv += ["--set", f"train.out_dir={json.dumps(output)}"]
    argv += ["--set", f"logging.run_name={json.dumps(str(request.get('name') or 'cloud-run'))}"]
    return argv


def _summary(
    output: Path, request: dict[str, Any], code: int, error: str, attached: int = 0
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    written = output / "summary.json"
    if written.is_file():
        try:
            loaded = json.loads(written.read_text())
            summary = loaded if isinstance(loaded, dict) else {}
        except ValueError:
            summary = {}
    summary.update(execution_target=request["target"], exit_code=code)
    with contextlib.suppress(OSError, ValueError):
        # which version of each extension ran, and from where
        summary["extensions"] = json.loads((output / EXTENSIONS_FILE).read_text())
    if request.get("usd_per_hour") is not None:
        summary["usd_per_hour"] = request["usd_per_hour"]
    if error:
        summary["error"] = error
    if code != 0:
        # a run that failed on the environment keeps what its snapshots brought back
        summary["files_kept"] = attached
    return summary


def _is_model_package(path: Path) -> bool:
    """Whether an archive is a model package: ``frontier_deploy`` writes its manifest first."""
    if path.suffix != ".tar":
        return False
    try:
        with tarfile.open(path) as tar:
            first = tar.next()
    except (tarfile.TarError, OSError):
        return False
    return first is not None and first.name == "model.json"


def result_files(output: Path) -> list[tuple[Path, str]]:
    """The files of a run's output to attach, under their names in the run. A directory
    that was also packed beside itself (``case.zarr`` next to ``case.zarr.tar``, the form
    viewers read) travels as its archive only: a rollout store holds thousands of files. A
    model package is attached under ``model/``, where the model registry looks for it: the
    trainer logs it there itself only when it can reach the server, which an environment
    cannot."""
    packed = {path.with_suffix("") for path in output.rglob("*.tar") if path.is_file()}
    return [
        (
            path,
            f"model/{path.name}" if _is_model_package(path) else str(path.relative_to(output)),
        )
        for path in sorted(output.rglob("*"))
        if path.is_file()
        and path.name != ".remote-job.json"
        and "__pycache__" not in path.parts
        and not any(parent in packed for parent in path.parents)
    ]


def attach(client: Any, run_id: str, files: list[tuple[Path, str]]) -> list[str]:
    """Attach files to the run, several at once, the index files last."""
    from concurrent.futures import ThreadPoolExecutor

    first = [f for f in files if f[0].name not in INDEX_FILES]
    last = [f for f in files if f[0].name in INDEX_FILES]
    with ThreadPoolExecutor(max_workers=UPLOAD_WORKERS) as pool:
        batches = [first[i::UPLOAD_WORKERS] for i in range(UPLOAD_WORKERS)]
        done = [
            name
            for names in pool.map(lambda b: _upload(client, run_id, b), batches)
            for name in names
        ]
    return done + _upload(client, run_id, last)


def post_metrics(client: Any, run_id: str, records: list[dict[str, Any]], key: str) -> None:
    """Post a batch of metric records once (``Idempotency-Key``). Sent as a plain request: a
    server's Python may carry an SDK older than this package, whose ``post_metrics`` takes
    no key, and the relay must not depend on it."""
    client._request(
        "POST",
        f"/api/v1/runs/{run_id}/metrics",
        json=records,
        headers={"Idempotency-Key": key},
    )


def run(request: dict[str, Any]) -> int:
    from frontier._run import _json_safe
    from frontier._server import ServerClient
    from frontier_data import remote

    output = Path(request["output"]).absolute()
    output.mkdir(parents=True, exist_ok=True)
    run_id = str(request["run_id"])
    client = ServerClient(os.environ["FRONTIER_SERVER"])
    client.patch_run(run_id, state="running")
    error = ""
    stopped = False

    def relay(state: dict[str, Any], save: Any) -> remote.MetricsRelay:
        # the metrics the training logs on the environment reach this run as it logs them
        return remote.MetricsRelay(
            lambda records, key: post_metrics(client, run_id, records, key),
            run_id,
            state,
            save,
        )

    try:
        code = remote.client(
            {
                "target": request["target"],
                "step": "train",
                "argv": trainer_argv(request),
                "output": str(output),
                "context": [],
            },
            metrics=relay,
        )
    except KeyboardInterrupt:
        # stopped (`frontier runs stop`, a cancelled job): the relay stopped the remote job
        # and brought back what it wrote; those files are attached like a result
        stopped = True
        error = "stopped before the training finished"
        print("cloud run stopped; attaching what it wrote so far", flush=True)
        code = 1
    except Exception as exc:  # noqa: BLE001 - the run records why
        error = one_line(str(exc)) or type(exc).__name__
        print(f"cloud run failed: {error}", flush=True)
        code = 1
    files = result_files(output)
    uploaded = attach(client, run_id, files)
    print(f"Attached {len(uploaded)} of {len(files)} files to run {run_id}", flush=True)
    if len(uploaded) != len(files) and not error:
        error = "some result files could not be attached to the run; they stay on the server"
    client.patch_run(
        run_id,
        state="killed" if stopped else "finished" if code == 0 else "failed",
        summary=_json_safe(_summary(output, request, code, error, len(uploaded))),
    )
    return code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True, help="The request the server wrote")
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.json)))


if __name__ == "__main__":
    main()
