# SPDX-License-Identifier: Apache-2.0
"""A training run on a cloud environment, as a job of the server that owns the run.

The server writes the client's effective config next to the job and queues
``python -m frontier_data.cloud_run --json <request>``. This module trains on the
environment through :mod:`frontier_data.remote`, attaches every file the training wrote to
the run, and marks the run finished or failed. The remote job's output is copied here while
it runs (after each checkpoint), so a run whose environment ends early is failed with the
files it had written by then. The environment's connection reaches this
process only when a trusted worker claims the job (``FRONTIER_REMOTE_ENVIRONMENTS``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from frontier_data.board_run import _upload, one_line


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
    if request.get("usd_per_hour") is not None:
        summary["usd_per_hour"] = request["usd_per_hour"]
    if error:
        summary["error"] = error
    if code != 0:
        # a run that failed on the environment keeps what its snapshots brought back
        summary["files_kept"] = attached
    return summary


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
    try:
        code = remote.client(
            {
                "target": request["target"],
                "step": "train",
                "argv": trainer_argv(request),
                "output": str(output),
                "context": [],
            }
        )
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - the run records why
        error = one_line(str(exc)) or type(exc).__name__
        print(f"cloud run failed: {error}", flush=True)
        code = 1
    files = [
        (path, str(path.relative_to(output)))
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != ".remote-job.json"
    ]
    uploaded = _upload(client, run_id, files)
    print(f"Attached {len(uploaded)} of {len(files)} files to run {run_id}", flush=True)
    if len(uploaded) != len(files) and not error:
        error = "some result files could not be attached to the run; they stay on the server"
    client.patch_run(
        run_id,
        state="finished" if code == 0 else "failed",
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
