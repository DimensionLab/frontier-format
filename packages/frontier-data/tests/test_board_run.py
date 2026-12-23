# SPDX-License-Identifier: Apache-2.0
"""A board's run reports every step as `frontier-event:` lines (pipeline-run events v1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from frontier_data.board_run import EVENT_PREFIX, is_board_document, one_line, run_board


def _events(text: str) -> list[dict[str, Any]]:
    return [
        json.loads(line.split(EVENT_PREFIX, 1)[1])
        for line in text.splitlines()
        if EVENT_PREFIX in line
    ]


def _states(events: list[dict[str, Any]], step: str) -> list[str]:
    return [e["to"] for e in events if e["type"] == "step.state" and e.get("step") == step]


@pytest.mark.parametrize("reserved", [False, True])
def test_evaluation_calibration_does_not_reuse_validation(tmp_path, monkeypatch, capsys, reserved):
    from frontier_data.board_run import BoardRun

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    splits = {"train": ["train-case"], "val": ["selection-case"], "test": ["test-case"]}
    if reserved:
        splits["calibration"] = ["reserved-case"]
    (dataset / "manifest.json").write_text(json.dumps({"splits": splits}))
    runner = BoardRun(_doc(tmp_path))
    run = {"id": "run-test"}
    monkeypatch.setattr(runner, "_trained", lambda *args: (run, tmp_path / "best.pt", str(dataset)))
    monkeypatch.setattr(runner, "_run_env", lambda run: {})
    commands = []
    monkeypatch.setattr(runner, "_tools", lambda step, title, items: commands.extend(items) or True)
    assert runner._evaluate({"id": "report", "params": {}}, tmp_path / "eval", True) == run
    predictions = [
        command for command, _ in commands if command[:2] == ["frontier_train", "predict"]
    ]
    if reserved:
        assert len(predictions) == 1
        assert predictions[0][predictions[0].index("--split") + 1] == "calibration"
    else:
        assert not predictions
        assert "no reserved calibration split" in capsys.readouterr().out


def _doc(out: Path, steps: dict[str, Any] | None = None, **train: Any) -> dict[str, Any]:
    return {
        "format": "frontier-pipeline",
        "version": 1,
        "name": "demo",
        "nodes": [
            {"id": "src", "kind": "synthetic_source", "params": {"n": 3}, "inputs": []},
            {"id": "read", "kind": "vtk_reader", "params": {}, "inputs": ["src"]},
            {"id": "sink", "kind": "dataset_sink", "params": {"out_dir": ""}, "inputs": ["read"]},
            {"id": "train", "kind": "training_run", "params": train, "inputs": ["sink"]},
            {"id": "report", "kind": "report", "params": {}, "inputs": ["train"]},
        ],
        "run": {
            "id": "prun_t",
            "board": "Demo board",
            "work_dir": str(out / "work"),
            "datasets_dir": str(out / "datasets"),
            "steps": steps or {},
        },
    }


@pytest.mark.parametrize("valid", [True, False])
def test_recipe_runs_through_preparation_cli_and_retains_result(
    tmp_path: Path,
    capfd: Any,
    valid: bool,
) -> None:
    doc = _doc(tmp_path)
    params = {"map": {"p": "pressure"}} if valid else {"invalid_parameter": 1}
    doc["nodes"] = doc["nodes"][:3] + [
        {
            "id": "prepare",
            "kind": "recipe",
            "inputs": ["sink"],
            "params": {
                "text": json.dumps(
                    {
                        "name": "rename",
                        "steps": [
                            {"op": "prep.fields.rename", "params": params},
                        ],
                    }
                )
            },
        }
    ]
    assert run_board(doc, workers=1) is valid
    events = _events(capfd.readouterr().out)
    result = json.loads((tmp_path / "work/prepare/result.json").read_text())
    assert result["ok"] is valid
    assert result["steps"][0]["status"] == ("ok" if valid else "failed")
    assert _states(events, "prepare") == ["running", "succeeded" if valid else "failed"]


def _rename(step: str, inputs: list[str], old: str, new: str) -> dict[str, Any]:
    recipe = {"name": step, "steps": [{"op": "prep.fields.rename", "params": {"map": {old: new}}}]}
    return {"id": step, "kind": "recipe", "inputs": inputs, "params": {"text": json.dumps(recipe)}}


def _field_names(dataset: Path) -> set[str]:
    manifest = json.loads((dataset / "manifest.json").read_text())
    return {f["name"] if isinstance(f, dict) else str(f) for f in manifest["fields"]}


def test_preparation_steps_in_series_each_see_what_the_step_before_wrote(
    tmp_path: Path, capfd: Any
) -> None:
    """Two preparation steps wired one after the other (two Recipe or Prep op nodes): the
    second renames the field the first one made."""
    doc = _doc(tmp_path)
    doc["nodes"] = doc["nodes"][:3] + [
        _rename("second", ["first"], "pressure", "wall_pressure"),
        _rename("first", ["sink"], "p", "pressure"),
    ]
    assert run_board(doc, workers=1)
    events = _events(capfd.readouterr().out)
    order = [e["step"] for e in events if e.get("to") == "running" and e["step"] != "sink"]
    assert order[-2:] == ["first", "second"]
    done = next(e for e in events if e.get("step") == "second" and e.get("to") == "succeeded")
    dataset = Path(done["data"]["outputs"][0]["name"])
    names = _field_names(dataset)
    assert "wall_pressure" in names and not names & {"p", "pressure"}


def _succeeded(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The dataset output of every step that succeeded."""
    return {
        e["step"]: e["data"]["outputs"][0]
        for e in events
        if e.get("to") == "succeeded" and e["data"].get("outputs")
    }


def test_two_steps_that_change_one_dataset_in_place_are_refused(
    tmp_path: Path, capfd: Any
) -> None:
    """Two preparation steps fed by one dataset would change one directory in an order the
    board does not give. The run refuses both and says what to set."""
    doc = _doc(tmp_path)
    doc["nodes"] = doc["nodes"][:3] + [
        _rename("left", ["sink"], "p", "pressure"),
        _rename("right", ["sink"], "p", "wall_pressure"),
    ]
    assert not run_board(doc, workers=1)
    events = _events(capfd.readouterr().out)
    for step, other in (("left", "right"), ("right", "left")):
        failed = next(e for e in events if e.get("step") == step and e.get("to") == "failed")
        line = failed["data"]["error"]["line"]
        assert other in line and "write a new dataset" in line
    sink = _succeeded(events)["sink"]
    assert _field_names(Path(sink["name"])) >= {"p"}


def _branches(tmp_path: Path, mode: str, **merge: Any) -> dict[str, Any]:
    """sink -> left and right (each a branch with its own change) -> merge."""
    doc = _doc(tmp_path)
    left = _rename("left", ["sink"], "p", "pressure")
    left["params"]["text"] = json.dumps(
        {
            "name": "left",
            "steps": [
                {"op": "prep.fields.rename", "params": {"map": {"p": "pressure"}}},
                {"op": "prep.mesh.transform", "params": {"scale": 2.0}},
            ],
        }
    )
    right = _rename("right", ["sink"], "p", "wall_pressure")
    for node in (left, right):
        node["params"]["output"] = "new"
    doc["nodes"] = doc["nodes"][:3] + [
        right,
        left,
        {
            "id": "join",
            "kind": "merge",
            "inputs": ["left", "right"],
            "params": {
                "base": "left",
                "sources": [{"step": "right"}],
                "mode": mode,
                "params": json.dumps(merge),
                "output_name": "joined",
            },
        },
    ]
    return doc


def test_branches_write_their_own_datasets_and_a_merge_joins_their_fields(
    tmp_path: Path, capfd: Any
) -> None:
    from frontier_data.dataset import Dataset
    from frontier_data.versions import VersionStore

    doc = _branches(tmp_path, "fields")
    assert run_board(doc, workers=1)
    events = _events(capfd.readouterr().out)
    out = _succeeded(events)
    dirs = {step: Path(out[step]["name"]) for step in ("sink", "left", "right", "join")}
    # four directories: no two steps wrote the same one
    assert len(set(dirs.values())) == 4
    assert dirs["join"] == (tmp_path / "datasets" / "joined").resolve()
    # the merge ran after both branches
    order = [e["step"] for e in events if e.get("to") == "running"]
    assert order.index("join") > max(order.index("left"), order.index("right"))
    # each branch holds its own change, and the source holds none
    assert _field_names(dirs["sink"]) == {"p"} | (_field_names(dirs["sink"]) - {"p"})
    assert "p" in _field_names(dirs["sink"])
    assert not _field_names(dirs["sink"]) & {"pressure", "wall_pressure"}
    left, right = _field_names(dirs["left"]), _field_names(dirs["right"])
    assert "pressure" in left and not left & {"p", "wall_pressure"}
    assert "wall_pressure" in right and not right & {"p", "pressure"}
    # the merged dataset has the field of each branch, and the geometry of its base
    assert {"pressure", "wall_pressure"} <= _field_names(dirs["join"])
    sid = Dataset(dirs["sink"]).sample_ids[0]
    source_pts = Dataset(dirs["sink"]).sample(sid).points()
    assert (Dataset(dirs["join"]).sample(sid).points() == 2.0 * source_pts).all()
    assert (Dataset(dirs["right"]).sample(sid).points() == source_pts).all()
    taken = Dataset(dirs["join"]).sample(sid).field("wall_pressure")
    assert (taken == Dataset(dirs["right"]).sample(sid).field("wall_pressure")).all()

    # lineage: every dataset says what it came from, with the version it read
    stores = {step: VersionStore(d) for step, d in dirs.items()}
    names = {step: Dataset(d).manifest.name for step, d in dirs.items()}
    assert names["join"] == "joined" and names["left"] == f"{names['sink']}-left"
    sink_head = stores["sink"].head
    assert out["sink"].get("version") in (None, sink_head)
    for step in ("left", "right"):
        ops = [r for r in stores[step].provenance("op")]
        made = next(r for r in ops if r["op"] == "prep.dataset.branch")
        assert made["input_version"] == sink_head
        assert made["stats"]["source"] == {
            "dataset": names["sink"], "path": str(dirs["sink"]), "version": sink_head,
        }  # fmt: skip
        # the history of the source is in the branch: its first own version follows it
        log = [v.id for v in stores[step].log()]
        assert sink_head in log and log[0] == stores[step].head == out[step]["version"]
    join_ops = [r for r in stores["join"].provenance("op")]
    assert [r["op"] for r in join_ops][-2:] == ["prep.dataset.branch", "prep.dataset.merge_fields"]
    assert join_ops[-2]["stats"]["source"]["version"] == stores["left"].head
    merged = join_ops[-1]
    assert merged["stats"]["source"] == {
        "dataset": names["right"], "path": str(dirs["right"]), "version": stores["right"].head,
    }  # fmt: skip
    assert merged["stats"]["fields"] == ["wall_pressure"]
    assert merged["input_version"] == join_ops[-2].get("output_version", merged["input_version"])
    manifest = json.loads((dirs["join"] / "manifest.json").read_text())
    assert manifest["stats"]["branch"]["from"]["dataset"] == names["left"]
    # the chain of versions of the merged dataset goes back to the source through the base
    chain = [v.id for v in stores["join"].log()]
    assert stores["left"].head in chain and sink_head in chain

    # the board runs again: each branch starts from its source again, with the same result
    heads = {step: store.head for step, store in stores.items()}
    # the steps that made the source are reused, as the server does for a run from a step
    doc["run"]["steps"] = {
        "src": {"action": "cached"},
        "read": {"action": "cached"},
        "sink": {"action": "cached", "outputs": [out["sink"]]},
    }
    assert run_board(doc, workers=1)
    again = _succeeded(_events(capfd.readouterr().out))
    assert {s: Path(again[s]["name"]) for s in ("left", "right", "join")} == {
        s: dirs[s] for s in ("left", "right", "join")
    }
    assert again["join"]["version"] == heads["join"] and again["left"]["version"] == heads["left"]


def test_a_merge_of_samples_keeps_the_samples_of_every_branch(tmp_path: Path, capfd: Any) -> None:
    from frontier_data.dataset import Dataset

    doc = _branches(tmp_path, "samples", prefix="right/", require_same_units=False)
    assert run_board(doc, workers=1)
    out = _succeeded(_events(capfd.readouterr().out))
    join, left = Dataset(out["join"]["name"]), Dataset(out["left"]["name"])
    assert len(join.sample_ids) == 2 * len(left.sample_ids)
    assert set(left.sample_ids) < set(join.sample_ids)
    assert {f"right/{sid}" for sid in left.sample_ids} < set(join.sample_ids)
    # a conflict of sample ids stops the merge unless a rule is set
    clash = _branches(tmp_path / "clash", "samples", prefix="")
    assert not run_board(clash, workers=1)
    events = _events(capfd.readouterr().out)
    failed = next(e for e in events if e.get("step") == "join" and e.get("to") == "failed")
    assert "exists in both datasets" in failed["data"]["error"]["line"]
    kept = _branches(tmp_path / "kept", "samples", prefix="", on_conflict="replace")
    assert run_board(kept, workers=1)
    out = _succeeded(_events(capfd.readouterr().out))
    names = _field_names(Path(out["join"]["name"]))
    # every sample of the base was replaced by the one of the other branch
    assert "wall_pressure" in names and "pressure" not in names


def test_the_same_step_on_another_board_gets_a_dataset_of_its_own(
    tmp_path: Path, capfd: Any
) -> None:
    """Two boards of one project with a step of the same id: each branch has its own
    directory, a run of one board does not replace the dataset of the other, and each
    board finds its own branch again."""
    doc = _branches(tmp_path, "fields")
    assert run_board(doc, workers=1)
    first = _succeeded(_events(capfd.readouterr().out))
    other = _branches(tmp_path, "fields")
    other["run"]["board"] = "Another board"
    other["run"]["steps"] = {
        "src": {"action": "cached"},
        "read": {"action": "cached"},
        "sink": {"action": "cached", "outputs": [first["sink"]]},
    }
    # the merged dataset has a name the node chose: another board cannot take it
    assert not run_board(other, workers=1)
    events = _events(capfd.readouterr().out)
    second = _succeeded(events)
    for step in ("left", "right"):
        assert second[step]["name"] == first[step]["name"] + "-2"
        assert json.loads(Path(second[step]["name"], "manifest.json").read_text())[
            "name"
        ].endswith(f"-{step}-2")
    failed = next(e for e in events if e.get("step") == "join" and e.get("to") == "failed")
    line = failed["data"]["error"]["line"]
    assert line == (
        "A dataset named joined exists and is not the dataset of this step. "
        "Choose another name for the new dataset."
    )
    assert (Path(first["join"]["name"]) / "manifest.json").is_file()
    # with a name of its own it runs, and a second run finds the same directories
    other["nodes"][-1]["params"]["output_name"] = "joined elsewhere"
    assert run_board(other, workers=1)
    third = _succeeded(_events(capfd.readouterr().out))
    assert {s: third[s]["name"] for s in ("left", "right")} == {
        s: second[s]["name"] for s in ("left", "right")
    }
    assert third["join"]["name"].endswith("joined-elsewhere")
    # the first board still finds its own
    doc["run"]["steps"] = other["run"]["steps"]
    assert run_board(doc, workers=1)
    again = _succeeded(_events(capfd.readouterr().out))
    assert {s: again[s]["name"] for s in ("left", "right", "join")} == {
        s: first[s]["name"] for s in ("left", "right", "join")
    }


def test_a_merge_without_its_datasets_fails_with_what_is_missing(
    tmp_path: Path, capfd: Any
) -> None:
    doc = _branches(tmp_path, "fields")
    doc["nodes"][-1]["params"]["sources"] = []
    assert not run_board(doc, workers=1)
    events = _events(capfd.readouterr().out)
    failed = next(e for e in events if e.get("step") == "join" and e.get("to") == "failed")
    assert "Nothing to merge" in failed["data"]["error"]["line"]


def test_steps_report_running_progress_and_outputs_and_a_failure_skips_what_follows(
    tmp_path: Path, capfd: Any, monkeypatch: Any
) -> None:
    from frontier_data import board_run

    def missing_config(self: Any, step: str, argv: list[str], env: Any = None) -> tuple[int, str]:
        self._tail[step] = ["configuration not found: no-such-config"]
        return 2, self._tail[step][-1]

    monkeypatch.setattr(board_run.BoardRun, "_child", missing_config)
    ok = run_board(_doc(tmp_path, config="no-such-config"), workers=1)
    events = _events(capfd.readouterr().out)
    assert not ok
    for step in ("src", "read", "sink"):
        assert _states(events, step) == ["running", "succeeded"], step
    assert any(e["type"] == "step.progress" and e["step"] == "read" for e in events)
    # the sink binds the dataset it wrote: an empty path on the board is the default place
    done = next(e for e in events if e.get("step") == "sink" and e.get("to") == "succeeded")
    out = done["data"]["outputs"][0]
    assert (out["port"], out["kind"]) == ("dataset", "dataset_version")
    assert out["name"] == str((tmp_path / "datasets" / "demo-board").resolve())
    assert (Path(out["name"]) / "manifest.json").is_file()
    assert _states(events, "train") == ["running", "failed"]
    failed = next(e for e in events if e.get("step") == "train" and e.get("to") == "failed")
    assert "no-such-config" in failed["data"]["error"]["line"]
    assert "\n" not in failed["data"]["error"]["line"]
    assert _states(events, "report") == ["skipped"]
    assert events[-1]["type"] == "run.finished" and events[-1]["data"]["state"] == "failed"
    assert events[-1]["data"]["summary"] == {"ok": 3, "failed": 1, "cached": 0, "skipped": 1}
    assert all(e["at"].endswith("Z") for e in events)


def test_reused_steps_are_not_run_and_their_outputs_feed_what_runs(
    tmp_path: Path, capfd: Any
) -> None:
    plan = {
        "src": {"action": "cached", "outputs": []},
        "read": {"action": "cached", "outputs": []},
        "sink": {
            "action": "cached",
            "outputs": [{"port": "dataset", "kind": "dataset_version", "name": "/nowhere"}],
        },
        "train": {"action": "run", "outputs": []},
        "report": {"action": "skip", "outputs": []},
    }
    ok = run_board(_doc(tmp_path, plan, config="no-such-config"), workers=1)
    events = _events(capfd.readouterr().out)
    assert not ok
    assert {e.get("step") for e in events if e["type"] == "step.state"} == {"train"}
    assert not (tmp_path / "datasets").exists(), "the data steps did not run again"
    assert events[-1]["data"]["summary"] == {"ok": 0, "failed": 1, "cached": 3, "skipped": 1}


def _trained(tmp_path: Path, monkeypatch: Any, **params: Any) -> tuple[list[list[str]], bool]:
    """Run only the training step of the board; returns the commands it started."""
    from frontier_data import board_run

    started: list[list[str]] = []

    def child(self: Any, step: str, argv: list[str], env: Any = None) -> tuple[int, str]:
        started.append(argv[2:])
        self._tail[step] = [
            "error: PhysicsNeMo is not installed, and this model needs it",
            "hint: install it with pip install 'frontier-physicsnemo[physicsnemo]'",
        ]
        return 2, self._tail[step][-1]

    monkeypatch.setattr(board_run.BoardRun, "_child", child)
    plan = {
        "src": {"action": "cached", "outputs": []},
        "read": {"action": "cached", "outputs": []},
        "sink": {
            "action": "cached",
            "outputs": [{"port": "dataset", "kind": "dataset_version", "name": "/data"}],
        },
        "train": {"action": "run", "outputs": []},
        "report": {"action": "skip", "outputs": []},
    }
    return started, run_board(_doc(tmp_path, plan, **params), workers=1)


def test_a_training_step_with_a_base_model_fine_tunes_from_it(
    tmp_path: Path, monkeypatch: Any, capfd: Any
) -> None:
    def line() -> str:
        failed = [e for e in _events(capfd.readouterr().out) if e.get("to") == "failed"]
        return failed[0]["data"]["error"]["line"]

    # from scratch: `train`, no base
    started, _ = _trained(tmp_path, monkeypatch, config="c")
    assert started[0][:2] == ["frontier_train", "train"] and "--base" not in started[0]
    # the tool's error and hint are the one line on the node
    assert line() == (
        "PhysicsNeMo is not installed, and this model needs it. "
        "Install it with pip install 'frontier-physicsnemo[physicsnemo]'."
    )
    # a hub model goes by its id
    started, _ = _trained(tmp_path, monkeypatch, config="c", base_source="hub", base_ref="m-1")
    assert started[0][:2] == ["frontier_train", "finetune"]
    assert started[0][started[0].index("--base") + 1] == "m-1"
    # a run or a package by the file the server found for it
    weights = tmp_path / "best.pt"
    started, _ = _trained(
        tmp_path, monkeypatch, base_source="run", base_ref="r-9", base_dir=str(weights)
    )
    assert started[0][started[0].index("--base") + 1] == str(weights)
    capfd.readouterr()
    # asked for and not chosen, or not on this server: the step says so and starts nothing
    started, ok = _trained(tmp_path, monkeypatch, base_source="hub")
    assert not ok and not started and line() == "No base model is chosen. Choose one on the node."
    started, ok = _trained(tmp_path, monkeypatch, base_source="package", base_ref="wing@1")
    assert not started
    assert line() == "The model package wing@1 is not on this server. Choose another."
    started, ok = _trained(tmp_path, monkeypatch, base_source="elsewhere", base_ref="x")
    assert not started and "is not known" in line()


def test_the_boundaries_of_a_served_board_pass_through(tmp_path: Path, capsys) -> None:
    doc = {
        "format": "frontier-pipeline",
        "version": 1,
        "name": "served",
        "nodes": [
            {"id": "request", "kind": "service.in", "params": {"name": "x"}, "inputs": []},
            {"id": "response", "kind": "service.out", "params": {}, "inputs": ["request"]},
        ],
        "run": {"id": "prun_s", "board": "Served", "work_dir": str(tmp_path), "steps": {}},
    }
    assert is_board_document(doc)
    assert run_board(doc)
    events = _events(capsys.readouterr().out)
    assert _states(events, "request") == ["running", "succeeded"]
    assert _states(events, "response") == ["running", "succeeded"]


def test_input_adapt_and_optimise_steps_run_the_tools_with_what_the_node_set(
    tmp_path: Path, monkeypatch: Any, capfd: Any
) -> None:
    from frontier_data import board_run

    started: list[list[str]] = []

    def child(self: Any, step: str, argv: list[str], env: Any = None) -> tuple[int, str]:
        started.append(argv[2:])
        # the tools leave what the step reads afterwards
        if argv[2] == "frontier_data":
            out = Path(argv[argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "manifest.json").write_text("{}")
        if argv[2] == "frontier_train" and argv[3] == "infer":
            out = Path(argv[argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "manifest.json").write_text("{}")
        if argv[2] == "frontier_train" and argv[3] == "optimise":
            out = Path(argv[argv.index("--out") + 1])
            (out / "optimum").mkdir(parents=True, exist_ok=True)
            (out / "optimum.json").write_text(
                json.dumps(
                    {
                        "best": {"value": 0.27, "params": {"slant_angle": 12.0}},
                        "n_evaluations": 9,
                        "geometry_dir": str(out / "optimum"),
                    }
                )
            )
        return 0, ""

    def contract(self: Any, step: str, model: str) -> Path:
        path = self._work(step) / "contract.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        return path

    monkeypatch.setattr(board_run.BoardRun, "_child", child)
    monkeypatch.setattr(board_run.BoardRun, "_contract_file", contract)
    monkeypatch.setattr(
        board_run.subprocess,
        "run",
        lambda *a, **k: type(
            "R",
            (),
            {
                "returncode": 0,
                "stdout": json.dumps(
                    {
                        "problems": [
                            {"kind": "missing_parameter", "name": "reynolds", "fix": "set_value"}
                        ]
                    }
                ),
                "stderr": "",
            },
        )(),
    )
    train_out = {"port": "model", "kind": "run", "id": "r1", "name": str(tmp_path / "run")}
    doc = {
        "format": "frontier-pipeline",
        "version": 1,
        "name": "demo",
        "nodes": [
            {"id": "train", "kind": "training_run", "params": {}, "inputs": []},
            {
                "id": "input",
                "kind": "input",
                "params": {
                    "geometry_source": "shape",
                    "geometry": "ahmed",
                    "fields": '{"slant_angle": 25}',
                    "resolution": 16,
                },
                "inputs": ["train"],
            },
            {
                "id": "adapt",
                "kind": "adapt",
                "params": {"values": "reynolds=1e6"},
                "inputs": ["input", "train"],
            },
            {
                "id": "infer",
                "kind": "inference",
                "params": {},
                "inputs": ["adapt", "train"],
            },
            {
                "id": "opt",
                "kind": "optimise",
                "params": {
                    "geometry": "ahmed",
                    "free": "slant_angle",
                    "budget": 9,
                    "checks": '[{"check": "cp_range"}]',
                    "method": "auto",
                },
                "inputs": ["train"],
            },
        ],
        "run": {
            "id": "prun_t",
            "board": "Demo",
            "work_dir": str(tmp_path / "work"),
            "datasets_dir": str(tmp_path / "ds"),
            "steps": {"train": {"action": "cached", "outputs": [train_out]}},
        },
    }
    ok = run_board(doc, workers=1)
    events = _events(capfd.readouterr().out)
    assert ok, [e for e in events if e.get("to") == "failed"]
    by = {argv[0] + " " + argv[1]: argv for argv in started}
    inputs = by["frontier_data inputs"]
    assert inputs[inputs.index("--geometry") + 1] == "ahmed" and "--contract" in inputs
    assert inputs[inputs.index("--parameters") + 1] == '{"slant_angle": 25}'
    adapt = by["frontier_prep adapt"]
    assert adapt[adapt.index("--set") + 1] == "reynolds=1e6" and "--fixes" in adapt
    # the typed case is predicted without the training gate: it is not training data
    infer = by["frontier_train infer"]
    assert infer[infer.index("--data") + 1].endswith("adapted") and "--allow-ungated" in infer
    optimise = by["frontier_train optimise"]
    assert optimise[optimise.index("--free") + 1] == "slant_angle"
    request = json.loads(optimise[optimise.index("--json") + 1])
    assert request["budget"] == 9 and request["checks"] == [{"check": "cp_range"}]

    # what each step bound
    def outputs(step: str) -> list[dict[str, Any]]:
        return next(
            e["data"]["outputs"]
            for e in events
            if e.get("step") == step and e.get("to") == "succeeded"
        )

    assert outputs("input")[0]["kind"] == "dataset_version"
    assert outputs("adapt")[0]["name"].endswith("adapted")
    ports = {o["port"]: o for o in outputs("opt")}
    assert set(ports) == {"metrics", "optimum", "dataset"} and ports["metrics"]["kind"] == "run"
    assert ports["dataset"]["name"].endswith("optimum")
    best = [e for e in events if e["type"] == "step.metric" and e.get("step") == "opt"]
    assert {m["data"]["key"]: m["data"]["value"] for m in best} == {
        "optimise/best": 0.27,
        "optimise/evaluations": 9,
    }


def test_a_new_case_without_parameters_waits_and_the_run_goes_on(
    tmp_path: Path, capfd: Any
) -> None:
    # the last lane of a board asks for the parameters of a case the data does not hold:
    # until they are given, its steps are skipped and the run still succeeds
    train_out = {"port": "model", "kind": "run", "id": "r1", "name": str(tmp_path / "run")}
    data_out = {"port": "dataset", "kind": "dataset_version", "id": "d1", "name": str(tmp_path)}
    doc = {
        "format": "frontier-pipeline",
        "version": 1,
        "name": "demo",
        "nodes": [
            {"id": "import", "kind": "import", "params": {}, "inputs": []},
            {"id": "train", "kind": "training_run", "params": {}, "inputs": ["import"]},
            {
                "id": "new_case",
                "kind": "input",
                "params": {"geometry_source": "dataset", "fields": "", "ids": ""},
                "inputs": ["import", "train"],
            },
            {"id": "new_infer", "kind": "inference", "params": {}, "inputs": ["new_case", "train"]},
        ],
        "run": {
            "id": "prun_t",
            "board": "Demo",
            "work_dir": str(tmp_path / "work"),
            "datasets_dir": str(tmp_path / "ds"),
            "steps": {
                "import": {"action": "cached", "outputs": [data_out]},
                "train": {"action": "cached", "outputs": [train_out]},
            },
        },
    }
    assert run_board(doc, workers=1)
    events = _events(capfd.readouterr().out)
    assert _states(events, "new_case") == ["skipped"]
    assert _states(events, "new_infer") == ["skipped"]
    because = next(e for e in events if e.get("step") == "new_case" and e.get("to") == "skipped")
    assert "parameters" in because["data"]["because"]


def test_plain_pipelines_stay_plain_and_error_lines_are_one_line() -> None:
    assert not is_board_document({"nodes": [{"id": "a", "kind": "lod"}]})
    assert is_board_document({"nodes": [{"id": "a", "kind": "training_run"}]})
    assert is_board_document({"nodes": [], "run": {}})
    assert one_line("Traceback\n  File x\nValueError: bad split\n") == "ValueError: bad split"


def test_finished_run_sends_undefined_metrics_as_null(tmp_path, monkeypatch):
    from frontier._server import ServerClient
    from frontier_data.board_run import BoardRun

    updates = []
    monkeypatch.setenv("FRONTIER_SERVER", "http://localhost:8787")
    monkeypatch.setattr(
        ServerClient, "patch_run", lambda self, run, **kwargs: updates.append(kwargs)
    )
    BoardRun(_doc(tmp_path), workers=1)._finish(
        "run", {"metric/r2": float("nan"), "metric/mae": 0.1}
    )
    assert updates == [{"state": "finished", "summary": {"metric/r2": None, "metric/mae": 0.1}}]


def test_a_training_step_runs_a_model_file_only_when_this_machine_allows_it(
    tmp_path: Path, monkeypatch: Any, capfd: Any
) -> None:
    """A board can come from another person, and a model file is code."""
    import os

    from frontier import config

    def line() -> str:
        failed = [e for e in _events(capfd.readouterr().out) if e.get("to") == "failed"]
        return failed[0]["data"]["error"]["line"]

    environments: list[Any] = []
    file = tmp_path / "net.py"
    file.write_text("")

    def remember(self: Any, step: str, argv: list[str], env: Any = None) -> tuple[int, str]:
        environments.append(env)
        return 0, ""

    monkeypatch.setenv("FRONTIER_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FRONTIER_MODEL_FILES", raising=False)
    monkeypatch.delenv("FRONTIER_MODELS__ALLOW_MODEL_FILES", raising=False)
    config.reset()
    # not allowed: the step fails with what to set, and starts nothing
    started, ok = _trained(tmp_path, monkeypatch, config="c", model_file=str(file))
    assert not ok and not started
    assert "names a model file, which is code" in line()
    # allowed by the operator: the files reach the trainer in its environment
    monkeypatch.setenv("FRONTIER_MODELS__ALLOW_MODEL_FILES", "true")
    config.reset()
    other = tmp_path / "other.jl"
    other.write_text("")
    started, _ = _trained(tmp_path, monkeypatch, config="c", model_file=f"{file},\n{other}")
    assert started[0][:2] == ["frontier_train", "train"] and "--model-file" not in started[0]
    from frontier_data import board_run

    monkeypatch.setattr(board_run.BoardRun, "_child", remember)
    plan = {
        "src": {"action": "cached", "outputs": []},
        "read": {"action": "cached", "outputs": []},
        "sink": {
            "action": "cached",
            "outputs": [{"port": "dataset", "kind": "dataset_version", "name": "/data"}],
        },
        "train": {"action": "run", "outputs": []},
        "report": {"action": "skip", "outputs": []},
    }
    run_board(_doc(tmp_path, plan, config="c", model_file=f"{file},\n{other}"), workers=1)
    assert environments[0]["FRONTIER_MODEL_FILES"] == os.pathsep.join(
        [str(file.resolve()), str(other.resolve())]
    )
    # a step without a model file keeps the environment of the runner
    environments.clear()
    run_board(_doc(tmp_path, plan, config="c"), workers=1)
    assert environments[0] is None
    # a file that is not on this machine
    capfd.readouterr()
    monkeypatch.undo()
    monkeypatch.setenv("FRONTIER_MODELS__ALLOW_MODEL_FILES", "true")
    config.reset()
    started, ok = _trained(tmp_path, monkeypatch, config="c", model_file=str(tmp_path / "no.py"))
    assert not ok and not started and "is not on this machine" in line()
    monkeypatch.undo()
    config.reset()


def test_a_solver_training_runs_without_a_dataset_and_starts_from_the_solver_wired_in(
    tmp_path: Path, monkeypatch: Any, capfd: Any
) -> None:
    from frontier_data import board_run

    started: list[list[str]] = []

    def child(self: Any, step: str, argv: list[str], env: Any = None) -> tuple[int, str]:
        started.append(argv[2:])
        out = tmp_path / "work" / step
        board_run.emit(
            "step.output",
            step,
            data={"output": {"port": "model", "kind": "run", "id": f"r-{step}", "name": str(out)}},
        )
        self.outputs[step] = [{"port": "model", "kind": "run", "id": f"r-{step}", "name": str(out)}]
        return 0, ""

    monkeypatch.setattr(board_run.BoardRun, "_child", child)
    doc = {
        "nodes": [
            {
                "id": "general",
                "kind": "solver_training",
                "params": {"scenarios": ["beam_sag", "cable_hang"], "steps": 400, "iterations": 8},
                "inputs": [],
            },
            {
                "id": "domain",
                "kind": "solver_training",
                "params": {
                    "config": "my_solver.yaml",
                    "overrides": "train.lr=0.0001",
                    "probes": [{"name": "loss", "source": "train/loss", "every": 10}],
                },
                "inputs": ["general"],
            },
        ],
        "edges": [{"from": "general", "from_port": "model", "to": "domain", "to_port": "base"}],
        "run": {
            "id": "prun_1",
            "board": "Solver board",
            "work_dir": str(tmp_path / "work"),
            "steps": {
                "general": {"action": "run", "outputs": []},
                "domain": {"action": "run", "outputs": []},
            },
        },
    }
    assert run_board(doc, workers=1)
    general, domain = started
    assert general[:3] == ["frontier_train", "learned-solver", "train"]
    assert "--data" not in general
    assert general[general.index("--config") + 1] == "learned_solver_deformables"
    assert general[general.index("--scenarios") + 1] == "beam_sag,cable_hang"
    assert general[general.index("--steps") + 1] == "400"
    assert general[general.index("--iterations") + 1] == "8"
    assert f"train.out_dir={json.dumps(str(tmp_path / 'work' / 'general'))}" in general
    assert "--init-from" not in general
    assert domain[domain.index("--config") + 1] == "my_solver.yaml"
    assert domain[domain.index("--init-from") + 1] == str(tmp_path / "work" / "general")
    assert "train.lr=0.0001" in domain and "--scenarios" not in domain
    # the step's probes travel on its command line; a step without probes has none
    assert json.loads(domain[domain.index("--probes") + 1]) == [
        {"name": "loss", "source": "train/loss", "every": 10}
    ]
    assert "--probes" not in general
    events = _events(capfd.readouterr().out)
    assert _states(events, "domain")[-1] == "succeeded"


def test_a_solver_training_whose_base_did_not_run_here_says_so(
    tmp_path: Path, monkeypatch: Any, capfd: Any
) -> None:
    from frontier_data import board_run

    started: list[list[str]] = []
    monkeypatch.setattr(
        board_run.BoardRun,
        "_child",
        lambda self, step, argv, env=None: (started.append(argv), (0, ""))[1],
    )
    doc = {
        "nodes": [
            {"id": "general", "kind": "solver_training", "params": {}, "inputs": []},
            {"id": "domain", "kind": "solver_training", "params": {}, "inputs": ["general"]},
        ],
        "edges": [],
        "run": {
            "id": "prun_2",
            "work_dir": str(tmp_path / "work"),
            "steps": {
                "general": {"action": "cached", "outputs": []},
                "domain": {"action": "run", "outputs": []},
            },
        },
    }
    assert not run_board(doc, workers=1)
    assert not started
    failed = [e for e in _events(capfd.readouterr().out) if e.get("to") == "failed"]
    assert "no checkpoint on this machine" in failed[0]["data"]["error"]["line"]
