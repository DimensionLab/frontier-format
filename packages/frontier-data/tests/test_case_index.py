# SPDX-License-Identifier: Apache-2.0
"""The case index answers the questions the manifest answers, and follows the manifest."""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys

import pytest
from typer.testing import CliRunner

from frontier_data.case_index import (
    INDEX_PATH,
    CaseIndex,
    build_case_index,
    case_index_status,
    parse_where,
)
from frontier_data.cli import app
from frontier_data.versions import IGNORED_NAMES


def _dataset(root, count: int = 200):
    root.mkdir(parents=True, exist_ok=True)
    samples = [
        {"id": f"case_{i:04d}", "path": f"samples/case_{i:04d}", "n_points": 10 + i,
         "parameters": {"speed": i / count, "angle": float(i % 7), "label": "x",
                        "flag": True, "bad": float("inf")},
         "geometry_params": {"length": 1.0 + (i % 3)}}
        for i in range(count)
    ]
    manifest = {
        "format": "frontier-dataset", "version": 1, "name": "cases", "samples": samples,
        "splits": {"train": [s["id"] for s in samples[::2]],
                   "test": [s["id"] for s in samples[1::2]] + ["not-a-sample"]},
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def _expected(manifest, low, high, split=None):
    members = set(manifest["splits"][split]) if split else None
    return [s["id"] for s in manifest["samples"]
            if low <= s["parameters"]["speed"] <= high and (members is None or s["id"] in members)]


def test_filters_match_a_scan_of_the_manifest(tmp_path):
    manifest = _dataset(tmp_path)
    assert case_index_status(tmp_path) == "missing"
    with CaseIndex.open(tmp_path) as index:
        assert index.built and index.path == tmp_path / INDEX_PATH
        assert len(index) == 200 and index.splits == {"train": 100, "test": 101}
        # text, boolean and non-finite values are not filterable parameters
        assert index.parameters == ["angle", "length", "speed"]
        assert index.ids() == [s["id"] for s in manifest["samples"]]
        assert index.ids(where={"speed": (0.40, 0.45)}) == _expected(manifest, 0.40, 0.45)
        assert index.ids(where={"speed": (0.40, 0.45)}, split="train") == _expected(
            manifest, 0.40, 0.45, "train")
        assert index.count(where={"speed": (None, 0.1)}) == len(_expected(manifest, 0, 0.1))
        both = index.ids(where={"speed": (0.5, None), "angle": 3.0, "length": (2.0, 3.0)})
        assert both == [s["id"] for s in manifest["samples"]
                        if s["parameters"]["speed"] >= 0.5 and s["parameters"]["angle"] == 3.0
                        and s["geometry_params"]["length"] >= 2.0]
        assert index.ids(split="test", limit=3) == manifest["splits"]["test"][:3]
        picked = index.entries(["case_0007", "case_0001"])
        assert [e["id"] for e in picked] == ["case_0007", "case_0001"]
        assert picked[0] == manifest["samples"][7]
        with pytest.raises(KeyError, match="no numeric parameter 'label'"):
            index.ids(where={"label": 1.0})
        with pytest.raises(KeyError, match="no split 'val'"):
            index.ids(split="val")
        with pytest.raises(KeyError):
            index.entries(["absent"])
    assert case_index_status(tmp_path) == "fresh"
    with CaseIndex.open(tmp_path) as again:
        assert not again.built


def test_a_changed_manifest_rebuilds_the_index(tmp_path):
    _dataset(tmp_path, 50)
    CaseIndex.open(tmp_path).close()
    changed = _dataset(tmp_path, 60)  # a different size
    assert case_index_status(tmp_path) == "stale"
    with CaseIndex.open(tmp_path) as index:
        assert index.built and len(index) == 60
    # the same size and a new time: the content decides
    text = (tmp_path / "manifest.json").read_text()
    edited = text.replace('"case_0003"', '"case_x003"')
    assert len(edited) == len(text)
    (tmp_path / "manifest.json").write_text(edited)
    assert case_index_status(tmp_path) == "stale"
    with CaseIndex.open(tmp_path) as index:
        assert index.built and "case_x003" in index.ids() and "case_0003" not in index.ids()
    # the same content and a new time (a copy, a restore): still fresh, no rebuild
    info = (tmp_path / "manifest.json").stat()
    os.utime(tmp_path / "manifest.json", ns=(info.st_atime_ns, info.st_mtime_ns + 10**9))
    assert case_index_status(tmp_path) == "fresh"
    with CaseIndex.open(tmp_path) as index:
        assert not index.built
    # a damaged index file is a missing one
    (tmp_path / INDEX_PATH).write_bytes(b"not a database")
    assert case_index_status(tmp_path) == "stale"
    with CaseIndex.open(tmp_path, verify=True) as index:
        assert index.built and len(index) == len(changed["samples"])


def test_the_index_is_a_cache_outside_dataset_versions(tmp_path):
    _dataset(tmp_path / "a", 20)
    path = build_case_index(tmp_path / "a")
    assert path.parts[-3] in IGNORED_NAMES  # the version store does not track `.frontier`
    shutil.rmtree(path.parent)
    with CaseIndex.open(tmp_path / "a") as index:
        assert index.built and len(index) == 20
    with pytest.raises(FileNotFoundError, match="not a frontier-dataset"):
        CaseIndex.open(tmp_path / "missing")
    (tmp_path / "dup").mkdir()
    (tmp_path / "dup" / "manifest.json").write_text(json.dumps(
        {"samples": [{"id": "a", "path": "a"}, {"id": "a", "path": "b"}]}))
    with pytest.raises(ValueError, match="not unique"):
        CaseIndex.open(tmp_path / "dup")


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX modes")
def test_a_read_only_dataset_is_indexed_in_memory(tmp_path):
    manifest = _dataset(tmp_path / "ro", 30)
    mode = (tmp_path / "ro").stat().st_mode
    os.chmod(tmp_path / "ro", stat.S_IRUSR | stat.S_IXUSR)
    try:
        with CaseIndex.open(tmp_path / "ro") as index:
            assert index.path is None and index.built
            assert index.ids(where={"speed": (0.5, 1.0)}) == _expected(manifest, 0.5, 1.0)
    finally:
        os.chmod(tmp_path / "ro", mode)
    assert not (tmp_path / "ro" / INDEX_PATH).exists()


def test_cases_command_and_filter_syntax(tmp_path):
    manifest = _dataset(tmp_path, 40)
    assert parse_where(["a=1", "b=0.5:", "c=:2", "d = 1:3"]) == {
        "a": 1.0, "b": (0.5, None), "c": (None, 2.0), "d": (1.0, 3.0)}
    with pytest.raises(ValueError, match="name=value"):
        parse_where(["speed"])
    result = CliRunner().invoke(
        app, ["cases", str(tmp_path), "--where", "speed=0.5:0.6", "--split", "train"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["ids"] == _expected(manifest, 0.5, 0.6, "train")
    assert report["cases"] == 40 and report["matches"] == len(report["ids"])
    assert report["index_built"] and report["index"].endswith("cases.sqlite")
    failed = CliRunner().invoke(app, ["cases", str(tmp_path), "--where", "nope=1"])
    assert failed.exit_code != 0 and "no numeric parameter" in failed.output
