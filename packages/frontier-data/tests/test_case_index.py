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

from frontier_data import Dataset
from frontier_data.case_index import (
    INDEX_MIN_BYTES,
    INDEX_PATH,
    CaseCatalog,
    CaseIndex,
    build_case_index,
    cached_index_path,
    case_index_status,
    index_min_bytes,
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


POSIX = pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0,
                           reason="needs POSIX modes and a user that they apply to")


@POSIX
def test_a_read_only_dataset_keeps_its_index_in_the_cache_directory(tmp_path):
    manifest = _dataset(tmp_path / "ro", 30)
    mode = (tmp_path / "ro").stat().st_mode
    os.chmod(tmp_path / "ro", stat.S_IRUSR | stat.S_IXUSR)
    try:
        assert CaseIndex.find(tmp_path / "ro", build=False) is None
        with CaseIndex.open(tmp_path / "ro") as index:
            assert index.built and index.path == cached_index_path(tmp_path / "ro")
            assert index.ids(where={"speed": (0.5, 1.0)}) == _expected(manifest, 0.5, 1.0)
        assert case_index_status(tmp_path / "ro") == "fresh"
        with CaseIndex.open(tmp_path / "ro") as again:
            assert not again.built and again.path == cached_index_path(tmp_path / "ro")
        # the catalog and the dataset use it like an index of their own
        catalog = CaseCatalog(tmp_path / "ro", min_bytes=0)
        assert catalog.route == "index" and len(catalog) == 30
        catalog.close()
    finally:
        os.chmod(tmp_path / "ro", mode)
    assert not (tmp_path / "ro" / ".frontier").exists()
    # the manifest changes: the cached index is stale and is replaced
    changed = _dataset(tmp_path / "ro", 31)
    os.chmod(tmp_path / "ro", stat.S_IRUSR | stat.S_IXUSR)
    try:
        assert case_index_status(tmp_path / "ro") == "stale"
        with CaseIndex.open(tmp_path / "ro") as index:
            assert index.built and len(index) == len(changed["samples"])
    finally:
        os.chmod(tmp_path / "ro", mode)


@POSIX
def test_without_a_place_for_an_index_the_manifest_answers(tmp_path, monkeypatch):
    manifest = _large_dataset(tmp_path / "ro")
    blocked = tmp_path / "no-cache"
    blocked.mkdir()
    monkeypatch.setenv("FRONTIER_CACHE_DIR", str(blocked / "frontier"))
    modes = {path: path.stat().st_mode for path in (tmp_path / "ro", blocked)}
    for path in modes:
        os.chmod(path, stat.S_IRUSR | stat.S_IXUSR)
    try:
        assert CaseIndex.find(tmp_path / "ro") is None
        catalog = CaseCatalog(tmp_path / "ro", min_bytes=0)
        assert catalog.route == "manifest"
        assert catalog.ids(where={"speed": (0.5, 1.0)}) == _expected(manifest, 0.5, 1.0)
        with CaseIndex.open(tmp_path / "ro") as index:  # asked for by name: in memory
            assert index.path is None and index.built and len(index) == 1500
        dataset = Dataset(tmp_path / "ro")
        assert dataset.select(where={"speed": (0.5, 1.0)}) == _expected(manifest, 0.5, 1.0)
        assert dataset.last_route == "manifest"
    finally:
        for path, mode in modes.items():
            os.chmod(path, mode)


def _awkward(root, count: int = 60):
    """A manifest whose splits are not in sample order, repeat an id and name a stranger."""
    manifest = _dataset(root, count)
    ids = [s["id"] for s in manifest["samples"]]
    manifest["splits"] = {
        "train": [*reversed(ids[: count // 2]), ids[3], "not-a-sample"],
        "val": ids[count // 2::3],
        "empty": [],
    }
    manifest["stats"] = {"normalization": {"split": "train", "fields": {}}}
    manifest["fields"] = [{"name": "p", "location": "point"}]
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def test_the_catalog_gives_the_same_answers_from_the_manifest_and_from_the_index(tmp_path):
    manifest = _awkward(tmp_path)
    parsed = CaseCatalog(tmp_path, min_bytes=1 << 40)
    indexed = CaseCatalog(tmp_path, min_bytes=0)
    assert (parsed.route, indexed.route) == ("manifest", "index")
    assert len(parsed) == len(indexed) == 60
    assert list(parsed.samples) == list(indexed.samples) == [s["id"] for s in manifest["samples"]]
    assert list(parsed.splits) == list(indexed.splits) == ["train", "val", "empty"]
    for name in parsed.splits:
        assert parsed.splits[name] == indexed.splits[name], name
    # the order of the manifest's list, a repeated id kept, a stranger dropped
    assert indexed.splits["train"][:2] == ["case_0029", "case_0028"]
    assert indexed.splits["train"].count("case_0003") == 2
    assert "not-a-sample" not in indexed.splits["train"]
    assert "nope" not in indexed.splits and "case_0001" in indexed.samples
    assert "stranger" not in indexed.samples and 7 not in indexed.samples
    with pytest.raises(KeyError):
        indexed.splits["nope"]
    with pytest.raises(KeyError):
        indexed.samples["stranger"]
    assert dict(indexed.samples["case_0007"]) == dict(parsed.samples["case_0007"])
    assert parsed.header["name"] == indexed.header["name"] == "cases"
    assert indexed.header["stats"] == manifest["stats"]
    assert "samples" not in indexed.header and "splits" not in indexed.header
    queries = [
        {}, {"split": "train"}, {"where": {"speed": (0.2, 0.6)}},
        {"where": {"speed": (0.2, 0.6), "length": 2.0}, "split": "val"},
        {"where": {"angle": (None, 2.0)}, "limit": 5}, {"split": "empty"},
        {"where": {"speed": (0.9, None)}, "split": "train", "limit": 1},
    ]
    for query in queries:
        assert parsed.ids(**query) == indexed.ids(**query), query
    for catalog in (parsed, indexed):
        with pytest.raises(KeyError, match="no numeric parameter"):
            catalog.ids(where={"label": 1.0})
        with pytest.raises(KeyError, match="no split"):
            catalog.ids(split="nope")
    # the whole manifest stays one property away
    assert indexed.manifest == manifest and indexed.header is indexed.manifest
    indexed.close()


def test_the_catalog_chooses_the_route_by_the_size_of_the_manifest(tmp_path, monkeypatch):
    _dataset(tmp_path / "small", 20)
    _dataset(tmp_path / "large", 2000)
    assert (tmp_path / "small/manifest.json").stat().st_size < INDEX_MIN_BYTES
    assert (tmp_path / "large/manifest.json").stat().st_size > INDEX_MIN_BYTES
    assert CaseCatalog(tmp_path / "small").route == "manifest"
    assert not (tmp_path / "small" / INDEX_PATH).exists()
    assert CaseCatalog(tmp_path / "large", build=False).route == "manifest"
    assert not (tmp_path / "large" / INDEX_PATH).exists()
    large = CaseCatalog(tmp_path / "large")
    assert large.route == "index" and (tmp_path / "large" / INDEX_PATH).is_file()
    large.close()
    monkeypatch.setenv("FRONTIER_CASE_INDEX_MIN_BYTES", "0")
    assert index_min_bytes() == 0 and CaseCatalog(tmp_path / "small").route == "index"
    monkeypatch.setenv("FRONTIER_CASE_INDEX_MIN_BYTES", "not a number")
    assert index_min_bytes() == INDEX_MIN_BYTES
    # a manifest the index cannot hold is read as it is
    (tmp_path / "dup").mkdir()
    (tmp_path / "dup/manifest.json").write_text(json.dumps(
        {"format": "frontier-dataset", "samples": [{"id": "a", "path": "a"},
                                                   {"id": "a", "path": "b"}]}))
    duplicate = CaseCatalog(tmp_path / "dup", min_bytes=0)
    assert duplicate.route == "manifest" and len(duplicate) == 1


def test_an_exact_hash_decides_whether_the_index_answers(tmp_path):
    import hashlib

    _awkward(tmp_path)
    digest = hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()
    first = CaseCatalog(tmp_path, min_bytes=0, verify=digest)
    assert first.index is not None and first.index.built
    first.close()
    assert CaseIndex.find(tmp_path, verify="0" * 64, build=False) is None
    # same size, same modification time, other content: only the hash sees it
    path = tmp_path / "manifest.json"
    info = path.stat()
    text = path.read_text()
    path.write_text(text.replace('"name": "cases"', '"name": "casez"'))
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert path.stat().st_size == info.st_size
    assert case_index_status(tmp_path) == "fresh"  # the stamp cannot tell
    assert case_index_status(tmp_path, verify=True) == "stale"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    exact = CaseCatalog(tmp_path, min_bytes=0, verify=digest)
    assert exact.index is not None and exact.index.built
    assert exact.header["name"] == "casez"
    exact.close()


def _large_dataset(root, count: int = 1500):
    manifest = _dataset(root, count)
    for entry in manifest["samples"]:
        del entry["parameters"]["bad"]  # the validated manifest takes finite numbers
        entry["parameters"] = {k: v for k, v in entry["parameters"].items()
                               if isinstance(v, float)}
    manifest["splits"]["test"].remove("not-a-sample")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    assert (root / "manifest.json").stat().st_size > INDEX_MIN_BYTES
    return manifest


def test_a_large_dataset_is_listed_and_filtered_without_parsing_the_manifest(tmp_path):
    manifest = _large_dataset(tmp_path)
    expected = _expected(manifest, 0.25, 0.5, "train")
    dataset = Dataset(tmp_path)
    assert dataset._manifest is None, "a large manifest is not parsed when it is opened"
    assert dataset.select(where={"speed": (0.25, 0.5)}, split="train") == expected
    assert dataset.last_route == "index" and (tmp_path / INDEX_PATH).is_file()
    assert dataset._manifest is None

    again = Dataset(tmp_path)  # the index exists now: the cheap questions use it
    assert len(again) == 1500 and again.name == "cases"
    assert again.sample_ids == [s["id"] for s in manifest["samples"]]
    assert again.entry("case_0007").parameters["speed"] == 7 / 1500
    assert again.sample_dir("case_0007") == tmp_path / "samples/case_0007"
    with pytest.raises(KeyError):
        again.entry("stranger")
    assert again._manifest is None

    # the parsed manifest gives the same answers and then is the truth
    parsed = Dataset(tmp_path)
    assert len(parsed.manifest.samples) == 1500
    assert parsed.select(where={"speed": (0.25, 0.5)}, split="train") == expected
    assert parsed.last_route == "manifest"
    assert parsed.select(where={"length": 2.0}, limit=3) == [
        s["id"] for s in manifest["samples"] if s["geometry_params"]["length"] == 2.0][:3]
    with pytest.raises(KeyError, match="no numeric parameter"):
        parsed.select(where={"nope": 1.0})
    with pytest.raises(KeyError, match="no split"):
        parsed.select(split="nope")
    parsed.manifest.splits["train"] = ["case_0500"]  # not saved yet
    assert parsed.select(where={"speed": (0.25, 0.5)}, split="train") == ["case_0500"]
    parsed.save_manifest()
    assert case_index_status(tmp_path) == "stale"
    fresh = Dataset(tmp_path)
    assert fresh.select(where={"speed": (0.25, 0.5)}, split="train") == ["case_0500"]
    assert fresh.last_route == "index" and case_index_status(tmp_path) == "fresh"


def test_a_small_dataset_is_parsed_as_before(tmp_path):
    manifest = _dataset(tmp_path, 20)
    for entry in manifest["samples"]:
        entry["parameters"] = {"speed": entry["parameters"]["speed"]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    dataset = Dataset(tmp_path)
    assert dataset._manifest is not None
    assert dataset.select(where={"speed": (0.5, 1.0)}) == _expected(manifest, 0.5, 1.0)
    assert dataset.last_route == "manifest" and not (tmp_path / ".frontier").exists()
    (tmp_path / "manifest.json").write_text(json.dumps({**manifest, "format": "other"}))
    with pytest.raises(ValueError, match="unexpected dataset format"):
        Dataset(tmp_path)


def test_a_large_manifest_of_another_format_is_refused_when_opened(tmp_path):
    manifest = _large_dataset(tmp_path)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({**manifest, "format": "other"}, indent=2))
    with pytest.raises(ValueError, match="unexpected dataset format 'other'"):
        Dataset(tmp_path)
    # the format is not the first key: the manifest is parsed to find it
    moved = {k: v for k, v in manifest.items() if k != "format"} | {"format": "other"}
    path.write_text(json.dumps(moved, indent=2))
    with pytest.raises(ValueError, match="unexpected dataset format 'other'"):
        Dataset(tmp_path)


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
