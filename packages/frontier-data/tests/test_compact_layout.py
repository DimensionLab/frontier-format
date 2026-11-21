# SPDX-License-Identifier: Apache-2.0
"""The compact layout (format version 2) holds the same data as the expanded one.

Every dataset kind the writers produce is written in the expanded layout, read, compacted
and read again with each engine. The arrays must be equal bit for bit, the dataset must
validate, and expanding must give back the first files byte for byte.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from arrayroute.consolidated import StaleStoreLayout, clear_cache
from arrayroute.engine_check import check_tree, zarr_arrays
from arrayroute.session import LocalReadSession
from frontier_data import Dataset, DatasetWriter, validate_dataset
from frontier_data.arrays import GridLayoutPolicy
from frontier_data.layout import (
    CompactStoreError,
    compact_dataset,
    compact_store,
    dataset_layout,
    expand_dataset,
    expand_store,
    open_for_write,
    require_expanded,
    store_layout,
    writable_store,
)
from frontier_data.mesh import make_box_mesh
from frontier_data.synthetic import write_synthetic_dataset
from frontier_data.versions import GATE_TAG, VersionStore

pytest.importorskip("zarrista")
pytest.importorskip("tensorstore")

ENGINES = ("zarr-python", "zarrista", "auto", "tensorstore")
KINDS = ("grid", "mesh", "point_cloud", "surface", "steady", "sharded")


def _steady(root: Path) -> None:
    def surface(subdivisions: int):
        mesh = make_box_mesh(subdivisions=subdivisions)
        mesh.point_fields["p"] = np.linspace(-1, 1, mesh.n_points, dtype=np.float32)[:, None]
        mesh.cell_fields["wss"] = np.ones((mesh.n_faces, 3), np.float32) * subdivisions
        # an array of zeros has no stored chunk: only its metadata says it exists
        mesh.cell_fields["zero"] = np.zeros((mesh.n_faces, 1), np.float32)
        return mesh

    writer = DatasetWriter(root, "steady")
    for subdivisions in (2, 3, 5):
        levels = {0: surface(subdivisions), 1: surface(subdivisions - 1)}
        writer.write_surface_sample(f"box_{subdivisions}", levels,
                                    parameters={"n": float(subdivisions)})
    writer.finalize()


def _sharded(root: Path) -> None:
    values = np.random.default_rng(3).normal(size=(6, 16, 12, 10, 2)).astype(np.float32)
    writer = DatasetWriter(root, "sharded")
    writer.write_grid_sample(
        "volume", fields={"velocity": values}, times=np.arange(6.0), spacing=[1.0, 1.0, 1.0],
        static={"wet": np.ones((16, 12, 10), bool)},
        signals={"force": np.arange(18.0, dtype=np.float32).reshape(6, 3)},
        storage_layout=GridLayoutPolicy(chunk_bytes=4096, shard_bytes=32768),
    )
    writer.finalize()


def make(root: Path, kind: str) -> Path:
    if kind == "steady":
        _steady(root)
    elif kind == "sharded":
        _sharded(root)
    else:
        write_synthetic_dataset(root, kind, n_samples=2, n_steps=4,
                                size=6 if kind == "surface" else 12 if kind == "grid" else 40)
    return root


def tree(root: Path) -> dict[str, str]:
    """Relative path to SHA-256 of every file of a dataset outside its caches."""
    found = {}
    for directory, names, files in os.walk(root):
        names[:] = [n for n in names if n != ".frontier"]
        for name in files:
            path = Path(directory) / name
            found[path.relative_to(root).as_posix()] = hashlib.sha256(
                path.read_bytes()).hexdigest()
    return found


def arrays(root: Path, engine: str) -> dict[str, tuple]:
    """Every array of a dataset read whole: path to (dtype, shape, bytes)."""
    session = LocalReadSession(engine, buffer_bytes=1 << 30)
    out = {}
    for store in sorted(root.glob("samples/*/*.zarr")):
        keys = sorted(path.relative_to(store).as_posix() for path, _ in zarr_arrays(store))
        for key in keys:
            reader = session.open(store, key)
            value = np.asarray(reader.read(tuple(slice(None) for _ in reader.backend.spec.shape)))
            out[f"{store.relative_to(root).as_posix()}/{key}"] = (
                value.dtype.str, value.shape, value.tobytes())
    return out


@pytest.mark.parametrize("kind", KINDS)
def test_compact_datasets_hold_the_same_arrays_in_every_engine(tmp_path, kind):
    root = make(tmp_path / "data", kind)
    first_files = tree(root)
    expected = arrays(root, "zarr-python")
    assert expected, "the dataset has arrays"
    before = dataset_layout(root)
    assert before["layout"] == "expanded" and before["version"] == 1

    report = compact_dataset(root)
    clear_cache()
    after = dataset_layout(root)
    assert after["layout"] == "compact" and after["version"] == 2
    assert report["files_after"] < report["files_before"]
    # one metadata file per store, and no chunk file changed
    metadata = [p for p in tree(root) if p.endswith("/zarr.json")]
    assert len(metadata) == len(list(root.glob("samples/*/*.zarr")))
    chunks = {p: h for p, h in first_files.items() if ".zarr/" in p and not p.endswith(".json")}
    assert {p: h for p, h in tree(root).items() if p in chunks} == chunks

    for engine in ENGINES:
        assert arrays(root, engine) == expected, engine
    checked = check_tree(root, engines=("zarrista", "auto", "tensorstore"))
    assert checked["arrays"] == len(expected)
    for array in checked["results"]:
        for engine, entry in array["engines"].items():
            assert entry["status"] == "same", (array["path"], engine, entry)
        assert array["engines"]["auto"]["used"] == "zarrista", array["path"]

    validation = validate_dataset(root, deep=True)
    assert validation.ok, validation.errors

    restored = expand_dataset(root)
    clear_cache()
    assert restored["written_files"] == report["removed_files"]
    assert tree(root) == first_files  # byte for byte, the manifest included
    assert dataset_layout(root)["layout"] == "expanded"


@pytest.mark.parametrize("kind", KINDS)
def test_the_sample_reader_gives_the_same_values_in_both_layouts(tmp_path, kind):
    root = make(tmp_path / "data", kind)

    def snapshot() -> dict:
        dataset = Dataset(root)
        out = {"ids": dataset.sample_ids, "transient": dataset.is_transient}
        for sid in dataset.sample_ids:
            sample = dataset.sample(sid)
            names = sample.field_names()
            out[sid] = {
                "kind": sample.kind, "names": names, "n_steps": sample.n_steps,
                "static": sample.static_names, "signals": sample.signal_names,
                "attrs": {k: v for k, v in sample.attrs.items() if k != "frontier_layout"},
                "fields": {n: np.asarray(sample.field(n)).tobytes() for n in names},
                "dims": {n: sample.dims(n) for n in names},
            }
            if sample.kind == "surface":
                out[sid]["levels"] = dataset.lod_levels(sid)
                surface = dataset.surface(sid)
                out[sid]["points"] = surface.points.tobytes()
                out[sid]["faces"] = surface.faces.tobytes()
        return out

    expected = snapshot()
    compact_dataset(root)
    clear_cache()
    assert snapshot() == expected


def test_compaction_is_repeatable_and_folds_in_new_node_files(tmp_path):
    import zarr

    root = make(tmp_path / "data", "steady")
    store = root / "samples/box_3/surface.zarr"
    compact_store(store)
    first = (store / "zarr.json").read_bytes()
    assert store_layout(store) == "compact"
    compact_store(store)
    assert (store / "zarr.json").read_bytes() == first  # nothing to do the second time

    # A writer that does not know the layout adds an array in place: it writes a node file.
    group = zarr.open_group(str(store), mode="r+")
    added = np.arange(12, dtype=np.float32).reshape(4, 3)
    group.create_array("fields/extra", shape=added.shape, dtype=added.dtype)[...] = added
    assert store_layout(store) == "mixed"
    clear_cache()
    for engine in ENGINES:
        session = LocalReadSession(engine)
        assert np.array_equal(session.read(store, "fields/extra", (slice(None), slice(None))),
                              added), engine
    compact_store(store)
    clear_cache()
    assert store_layout(store) == "compact"
    assert np.array_equal(
        LocalReadSession().read(store, "fields/extra", (slice(None), slice(None))), added)
    assert "fields/extra" in json.loads((store / "zarr.json").read_text())[
        "consolidated_metadata"]["metadata"]


def test_a_node_file_wins_over_the_root_file(tmp_path):
    import zarr

    root = make(tmp_path / "data", "steady")
    store = root / "samples/box_2/surface.zarr"
    compact_store(store)
    clear_cache()
    replaced = np.full((7, 1), 3.5, np.float32)
    group = zarr.open_group(str(store), mode="r+")
    group.create_array("fields/p", shape=replaced.shape, dtype=replaced.dtype,
                       overwrite=True)[...] = replaced
    clear_cache()
    for engine in ENGINES:
        assert np.array_equal(
            LocalReadSession(engine).read(store, "fields/p", (slice(None), slice(None))),
            replaced), engine


def test_a_change_that_the_root_file_does_not_describe_is_refused(tmp_path):
    root = make(tmp_path / "data", "steady")
    compact_dataset(root)
    clear_cache()
    store = root / "samples/box_5/surface.zarr"
    # an array of zeros has no directory in the compact layout and still reads as zeros
    zero = LocalReadSession().read(store, "cell_fields/zero", (slice(None), slice(None)))
    assert zero.shape[1] == 1 and not zero.any()
    assert not (store / "cell_fields/zero").exists()

    os.rename(store / "cell_fields/wss", store / "cell_fields/shear")  # a rename in place
    clear_cache()
    for engine in ENGINES:
        with pytest.raises(StaleStoreLayout, match="changed after"):
            LocalReadSession(engine).open(store, "cell_fields/wss")
    with pytest.raises(StaleStoreLayout, match="its directory is missing"):
        compact_store(store)
    with pytest.raises(StaleStoreLayout):
        expand_store(store)
    validation = validate_dataset(root)
    assert not validation.ok
    assert any("storage layout" in str(error) for error in validation.errors)


def test_a_writer_can_finish_a_dataset_in_the_compact_layout(tmp_path, monkeypatch):
    def write(root: Path, **options) -> None:
        writer = DatasetWriter(root, "boxes", **options)
        mesh = make_box_mesh(subdivisions=3)
        mesh.point_fields["p"] = np.ones((mesh.n_points, 1), np.float32)
        writer.write_surface_sample("a", {0: mesh})
        manifest = writer.finalize()
        assert manifest.version == json.loads((root / "manifest.json").read_text())["version"]

    write(tmp_path / "default")
    assert dataset_layout(tmp_path / "default")["layout"] == "expanded"
    write(tmp_path / "asked", layout="compact")
    assert dataset_layout(tmp_path / "asked")["layout"] == "compact"
    assert Dataset(tmp_path / "asked").manifest.version == 2
    monkeypatch.setenv("FRONTIER_DATASET_LAYOUT", "compact")
    write(tmp_path / "environment")
    assert dataset_layout(tmp_path / "environment")["layout"] == "compact"
    assert np.array_equal(Dataset(tmp_path / "environment").surface("a").points,
                          Dataset(tmp_path / "default").surface("a").points)
    with pytest.raises(ValueError, match="layout must be one of"):
        DatasetWriter(tmp_path / "bad", "x", layout="zip")
    monkeypatch.setenv("FRONTIER_DATASET_LAYOUT", "zip")
    with pytest.raises(ValueError, match="FRONTIER_DATASET_LAYOUT"):
        DatasetWriter(tmp_path / "bad2", "x")


def test_a_versioned_dataset_keeps_its_history_and_its_gate(tmp_path):
    root = make(tmp_path / "data", "steady")
    store = VersionStore(root)
    baseline = store.init()
    store.tag(GATE_TAG, baseline.id)
    files_before = dataset_layout(root)

    report = compact_dataset(root)
    clear_cache()
    store = VersionStore(root)
    head = store.version("HEAD")
    assert report["version"] == head.id != baseline.id
    assert head.parent == baseline.id
    assert store.gate_status()["train_ready"], "no array changed: the gate still holds"
    assert store.status().clean
    assert head.op_record is not None
    record = store.record(head.op_record)
    assert record is not None
    assert record["op"] == "prep.layout" and record["params"] == {"layout": "compact"}
    after = dataset_layout(root)
    assert after["version_store"] == "compact" and after["tree_files"] == 0
    assert after["files"] < files_before["files"]
    assert not (root / ".frontier/trees").exists()

    # both versions can be listed, compared and checked out
    assert store.flatten(store.version(baseline.id))
    difference = store.diff(baseline.id, head.id)
    assert all(not entry["arrays"] for entry in difference["samples"]["modified"].values())
    expected = Dataset(root).surface("box_3").points.copy()
    store.checkout(baseline.id)
    clear_cache()
    assert store_layout(root / "samples/box_3/surface.zarr") == "expanded"
    assert np.array_equal(Dataset(root).surface("box_3").points, expected)
    store.checkout(head.id)
    clear_cache()
    assert store_layout(root / "samples/box_3/surface.zarr") == "compact"

    # a later version stores its sample trees in the one file
    meta = root / "samples/box_3/meta.json"
    changed = json.loads(meta.read_text())
    changed["solver"] = "edited"
    tmp = meta.with_suffix(".tmp")
    tmp.write_text(json.dumps(changed))
    os.replace(tmp, meta)
    later = store.commit("edit")
    assert later is not None and not (root / ".frontier/trees").exists()
    assert store.flatten(store.version(later.id))["samples/box_3/meta.json"]
    assert store.gc()["removed_trees"] == 0

    restored = expand_dataset(root)
    clear_cache()
    store = VersionStore(root)
    assert restored["version"] == store.head
    assert dataset_layout(root)["version_store"] == "expanded"
    assert len(store.log()) == 4
    assert validate_dataset(root).ok


def test_a_changed_array_does_not_keep_the_gate(tmp_path):
    root = make(tmp_path / "data", "steady")
    store = VersionStore(root)
    baseline = store.init()
    store.tag(GATE_TAG, baseline.id)
    assert store._same_arrays(baseline, baseline)
    shutil.rmtree(root / "samples/box_2/surface.zarr/cell_fields/wss")
    changed = store.commit("drop an array")
    assert changed is not None and not store._same_arrays(baseline, changed)


def test_the_commands_report_and_convert_the_layout(tmp_path):
    from typer.testing import CliRunner

    from frontier_data.cli import app

    root = make(tmp_path / "data", "steady")
    runner = CliRunner()
    shown = json.loads(runner.invoke(app, ["layout", str(root), "--json"]).stdout)
    assert shown["layout"] == "expanded" and shown["version"] == 1
    assert shown["stores"] == {"expanded": 3, "compact": 0, "mixed": 0}
    done = runner.invoke(app, ["compact", str(root), "--json"])
    assert done.exit_code == 0, done.output
    report = json.loads(done.stdout)
    assert report["files_after"] < report["files_before"] and report["stores"] == 3
    assert "compact layout" in runner.invoke(app, ["layout", str(root)]).stdout
    assert runner.invoke(app, ["validate", str(root)]).exit_code == 0
    again = json.loads(runner.invoke(app, ["compact", str(root), "--json"]).stdout)
    assert again["files_after"] == again["files_before"] == report["files_after"]
    back = runner.invoke(app, ["expand", str(root), "--workers", "2"])
    assert back.exit_code == 0 and "expanded layout" in back.stdout
    assert json.loads(runner.invoke(app, ["layout", str(root), "--json"]).stdout)[
        "layout"] == "expanded"
    failed = runner.invoke(app, ["compact", str(tmp_path / "missing")])
    assert failed.exit_code != 0


def test_a_version_1_manifest_with_a_compact_store_does_not_validate(tmp_path):
    root = make(tmp_path / "data", "steady")
    compact_store(root / "samples/box_2/surface.zarr")  # the manifest still says version 1
    clear_cache()
    report = validate_dataset(root)
    assert not report.ok
    assert any("needs manifest version 2" in str(error) for error in report.errors)
    assert dataset_layout(root)["layout"] == "mixed"


def test_a_writer_that_extends_a_store_expands_it_and_a_commit_compacts_it_again(tmp_path):
    from frontier_data.lod import add_mesh_lods

    root = tmp_path / "data"
    # large enough for a coarser level to exist
    write_synthetic_dataset(root, "mesh", n_samples=1, n_steps=2, size=30000)
    store = VersionStore(root)
    store.init()
    compact_dataset(root)
    clear_cache()
    sid = Dataset(root).sample_ids[0]
    mesh = root / "samples" / sid / "mesh.zarr"
    assert store_layout(mesh) == "compact"
    before = arrays(root, "auto")

    done = add_mesh_lods(root, (1, 2, 3), force=True)
    clear_cache()
    assert done[sid] and store_layout(mesh) == "expanded"  # node files for the new arrays
    after = arrays(root, "auto")
    assert {key: value for key, value in after.items() if "/lod/" not in key} == {
        key: value for key, value in before.items() if "/lod/" not in key}
    assert any("/lod/" in key for key in after)

    version = VersionStore(root).commit("levels of detail")
    clear_cache()
    assert version is not None and store_layout(mesh) == "compact"
    assert arrays(root, "auto") == after
    assert arrays(root, "tensorstore") == after
    assert validate_dataset(root).ok


def test_a_commit_refuses_a_compact_store_that_lost_an_array(tmp_path):
    root = make(tmp_path / "data", "steady")
    store = VersionStore(root)
    store.init()
    compact_dataset(root)
    clear_cache()
    shutil.rmtree(root / "samples/box_3/surface.zarr/cell_fields/wss")
    # something else changes too, so that the store is not compact any more
    extra = root / "samples/box_3/surface.zarr/extra"
    extra.mkdir()
    (extra / "zarr.json").write_text(json.dumps(
        {"attributes": {}, "zarr_format": 3, "node_type": "group"}))
    with pytest.raises(StaleStoreLayout, match="its directory is missing"):
        VersionStore(root).commit("a removal the root file does not know")


def _files(store: Path) -> dict[str, tuple[int, int]]:
    return {path.relative_to(store).as_posix(): (path.stat().st_ino, path.stat().st_mtime_ns)
            for path in sorted(store.rglob("*")) if path.is_file()}


@pytest.mark.parametrize("layout", ["expanded", "compact"])
def test_a_change_in_place_goes_through_one_helper_in_both_layouts(tmp_path, layout):
    """Replace, add and remove an array of a store: the next reader sees the change, and a
    commit of a compact dataset leaves a compact store."""
    root = make(tmp_path / "data", "steady")
    store = VersionStore(root)
    store.init()
    if layout == "compact":
        compact_dataset(root)
    surface = root / "samples/box_3/surface.zarr"
    assert store_layout(surface) == layout
    before = _files(surface)

    assert writable_store(surface) == surface
    assert store_layout(surface) == "expanded"
    if layout == "expanded":
        assert _files(surface) == before  # nothing is written for an expanded store
    group = open_for_write(surface)
    values = np.asarray(group["fields/p"][...]) * 2
    shutil.rmtree(surface / "fields/p")
    group["fields"].create_array("p", data=values)
    group["fields"].create_array("added", data=values + 1)
    shutil.rmtree(surface / "cell_fields/zero")
    clear_cache()

    def read() -> dict[str, np.ndarray]:
        sample = Dataset(root).sample("box_3")
        assert {"added", "p"} <= set(sample.field_names("point"))
        assert "zero" not in sample.field_names("cell")
        return {name: sample.field(name, location="point") for name in ("added", "p")}

    found = read()
    np.testing.assert_array_equal(found["p"], values)
    np.testing.assert_array_equal(found["added"], values + 1)
    assert VersionStore(root).commit("a change in place") is not None
    clear_cache()
    assert store_layout(surface) == layout
    after = read()
    assert all(np.array_equal(after[name], found[name]) for name in found)

    with pytest.raises(ValueError, match="mode r\\+ or a"):
        open_for_write(surface, mode="w")
    # a path that is not a store yet is left alone
    assert writable_store(tmp_path / "new.zarr") == tmp_path / "new.zarr"
    assert not (tmp_path / "new.zarr").exists()


def test_a_tool_that_needs_the_expanded_layout_says_how_to_get_it(tmp_path):
    from frontier_data.storage_layout import repack_dataset

    root = make(tmp_path / "data", "grid")
    store = sorted(root.glob("samples/*/grid.zarr"))[0]
    require_expanded(store, "a repack of the chunk files")  # an expanded store: no error
    compact_dataset(root)
    with pytest.raises(CompactStoreError, match="frontier-data expand DATASET") as refused:
        require_expanded(store, "a repack of the chunk files")
    assert "a repack of the chunk files" in str(refused.value)
    assert "compact layout" in str(refused.value)
    with pytest.raises(CompactStoreError, match="frontier-data expand"):
        repack_dataset(root, tmp_path / "repacked")
    assert not (tmp_path / "repacked").exists()
    expand_dataset(root)
    repack_dataset(root, tmp_path / "repacked")
    assert validate_dataset(tmp_path / "repacked").ok


def test_a_sample_store_is_opened_for_a_change_only_through_the_helper():
    """A new place that opens a store with ``r+`` or ``a`` would write stale metadata into
    a compact store. The known places open a store that they created a moment before."""
    import re

    packages = Path(__file__).resolve().parents[2]
    if not (packages / "frontier-prep" / "src").is_dir():
        pytest.skip("the other packages are not part of this checkout")
    in_place = re.compile(
        r"""zarr\.open(?:_group|_array)?\((?:(?!zarr\.open).){0,200}?mode\s*=\s*["'](?:r\+|a)["']""",
        re.DOTALL)
    found = {
        path.relative_to(packages).as_posix()
        for path in packages.glob("frontier*/src/**/*.py")
        if in_place.search(path.read_text(encoding="utf-8"))
    }
    assert found == {
        "frontier-data/src/frontier_data/arrays.py",       # the store of the sample it writes
        "frontier-data/src/frontier_data/dataset.py",      # the same, after a direct write
        "frontier-data/src/frontier_data/predictions.py",  # a new prediction store
    }
    helper = (packages / "frontier-data/src/frontier_data/layout.py").read_text(encoding="utf-8")
    assert "zarr.open_group(str(writable_store(store)), mode=mode)" in helper
