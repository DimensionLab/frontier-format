# SPDX-License-Identifier: Apache-2.0
"""The compression level of the writers is a setting. Every level reads the same values."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from arrayroute.engine_check import zarr_arrays
from arrayroute.session import LocalReadSession
from frontier_data import DatasetWriter, direct_write
from frontier_data.dataset import (
    COMPRESSION_LEVEL,
    COMPRESSION_LEVEL_ENV,
    compression,
    compression_level,
)
from frontier_data.mesh import make_box_mesh
from frontier_data.synthetic import write_synthetic_dataset


def levels(root: Path) -> set[int]:
    """The Blosc level in the metadata of every compressed array under ``root``."""
    found = set()
    for path, _ in zarr_arrays(root):
        for codec in json.loads((path / "zarr.json").read_text())["codecs"]:
            if codec["name"] == "blosc":
                assert codec["configuration"]["cname"] == "zstd"
                assert codec["configuration"]["shuffle"] == "shuffle"
                found.add(codec["configuration"]["clevel"])
            for inner in codec.get("configuration", {}).get("codecs", []):
                if inner["name"] == "blosc":
                    found.add(inner["configuration"]["clevel"])
    return found


def write(root: Path, **options) -> None:
    writer = DatasetWriter(root, "boxes", **options)
    for subdivisions in (4, 6):
        mesh = make_box_mesh(subdivisions=subdivisions)
        mesh.point_fields["p"] = np.linspace(0, 1, mesh.n_points, dtype=np.float32)[:, None]
        writer.write_surface_sample(f"box_{subdivisions}", {0: mesh})
    writer.finalize()


def size(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("c.*") if p.is_file())


def test_the_default_is_level_5_and_the_setting_changes_it(tmp_path, monkeypatch):
    assert COMPRESSION_LEVEL == 5 and compression_level() == 5
    write(tmp_path / "default")
    assert levels(tmp_path / "default") == {5}
    with compression(3):
        assert compression_level() == 3
        write(tmp_path / "three")
        with compression(None):  # nothing changes
            assert compression_level() == 3
        with compression(1):
            assert compression_level() == 1
        assert compression_level() == 3
    assert compression_level() == 5
    assert levels(tmp_path / "three") == {3}
    monkeypatch.setenv(COMPRESSION_LEVEL_ENV, "1")
    assert compression_level() == 1
    write(tmp_path / "one")
    assert levels(tmp_path / "one") == {1}
    with compression(9):  # the block wins over the environment
        write(tmp_path / "nine")
    assert levels(tmp_path / "nine") == {9}
    assert size(tmp_path / "nine") <= size(tmp_path / "one")
    for bad in ("ten", "10", "-1", "2.5"):
        monkeypatch.setenv(COMPRESSION_LEVEL_ENV, bad)
        with pytest.raises(ValueError, match="FRONTIER_COMPRESSION_LEVEL"):
            compression_level()
    monkeypatch.delenv(COMPRESSION_LEVEL_ENV)
    wrong: list[Any] = [10, -1, True, "x"]
    for bad in wrong:
        with pytest.raises(ValueError, match="compression level"), compression(bad):
            pass


def test_the_level_of_a_block_belongs_to_its_thread(tmp_path):
    seen = {}

    def other() -> None:
        seen["other"] = compression_level()

    with compression(2):
        thread = threading.Thread(target=other)
        thread.start()
        thread.join()
        seen["here"] = compression_level()
    assert seen == {"other": 5, "here": 2}


@pytest.mark.parametrize("direct", ["1", "0"])
@pytest.mark.parametrize("kind", ["surface", "mesh", "grid"])
def test_every_level_reads_the_same_in_every_engine(tmp_path, monkeypatch, kind, direct):
    pytest.importorskip("zarrista")
    pytest.importorskip("tensorstore")
    monkeypatch.setenv(direct_write.DIRECT_ENV, direct)

    def arrays(root: Path, engine: str) -> dict[str, bytes]:
        session = LocalReadSession(engine, buffer_bytes=1 << 30)
        out = {}
        for path, _ in zarr_arrays(root):
            reader = session.open(path, "")
            whole = tuple(slice(None) for _ in reader.backend.spec.shape)
            out[path.relative_to(root).as_posix()] = np.asarray(reader.read(whole)).tobytes()
        return out

    expected = None
    for level in (0, 1, 3, 5, 9):
        root = tmp_path / f"level-{level}"
        with compression(level):
            write_synthetic_dataset(root, kind, n_samples=1, n_steps=3,
                                    size=6 if kind == "surface" else 12 if kind == "grid" else 40)
        assert levels(root) == {level}
        for engine in ("zarr-python", "zarrista", "auto", "tensorstore"):
            read = arrays(root, engine)
            expected = expected or read
            assert read == expected, (level, engine)
    assert expected


def test_the_connector_writer_uses_the_same_setting(monkeypatch):
    convert = pytest.importorskip("frontier_connectors.convert")
    assert convert.compression_level() == 5
    monkeypatch.setenv(COMPRESSION_LEVEL_ENV, "2")
    assert convert.compression_level() == 2
    with compression(7):
        assert convert.compression_level() == 7
        assert convert._compressors()[0].clevel == 7
