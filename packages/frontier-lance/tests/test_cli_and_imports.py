# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys

import pytest


def test_package_imports_without_lance():
    """Importing the package and its modules must not import the native packages."""
    code = (
        "import sys\n"
        "import frontier_lance, frontier_lance.store, frontier_lance.adapter\n"
        "import frontier_lance.index, frontier_lance.tables, frontier_lance.loader\n"
        "import frontier_lance.cli\n"
        "loaded = [m for m in ('lance', 'lancedb', 'pyarrow', 'torch') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_lance_is_reported_with_the_install_command(monkeypatch, tmp_path):
    from frontier_lance import _deps

    monkeypatch.setitem(sys.modules, "lance", None)
    monkeypatch.setitem(sys.modules, "lancedb", None)
    with pytest.raises(ImportError, match=r"frontier-lance\[lance\]"):
        _deps.require_lance()
    with pytest.raises(ImportError, match=r"frontier-lance\[lance\]"):
        _deps.require_lancedb()


def test_command_line_export_index_nearest(surface_dataset, tmp_path, capsys):
    pytest.importorskip(
        "lancedb", reason="lancedb is not installed: pip install 'frontier-lance[lance]'",
    )
    pytest.importorskip(
        "lance", reason="pylance is not installed: pip install 'frontier-lance[lance]'",
    )
    from frontier_lance.cli import main

    root, truth = surface_dataset
    export, database = str(tmp_path / "export"), str(tmp_path / "db")
    main(["export", str(root), export])
    assert json.loads(capsys.readouterr().out)["samples"] == len(truth)
    main(["info", export])
    info = json.loads(capsys.readouterr().out)
    assert info["arrays"]["surface.zarr/points"]["row_shape"] == [3]
    main(["scan", export, "--where", "inlet_velocity > 1.6"])
    assert [r["id"] for r in json.loads(capsys.readouterr().out)] == ["case_05"]
    main(["index", export, database])
    assert json.loads(capsys.readouterr().out)["cases"] == len(truth)
    main(["nearest", database, "case_00", "-k", "2", "--where", "split = 'train'"])
    found = json.loads(capsys.readouterr().out)
    assert len(found) == 2 and found[0]["id"] == "case_01"
    main(["nearest", database, "--parameter", "inlet_velocity=1.0",
          "--parameter", "inlet_temperature=280", "-k", "1"])
    assert json.loads(capsys.readouterr().out)[0]["id"] == "case_02"
    with pytest.raises(SystemExit, match="exists"):
        main(["export", str(root), export])
