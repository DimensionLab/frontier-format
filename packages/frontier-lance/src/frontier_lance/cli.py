# SPDX-License-Identifier: Apache-2.0
"""Command line: ``python -m frontier_lance <command>`` or ``frontier-lance <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import Any


def _print(value: Any) -> None:
    json.dump(value, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")


def _export(args: argparse.Namespace) -> None:
    from .store import export_dataset

    _print(asdict(export_dataset(args.dataset, args.export, keys=args.key or None)))


def _info(args: argparse.Namespace) -> None:
    from .store import LanceDatasetReader

    reader = LanceDatasetReader(args.export)
    _print({
        "name": reader.name,
        "samples": len(reader),
        "parameters": reader.parameter_columns,
        "arrays": {k: {"dtype": v.dtype, "row_shape": v.tail, "rows": v.rows}
                   for k, v in reader.arrays.items()},
        "versions": [v["version"] for v in reader.versions()],
        "bytes": reader.size_bytes(),
    })


def _scan(args: argparse.Namespace) -> None:
    from .store import LanceDatasetReader

    _print(LanceDatasetReader(args.export).scan(args.where, limit=args.limit).to_pylist())


def _index(args: argparse.Namespace) -> None:
    from .index import CaseIndex

    index = CaseIndex.build(
        args.source, args.database, table=args.table, geometry=not args.no_geometry,
        overwrite=args.overwrite,
    )
    _print({"cases": len(index), "vector_columns": index.vector_columns,
            "parameters": index.parameter_names})


def _nearest(args: argparse.Namespace) -> None:
    from .index import CaseIndex

    index = CaseIndex.open(args.database, args.table)
    parameters = None
    if args.parameter:
        parameters = {}
        for text in args.parameter:
            name, separator, value = text.partition("=")
            if not separator:
                raise SystemExit(f"--parameter needs name=value, got {text!r}")
            parameters[name] = float(value)
    if (args.case is None) == (parameters is None):
        raise SystemExit("Give a case id or --parameter name=value for every parameter")
    _print(index.nearest(args.case, parameters=parameters, by=args.by, k=args.k, where=args.where))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="frontier-lance",
        description="Lance storage and case search for Frontier datasets",
    )
    commands = root.add_subparsers(dest="command", required=True)

    export = commands.add_parser("export", help="Write a Frontier dataset as a Lance export")
    export.add_argument("dataset", help="Frontier dataset directory (it is only read)")
    export.add_argument("export", help="New directory for the Lance export")
    export.add_argument("--key", action="append", help="Export only this array key; repeatable")
    export.set_defaults(run=_export)

    info = commands.add_parser("info", help="Describe a Lance export")
    info.add_argument("export")
    info.set_defaults(run=_info)

    scan = commands.add_parser("scan", help="List the samples of an export that pass a filter")
    scan.add_argument("export")
    scan.add_argument("--where", help="SQL filter, for example \"inlet_velocity > 1.0\"")
    scan.add_argument("--limit", type=int)
    scan.set_defaults(run=_scan)

    index = commands.add_parser("index", help="Build a case index")
    index.add_argument("source", help="Frontier dataset directory or Lance export")
    index.add_argument("database", help="LanceDB directory for the index")
    index.add_argument("--table", default="cases")
    index.add_argument("--no-geometry", action="store_true",
                       help="Index the parameters only; do not read the points")
    index.add_argument("--overwrite", action="store_true")
    index.set_defaults(run=_index)

    nearest = commands.add_parser("nearest", help="Find the cases nearest to a case")
    nearest.add_argument("database")
    nearest.add_argument("case", nargs="?", help="Id of a case in the index")
    nearest.add_argument("--parameter", action="append", metavar="NAME=VALUE",
                         help="Search by raw parameter values instead of a case id")
    nearest.add_argument("--table", default="cases")
    nearest.add_argument("--by", choices=["vector", "parameters", "geometry", "embedding"])
    nearest.add_argument("-k", type=int, default=5)
    nearest.add_argument("--where", help="SQL filter, for example \"split = 'train'\"")
    nearest.set_defaults(run=_nearest)
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    try:
        args.run(args)
    except (ImportError, FileNotFoundError, FileExistsError, KeyError, ValueError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        raise SystemExit(f"frontier-lance: {message}") from exc
