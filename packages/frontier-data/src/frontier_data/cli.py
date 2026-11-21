# SPDX-License-Identifier: Apache-2.0
"""``python -m frontier_data`` command line interface (typer + rich)."""

from __future__ import annotations

import json
import logging
import time
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.table import Table

from frontier_data import joblog
from frontier_data.pipeline import PipelineEvent

app = typer.Typer(
    help="Ingest, inspect, validate and version Frontier datasets",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
ingest_app = typer.Typer(
    help="Download a public dataset and convert it to the Frontier dataset format",
    no_args_is_help=True,
)
app.add_typer(ingest_app, name="ingest")
from frontier_data.cli_versions import versions_app  # noqa: E402

app.add_typer(versions_app, name="versions")
console = joblog.console("frontier_data")


@app.command("data-adapters")
def data_adapters_command(
    json_output: Annotated[
        bool, typer.Option("--json", help="Machine-readable capabilities")
    ] = False,
) -> None:
    """List installed data engines on this executor without loading their native libraries."""
    from frontier_plugins.data_adapters import catalog

    rows = catalog()
    if json_output:
        typer.echo(json.dumps({"adapters": rows, "scope": "current executor"}, indent=2))
        return
    if not rows:
        typer.echo("No data adapters installed in this executor's Python environment.")
        return
    table = Table("Adapter", "Stages", "Devices", "Availability")
    for row in rows:
        capabilities = row.get("capabilities", {})
        table.add_row(
            f"{row['plugin'] or 'unknown'}/{row['adapter']}",
            ", ".join(capabilities.get("stages", [])),
            ", ".join(capabilities.get("devices", [])),
            "Installed; runtime untested" if row["available"] else "; ".join(row["problems"]),
        )
    console.print(table)
    typer.echo("Use query-field for a Frontier dataset or query-array for a source array.")


def _adapter_id(value: str) -> tuple[str, str]:
    parts = value.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("Use plugin/adapter from frontier-data data-adapters")
    return parts[0], parts[1]


class ExportCasting(StrEnum):
    safe = "safe"
    same_kind = "same_kind"
    unsafe = "unsafe"


@app.command("query-array")
def query_array(
    store: Path,
    array_path: str,
    adapter: Annotated[str, typer.Option(help="Installed read adapter, e.g. frontier-data/hdf5")],
    dimension: Annotated[list[str], typer.Option(help="One name per axis, in storage order")],
    units: Annotated[str, typer.Option(help="Declared field units, e.g. Pa or m/s")],
    association: Annotated[str, typer.Option(help="Declared association, e.g. node or cell")],
    select: Annotated[list[str] | None, typer.Option(help="Named index/slice")] = None,
    budget_mib: Annotated[int, typer.Option(min=1)] = 128,
    max_output_mib: Annotated[int, typer.Option(min=1)] = 1024,
    out: Annotated[Path | None, typer.Option(help="Write .npy; omit to inspect read costs")] = None,
    out_dtype: Annotated[
        str | None, typer.Option(help="Export dtype; use with --out or --explain-export")
    ] = None,
    casting: Annotated[
        ExportCasting, typer.Option(help="safe rejects precision loss; same_kind/unsafe permit it")
    ] = ExportCasting.safe,
    explain_export: Annotated[
        bool, typer.Option(help="Inspect export size, buffers and extents; no payload reads")
    ] = False,
    export_plan_tiles: Annotated[
        int, typer.Option(min=1, help="Maximum tiles examined by --explain-export")
    ] = 4096,
) -> None:
    """Select an immutable local source array before importing a complete dataset.

    Supply dimensions, units and association from the source's scientific schema.
    These declarations are recorded, not inferred or converted. Keep the source
    unchanged while reading. This command does not create a snapshot.
    """
    from frontier_data.query import ArrayFieldReader, parse_selectors

    try:
        plugin, name = _adapter_id(adapter)
        source = {"store": str(store.resolve()), "array_path": array_path}
        with ArrayFieldReader.from_plugin(
            plugin, name, source, dimensions=tuple(dimension), units=units,
            association=association, buffer_bytes=budget_mib << 20,
        ) as reader:
            _query_field_output(
                reader, parse_selectors(select or []), None, array_path, adapter,
                out, max_output_mib,
                {"kind": "local-array", **source, "adapter": reader.adapter_info,
                 "scientific_metadata": "caller-declared; not inferred or converted"},
                out_dtype=out_dtype, casting=casting.value,
                explain_export=explain_export, export_plan_tiles=export_plan_tiles,
            )
    except (
        ValueError, KeyError, OSError, ImportError, MemoryError, TypeError, RuntimeError
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("catalog-build")
def catalog_build(dataset: Path, out: Path) -> None:
    """Create an indexed metadata snapshot of a dataset that is not being modified."""
    import sqlite3
    from dataclasses import asdict

    from frontier_data.catalog import index_dataset

    try:
        receipt = index_dataset(dataset, out)
        typer.echo(json.dumps(asdict(receipt), default=str))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("catalog-inspect")
def catalog_inspect(
    catalog: Path,
    sample: str | None = None,
    start: Annotated[int, typer.Option(min=0)] = 0,
    limit: Annotated[int, typer.Option(min=1, max=4096)] = 20,
    verify: bool = False,
) -> None:
    """Browse indexed sample metadata; --verify explicitly checks every record."""
    import sqlite3

    from frontier_data.catalog import inspect_catalog

    try:
        typer.echo(
            json.dumps(
                inspect_catalog(catalog, sample=sample, start=start, limit=limit, verify=verify)
            )
        )
    except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("cases")
def cases(
    dataset: Path,
    where: Annotated[
        list[str] | None,
        typer.Option(help="Parameter filter: name=value or name=low:high; repeat to combine"),
    ] = None,
    split: Annotated[str | None, typer.Option(help="Only the cases of this split")] = None,
    limit: Annotated[int | None, typer.Option(min=1, help="Print at most this many ids")] = None,
    verify: Annotated[
        bool, typer.Option(help="Compare the index with the SHA-256 of manifest.json")
    ] = False,
) -> None:
    """List case ids by split and parameter range from the case index of the dataset."""
    import sqlite3

    from frontier_data.case_index import CaseIndex, parse_where

    try:
        with CaseIndex.open(dataset, verify=verify) as index:
            selected = parse_where(where or [])
            typer.echo(json.dumps({
                "cases": len(index),
                "matches": index.count(where=selected, split=split),
                "ids": index.ids(where=selected, split=split, limit=limit),
                "parameters": index.parameters,
                "splits": index.splits,
                "index": str(index.path) if index.path else None,
                "index_built": index.built,
            }))
    except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("query-field")
def query_field(
    dataset: Path,
    sample: str,
    field: str,
    select: Annotated[
        list[str] | None, typer.Option(help="Named index/slice, e.g. time=10 x=20:80")
    ] = None,
    engine: str = "auto",
    adapter: Annotated[
        str | None, typer.Option(help="Installed plugin/adapter; list choices with data-adapters")
    ] = None,
    read_strategy: Annotated[
        str, typer.Option(help="native, dense, parallel or bulk; choose with benchmark-field")
    ] = "native",
    gather_workers: Annotated[
        int, typer.Option(min=1, max=256, help="Maximum inner workers for parallel gathering")
    ] = 4,
    location: Annotated[
        str | None, typer.Option(help="Scientific location: point, cell, grid or global")
    ] = None,
    lod: Annotated[int, typer.Option(min=0, help="Stored level of detail; 0 is finest")] = 0,
    budget_mib: Annotated[int, typer.Option(min=1)] = 128,
    profile: Annotated[
        Path | None, typer.Option(help="Completed tune-field report for this field and region")
    ] = None,
    range_policy: Annotated[
        Path | None, typer.Option(help="Zarr range policy JSON; per-batch fetch limits")
    ] = None,
    plan_workers: Annotated[
        int | None, typer.Option(min=1, help="Plan up to this many concurrent readers")
    ] = None,
    total_read_budget_mib: Annotated[
        int | None, typer.Option(min=1, help="Aggregate read buffers for the concurrency plan")
    ] = None,
    max_output_mib: Annotated[
        int, typer.Option(min=1, help="Maximum exported array size; read buffers remain bounded")
    ] = 1024,
    out: Annotated[
        Path | None, typer.Option(help="Write .npy; omit to inspect read costs only")
    ] = None,
    out_dtype: Annotated[
        str | None, typer.Option(help="Export dtype; use with --out or --explain-export")
    ] = None,
    casting: Annotated[
        ExportCasting, typer.Option(help="safe rejects precision loss; same_kind/unsafe permit it")
    ] = ExportCasting.safe,
    explain_export: Annotated[
        bool, typer.Option(help="Inspect export size, buffers and extents; no payload reads")
    ] = False,
    export_plan_tiles: Annotated[
        int, typer.Option(min=1, help="Maximum tiles examined by --explain-export")
    ] = 4096,
) -> None:
    """Inspect or read a field region without loading a whole simulation."""
    from dataclasses import asdict

    from arrayroute.ranges import RangePolicy
    from arrayroute.session import LocalReadSession
    from frontier_data.dataset import Dataset
    from frontier_data.query import FieldReader, parse_selectors

    try:
        if profile is not None:
            from frontier_data.tuning import profiled_field

            if (adapter is not None or engine != 'auto'
                    or read_strategy != 'native' or gather_workers != 4
                    or budget_mib != 128 or range_policy is not None or plan_workers is not None
                    or total_read_budget_mib is not None):
                raise ValueError('Use --profile without manual reader settings or buffer limits')
            selectors = parse_selectors(select or [])
            reader, receipt = profiled_field(profile, dataset, sample, field, selectors,
                                             location=location, lod=lod)
            _query_field_output(reader, selectors, sample, field, reader.engine,
                out, max_output_mib, {'kind': 'dataset', 'path': str(dataset.resolve()),
                    'location': reader.location, 'lod': reader.lod, 'profile': receipt},
                out_dtype=out_dtype, casting=casting.value,
                explain_export=explain_export, export_plan_tiles=export_plan_tiles)
            return
        selected_adapter = None
        if adapter is not None:
            selected_adapter = _adapter_id(adapter)
            if (engine != "auto" or range_policy is not None
                    or read_strategy != "native" or gather_workers != 4):
                raise ValueError("Use --adapter without built-in engine, range or gather settings")
        policy = None
        if range_policy is not None:
            with range_policy.open('rb') as handle:
                raw = handle.read(65537)
            if len(raw) > 65536:
                raise ValueError('Range policy JSON must be at most 64 KiB')
            document = json.loads(raw)
            if not isinstance(document, dict):
                raise ValueError('Range policy must be a JSON object')
            try:
                policy = RangePolicy(**document)
            except TypeError as exc:
                raise ValueError(f'Invalid range policy: {exc}') from exc
        selected_sample = Dataset(dataset).sample(sample)
        reader = FieldReader(
            selected_sample,
            field,
            location=location,
            lod=lod,
            buffer_bytes=budget_mib << 20,
            adapter=selected_adapter,
            session=None if selected_adapter else LocalReadSession(
                                     engine, buffer_bytes=budget_mib << 20,
                                     range_policy=policy, read_strategy=read_strategy,
                                     gather_workers=gather_workers),
        )
        _query_field_output(
            reader,
            parse_selectors(select or []),
            sample,
            field,
            reader.engine,
            out,
            max_output_mib,
            {
                "kind": "dataset",
                "path": str(dataset.resolve()),
                "location": reader.location,
                "lod": reader.lod,
                "adapter": reader.adapter_info,
                "range_policy": asdict(policy) if policy is not None else None,
                "read_strategy": read_strategy,
                "gather_workers": gather_workers if read_strategy in {"parallel", "bulk"} else None,
            },
            plan_workers=plan_workers,
            total_read_budget_mib=total_read_budget_mib,
            out_dtype=out_dtype, casting=casting.value,
            explain_export=explain_export, export_plan_tiles=export_plan_tiles,
        )
    except (
        ValueError, KeyError, OSError, ImportError, MemoryError, TypeError, RuntimeError
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command('tune-field')
def tune_field_command(
    dataset: Path, sample: str, field: str,
    vary: Annotated[str, typer.Option(help='Dimension whose representative regions are measured')],
    select: Annotated[
        list[str] | None, typer.Option(help='Fixed region on other dimensions')
    ] = None,
    engine: Annotated[
        list[str] | None, typer.Option(help='Engines to compare; default: all three')
    ] = None,
    count: Annotated[int, typer.Option(min=1, max=4096)] = 8,
    workers: Annotated[list[int] | None, typer.Option(min=1, max=256)] = None,
    gather_workers: Annotated[int, typer.Option(min=1, max=256)] = 8,
    native_threads: Annotated[int, typer.Option(min=1, max=256)] = 8,
    location: str | None = None, lod: Annotated[int, typer.Option(min=0)] = 0,
    total_read_budget_mib: Annotated[int, typer.Option(min=1)] = 128,
    max_output_mib: Annotated[int, typer.Option(min=1)] = 1024,
    repeats: Annotated[int, typer.Option(min=1, max=100)] = 3,
    time_budget_s: Annotated[float, typer.Option(min=0.001)] = 60,
    out: Annotated[
        Path | None, typer.Option(help='Save JSON report without replacing a file')
    ] = None,
) -> None:
    """Compare exact reads and save a recommendation reusable with query-field --profile."""
    import os

    from arrayroute.settings import ReadSettings
    from frontier_data.query import parse_selectors
    from frontier_data.tuning import save_report, tune_field

    try:
        if out is not None and os.path.lexists(out):
            raise FileExistsError(out)
        engines = engine or ['zarr-python', 'zarrista', 'tensorstore']
        if len(set(engines)) != len(engines):
            raise ValueError('Choose each engine only once')
        settings = []
        for name in engines:
            for strategy in (['native', 'dense', 'parallel', 'bulk'] if name == 'zarrista'
                             else ['native']):
                settings.append(ReadSettings(name, strategy,
                    gather_workers if strategy in {'parallel', 'bulk'} else 4,
                    native_threads if name == 'tensorstore' else 1))
        report = tune_field(dataset, sample, field, vary=vary, fixed=parse_selectors(select or []),
            settings=settings, count=count, worker_counts=workers or [1, 2, 4],
            total_buffer_bytes=total_read_budget_mib << 20, max_output_bytes=max_output_mib << 20,
            repeats=repeats, time_budget_seconds=time_budget_s, location=location, lod=lod)
        if out is not None:
            save_report(out, report)
        typer.echo(json.dumps(report, indent=2))
    except (ValueError, KeyError, OSError, ImportError, MemoryError, TypeError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("benchmark-field")
def benchmark_field(
    dataset: Path,
    sample: str,
    field: str,
    vary: Annotated[str, typer.Option(help="Dimension to sample, e.g. time or x")],
    select: Annotated[
        list[str] | None, typer.Option(help="Fixed region on other dimensions")
    ] = None,
    count: Annotated[int, typer.Option(min=1, max=4096)] = 8,
    workers: Annotated[list[int] | None, typer.Option(min=1, max=256)] = None,
    engine: str = "auto",
    read_strategy: Annotated[
        str, typer.Option(help="native, dense, parallel or bulk; compare on your selected regions")
    ] = "native",
    gather_workers: Annotated[
        int, typer.Option(min=1, max=256, help="Maximum inner workers for parallel gathering")
    ] = 4,
    location: str | None = None,
    lod: Annotated[int, typer.Option(min=0)] = 0,
    total_read_budget_mib: Annotated[int, typer.Option(min=1)] = 128,
    max_output_mib: Annotated[
        int, typer.Option(min=1, help="All passes, decoded output cap")
    ] = 1024,
    repeats: Annotated[int, typer.Option(min=1, max=100)] = 3,
    time_budget_s: Annotated[
        float, typer.Option(min=0.001, help="Stops new reads; an active native read must finish")
    ] = 60,
) -> None:
    """Measure verified reads on your unchanged dataset; report settings without applying them."""
    import hashlib

    from arrayroute.probe import probe_reads
    from arrayroute.session import LocalReadSession
    from frontier_data.arrays import Sample
    from frontier_data.dataset import Dataset
    from frontier_data.query import FieldReader, parse_selectors

    try:
        directory = Dataset(dataset).sample_dir(sample)
        meta_path = directory / "meta.json"
        metadata_hash = hashlib.sha256(meta_path.read_bytes()).hexdigest()

        def open_field(budget):
            return FieldReader(
                Sample.open(directory, sample_id=sample), field, location=location, lod=lod,
                session=LocalReadSession(engine, buffer_bytes=budget, tensorstore_threads=1,
                                         read_strategy=read_strategy,
                                         gather_workers=gather_workers),
            )

        prototype = open_field(total_read_budget_mib << 20)
        fixed = parse_selectors(select or [])
        if vary not in prototype.dimensions or vary in fixed:
            raise ValueError(f"Choose --vary from {prototype.dimensions}, outside --select")
        length = prototype.reader.backend.spec.shape[prototype.dimensions.index(vary)]
        count = min(count, length)
        indices = [i * (length - 1) // (count - 1) if count > 1 else 0 for i in range(count)]
        regions = [prototype.selection({**fixed, vary: i}) for i in indices]
        result = probe_reads(
            lambda budget: open_field(budget).reader, regions,
            worker_counts=workers or [1, 2, 4], total_buffer_bytes=total_read_budget_mib << 20,
            max_output_bytes=max_output_mib << 20, time_budget_seconds=time_budget_s,
            repeats=repeats,
        )
        if hashlib.sha256(meta_path.read_bytes()).hexdigest() != metadata_hash:
            raise ValueError("Sample metadata changed during the pilot")
        result.update(
            dataset=str(dataset.resolve()), sample=sample, field=field, engine=engine,
            read_strategy=read_strategy,
            gather_workers=gather_workers if read_strategy in {"parallel", "bulk"} else None,
            units=prototype.units, association=prototype.association,
            varied_dimension=vary, selected_indices=indices, metadata_sha256=metadata_hash,
            fixed_region={key: str(value) for key, value in fixed.items()},
            native_thread_policy="TensorStore: one thread in each native pool per reader; "
                                 "other engines use defaults",
        )
        typer.echo(json.dumps(result, indent=2))
    except (ValueError, KeyError, IndexError, OSError, ImportError, MemoryError, TypeError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _query_field_output(
    reader, selectors, sample, field, engine, out, max_output_mib, source,
    *, plan_workers=None, total_read_budget_mib=None, out_dtype=None,
    explain_export=False, export_plan_tiles=4096,
    casting: Literal["safe", "same_kind", "unsafe"] = "safe",
):
    from dataclasses import asdict

    from arrayroute import ReadStats
    from arrayroute.export import plan_npy, save_npy

    if (plan_workers is None) != (total_read_budget_mib is None):
        raise ValueError("Provide both --plan-workers and --total-read-budget-mib")
    with reader:
        if explain_export and out is not None:
            raise ValueError("Use --explain-export without --out; omit it to export")
        if not explain_export and out is None and (out_dtype is not None or casting != "safe"):
            raise ValueError("Use --out or --explain-export with --out-dtype or --casting")
        result = {
            **reader.describe(selectors),
            "sample": sample,
            "field": field,
            "engine": engine,
            "source": source,
        }
        if plan_workers is not None and total_read_budget_mib is not None:
            result["concurrency"] = asdict(reader.plan_concurrency(
                selectors, total_buffer_bytes=total_read_budget_mib << 20, max_workers=plan_workers,
            ))
        if explain_export:
            result["export_plan"] = asdict(plan_npy(
                reader.reader, reader.selection(selectors), max_output_bytes=max_output_mib << 20,
                dtype=out_dtype, casting=casting, max_tiles=export_plan_tiles,
            ))
        if out is not None:
            stats = ReadStats()
            exported = save_npy(
                reader.reader,
                reader.selection(selectors),
                out,
                max_output_bytes=max_output_mib << 20,
                stats=stats, dtype=out_dtype, casting=casting,
            )
            result["export"] = asdict(exported)
            result["read"] = asdict(stats)
        typer.echo(json.dumps(result, indent=2))


@app.command("query-snapshot")
def query_snapshot(
    repository: Path,
    array_path: str,
    snapshot_id: str | None = None,
    branch: str | None = None,
    retention_token: Annotated[
        str | None, typer.Option(help="Verify this existing consumer reference before reading")
    ] = None,
    retention_purpose: str = "reader",
    select: Annotated[list[str] | None, typer.Option(help="Named index/slice")] = None,
    budget_mib: Annotated[int, typer.Option(min=1)] = 128,
    plan_workers: Annotated[
        int | None, typer.Option(min=1, help="Plan up to this many concurrent readers")
    ] = None,
    total_read_budget_mib: Annotated[
        int | None, typer.Option(min=1, help="Aggregate read buffers for the concurrency plan")
    ] = None,
    max_output_mib: Annotated[int, typer.Option(min=1)] = 1024,
    out: Annotated[
        Path | None, typer.Option(help="Write .npy; omit for metadata and read costs")
    ] = None,
    out_dtype: Annotated[
        str | None, typer.Option(help="Export dtype; use with --out or --explain-export")
    ] = None,
    casting: Annotated[
        ExportCasting, typer.Option(help="safe rejects precision loss; same_kind/unsafe permit it")
    ] = ExportCasting.safe,
    explain_export: Annotated[
        bool, typer.Option(help="Inspect export size, buffers and extents; no payload reads")
    ] = False,
    export_plan_tiles: Annotated[
        int, typer.Option(min=1, help="Maximum tiles examined by --explain-export")
    ] = 4096,
) -> None:
    """Pin an Icechunk field revision and inspect or export a scientific region."""
    if (snapshot_id is None) == (branch is None):
        raise typer.BadParameter("Choose exactly one of --snapshot-id or --branch")
    try:
        import icechunk as ic
    except ImportError as exc:
        raise typer.BadParameter(
            "Use Python 3.12+ and install frontier-data[snapshots] to read revisions"
        ) from exc
    from arrayroute.retention import RetentionPin
    from arrayroute.snapshot import FilesystemRepository, Snapshot, SnapshotReadSession
    from frontier_data.query import SnapshotFieldReader, parse_selectors

    try:
        location = FilesystemRepository(str(repository))
        pinned = (
            Snapshot(location, snapshot_id)
            if snapshot_id is not None
            else Snapshot.resolve(location, branch=branch or "main")
        )
        reader = SnapshotFieldReader(
            SnapshotReadSession(pinned, buffer_bytes=budget_mib << 20),
            array_path,
            retention=(
                RetentionPin(pinned, retention_token, retention_purpose)
                if retention_token is not None
                else None
            ),
        )
        _query_field_output(
            reader,
            parse_selectors(select or []),
            None,
            array_path,
            "icechunk",
            out,
            max_output_mib,
            {"kind": "snapshot", "repository": str(repository.resolve()), "array_path": array_path},
            plan_workers=plan_workers,
            total_read_budget_mib=total_read_budget_mib,
            out_dtype=out_dtype, casting=casting.value,
            explain_export=explain_export, export_plan_tiles=export_plan_tiles,
        )
    except (ValueError, KeyError, OSError, MemoryError, TypeError, ic.IcechunkError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("compare-field")
def compare_field(
    reference: Path,
    candidate: Path,
    sample: str,
    field: str,
    tolerance: Annotated[float, typer.Option(help="Absolute tolerance in the stored field units")],
    select: Annotated[list[str] | None, typer.Option(help="Named index/slice")] = None,
    candidate_sample: str | None = None,
    engine: str = "auto",
    budget_mib: Annotated[int, typer.Option(min=1)] = 128,
) -> None:
    """Measure error between explicitly paired fields with the same geometry/index space."""
    from dataclasses import asdict

    from frontier_data.dataset import Dataset
    from frontier_data.query import FieldReader, compare_fields, parse_selectors

    try:
        expected = FieldReader(
            Dataset(reference).sample(sample), field, engine=engine, buffer_bytes=budget_mib << 20
        )
        actual = FieldReader(
            Dataset(candidate).sample(candidate_sample or sample),
            field,
            engine=engine,
            buffer_bytes=budget_mib << 20,
        )
        result = compare_fields(
            expected, actual, parse_selectors(select or []), absolute_tolerance=tolerance
        )
        typer.echo(
            json.dumps(
                {
                    "field": field,
                    "units": expected.units,
                    "association": expected.association,
                    "assessment": {**asdict(result), "passed": result.passed},
                },
                indent=2,
            )
        )
        if not result.passed:
            raise typer.Exit(1)
    except (ValueError, KeyError, OSError, ImportError, MemoryError, ArithmeticError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _setup_logging(verbose: bool) -> None:
    joblog.setup(verbose)
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)


def _parse_levels(text: str) -> list[int]:
    return sorted({int(x) for x in text.split(",") if x.strip()})


class _Progress:
    """Console progress printer for pipeline events."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self._last: dict[str, float] = {}

    def __call__(self, ev: PipelineEvent) -> None:
        t = time.perf_counter() - self.t0
        if ev.status == "start":
            console.print(f"[dim]{t:7.1f}s[/] [bold]{ev.node_id}[/] start")
        elif ev.status == "done":
            console.print(
                f"[dim]{t:7.1f}s[/] [bold]{ev.node_id}[/] done "
                f"({ev.done}/{ev.total}, {ev.elapsed_s:.1f}s in node)"
                if ev.total
                else f"[dim]{t:7.1f}s[/] [bold]{ev.node_id}[/] done ({ev.elapsed_s:.1f}s)"
            )
        elif ev.status == "error":
            console.print(
                f"[dim]{t:7.1f}s[/] [red]{ev.node_id}[/] {ev.item_id or ''} ERROR {ev.message}"
            )
        elif ev.status == "progress" and ev.total:
            key = f"{ev.node_id}:{ev.item_id}"
            if key in self._last:
                return
            self._last[key] = t
            if ev.item_id:
                console.print(
                    f"[dim]{t:7.1f}s[/] {ev.node_id} {ev.item_id} [{ev.done}/{ev.total}] "
                    f"{ev.elapsed_s:.1f}s"
                    if ev.elapsed_s
                    else f"[dim]{t:7.1f}s[/] {ev.node_id} {ev.item_id} [{ev.done}/{ev.total}]"
                )
            elif ev.message:
                console.print(f"[dim]{t:7.1f}s[/] {ev.node_id} {ev.message} [{ev.done}/{ev.total}]")


@ingest_app.command("ahmedml")
def ingest_ahmedml(
    runs: Annotated[str, typer.Option(help='Runs to ingest, e.g. "1-40" or "1,3,5-8"')] = "1-8",
    out: Annotated[Path, typer.Option(help="Write the dataset to this directory")] = Path(
        "datasets/ahmedml-8"
    ),
    raw_dir: Annotated[Path, typer.Option(help="Keep raw downloads in this directory")] = Path(
        "datasets/raw/ahmedml"
    ),
    lod: Annotated[str, typer.Option(help="Store these LOD levels, comma separated")] = "0,2,3",
    workers: Annotated[int, typer.Option(help="Set the number of worker processes")] = 4,
    split: Annotated[
        str, typer.Option(help="Set the active split: random | parameter_holdout")
    ] = "random",
    quality: Annotated[bool, typer.Option(help="Run quality checks after ingest")] = True,
    local: Annotated[
        bool, typer.Option(help="Use the files already in --raw-dir instead of downloading")
    ] = False,
    revision: Annotated[
        str | None, typer.Option(help="Pin the Hugging Face revision (commit or tag)")
    ] = None,
    copy_stl: Annotated[bool, typer.Option(help="Copy geometry.stl into each sample")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Log debug messages")] = False,
) -> None:
    """Download AhmedML runs and convert them to a surface dataset"""
    from frontier_data.nodes import ahmedml_pipeline
    from frontier_data.pipeline import PipelineRunner

    _setup_logging(verbose)
    pipeline = ahmedml_pipeline(
        out,
        runs,
        raw_dir=raw_dir,
        lod_levels=_parse_levels(lod),
        split_strategy=split,
        quality=quality,
        source_kind="local_source" if local else "hf_source",
        revision=revision,
        copy_stl=copy_stl,
    )
    console.print(
        f"[bold]ingest ahmedml[/] runs={runs} out={out} lod={_parse_levels(lod)} workers={workers}"
    )
    runner = PipelineRunner(workers=workers, on_event=_Progress())
    result = runner.run(pipeline)
    table = Table(title="node timings")
    table.add_column("node")
    table.add_column("seconds (sum over items)", justify="right")
    for nid, secs in result.timings.items():
        table.add_row(nid, f"{secs:.1f}")
    console.print(table)
    console.print(
        f"finished in {result.elapsed_s:.1f}s, {len(result.items)} samples, "
        f"{len(result.errors)} errors"
    )
    for err in result.errors:
        console.print(f"[red]{err.get('item_id') or err.get('node_id')}: {err['error']}[/]")
    for nid, out_ in result.outputs.items():
        if out_:
            console.print(f"  {nid}: {json.dumps(out_, default=str)[:300]}")
    if result.errors:
        raise typer.Exit(code=1)


def _ingest_summary(ds: object) -> None:
    from frontier_data.dataset import Dataset

    assert isinstance(ds, Dataset)
    m = ds.manifest
    console.print(
        f"[bold]{m.name}[/] v{m.version}.{m.minor} {m.sample_kind}/{m.temporal}: "
        f"{len(m.samples)} samples, "
        + ", ".join(f"{k}={len(v)}" for k, v in m.splits.items())
        + f" at {ds.root}"  # no size walk: stores have many chunk files (slow on network disks)
    )
    if m.time:
        console.print(f"time: {m.time.n_steps} steps, dt={m.time.dt}, uniform={m.time.uniform}")
    console.print(f"fields: {[(f.name, f.channels) for f in m.fields]}  params: {m.parameters}")


@ingest_app.command("the-well")
def ingest_the_well_cmd(
    name: Annotated[
        str, typer.Argument(help="Name the The Well dataset, e.g. turbulent_radiative_layer_2D")
    ],
    out: Annotated[Path | None, typer.Option(help="Output dataset directory")] = None,
    trajectories: Annotated[
        int, typer.Option(help="Limit the total number of trajectories (0 = all)")
    ] = 8,
    source_splits: Annotated[
        str, typer.Option(help="Read these source split folders, comma separated")
    ] = "train,valid,test",
    per_file: Annotated[
        int | None, typer.Option(help="Limit the trajectories taken from each HDF5 file")
    ] = None,
    resplit: Annotated[
        bool, typer.Option(help="Split by trajectory instead of keeping the source splits")
    ] = False,
    raw_dir: Annotated[Path | None, typer.Option(help="Raw download cache")] = None,
    time_stride: Annotated[int, typer.Option(help="Keep every n-th step")] = 1,
    max_steps: Annotated[int | None, typer.Option(help="Keep at most this many steps")] = None,
    read_buffer_mib: Annotated[int, typer.Option(min=1, help="ArrayRoute temporary read MiB")] = 32,
    materialization_mib: Annotated[
        int, typer.Option(min=1, help="Per-block source/output conversion allowance in MiB")
    ] = 512,
    max_gb: Annotated[
        float | None, typer.Option(help="Stop downloading after this many GB")
    ] = None,
    fields: Annotated[
        str | None, typer.Option(help="Keep only these fields, comma separated")
    ] = None,
    quality: Annotated[bool, typer.Option(help="Run quality checks after ingest")] = True,
    local: Annotated[
        bool, typer.Option(help="Use the files already in --raw-dir instead of downloading")
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Log debug messages")] = False,
) -> None:
    """Download part of a The Well dataset and convert it to transient grid samples"""
    from frontier_data.ingest.the_well import ingest_the_well

    _setup_logging(verbose)
    ds = ingest_the_well(
        name,
        out or Path("datasets") / f"the-well-{name}",
        trajectories=trajectories or None,
        source_splits=[s.strip() for s in source_splits.split(",") if s.strip()],
        per_file=per_file,
        resplit=resplit,
        raw_dir=raw_dir,
        time_stride=time_stride,
        max_steps=max_steps,
        read_buffer_bytes=read_buffer_mib << 20,
        materialization_bytes=materialization_mib << 20,
        max_bytes=max_gb * 1e9 if max_gb else None,
        fields=[f.strip() for f in fields.split(",")] if fields else None,
        quality=quality,
        download=not local,
        progress=lambda msg, d, t: console.print(f"  [{d}/{t}] {msg}"),
    )
    _ingest_summary(ds)


@ingest_app.command("meshgraphnets")
def ingest_meshgraphnets_cmd(
    name: Annotated[
        str, typer.Argument(help="Name the dataset: cylinder_flow | airfoil | flag_simple | ...")
    ] = ("cylinder_flow"),
    out: Annotated[Path | None, typer.Option(help="Output dataset directory")] = None,
    trajectories: Annotated[
        int, typer.Option(help="Limit the total number of trajectories, split 80/10/10")
    ] = 12,
    train: Annotated[int | None, typer.Option(help="Set the number of train trajectories")] = None,
    val: Annotated[int | None, typer.Option(help="Set the number of val trajectories")] = None,
    test: Annotated[int | None, typer.Option(help="Set the number of test trajectories")] = None,
    raw_dir: Annotated[Path | None, typer.Option(help="Raw download cache")] = None,
    time_stride: Annotated[int, typer.Option(help="Keep every n-th step")] = 1,
    max_steps: Annotated[int | None, typer.Option(help="Keep at most this many steps")] = None,
    quality: Annotated[bool, typer.Option(help="Run quality checks after ingest")] = True,
    local: Annotated[
        bool, typer.Option(help="Use the files already in --raw-dir instead of downloading")
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Log debug messages")] = False,
) -> None:
    """Download part of a MeshGraphNets dataset and convert it to transient mesh samples"""
    from frontier_data.ingest.meshgraphnets import ingest_meshgraphnets

    _setup_logging(verbose)
    counts: int | dict[str, int] = trajectories
    if train is not None or val is not None or test is not None:
        counts = {"train": train or 0, "val": val or 0, "test": test or 0}
    ds = ingest_meshgraphnets(
        name,
        out or Path("datasets") / f"meshgraphnets-{name}",
        trajectories=counts,
        raw_dir=raw_dir,
        time_stride=time_stride,
        max_steps=max_steps,
        quality=quality,
        download=not local,
        progress=lambda msg, d, t: console.print(f"  [{d}/{t}] {msg}"),
    )
    _ingest_summary(ds)


@app.command("inspect")
def inspect_cmd(
    dataset: Annotated[Path, typer.Argument(help="Dataset directory")],
    sample: Annotated[str | None, typer.Option(help="Print meta.json of this sample")] = None,
    offset: Annotated[int, typer.Option(min=0, help="First sample in the manifest to show")] = 0,
    limit: Annotated[int, typer.Option(min=1, max=1000, help="Maximum samples to show")] = 20,
    measure_storage: Annotated[
        bool, typer.Option("--measure-storage", help="Walk all stored files to measure their size")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Structured metadata and sample page")
    ] = False,
) -> None:
    """Inspect catalog metadata without scanning simulation payloads."""
    from frontier_data.dataset import Dataset

    if sample is not None and offset:
        raise typer.BadParameter("Choose a sample or a page offset, not both")
    try:
        ds = Dataset(dataset)
        entries = (
            [ds.entry(sample)]
            if sample is not None
            else ds.manifest.samples[offset : offset + limit]
        )
        detail = ds.meta(sample).model_dump() if sample is not None else None
        size = ds.size_bytes() if measure_storage else None
    except (ValueError, KeyError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    m = ds.manifest
    end = min(offset + len(entries), len(m.samples))
    next_offset = end if sample is None and end < len(m.samples) else None
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "name": m.name,
                    "format": m.format,
                    "version": m.version,
                    "minor": m.minor,
                    "sample_kind": m.sample_kind,
                    "temporal": m.temporal,
                    "domain": m.domain,
                    "total_samples": len(m.samples),
                    "storage_bytes": size,
                    "storage_measured": measure_storage,
                    "quality_report": m.quality,
                    "fields": [field.model_dump() for field in m.fields],
                    "time": m.time.model_dump() if m.time is not None else None,
                    "splits": {name: len(ids) for name, ids in m.splits.items()},
                    "page": {
                        "offset": offset if sample is None else None,
                        "limit": limit,
                        "next_offset": next_offset,
                    },
                    "samples": [entry.model_dump() for entry in entries],
                    "sample_metadata": detail,
                },
                indent=2,
            )
        )
        return
    console.print(f"[bold]{m.name}[/] ({m.format} v{m.version}) at {ds.root}")
    console.print(f"samples: {len(m.samples)}  fields: {[f.name for f in m.fields]}")
    console.print(
        f"storage: {size / 1e6:.1f} MB (measured)"
        if size is not None
        else "storage: not scanned; use --measure-storage for a full file inventory"
    )
    console.print(f"geometry params: {m.geometry_params}")
    if m.splits:
        console.print(
            f"splits ({(m.split_strategy or {}).get('name')}): "
            + ", ".join(f"{k}={len(v)}" for k, v in m.splits.items())
        )
        if m.split_families:
            console.print(f"split families: {list(m.split_families)}")
    if m.quality:
        console.print("quality report:", m.quality, markup=False)
    title = (
        f"sample {sample}"
        if sample is not None
        else (
            f"samples {offset + 1}–{end} of {len(m.samples)}"
            if entries
            else "no samples in this page"
        )
    )
    table = Table(title=title)
    if m.minor >= 1 and (m.temporal == "transient" or m.sample_kind != "surface"):
        console.print(
            f"kind: {m.sample_kind}  temporal: {m.temporal}  domain: {m.domain}  "
            f"license: {m.license}  hub_id: {m.hub_id}"
        )
        if m.time:
            console.print(
                f"time: up to {m.time.n_steps} steps, dt={m.time.dt} {m.time.units}, "
                f"uniform={m.time.uniform}"
            )
        for col in ("id", "kind", "steps", "points", "cells", "shape", "parameters"):
            table.add_column(col, justify="left" if col in ("id", "parameters") else "right")
        for s in entries:
            table.add_row(
                s.id,
                s.sample_kind,
                str(s.n_steps),
                str(s.n_points),
                str(s.n_cells),
                "x".join(map(str, s.shape)) if s.shape else "-",
                ", ".join(f"{k}={v:.4g}" for k, v in s.parameters.items()),
            )
    else:
        for col in ("id", "points", "faces", "lods", "cd", "cl", "slant"):
            table.add_column(col, justify="right" if col != "id" else "left")
        for s in entries:
            table.add_row(
                s.id,
                str(s.n_points),
                str(s.n_faces),
                ",".join(map(str, s.lod_levels)),
                f"{s.forces.get('cd', float('nan')):.4f}",
                f"{s.forces.get('cl', float('nan')):.4f}",
                f"{s.geometry_params.get('slant-angle-degrees', float('nan')):.1f}",
            )
    console.print(table)
    if next_offset is not None:
        console.print(f"Next page: --offset {next_offset} --limit {limit}")
    if detail is not None:
        console.print_json(json.dumps(detail, default=str))


@app.command("validate")
def validate_cmd(
    dataset: Annotated[Path, typer.Argument(help="Dataset directory")],
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON")] = False,
    shallow: Annotated[bool, typer.Option(help="Skip reading connectivity arrays")] = False,
    strict: Annotated[bool, typer.Option(help="Exit non-zero on warnings too")] = False,
) -> None:
    """Check a dataset against the Frontier dataset format"""
    from frontier_data.validate import validate_dataset

    rep = validate_dataset(dataset, deep=not shallow)
    if as_json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        for issue in rep.issues:
            colour = "red" if issue.level == "error" else "yellow"
            console.print(f"[{colour}]{issue.level:7s}[/] {issue.where}: {issue.message}")
        colour = "green" if rep.ok else "red"
        console.print(
            f"[{colour}]{'valid' if rep.ok else 'INVALID'}[/] frontier-dataset v{rep.version}: "
            f"{rep.n_samples} samples, {rep.n_arrays} field arrays, "
            f"{len(rep.errors)} errors, {len(rep.warnings)} warnings"
        )
    if not rep.ok or (strict and rep.warnings):
        raise typer.Exit(code=1)


@app.command("layout")
def layout_cmd(
    dataset: Annotated[Path, typer.Argument(help="Dataset directory")],
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON")] = False,
) -> None:
    """Show how a dataset is stored: expanded or compact, and its number of files"""
    from frontier_data.layout import dataset_layout

    try:
        report = dataset_layout(dataset)
    except (OSError, ValueError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if as_json:
        print(json.dumps(report, indent=2))
        return
    stores = ", ".join(f"{count} {name}" for name, count in report["stores"].items() if count)
    console.print(
        f"{report['layout']} layout, format version {report['version']}: "
        f"{report['files']} files; sample stores: {stores or 'none'}; "
        f"version store: {report['version_store'] or 'none'}"
    )


def _convert_layout(dataset: Path, target: str, workers: int, commit: bool, as_json: bool) -> None:
    from frontier_data import layout

    change = layout.compact_dataset if target == "compact" else layout.expand_dataset
    try:
        report = change(dataset, workers=workers, commit=commit)
    except (OSError, ValueError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if as_json:
        print(json.dumps(report, indent=2))
        return
    version = f"; recorded as version {report['version']}" if report["version"] else ""
    console.print(
        f"{target} layout: {report['stores']} sample stores, "
        f"{report['files_before']} files before, {report['files_after']} after{version}"
    )


@app.command("compact")
def compact_cmd(
    dataset: Annotated[Path, typer.Argument(help="Dataset directory")],
    workers: Annotated[int, typer.Option(min=1, help="Stores converted at the same time")] = 8,
    no_commit: Annotated[
        bool, typer.Option("--no-commit", help="Do not record the result as a dataset version")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON")] = False,
) -> None:
    """Store a dataset with one metadata file per sample store (format version 2)"""
    _convert_layout(dataset, "compact", workers, not no_commit, as_json)


@app.command("expand")
def expand_cmd(
    dataset: Annotated[Path, typer.Argument(help="Dataset directory")],
    workers: Annotated[int, typer.Option(min=1, help="Stores converted at the same time")] = 8,
    no_commit: Annotated[
        bool, typer.Option("--no-commit", help="Do not record the result as a dataset version")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON")] = False,
) -> None:
    """Store a dataset with one metadata file per array and group (format version 1)"""
    _convert_layout(dataset, "expanded", workers, not no_commit, as_json)


@app.command("synth")
def synth_cmd(
    out: Annotated[Path, typer.Argument(help="Output dataset directory")],
    kind: Annotated[
        str,
        typer.Option(help="Choose the kind: grid | grid_advection | mesh | surface | point_cloud"),
    ] = "grid",
    samples: Annotated[int, typer.Option(help="Set the number of trajectories")] = 8,
    steps: Annotated[int, typer.Option(help="Set the steps per trajectory")] = 32,
    size: Annotated[int | None, typer.Option(help="Set the grid side or target node count")] = None,
    seed: Annotated[int, typer.Option(help="Set the random seed")] = 0,
) -> None:
    """Write a small synthetic transient dataset"""
    from frontier_data.synthetic import write_synthetic_dataset

    ds = write_synthetic_dataset(out, kind, n_samples=samples, n_steps=steps, seed=seed, size=size)
    console.print(f"wrote {len(ds)} {ds.manifest.sample_kind} trajectories to {ds.root}")


@app.command("quality")
def quality_cmd(
    dataset: Annotated[Path, typer.Argument(help="Dataset directory")],
    html: Annotated[bool, typer.Option(help="Write report.html too")] = True,
    engine: Annotated[
        str, typer.Option(help="ArrayRoute engine: auto, zarr-python, tensorstore, zarrista")
    ] = "auto",
    read_buffer_mib: Annotated[
        int, typer.Option(min=1, help="Read allowance in MiB; numerical scratch is additional")
    ] = 128,
    statistics_workspace_mib: Annotated[
        int, typer.Option(min=4, help="Exact-statistics scratch per worker in MiB")
    ] = 32,
    native_threads: Annotated[
        int, typer.Option(min=1, max=256, help="TensorStore native threads")
    ] = 8,
    cache_mib: Annotated[
        int,
        typer.Option(min=0, help="TensorStore cache soft limit in MiB, additional to read buffers"),
    ] = 0,
    immutable_inputs: Annotated[
        bool,
        typer.Option(
            help="Assert inputs stay unchanged; allows TensorStore to skip freshness checks"
        ),
    ] = False,
) -> None:
    """Run quality checks and write quality/report.json and report.html."""
    from arrayroute.settings import ReadSettings
    from frontier_data.dataset import Dataset
    from frontier_data.quality import run_quality

    _setup_logging(False)
    try:
        settings = ReadSettings(
            engine=engine,
            tensorstore_threads=native_threads,
            tensorstore_cache_bytes=cache_mib << 20,
            immutable=immutable_inputs,
        )
    except (ValueError, TypeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    ds = Dataset(dataset)
    rep = run_quality(
        ds,
        write_html=html,
        progress=lambda msg, d, t: console.print(f"  [{d}/{t}] {msg}"),
        session=settings.session(read_buffer_mib << 20),
        statistics_workspace_bytes=statistics_workspace_mib << 20,
    )
    s = rep["summary"]
    colour = {"pass": "green", "warn": "yellow", "fail": "red"}[s["status"]]
    console.print(
        f"[{colour}]{s['status']}[/] pass={s['pass']} warn={s['warn']} fail={s['fail']} "
        f"dataset={s['dataset_checks']} -> {ds.root / 'quality'}"
    )
    table = Table(title="findings")
    table.add_column("sample")
    table.add_column("check")
    table.add_column("status")
    table.add_column("detail")
    for row in rep["samples"]:
        for c in row["checks"]:
            if c["status"] in ("warn", "fail"):
                table.add_row(
                    row["id"], c["check"], c["status"], json.dumps(c["detail"], default=str)[:120]
                )
    for c in rep["dataset_checks"]:
        if c["status"] in ("warn", "fail"):
            d = {k: v for k, v in c["detail"].items() if k != "parameters"}
            table.add_row("<dataset>", c["check"], c["status"], json.dumps(d, default=str)[:120])
    if table.row_count:
        console.print(table)


@app.command("pipeline")
def pipeline_cmd(
    path: Annotated[
        Path | None, typer.Argument(help="Run this pipeline.json (omit with --json or --stdin)")
    ] = None,
    workers: Annotated[int, typer.Option(help="Set the number of worker processes")] = 4,
    json_text: Annotated[
        str | None, typer.Option("--json", help="Run this inline pipeline JSON")
    ] = None,
    stdin: Annotated[
        bool, typer.Option("--stdin", help="Read the pipeline JSON from stdin")
    ] = False,
) -> None:
    """Run a pipeline from a file, --json or --stdin"""
    import sys

    from frontier_data.pipeline import Pipeline, PipelineRunner

    _setup_logging(False)
    if json_text is not None:
        doc = json.loads(json_text)
    elif stdin:
        doc = json.load(sys.stdin)
    elif path is not None:
        doc = json.loads(path.read_text())
    else:
        raise typer.BadParameter("No pipeline given. Pass a pipeline.json path, --json or --stdin.")
    from frontier_data.board_run import is_board_document, run_board

    if is_board_document(doc):
        # a board's run: every step reports its state as events (and may train or evaluate)
        if not run_board(doc, workers=workers):
            raise typer.Exit(code=1)
        return
    pipeline = Pipeline.model_validate(doc)
    result = PipelineRunner(workers=workers, on_event=_Progress()).run(pipeline)
    console.print(f"finished in {result.elapsed_s:.1f}s with {len(result.errors)} errors")
    if result.errors:
        raise typer.Exit(code=1)


@app.command("mesh-lods")
def mesh_lods_cmd(
    dataset: Annotated[Path, typer.Argument(help="Dataset directory (with manifest.json)")],
    levels: Annotated[str, typer.Option(help="Add these LOD levels, comma separated")] = "1,2,3",
    samples: Annotated[
        str | None, typer.Option(help="Process only these sample ids, comma separated")
    ] = None,
    force: Annotated[bool, typer.Option(help="Rebuild levels that already exist")] = False,
) -> None:
    """Add coarser LOD levels to the mesh samples of a dataset"""
    from frontier_data.lod import add_mesh_lods

    _setup_logging(False)
    ids = [s.strip() for s in samples.split(",")] if samples else None
    done = add_mesh_lods(
        dataset, _parse_levels(levels), sample_ids=ids, force=force, log_fn=console.print
    )
    console.print(f"{len(done)} mesh samples have LOD levels")


@app.command("nodes")
def nodes_cmd() -> None:
    """List the built-in pipeline node kinds"""
    import frontier_data.nodes  # noqa: F401
    from frontier_data.pipeline import REGISTRY

    table = Table(title="node kinds")
    for col in ("kind", "role", "scope", "params", "description"):
        table.add_column(col)
    for spec in REGISTRY.values():
        table.add_row(
            spec.kind, spec.role, spec.scope, json.dumps(spec.params, default=str), spec.description
        )
    console.print(table)


@app.command("inputs")
def inputs_cmd(
    out: Annotated[Path, typer.Option("--out", help="Write the input dataset here")],
    parameters: Annotated[
        str | None,
        typer.Option(
            "--parameters", help="A JSON object (one case), a JSON list, or a CSV/JSON file"
        ),
    ] = None,
    geometry: Annotated[
        str | None, typer.Option("--geometry", help="A parametric shape (ahmed)")
    ] = None,
    files: Annotated[
        list[Path] | None, typer.Option("--file", help="A surface file; repeatable")
    ] = None,
    dataset: Annotated[
        Path | None, typer.Option("--dataset", help="Take the shapes of this dataset")
    ] = None,
    ids: Annotated[
        str | None, typer.Option("--ids", help="Samples of the dataset, comma separated")
    ] = None,
    contract: Annotated[
        Path | None,
        typer.Option("--contract", help="JSON file: the model contract the cases are for"),
    ] = None,
    name: Annotated[str, typer.Option("--name", help="Dataset name")] = "input",
    resolution: Annotated[
        int, typer.Option("--resolution", help="Segments along a parametric shape")
    ] = 24,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON")] = False,
) -> None:
    """Write typed parameters and geometry as an input dataset for inference"""
    from frontier_data.inputs import write_input

    params: Any = None
    if parameters:
        text = parameters.strip()
        params = json.loads(text) if text.startswith(("{", "[")) else Path(text)
    doc = json.loads(contract.read_text(encoding="utf-8")) if contract else None
    made = write_input(
        out,
        params,
        geometry=geometry,
        geometry_files=list(files) if files else None,
        dataset=dataset,
        sample_ids=[i for i in (ids or "").split(",") if i.strip()] or None,
        contract=doc,
        name=name,
        resolution=resolution,
    )
    manifest = json.loads((made / "manifest.json").read_text(encoding="utf-8"))
    if as_json:
        print(json.dumps({"dataset": str(made), "samples": [s["id"] for s in manifest["samples"]]}))
    else:
        console.print(f"input dataset {made}: {len(manifest['samples'])} case(s)")


def main() -> None:
    """Console entry point: an expected failure ends in one line, not a traceback."""
    from frontier_data.cli_errors import run

    run(app)


if __name__ == "__main__":  # pragma: no cover
    main()
