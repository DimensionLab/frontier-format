<!-- SPDX-License-Identifier: Apache-2.0 -->

# Frontier dataset format

Normative description of `frontier-dataset` v1, the v1.1 additions and the compact layout of
version 2. The reference
implementation is `frontier_data` (Python) with a second reader in Rust.

## Version 1: steady surfaces (`frontier-dataset v1`)

A dataset is a directory (local, S3, or PFS) with:

```
<dataset>/
  manifest.json              # {"format":"frontier-dataset","version":1,"name":..,"source":{..},"samples":[{"id":"run_1","path":"samples/run_1", ...}],"splits":{"train":[..],"val":[..],"test":[..]},"fields":[...],"conditions":[...]}
  samples/<id>/
    meta.json                # v_CFD vector: solver, solver_version, turbulence_model, fidelity, mesh stats, bcs, geometry params, conditions, provenance (source URL, sha256 of raw files)
    surface.zarr/            # zarr v3 group: points (N,3) f32, faces (M,3) i32 (triangulated), cell_area (M,) f32, fields/<name> (N or M, C) f32, lod/<level>/... (decimated copies)
    forces.json              # {"cd":..,"cl":..,"cs":..}
    geometry.stl (optional)
  quality/
    report.json              # per-sample checks + dataset summary (see Quality)
    report.html
```

Sample ids are stable strings. Fields are named as in the solver (`p`, `wallShearStress`),
with units in meta. Points/faces are float32/int32. LOD levels: 0 = full, 1 = ~100k faces,
2 = ~20k faces, 3 = ~5k faces (quadric decimation or vertex clustering). Every sample stores
at least levels 0 and 2 so a viewer can show 100 cases at once.

## Version 1.1: kinds, time, signals `frontier-dataset` v1.1 (backward compatible with v1)

`manifest.json` gains:

```json
{
  "version": 1,
  "minor": 1,
  "sample_kind": "surface | mesh | grid | point_cloud",
  "temporal": "steady | transient",
  "time": { "n_steps": 100, "dt": 0.01, "units": "s", "uniform": true },
  "domain": "cfd | structural | thermal | multiphysics | materials | geophysical | other",
  "license": "CC-BY-SA-4.0",
  "citation": "...",
  "hub_id": "ahmedml"
}
```

Per sample, exactly one of:

- `surface.zarr` (v1): `points (N,3)`, `faces (M,3)`, `cell_area (M,)`, `fields/<name>`, `cell_fields/<name>`, `lod/<level>/...`.
- `mesh.zarr`: unstructured 2D/3D volume mesh: `points (N,D)`, `cells (K,P)` padded with -1,
  `cell_types (K,)` (VTK cell type ids), `fields/<name>`, `cell_fields/<name>`.
- `grid.zarr`: regular grid: `fields/<name>` shaped `(T?, X, Y[, Z], C)`, `coords/x|y|z`,
  attrs `spacing`, `origin`, `boundary_conditions`.
- `points.zarr`: point cloud: `points (N,D)`, `fields/<name>`.

New Frontier writers use the Zarr v3 `default` chunk-key encoding with separator `.`
(for example, `c.0.0.0`). Flat keys avoid a directory for each chunk dimension, which
can consume substantial quota on network filesystems. Readers follow each array's
metadata and also accept existing `/` keys (`c/0/0/0`); existing datasets need no
conversion. Both encodings are part of the same dataset format.

Time: transient samples carry `times (T,)` f64 at the group root and every time-dependent
array has time as its **first** axis. Readers follow its recorded chunk/shard layout;
a time selection may decode adjacent frames sharing the same chunk. Every field array carries the attribute
`dims = ["time","point","component"]` (or `["time","x","y","component"]`, `["cell","component"]`,
...). Readers must use `dims`; when absent the v1 default `["point"|"cell","component"]`
applies. Moving meshes add `points_t (T,N,D)`. Static inputs (geometry, material maps, BC
masks) live under `static/<name>` without a time axis.

Additions (v1.1, backward compatible; reference: `packages/frontier-data/README.md`):
global signals (force coefficients over time, probes, ODE outputs) live in the sample's store
as `signals/<name>` shaped `(T, C)` with `dims = ["time","component"]`; cell-centred grids set
the root attribute `location: "cell"` (`coords` are then cell centres, default `"node"`); every
store carries the root attribute `sample_kind`. Time chunk sizes are storage policy, not
a format limit. Default grid writers use ArrayRoute `bounded-spatiotemporal-grid-v2`:
small complete frames share at most 512 KiB and 4096 time steps per chunk, while large
frames retain one time step with bounded spatial chunks and shards. Explicit step limits
remain supported. Array `storage_layout` attributes record the algorithm and effective
limits; Zarr metadata records the actual chunks and shards. Repacking changes encoded
objects, not the logical schema or decoded values. Other sample kinds and incremental
appenders have their own chunk policies. Rollout predictions are a sample store of the
same kind with fields
`<field>_pred|_true|_err[|_std]`, uploaded as the run artifact `predictions/<sid>.zarr.tar`.
Step-by-step writing: `frontier_data.SampleAppender` / `DatasetWriter.append_sample`.

`meta.json` keeps the `v_CFD` vector and adds `time` (t0, dt, n_steps, averaging window),
`parameters` (the per-sample scalar conditioning: Re, Ma, AoA, material constants, ...).

Reference readers/writers: Python `frontier_data.dataset`,
Rust `frontier-server/src/zarr.rs`.

Server additions: `GET .../samples/{sid}/surface?lod=&t=<index>` and
`GET .../samples/{sid}/grid?field=&t=<index>&stride=<n>` (Arrow IPC: one row, `values`
List<f32> + schema metadata `shape`, `dims`, `time`), `GET .../samples/{sid}/times`.

## Version 2: the compact layout (`"version": 2`)

Version 2 holds the same samples, arrays and values as version 1.1. It changes where
metadata is kept, so that a dataset has fewer files. It is the data model version 2
(`frontier_core::DATA_MODEL_VERSION`, `frontier_data.DATA_MODEL_VERSION`).

- **Version 1 stays valid and is the default.** A writer emits version 1 unless the compact
  layout is asked for. Every reader of data model 2 reads versions 1 and 2. A dataset of
  version 1 needs no migration.
- **A reader of data model 1 does not read version 2.** It refuses the manifest
  (`"version": 2`) or does not find the arrays. This is why the version number changed.

What changes in a dataset of version 2:

1. **Sample stores.** The root `zarr.json` of a store holds the metadata document of every
   array and group below it, as consolidated metadata in the inline form of Zarr-Python:

   ```json
   {
     "attributes": {
       "...": "the attributes of the store, as in version 1",
       "frontier_layout": {
         "metadata": "consolidated",
         "empty": ["cell_fields/zero"]
       }
     },
     "zarr_format": 3,
     "consolidated_metadata": {
       "kind": "inline",
       "must_understand": false,
       "metadata": {
         "points": { "zarr_format": 3, "node_type": "array", "...": "..." },
         "fields": { "zarr_format": 3, "node_type": "group", "...": "..." },
         "fields/p": { "zarr_format": 3, "node_type": "array", "...": "..." }
       }
     },
     "node_type": "group"
   }
   ```

   The `zarr.json` files of the arrays and groups are removed. Chunk files do not change:
   the same names, the same bytes. A directory that held only a metadata file is removed.
   `frontier_layout.empty` lists the arrays that have no stored chunk (an array that holds
   only its fill value).

2. **Version store.** The sample trees are lines of one file, `.frontier/trees.jsonl`
   (`{"hash": "<sha256>", "tree": {"<path>": ["<hash>", <size>]}}`), in place of one file
   per tree under `.frontier/trees/`. Objects, versions, tags and the provenance log do not
   change.

3. **Manifest.** `"version": 2`. Nothing else changes.

Rules for a reader:

- The metadata of a node is its own `zarr.json` when that file exists, else its entry in the
  root file. A store may be mixed: a writer that adds an array in place writes a node file.
- An array that the root file lists, that has no directory and that is not in
  `frontier_layout.empty` is an error. The store was changed after it was compacted.
- A parsed root file may be cached. The cache must be checked against the size and the
  modification time of the file.
- A subtree of the version store is read from `trees/<hash>.json` when that file exists, else
  from `trees.jsonl`.

Rules for a writer:

- A program that adds, renames or removes arrays in place needs an expanded store. It gets
  one from `frontier_data.layout.writable_store(store)`, or opens the store with
  `frontier_data.layout.open_for_write(store)`: both write the node files of a compact store
  first and leave an expanded store as it is. Every writer of this repository does this
  (data preparation, LOD levels, evaluation). A change that goes around these functions is
  not seen by a reader, and a removed array makes the store stale.
- A commit of a dataset of version 2 moves the node files that a writer left back into the
  root files. A dataset of version 2 may hold expanded stores between a write and its commit.
- A dataset of version 1 holds expanded stores only. `prep.dataset.merge` expands the
  samples that it takes from a compact dataset into a dataset of version 1. The validator
  reports a compact store in a dataset of version 1 as an error.
- A program that cannot work on a compact store calls
  `frontier_data.layout.require_expanded(store, operation)`. It fails with one message that
  names `frontier-data expand`.
- `frontier-data compact DATASET` and `frontier-data expand DATASET` convert a dataset in
  place, in both directions. Expanding gives back the files of version 1 byte for byte.
  `frontier-data layout DATASET` reports the layout. `DatasetWriter(layout="compact")`,
  `frontier_connectors convert --layout compact` and the environment variable
  `FRONTIER_DATASET_LAYOUT=compact` finish a new dataset in the compact layout.
- With a version store, the conversion is recorded as a version with the provenance
  operation `prep.layout`. The `train-ready` tag moves to that version when the two versions
  hold the same chunk files and the same metadata documents.

A compact store is not a store of the Zarr v3 specification alone: the specification asks
for one `zarr.json` per node, and consolidated metadata is a convention of Zarr-Python.
Zarr-Python (3.1 or later), Zarrista and TensorStore read a compact store through
`arrayroute.LocalReadSession`; the Rust reader is `frontier-server/src/zarr/layout.rs`. A
tool that knows only the specification needs `frontier-data expand` first.

## Compression

The arrays are compressed with Blosc (zstd, byte shuffle). The level is a setting of the
writer, from 0 to 9: `frontier_data.dataset.compression(level)` in Python, the option
`--compression-level` of `frontier_connectors convert`, or the environment variable
`FRONTIER_COMPRESSION_LEVEL`. The default is 5. The level is recorded in the metadata of
each array. Every level is read by every reader, and a dataset may hold arrays of
different levels.

## Case index

`<dataset>/.frontier/index/cases.sqlite` is a cache of the sample entries, the splits and
the numeric parameters of `manifest.json`, for listing and filtering the cases of a large
dataset without parsing the manifest. It is not part of the format: the manifest is the
source of truth, the index records the size, modification time and SHA-256 of the manifest
it was built from, and a reader ignores an index that does not match. It can be deleted at
any time. For a dataset directory that cannot be written, the index is kept in the cache
directory of the user (`FRONTIER_CACHE_DIR`, else `XDG_CACHE_HOME/frontier`, else
`~/.cache/frontier`).

## Quality & UQ vocabulary

Quality checks (each yields `{"check":..,"status":"pass|warn|fail","detail":..}`): nan/inf
fields, field range outliers (per-field robust z-score vs dataset), degenerate faces, area
sum vs STL area, force-coefficient consistency (integrated pressure drag vs csv), duplicate
geometry (hash of geometry params), parameter coverage (Latin-hypercube gaps), split leakage.
Dataset-level: parameter-space coverage, field statistics, recommended normalization.

Uncertainty quantification: deep ensemble (≥3 seeds) or MC-dropout giving per-point std;
conformal prediction on the calibration split giving 90% intervals for Cd; OOD score by
Mahalanobis distance of geometry parameters vs train set.

## Metric keys

`train/loss`, `train/lr`, `train/samples_per_s`, `train/loader_wait_frac`, `train/gpu_mem_gb`,
`val/loss`, `val/field/p/l2_rel`, `val/field/p/linf`, `val/cd/mae`, `val/cd/rel_err`,
`val/cd/r2`, `test/...` same, `uq/cd/coverage_90`, `uq/cd/interval_width`, `ood/score_mean`.
Steps are optimizer steps; epoch metrics also log `epoch`.
