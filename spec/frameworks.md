<!-- SPDX-License-Identifier: Apache-2.0 -->

# Framework interface

How a physics-AI framework becomes a Frontier extension: the descriptor `framework.toml`,
the lifecycle, the process protocol, the run config and the files a run writes. The task
guide is "Bring a framework to Frontier" in the Frontier documentation; the code is
`frontier.frameworks` in the SDK (`packages/frontier`). Interface version `1.0.0`
(`frameworks` in `frontier-plugins`).

## Parts

| Part             | What it is                                                                                        |
| ---------------- | ------------------------------------------------------------------------------------------------- |
| `framework.toml` | The framework describing itself: identity, runtime, capabilities, environment, example catalogue. |
| `Adapter`        | The lifecycle: `prepare`, `train`, `evaluate`, `infer`, `export`, `visualise`.                    |
| `Context`        | What a stage gets: config, directories, resources, and the calls it reports through.              |
| Process protocol | The same lifecycle over JSON lines and shared buffers, for Julia and any other language.          |
| Arrays           | DLPack in one process; memory-mapped buffers and Arrow files across processes.                    |

## Discovery

An extension names the import package that holds `framework.toml` under the entry-point
group `frontier.frameworks`, keyed by the framework's id, and repeats it in `plugin.toml`:

```toml
# pyproject.toml
[project.entry-points."frontier.plugins"]
frontier-acme = "frontier_acme"

[project.entry-points."frontier.frameworks"]
acme = "frontier_acme"
```

```toml
# frontier_acme/plugin.toml
kind = "framework"
category = "physics-ml"

[api]
frameworks = ">=1,<2"

[frameworks]
acme = "frontier_acme"
```

The file is read from the package directory; the package is not imported. One plugin may
declare several frameworks, each in its own sub-package. An id that no entry point provides
may be the import path of such a package (a source tree on `PYTHONPATH`).

## `framework.toml`

```toml
schema = 1
id = "acme"                         # [a-z0-9][a-z0-9-]*; the value of `framework:` in a config
name = "Acme PINN"
version = "0.4.2"                   # version of the framework the extension is tested with
licence = "MIT"                     # SPDX expression of the framework (required)
homepage = "https://example.org/acme"
summary = "One line"
citation = ""

[runtime]
kind = "python"                     # python | jax | julia | process
adapter = "frontier_acme.adapter:AcmeAdapter"   # python, jax: the Adapter class
isolation = "inline"                # inline | process (python, jax)
python = ""                         # isolation = "process": another interpreter

# kind = "julia"
# project = "julia"                 # directory in the package with Project.toml
# entry = "julia/serve.jl"          # script that ends in FrontierFramework.serve(...)
# julia = ">=1.10"                  # accepted Julia versions
# threads = "auto"
# sysimage = ""

# kind = "process"
# command = ["{package}/bin/acme-serve"]     # placeholders: {package}, {python}

[capabilities]
stages = ["prepare", "train", "resume", "evaluate", "infer", "export", "visualise"]
devices = ["cpu", "cuda"]           # cpu | cuda | mps
distribution = ["single", "devices"]     # single | devices | processes
export = ["onnx", "native"]
fields = ["grid", "points", "mesh"]
precision = ["float32", "float64"]

[unsupported]                       # reasons shown to the user
"export:onnx" = "Fourier-feature layers have no ONNX exporter in Acme 0.4"
# keys: a stage, resume, or export:<format>, device:<name>, distribution:<name>,
#       fields:<kind>, precision:<name>

[environment]
python = ["jax[cuda12]>=0.4.30; sys_platform == 'linux'"]   # beyond the wheel's dependencies
system = ["libgomp1"]               # Debian package names

[environment.env]
XLA_PYTHON_CLIENT_PREALLOCATE = "false"

[environment.julia]
version = "1.11"                    # the release line `provision` installs
precompile = true

[examples.burgers-1d]
title = "Burgers 1D"
summary = "PINN for the viscous Burgers equation"
problem = "u_t + u u_x = (0.01/pi) u_xx on [-1,1]x[0,1]"
tags = ["pinn", "pde"]
source = "https://example.org/acme/examples/burgers"
stages = ["prepare", "train", "evaluate", "visualise"]

[examples.burgers-1d.params]        # the framework's own config, passed through
epochs = 20000

[examples.burgers-1d.smoke]         # merged over params by --smoke
epochs = 20

[examples.burgers-1d.dataset]
name = "Burgers reference solution"
source = "https://example.org/data/burgers.npz"   # URL, "hub:<id>" or "generated"
licence = "CC-BY-4.0"               # required unless generated
size_mb = 12
sha256 = ""
citation = ""

[examples.burgers-1d.expected."eval/rel_l2"]
value = 0.012
tolerance = 0.5                     # relative
direction = "lower"                 # lower | higher
note = "after 20000 epochs"

[examples.burgers-1d.hardware]
gpus = 1                            # recommended; 0: a CPU is enough
min_gpus = 0
gpu_memory_gb = 8
memory_gb = 16
minutes = 12
reference = "1x RTX 4090"
distribution = "single"

[[examples.burgers-1d.plots]]
title = "Loss"
keys = ["train/loss", "train/loss_pde"]
log_y = true

[examples.burgers-1d.view]
kind = "grid"                       # grid | points | mesh
dims = 2
fields = ["u"]

[examples.burgers-1d.unsupported]   # limits of this example only
export = "This example trains a model that is not exported"
```

Unknown keys are errors. A stage that `capabilities.stages` does not list, and every key of
`[unsupported]`, is reported with its reason wherever the framework is shown.
`python -m frontier.frameworks describe <id> --json` prints the parsed form with `limits`
and each example's `pipeline`.

## Run config

A framework run is a config with `task: framework`, run by `frontier run train`,
`frontier projects run`, a board step, a worker or a cloud environment.

```yaml
task: framework
framework: acme # id, or the import path of the package
example: burgers-1d # optional: its params, stages and expected values
stages: [prepare, train, evaluate, export, visualise] # default: the example's
params: { epochs: 5000 } # merged over the example's params
resources:
  gpus: 2 # default: every GPU of the run
  distribution: devices # default: the example's, else the framework's first
  device: auto # auto | cpu | cuda | mps
  precision: float32
export: { formats: [onnx] } # default: every declared format
data: { dir: null } # default: $FRONTIER_HOME/frameworks/<id>/data
train: { out_dir: runs/burgers, resume: auto } # resume: auto | <path> | false
logging: { project: my-project, run_name: burgers }
environment: { provision: false }
strict: false # true: an unsupported stage fails the run
```

`framework/<id>/<example>` names an example's config without a file, as `--config` and as
`extends:`. `--smoke` merges the example's `smoke` table over its `params`.

For each stage the host skips what the framework or the example cannot do (recorded under
`skipped` with the reason), calls the adapter, and after `evaluate` logs the returned
metrics (under `eval/` when they carry no namespace) and compares them with `expected`.
A process that did not train loads the best checkpoint first (`Adapter.load`).

As a step of a board run the process reports `step.output` (its run, as soon as it exists),
`step.progress` (the stage and how far it is) and `step.metric` (the expected metrics after
`evaluate`), as [pipeline run events](pipeline-run-events.md).

Exit codes: 0 finished, 1 the framework failed, 2 the config is invalid, 3 unsupported with
`strict` (or a device, distribution or precision the framework lacks), 4 the machine lacks
what the framework needs.

### Files of a run

| File                                     | Content                                                                                                                                                                    |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `summary.json`                           | The run's summary: stages with seconds and status, `skipped`, `warnings`, `resources`, `metrics`, `last_metrics`, `expected`, `checkpoints`, `exports`, `fields`, `error`. |
| `framework.json`                         | Framework, example, params, resources and every registered checkpoint, export and field sample; what a resumed training and a later process read.                          |
| `expected.json`                          | The comparison with the example's expected values.                                                                                                                         |
| `checkpoints/`                           | Whatever the framework wrote and registered.                                                                                                                               |
| `export/<format>/`, `export/export.json` | Exported files with SHA-256, size, inputs and outputs.                                                                                                                     |
| `predictions/<sample>.zarr.tar`          | 2D/3D results as Frontier dataset samples, read by the app's viewers.                                                                                                      |

With a server the registered files are attached to the run as they are made; on a managed
cloud environment the whole output directory is attached when the run ends.

## Adapter and context

```python
from frontier.frameworks import Adapter, Context, Unsupported

class AcmeAdapter(Adapter):
    def prepare(self, ctx: Context) -> None: ...
    def train(self, ctx: Context) -> None: ...
    def evaluate(self, ctx: Context) -> dict[str, float] | None: ...
    def infer(self, ctx: Context, inputs: dict[str, Array]) -> dict[str, Array]: ...
    def export(self, ctx: Context, format: str) -> Path | list[Path] | None: ...
    def visualise(self, ctx: Context) -> None: ...
    def load(self, ctx: Context) -> None: ...
    def close(self) -> None: ...
```

Stages that are not overridden raise `Unsupported`. One instance serves a run.

| `Context`                                             | Meaning                                                                         |
| ----------------------------------------------------- | ------------------------------------------------------------------------------- |
| `framework`, `example`, `params`, `stage`, `smoke`    | What runs. `params` is the framework's own config.                              |
| `out_dir`, `checkpoint_dir`, `export_dir`             | The run's output.                                                               |
| `data_dir`, `work_dir`                                | The framework's dataset cache; scratch.                                         |
| `resources`                                           | `gpus`, `device`, `devices`, `distribution`, `world_size`, `rank`, `precision`. |
| `resume_from`, `checkpoint_path`                      | The checkpoint to continue from; the checkpoint `load` restores.                |
| `state`, `run`                                        | A dict shared by the stages of a process; the Frontier run.                     |
| `log(values, step=None)`, `every(steps, seconds)`     | Live metrics; a cadence.                                                        |
| `progress(fraction, message)`, `should_stop()`        | Progress; whether the run was asked to stop.                                    |
| `checkpoint(path, step, metrics, best)`               | Register a checkpoint file or directory.                                        |
| `artifact(path, name)`, `exported(path, format, ...)` | Attach a file; register an export.                                              |
| `dataset()`, `fetch(url, name, sha256)`               | The example's data, fetched once; any other file.                               |
| `fields(sample, kind=..., fields=..., ...)`           | A 2D/3D result.                                                                 |
| `exchange`                                            | Shared buffers for another process.                                             |

`frontier.frameworks.RecordingSink` keeps the reports of a context in memory for an
extension's tests.

### Fields

`ctx.fields(sample, kind=, fields=, reference=, coords=, spacing=, origin=, points=, cells=,
cell_types=, times=, units=, meta=)`:

| `kind`   | Arrays                                                                                                              |
| -------- | ------------------------------------------------------------------------------------------------------------------- |
| `grid`   | Each field `(X[, Y[, Z]])`, or `(T, X[, Y[, Z]])` with `times`; `coords` (`x`, `y`, `z`) or `spacing` and `origin`. |
| `points` | `points (N, 2 or 3)`; each field `(N,)` or `(T, N)`.                                                                |
| `mesh`   | `points`, `cells (K, P)` padded with `-1`, optional VTK `cell_types`; fields as for points.                         |

A field with an entry in `reference` is stored as `<name>_pred`, `<name>_true` and
`<name>_err`.

## Process protocol `frontier-framework/1`

Frontier starts the program with:

| Variable                                                       | Meaning                                                                                                   |
| -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `FRONTIER_FRAMEWORK_PROTOCOL`                                  | `1`                                                                                                       |
| `FRONTIER_FRAMEWORK_EXCHANGE`                                  | Directory for shared buffers (`/dev/shm` where there is one).                                             |
| `FRONTIER_FRAMEWORK_JL`                                        | Path of `FrontierFramework.jl` (Julia runtimes).                                                          |
| `FRONTIER_RANK`, `FRONTIER_WORLD_SIZE`, `FRONTIER_COORDINATOR` | Set for `distribution: processes`, with `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`. |

Requests are one JSON object per line on standard input. A line of output that contains
`@frontier ` carries one JSON event after that prefix; any other output is log text.

```json
{"id":1,"op":"hello","protocol":1}
{"id":2,"op":"stage","stage":"train","context":{...}}
{"id":3,"op":"infer","context":{...},"inputs":{"x":{ArrayRef}}}
{"id":4,"op":"stop"}
{"id":5,"op":"shutdown"}
```

`stage` is `prepare`, `train`, `evaluate`, `export`, `visualise` or `load`. `context` holds
`framework`, `framework_file`, `example`, `params`, `stage`, `smoke`, `out_dir`,
`checkpoint_dir`, `export_dir`, `data_dir`, `work_dir`, `resume_from`, `checkpoint_path`,
`dataset` (fetched by the host), `resources` and `format` (export).

```json
{"id":1,"event":"ready","protocol":1,"name":"Acme.jl","version":"1.2.0","stages":["train","evaluate"]}
{"id":2,"event":"metrics","step":120,"values":{"train/loss":0.031}}
{"id":2,"event":"progress","fraction":0.4,"message":"epoch 8/20"}
{"id":2,"event":"checkpoint","path":"/run/checkpoints/step-120.jls","step":120,"best":false,"metrics":{}}
{"id":2,"event":"artifact","path":"/run/loss.png","name":"plots/loss.png"}
{"id":2,"event":"fields","sample":"burgers","kind":"grid","fields":{"u":{ArrayRef}},"reference":null,"coords":{"x":{ArrayRef}},"spacing":null,"origin":null,"points":null,"cells":null,"cell_types":null,"times":null,"units":{},"meta":{}}
{"id":2,"event":"exported","path":"/run/export/onnx/model.onnx","format":"onnx","inputs":[],"outputs":[]}
{"id":2,"event":"done","result":{"rel_l2":0.011}}
{"id":2,"event":"error","kind":"unsupported","message":"...","fix":""}
```

`done` ends a request; its `result` is the metrics of `evaluate` or the output references of
`infer`. `error` ends it with `kind` `unsupported`, `environment` or `failed`. `stop` is not
answered: the running stage returns early and ends with `done`. Metrics events may be
written in batches no older than 50 ms.

### Array references

```json
{
  "path": "/dev/shm/frontier-x-ab12/u.1.bin",
  "dtype": "<f4",
  "shape": [256, 100],
  "order": "C",
  "offset": 0
}
```

A raw little-endian C-ordered buffer in a file both sides map. `dtype` is a NumPy type
string. The arrays of `infer` are written into buffers both sides keep between calls: the
same reference then names new contents, valid until the next call. A column-major language
maps the same bytes with the axes reversed. Tables use Arrow IPC files in the same
directory.

## Compute

| `distribution` | What Frontier starts                                                                                                               |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `single`       | One process, one device.                                                                                                           |
| `devices`      | One process that sees every GPU of the run (`resources.devices`) and spreads the work itself, with its own launcher if it has one. |
| `processes`    | One process per GPU, each with one visible GPU and its rank; rank 0 reports.                                                       |

A run that uses fewer GPUs than the machine shows is given only those
(`CUDA_VISIBLE_DEVICES`), so the framework neither sees nor reserves the others.
Frontier's PyTorch launcher is not put in front of a framework run, and a PyTorch
rendezvous left in the job's environment is removed. A managed cloud environment is rented
with the run's GPU count (`--gpus N`). Several machines are not supported in version 1.

## In the app and the API

No framework is installed by default. `GET /api/v1/frameworks` returns under `frameworks`
what `python -m frontier.frameworks list --check --json` prints for the server's runtime:
every installed framework with its runtime, capabilities, `limits`, environment, example
catalogue and `health`. Under `available` it names the framework extensions of the catalog
that are not installed and the ones that are switched off, each with its `status`; the
template gallery lists them with a link to their page under Extensions, where they are
installed (`can_install`: whether the caller may). The plugin listing
(`GET /api/v1/plugins`) carries, for an extension that brings frameworks, the same rows under
`frameworks`, with `example_count` in place of the examples, and one project template per example under `templates`, with the id
`<framework>-<example>`, `board: "framework"` and `config: "framework/<framework>/<example>"`.
A template's `framework` table holds what its card and board show: the problem, the dataset
with source and licence, the hardware, the expected values, the plots, the result view, the
stages, the example's parameters, `limits` and `unavailable` (why the framework cannot run
on the runtime yet, with the fix; empty when it can).

## Health and provisioning

`python -m frontier.frameworks check <id> [--deep] [--json]` returns `available` and
`findings`, each with `code`, `message`, `fix` and `fatal`:

| Code                     | Meaning                                                            |
| ------------------------ | ------------------------------------------------------------------ |
| `missing-package`        | A requirement of `environment.python` is not installed.            |
| `missing-runtime`        | Julia, the named interpreter or the program is absent or too old.  |
| `missing-system-package` | A Debian package of `environment.system` is not installed.         |
| `adapter-missing`        | The adapter's module, the Julia entry or its project is not there. |
| `adapter-import-failed`  | The adapter cannot be imported (`--deep`).                         |
| `adapter-mismatch`       | Declared stages and implemented stages differ (`--deep`).          |
| `no-gpu-support`         | JAX is installed without CUDA on a machine with GPUs (not fatal).  |
| `gpu-unused`             | The framework does not use the machine's GPUs (not fatal).         |
| `no-gpu`                 | The run asks for a GPU and the machine has none.                   |

`provision <id>` installs the missing Python packages into the current environment, the
official Julia build of `environment.julia.version` into `$FRONTIER_HOME/julia` (the archive
is checked against the SHA-256 of Julia's release index), the framework's Julia project
(`Pkg.instantiate`, `Pkg.precompile`), and system packages when the process is root on a
Debian system. A run does the same first when its config says
`environment: {provision: true}`.
