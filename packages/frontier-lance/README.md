# frontier-lance

Optional plugin for Frontier datasets, built on [Lance](https://github.com/lance-format/lance)
and [LanceDB](https://github.com/lancedb/lancedb). It does three things:

- **Storage.** It writes a Frontier dataset as a Lance export and reads the same arrays back.
  A point subset of one sample is a row lookup; the sample is not decoded whole.
- **Case search.** It builds an index over the cases of a dataset and finds the nearest cases
  by parameters, by a geometry descriptor or by embeddings that you supply, with an SQL filter.
- **Result tables.** It keeps predictions, errors per sample and run metrics in versioned
  tables that you can filter.

The plugin does not change how Frontier stores or trains. A Frontier dataset directory stays
the source; an export is a copy that you can delete.

## Install

```bash
pip install 'frontier-lance[lance]'
```

The `lance` extra installs `pylance` and `lancedb`. These are native wheels of 70 to 90 MB
each. Without the extra the package imports, and every function that needs Lance stops with
the install command.

| Package   | Licence    | Used for                         |
| --------- | ---------- | -------------------------------- |
| `pylance` | Apache-2.0 | Lance export and array reads     |
| `lancedb` | Apache-2.0 | Case search and result tables    |
| `pyarrow` | Apache-2.0 | Tables in memory; Lance needs it |

## Export and read

```bash
frontier-lance export datasets/bend bend.lance
frontier-lance info bend.lance
frontier-lance scan bend.lance --where "inlet_velocity > 1.0 AND split = 'train'"
```

```python
from frontier_lance.store import LanceDatasetReader, export_dataset

export_dataset("datasets/bend", "bend.lance")          # the source is only read
reader = LanceDatasetReader("bend.lance")

reader.sample_ids                                      # manifest order
reader.parameters("run_7")                             # {"inlet_velocity": 0.93, ...}
points = reader.read("run_7", "surface.zarr/points")   # (N, 3) float32, equal to the source
subset = reader.read("run_7", "surface.zarr/points", [5, 90, 12])   # rows, in this order
arrays = reader.sample("run_7")                        # every array of the sample
```

An array key is the store name and the path of the array in it, as in the source dataset:
`surface.zarr/points`, `surface.zarr/cell_fields/p`, `surface.zarr/lod/2/points`.

### Layout of an export

```
bend.lance/samples.lance       one row per sample: id, split, parameters, meta, row ranges
bend.lance/arrays/0000.lance   one Lance dataset per array key; one row per point or cell,
                               all samples one after the other in manifest order
```

An array of shape `(N, 3)` is `N` rows of a `fixed_size_list<float32>[3]` column. The sample
table holds the start row and the row count of every array of every sample, every numeric
parameter as a column, and the `meta.json` and `forces.json` of each sample as text. The
manifest of the source is in the schema metadata. The dataset version store and the quality
report of the source are not exported.

Limits:

- All samples must have the same dtype and the same shape after the first axis for one key.
- Bool, integer and float arrays are exported. Other dtypes stop the export.
- Lance does not compress these columns. An export of a compressed dataset is larger than
  the source.
- There is no command that writes an export back to a Frontier dataset directory. Keep the
  source.

## Data adapter

The plugin registers the adapter `lance` in the `frontier.data_adapters` entry-point group.
It opens one array of one sample with the same selection and memory-budget contract as the
built-in engines:

```python
from frontier_data.query import ArrayFieldReader

with ArrayFieldReader.from_plugin(
    "frontier-lance", "lance",
    {"store": "bend.lance", "array_path": "run_7/surface.zarr/points"},
    dimensions=("point", "component"), units="m", association="node",
) as reader:
    rows = reader.read_rows([5, 90, 12])
```

## Point subsets for training

`PointSubsetDataset` returns fixed-size random subsets and reads only the rows it returns. It
is a map-style dataset for `torch.utils.data.DataLoader`; it returns NumPy arrays and does not
import torch.

```python
from frontier_lance.loader import PointSubsetDataset

data = PointSubsetDataset(
    reader, reader.ids("train"),
    points_key="surface.zarr/points",
    field_key="surface.zarr/cell_fields/p",
    cells_key="surface.zarr/faces",     # only for a field stored per cell
    num_points=8192,
)
item = data[0]      # {"id", "idx", "points", "values", "mask", "rows"}
data.set_epoch(1)   # a new subset per epoch; reaches data-loader workers
```

## Case search

```bash
frontier-lance index bend.lance cases.db
frontier-lance nearest cases.db run_7 -k 5 --where "split = 'train'"
frontier-lance nearest cases.db --parameter inlet_velocity=1.1 --parameter inlet_temperature=160
```

```python
from frontier_lance.index import CaseIndex

index = CaseIndex.build("datasets/bend", "cases.db")   # or a Lance export
index.nearest("run_7", k=5)                            # parameters and geometry together
index.nearest("run_7", by="geometry", k=5, where="inlet_velocity < 1.0")
index.nearest(parameters={"inlet_velocity": 1.1, "inlet_temperature": 160.0}, k=3)
index.novelty("run_42", k=5)                           # mean distance to 5 nearest train cases
```

The index has up to four vector columns:

| Column       | Content                                                                  |
| ------------ | ------------------------------------------------------------------------ |
| `parameters` | The numeric parameters that every case has, each scaled to unit variance |
| `geometry`   | A 12-number descriptor of the points, scaled the same way                |
| `vector`     | `parameters` and `geometry` joined; the default                          |
| `embedding`  | Vectors that you pass to `build(..., embeddings={case id: vector})`      |

The geometry descriptor holds the bounding-box extents, the centroid, the three principal
standard deviations, the mean and spread of the distance to the centroid and the logarithm of
the point count. It separates cases that differ in size, position or proportions. It does not
see local shape detail and it changes when the geometry is rotated.

Distances are Euclidean in the scaled space. A search without a vector index compares against
every row and is exact. `index.create_vector_index(by, index_type="IVF_FLAT")` builds an
approximate index; use it only when the exact search is too slow for your number of cases.

`novelty` is a distance. It is not a probability. To decide whether a case is out of
distribution, compare its value with the values of the training cases.

## Result tables

```python
from frontier_lance.tables import ResultStore

store = ResultStore("results.db")
version = store.append("errors", [{"run": "r12", "sample": "run_7", "rel_l2": 0.031}])
store.scan("errors", "run = 'r12' AND rel_l2 > 0.1", columns=["sample", "rel_l2"])
store.scan("errors", version=version)      # the rows as they were at that version
```

Every `append` makes a new table version and a new data file. After many small appends, call
`store.compact(name)`.

## Storage systems

Lance commits a new version by writing a new manifest file. For stores that cannot write a
file atomically "only if it is absent", the Lance documentation prescribes a commit lock.
This plugin was tested on a local disk only. On NFS, Lustre and similar network file systems,
write from one process at a time until you have tested concurrent writers on your system.
Lance does not call `fsync` on local writes unless the storage option `local_fsync` is set.

## Development

```bash
uv run pytest packages/frontier-lance/tests
```

The tests that need Lance are skipped, with the install command as the reason, when `pylance`
or `lancedb` is not installed.
