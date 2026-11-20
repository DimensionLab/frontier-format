# SPDX-License-Identifier: Apache-2.0
"""Data adapter for the ``frontier.data_adapters`` entry-point group.

``source`` is ``{"store": <export directory>, "array_path": "<sample id>/<array key>"}``,
for example ``{"store": "bend.lance", "array_path": "run_7/surface.zarr/points"}``. The
backend follows the ArrayRoute ``Backend`` protocol: ``spec``, ``dtype`` and ``read``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from arrayroute.plan import ArraySpec, Selection

from .store import LanceDatasetReader

#: Rows that one planned read step covers. Lance reads single rows; this only sets the
#: granularity at which ArrayRoute splits a selection that is larger than its buffer.
ROWS_PER_STEP = 8192


class LanceArrayBackend:
    """One array of one sample in a Lance export."""

    def __init__(self, reader: LanceDatasetReader, sample_id: str, key: str) -> None:
        self._reader = reader
        self.sample_id, self.key = sample_id, key
        self.dtype = reader.dtype(key)
        shape = reader.shape(sample_id, key)
        chunks = (max(1, min(shape[0], ROWS_PER_STEP)), *(max(1, n) for n in shape[1:]))
        self.spec = ArraySpec(shape, chunks, self.dtype.itemsize)

    def read(self, selection: Selection) -> np.ndarray:
        if len(selection) != len(self.spec.shape):
            raise ValueError("Specify one integer or slice for every array dimension")
        first, rest = selection[0], selection[1:]
        count = self.spec.shape[0]
        if isinstance(first, slice):
            rows = self._reader.read(self.sample_id, self.key, first)
            return np.ascontiguousarray(rows[(slice(None), *rest)])
        index = first + count if first < 0 else first
        if not 0 <= index < count:
            raise IndexError(f"row {first} is out of range for {count} rows")
        rows = self._reader.read(self.sample_id, self.key, slice(index, index + 1))
        return np.ascontiguousarray(rows[(0, *rest)])

    def close(self) -> None:
        self._reader.close()

    def __getstate__(self) -> dict[str, Any]:
        return vars(self)


def lance(source: dict[str, str], *, version: int | None = None) -> Any:
    """Open one array of a Lance export; the returned backend owns its dataset handles."""
    if set(source) != {"store", "array_path"}:
        raise ValueError("Lance sources require store (export directory) and array_path")
    sample_id, separator, key = source["array_path"].partition("/")
    if not separator or not sample_id or not key:
        raise ValueError("array_path must be '<sample id>/<array key>'")
    return LanceArrayBackend(LanceDatasetReader(source["store"], version=version), sample_id, key)
