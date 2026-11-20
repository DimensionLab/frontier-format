# SPDX-License-Identifier: Apache-2.0
"""Fixed-size point subsets of the samples of a Lance export, for a training loop.

Each item reads only the rows it returns: the sample is never loaded whole. The class has
``__len__`` and ``__getitem__`` and returns NumPy arrays, so it works as a map-style
``torch.utils.data.Dataset`` without this module importing torch.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .store import LanceDatasetReader


class PointSubsetDataset:
    """Random point subsets with their field values.

    ``points_key`` and ``field_key`` are array keys of the export. For a field stored per
    cell, give ``cells_key`` (the connectivity): the item then holds the centres of the
    chosen cells, computed from the vertices those cells use. Samples with fewer rows than
    ``num_points`` are padded with repeated rows; ``mask`` is False for the padding.

    The subset of item ``i`` in epoch ``e`` is drawn from ``default_rng([seed, e, i])``, so a
    run is repeatable. The epoch number is in shared memory: ``set_epoch`` in the main
    process reaches the worker processes of a data loader that were started from it.
    """

    def __init__(
        self,
        reader: LanceDatasetReader,
        ids: Sequence[str],
        *,
        points_key: str,
        field_key: str,
        cells_key: str | None = None,
        num_points: int = 8192,
        seed: int = 0,
        transform: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        if num_points < 1:
            raise ValueError("num_points must be at least 1")
        self.reader = reader
        self.ids = list(ids)
        self.points_key, self.field_key, self.cells_key = points_key, field_key, cells_key
        self.num_points = num_points
        self.seed = seed
        self._epoch = multiprocessing.get_context("spawn").RawValue("q", 0)
        self.transform = transform

    def set_epoch(self, epoch: int) -> None:
        self._epoch.value = int(epoch)

    @property
    def epoch(self) -> int:
        return int(self._epoch.value)

    def __len__(self) -> int:
        return len(self.ids)

    def select(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Row numbers and mask of item ``index`` in the current epoch."""
        count = self.reader.shape(self.ids[index], self.field_key)[0]
        rng = np.random.default_rng([self.seed, self.epoch, index])
        if count >= self.num_points:
            return rng.choice(count, self.num_points, replace=False), np.ones(self.num_points, bool)
        pad = rng.choice(count, self.num_points - count, replace=True)
        mask = np.concatenate([np.ones(count, bool), np.zeros(len(pad), bool)])
        return np.concatenate([np.arange(count), pad]), mask

    def __getitem__(self, index: int) -> Any:
        sid = self.ids[index]
        rows, mask = self.select(index)
        values = self.reader.read(sid, self.field_key, rows)
        if self.cells_key is None:
            points = self.reader.read(sid, self.points_key, rows)
        else:
            cells = self.reader.read(sid, self.cells_key, rows)
            used, inverse = np.unique(cells[cells >= 0], return_inverse=True)
            vertices = self.reader.read(sid, self.points_key, used)
            local = np.full(cells.shape, -1, dtype=np.int64)
            local[cells >= 0] = inverse
            valid = local >= 0
            corners = vertices[np.where(valid, local, 0)].astype(np.float64)
            summed = (corners * valid[..., None]).sum(axis=1)
            points = (summed / np.maximum(valid.sum(axis=1), 1)[:, None]).astype(np.float32)
        item = {"id": sid, "idx": index, "points": points, "values": values, "mask": mask,
                "rows": rows}
        return self.transform(item) if self.transform is not None else item
