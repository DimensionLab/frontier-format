# SPDX-License-Identifier: Apache-2.0
"""Result tables in LanceDB: predictions, errors per sample and run metrics.

Every append makes a new table version. A reader can pin a version, so a report keeps
reading the rows it was made from after more rows arrive.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._deps import require_lancedb, require_pyarrow


class ResultStore:
    """Named tables in one LanceDB directory."""

    def __init__(self, database: str | Path) -> None:
        self.database = str(database)
        self._connection = require_lancedb().connect(self.database)

    def tables(self) -> list[str]:
        return sorted(self._connection.list_tables().tables)

    def append(self, name: str, rows: Any) -> int:
        """Add rows (a ``pyarrow.Table`` or a list of dicts with the same keys); the table is
        created on the first call. Returns the new table version."""
        pa = require_pyarrow()
        data = rows if isinstance(rows, pa.Table) else pa.Table.from_pylist(list(rows))
        if name in self.tables():
            table = self._connection.open_table(name)
            table.add(data)
        else:
            table = self._connection.create_table(name, data=data)
        return int(table.version)

    def scan(
        self,
        name: str,
        where: str | None = None,
        columns: Sequence[str] | None = None,
        *,
        limit: int | None = None,
        version: int | None = None,
    ) -> Any:
        """Rows as a ``pyarrow.Table``. ``where`` is an SQL filter, for example
        ``"run = 'r12' AND rel_l2 > 0.1"``. ``version`` reads the table as it was then."""
        table = self._connection.open_table(name)
        if version is not None:
            table.checkout(version)
        query = table.search()
        if where:
            query = query.where(where)
        if columns is not None:
            query = query.select(list(columns))
        return query.limit(limit if limit is not None else table.count_rows()).to_arrow()

    def versions(self, name: str) -> list[Mapping[str, Any]]:
        return list(self._connection.open_table(name).list_versions())

    def create_scalar_index(self, name: str, column: str) -> None:
        from lancedb.index import BTree

        self._connection.open_table(name).create_index(column, config=BTree())

    def compact(self, name: str) -> None:
        """Merge the small files that many appends leave behind. LanceDB also removes table
        versions older than seven days in this step."""
        self._connection.open_table(name).optimize()
