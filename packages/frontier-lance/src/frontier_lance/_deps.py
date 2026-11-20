# SPDX-License-Identifier: Apache-2.0
"""Import the optional native packages late, with one clear message when they are absent."""

from __future__ import annotations

from typing import Any

INSTALL_HINT = "install it with: pip install 'frontier-lance[lance]'"


def require_lance() -> Any:
    """The ``lance`` module (PyPI distribution ``pylance``)."""
    try:
        import lance
    except ImportError as exc:
        raise ImportError(f"Lance storage needs the pylance package; {INSTALL_HINT}") from exc
    return lance


def require_lancedb() -> Any:
    try:
        import lancedb
    except ImportError as exc:
        message = f"Case search and tables need the lancedb package; {INSTALL_HINT}"
        raise ImportError(message) from exc
    return lancedb


def require_pyarrow() -> Any:
    try:
        import pyarrow
    except ImportError as exc:
        raise ImportError(f"Lance needs the pyarrow package; {INSTALL_HINT}") from exc
    return pyarrow
