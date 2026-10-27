# SPDX-License-Identifier: Apache-2.0
"""Small file-system helpers shared by the dataset writers.

Versioned files in a dataset are read-only hardlinks (mode 0o444, see ``versions.py``), so
every writer updates them by writing a temporary file and renaming it over the old one. On
POSIX a rename only needs write access to the directory; on Windows ``os.replace`` onto a
read-only file raises ``PermissionError``. :func:`replace_file` makes the two behave alike.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path


def replace_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    """``os.replace(src, dst)`` that also succeeds when ``dst`` is a read-only file.

    The read-only bit is cleared on ``dst`` only after a first attempt failed and only on
    the file that is about to be replaced (a hardlinked version object keeps its content:
    the rename unlinks this directory entry, it does not write through the link).
    """
    src, dst = Path(src), Path(dst)
    try:
        os.replace(src, dst)
        return
    except PermissionError:
        if not dst.exists():
            raise
    try:
        mode = os.stat(dst).st_mode
        os.chmod(dst, mode | stat.S_IWUSR)
    except OSError:
        pass
    os.replace(src, dst)


def remove_tree(path: str | os.PathLike[str]) -> None:
    """``shutil.rmtree`` that also removes read-only files (Windows refuses to delete them;
    a versioned chunk copied from the object store may carry the bit)."""
    import shutil

    def _on_error(func: object, failed: str, exc_info: object) -> None:
        exc = exc_info[1] if isinstance(exc_info, tuple) else exc_info
        if isinstance(exc, PermissionError):
            try:
                os.chmod(failed, stat.S_IWUSR | stat.S_IRUSR)
                os.unlink(failed)
                return
            except OSError:
                pass
        if isinstance(exc, BaseException):
            raise exc
        raise OSError(f"cannot remove {failed}")

    # `onerror` (not the 3.12 `onexc`) keeps Python 3.11 support
    shutil.rmtree(path, onerror=_on_error)
