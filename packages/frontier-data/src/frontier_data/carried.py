# SPDX-License-Identifier: Apache-2.0
"""The extension packages a job carries.

A server names the extensions of a job in ``FRONTIER_EXTENSIONS``
(:mod:`frontier_plugins.extension_set`). This module gets their wheels by digest, from the
store on this machine or from the server, and installs them into a folder for the job::

    python -m frontier_data.carried prepare --root <cache>

prints that folder as its last line (nothing when the job needs none). The worker puts it on
the module path before it starts the job. A job for a cloud environment sends the same wheels
there instead (:func:`frontier_data.remote.client`).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from frontier_plugins import extension_set

Fetch = Callable[[str, Path], None]
_DIGEST = re.compile(r"[0-9a-f]{64}")
_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*\.whl")


def store() -> Path:
    """The extension store of a server on this machine."""
    home = os.environ.get("FRONTIER_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".frontier") / "extensions"


def download(digest: str, path: Path) -> None:
    """The package with this digest from the server that queued the job."""
    from frontier._server import ServerClient

    server = os.environ.get("FRONTIER_SERVER")
    if not server:
        raise ValueError("FRONTIER_SERVER is not set, so extension packages cannot be fetched")
    client = ServerClient(server, timeout=600)
    try:
        # by itself, not through a helper of the SDK: the environment may hold an older one
        path.write_bytes(client._request("GET", f"/api/v1/plugins/packages/{digest}").content)
    finally:
        client.close()


def wheel(extension: Any, cache: Path, fetch: Fetch = download) -> Path:
    """The wheel of an extension as ``<cache>/<digest>/<file>``, checked against its digest."""
    from frontier_data.remote import digest_file

    digest, name = str(extension.digest or ""), str(extension.file)
    if not _DIGEST.fullmatch(digest) or not _FILE.fullmatch(name):
        raise ValueError(f"The package of the extension {extension.id} is not named correctly")
    target = cache / digest / name
    if target.is_file() and digest_file(target) == digest:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{os.getpid()}.part")
    try:
        kept = store() / digest / name
        try:
            shutil.copyfile(kept, partial)
        except OSError:  # another machine, or a store this account may not read
            fetch(digest, partial)
        if digest_file(partial) != digest:
            raise ValueError(f"The package of the extension {extension.id} did not arrive intact")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def wheels(cache: Path, fetch: Fetch = download) -> list[tuple[str, Path]] | None:
    """Digest and wheel of every stored package of this job; None when no server named the
    extensions of this process."""
    current = extension_set.current()
    if current is None:
        return None
    return [(str(e.digest), wheel(e, cache, fetch)) for e in current.extensions if e.digest]


def prepare(root: Path, fetch: Fetch = download) -> Path | None:
    """Install the stored packages of this job together and return the folder to put on the
    module path; None when it has none. The folder is shared by jobs with the same packages."""
    from frontier_data.remote import install_extras

    found = wheels(root / "packages", fetch)
    if not found:
        return None
    transfers = root / "transfers"
    transfers.mkdir(parents=True, exist_ok=True)
    names = []
    for digest, path in found:
        blob = transfers / digest
        if not blob.is_file():
            partial = transfers / f".{digest}.{os.getpid()}"
            shutil.copyfile(path, partial)
            partial.replace(blob)
        names.append(f"wheel:{digest}:{path.name}")
    return install_extras(transfers, names)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare",))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    try:
        folder = prepare(args.root)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"The extensions of this job could not be prepared: {exc}", file=sys.stderr)
        return 1
    if folder is not None:
        print(folder, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
