# SPDX-License-Identifier: Apache-2.0
"""The extension packages a job carries.

A server names the extensions of a job in ``FRONTIER_EXTENSIONS``
(:mod:`frontier_plugins.extension_set`). This module gets their wheels by digest, from the
store on this machine or from the server, and installs them into a folder for the job::

    python -m frontier_data.carried prepare --root <cache>

prints that folder as its last line (nothing when the job needs none). The worker puts it on
the module path before it starts the job. When the job asks for an extension that needs another
Frontier SDK than the one here (:mod:`frontier_plugins.needs`; the job's command is in
``FRONTIER_JOB_COMMAND``), nothing is installed and the reason is the last line of the error. A
job for a cloud environment sends the same wheels there instead
(:func:`frontier_data.remote.client`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from frontier_plugins import extension_set, needs

#: the command of the job being prepared, as a JSON list; set by the worker
COMMAND_ENV = "FRONTIER_JOB_COMMAND"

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


def config_of(argv: Sequence[str]) -> Any:
    """The config file a command names, parsed; None when it names none that can be read (a
    config an extension ships is named by its collection instead)."""
    args = [str(a) for a in argv]
    path = next((b for a, b in zip(args, args[1:], strict=False) if a == "--config"), "")
    try:
        text = Path(path).read_text(encoding="utf-8") if path else ""
    except (OSError, ValueError):
        return None
    try:
        return json.loads(text)
    except ValueError:
        pass
    try:
        import yaml

        return yaml.safe_load(text)
    except Exception:  # noqa: BLE001 - the job's own program reports a config it cannot read
        return None


def unusable(
    argv: Sequence[str], cache: Path, fetch: Fetch = download
) -> tuple[list[str], list[str]]:
    """The extensions of this job's set that the Frontier code here cannot run, in words:
    those ``argv`` asks for, and the others."""
    from importlib import metadata

    current = extension_set.current()
    if current is None:
        return [], []
    names = needs.named(config_of(argv), argv)
    asked: list[str] = []
    others: list[str] = []
    for extension in current.extensions:
        try:
            if extension.digest:
                doc, groups = needs.read_wheel(wheel(extension, cache, fetch))
                problem = needs.of_manifest(doc)["problem"]
            else:
                dist = metadata.distribution(extension.dist)
                groups = {}
                for ep in dist.entry_points:
                    groups.setdefault(ep.group, {})[ep.name] = ep.value
                problem = needs.of_distribution(dist)["problem"]
        except (KeyError, ValueError, OSError, metadata.PackageNotFoundError):
            continue  # what cannot be read is reported when it is installed or loaded
        if problem:
            (asked if needs.uses(names, groups) else others).append(problem)
    return asked, others


def job_command() -> list[str]:
    try:
        argv = json.loads(os.environ.get(COMMAND_ENV) or "[]")
    except ValueError:
        return []
    return [str(a) for a in argv] if isinstance(argv, list) else []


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
        asked, others = unusable(job_command(), args.root / "packages")
        for problem in others:
            print(f"Not usable in this job: {problem}", file=sys.stderr)
        if asked:
            print(" ".join(asked), file=sys.stderr)
            return 1
        folder = prepare(args.root)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"The extensions of this job could not be prepared: {exc}", file=sys.stderr)
        return 1
    if folder is not None:
        print(folder, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
