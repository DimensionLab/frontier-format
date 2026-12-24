# SPDX-License-Identifier: Apache-2.0
"""What an extension needs of the Frontier code that runs it.

An extension states it in one place, the ``[api]`` table of its ``plugin.toml``: the plugin
interfaces it implements and, as ``sdk``, the Frontier SDK it was built for::

    [api]
    sdk = ">=1.1,<2"
    solvers = ">=1,<2"

The statement is compared with the code this Python would import
(:func:`frontier_plugins.host_apis`), not with the version of an installed package: a server or
a rented machine may run newer sources in front of the packages of its image. Nothing here
imports an extension or the SDK.

``python -m frontier_plugins.needs [--job <json>] <folder>...`` answers for unpacked wheels, so
a server can ask before it installs one or rents a machine for a run that uses it.
"""

from __future__ import annotations

import argparse
import configparser
import functools
import json
import logging
import tomllib
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

from frontier_plugins import SDK, check_api, host_apis, manifest_for_distribution

log = logging.getLogger("frontier.plugins")

#: kinds whose extensions build on the SDK, so one that does not state it gets a note
SDK_KINDS = frozenset({"solver", "problem", "framework", "model", "template"})
UNSTATED = "It does not state which Frontier SDK it needs ([api] sdk in plugin.toml)."

#: Where a run's config names something an extension provides: key -> entry-point group.
NAMED_BY = {
    "task": "frontier_train.tasks",
    "problem": "frontier.problems",
    "solver": "frontier.solvers",
    "framework": "frontier.frameworks",
    "extends": "frontier_train.configs",
    "config": "frontier_train.configs",
}


def of_manifest(doc: Mapping[str, Any]) -> dict[str, Any]:
    """``needs`` (the stated ranges), ``problem`` (why this Python cannot run the extension,
    None when it can) and ``note`` for a parsed ``plugin.toml``."""
    api = doc.get("api")
    stated = {str(k): str(v) for k, v in api.items()} if isinstance(api, dict) else {}
    shown = f"{doc.get('id') or 'The extension'} {doc.get('version') or ''}".strip()
    checked = check_api(api)
    problem = None if checked.compatible else f"{shown}: {' '.join(checked.errors)}"
    quiet = SDK not in stated and str(doc.get("kind", "")) in SDK_KINDS
    return {"needs": stated, "problem": problem, "note": UNSTATED if quiet else None}


def _table(entry_points: Iterable[Any]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for ep in entry_points:
        out.setdefault(ep.group, {})[ep.name] = ep.value
    return out


def read_site(folder: Path) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Manifest and entry points of an unpacked wheel, or the manifest of a ``plugin.toml``."""
    if folder.name == "plugin.toml":
        return tomllib.loads(folder.read_text(encoding="utf-8")), {}
    for dist in metadata.distributions(path=[str(folder)]):
        groups = _table(dist.entry_points)
        for module in groups.get("frontier.plugins", {}).values():
            path = folder.joinpath(*module.split(":", 1)[0].split("."), "plugin.toml")
            return tomllib.loads(path.read_text(encoding="utf-8")), groups
    raise ValueError(f"{folder} holds no Frontier extension")


def read_wheel(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Manifest and entry points of a wheel file."""
    with zipfile.ZipFile(path) as z:
        info = next((n for n in z.namelist() if n.endswith(".dist-info/entry_points.txt")), "")
        table = configparser.ConfigParser(delimiters=("=",), interpolation=None)
        table.optionxform = str  # type: ignore[assignment,method-assign] - names keep their case
        table.read_string(z.read(info).decode() if info else "")
        groups = {section: dict(table[section]) for section in table.sections()}
        for module in groups.get("frontier.plugins", {}).values():
            name = module.split(":", 1)[0].replace(".", "/") + "/plugin.toml"
            return tomllib.loads(z.read(name).decode()), groups
    raise ValueError(f"{path.name} holds no Frontier extension")


# -- what a job uses ----------------------------------------------------------------------


def named(config: Any, argv: Sequence[str] = ()) -> set[tuple[str, str]]:
    """``(entry-point group, name)`` of what a config and a command line ask extensions for;
    the group is empty for the module a command runs."""
    out: set[tuple[str, str]] = set()

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                group = NAMED_BY.get(str(key))
                name = item.get("name") if isinstance(item, Mapping) else item
                if group and isinstance(name, str) and name:
                    out.add((group, name))
                walk(item)
        elif isinstance(value, list | tuple):
            for item in value:
                walk(item)

    walk(config)
    args = [str(a) for a in argv]
    for flag, value in zip(args, args[1:], strict=False):
        if flag == "-m":
            out.add(("", value.split(".", 1)[0]))
        elif flag == "--config":
            out.add((NAMED_BY["config"], value))
    return out


def uses(names: Iterable[tuple[str, str]], entry_points: Mapping[str, Mapping[str, str]]) -> bool:
    """Whether an extension with these entry points provides one of ``names``."""
    modules = {
        value.split(":", 1)[0].split(".", 1)[0]
        for value in entry_points.get("frontier.plugins", {}).values()
    }
    for group, name in names:
        if not group and name in modules:
            return True
        # `sailing/tp52` is the entry `sailing`, a collection
        if {name, name.split("/", 1)[0]} & set(entry_points.get(group, {})):
            return True
    return False


# -- installed extensions -----------------------------------------------------------------


@functools.lru_cache(maxsize=512)
def _of_installed(name: str, version: str) -> dict[str, Any]:
    try:
        doc = manifest_for_distribution(metadata.distribution(name))
    except (ValueError, OSError, ImportError, metadata.PackageNotFoundError) as exc:
        # an unreadable manifest is reported by the checks that load the extension
        log.debug("%s: %s", name, exc)
        doc = None
    return of_manifest(doc) if doc else {"needs": {}, "problem": None, "note": None}


def of_distribution(dist: Any) -> dict[str, Any]:
    """:func:`of_manifest` for an installed distribution, read once per process."""
    return _of_installed(str(dist.metadata["Name"]), str(dist.version))


def unmet(ep: Any) -> str | None:
    """Why the code of this Python cannot run the extension of an entry point, or None."""
    dist = getattr(ep, "dist", None)
    if dist is None or not any(e.group == "frontier.plugins" for e in dist.entry_points):
        return None
    return of_distribution(dist)["problem"]


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "folders", nargs="*", type=Path, help="Folders of unpacked wheels, or plugin.toml files"
    )
    parser.add_argument("--job", help='JSON {"config": {...}, "argv": [...]}: what a run asks for')
    parser.add_argument("--json", action="store_true", help="Print JSON (always)")
    parser.add_argument("--compact", action="store_true", help="On one line")
    args = parser.parse_args()
    job = json.loads(args.job) if args.job else {}
    names = named(job.get("config"), job.get("argv") or ())
    rows = []
    for folder in args.folders:
        try:
            doc, entry_points = read_site(folder)
        except (ValueError, OSError) as exc:
            rows.append({"path": str(folder), "error": str(exc)})
            continue
        used = uses(names, entry_points)
        rows.append({"path": str(folder), "id": doc.get("id"), **of_manifest(doc), "used": used})
    answer = {"apis": host_apis(), "extensions": rows}
    print(json.dumps(answer, indent=None if args.compact else 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
