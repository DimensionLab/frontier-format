# SPDX-License-Identifier: Apache-2.0
"""The extensions a job may use.

A server hands every job the set of extensions installed for its submitter, their teams and
the organisation, as JSON in ``FRONTIER_EXTENSIONS``::

    {"schema": "frontier-extensions/1",
     "included": ["frontier-data", "frontier-prep"],
     "extensions": [{"id": "acme", "dist": "frontier-acme", "version": "1.2.0",
                     "digest": "<sha256 or null>", "file": "frontier_acme-1.2.0-....whl",
                     "scope": "user", "scope_name": "ada"}],
     "can_install": {"user": true, "team": ["Aero: grace"], "org": ["ada"]},
     "shared": false, "hidden": []}

``included`` extensions belong to Frontier itself. An extension without a digest is the
version in the server's own Python environment. An installed extension outside the set is
refused before its code is imported. ``shared`` is an organisation that still uses everything
the server brings without installing it: there an extension outside the list applies too (the
server's own source tree brings some that its Python environment does not list), except those
in ``hidden``, which the organisation gives to other teams only. Without the variable (a
laptop, a script) every installed extension applies. This decides what applies to a job;
it is no sandbox.
"""

from __future__ import annotations

import functools
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

ENV = "FRONTIER_EXTENSIONS"
SCHEMA = "frontier-extensions/1"


class ExtensionSetError(ValueError):
    """``FRONTIER_EXTENSIONS`` is there and cannot be read."""


class NotInstalledError(RuntimeError):
    """The extension is not installed for the person, team or organisation of this job."""


def normalize(name: str) -> str:
    """PEP 503 normalised distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class Extension:
    id: str
    dist: str
    version: str
    #: SHA-256 of the wheel in the server's store; None for the server's own environment
    digest: str | None = None
    #: file name of that wheel
    file: str = ""
    #: ``user``, ``team`` or ``org``, and whose
    scope: str = ""
    scope_name: str = ""


@dataclass(frozen=True)
class ExtensionSet:
    extensions: tuple[Extension, ...] = ()
    included: frozenset[str] = frozenset()
    #: who can install what is missing: ``user`` (bool), ``team`` and ``org`` (names)
    can_install: dict[str, Any] = field(default_factory=dict)
    #: the organisation uses what the server brings without installing it
    shared: bool = False
    #: ids the organisation gives to other teams only
    hidden: frozenset[str] = frozenset()

    def brought(self, dist: str, extension_id: str = "") -> bool:
        """Whether an extension outside the list applies because the server brings it."""
        if not self.shared:
            return False
        names = {normalize(dist), normalize(extension_id or dist)}
        return not names & {normalize(h) for h in self.hidden}

    def find(self, dist: str) -> Extension | None:
        wanted = normalize(dist)
        return next((e for e in self.extensions if normalize(e.dist) == wanted), None)

    def refusal(self, dist: str, version: str, extension_id: str = "") -> str | None:
        """Why the installed distribution must not be used, or None when it may."""
        if normalize(dist) in self.included:
            return None
        shown = extension_id or dist
        found = self.find(dist)
        if found is None:
            if self.brought(dist, extension_id):
                return None
            return f"The extension {shown} is not installed for you. {self.advice(shown)}"
        if found.version and not _same_version(found.version, version):
            return (
                f"The extension {shown} is installed for you as version {found.version}, but "
                f"this environment holds version {version}"
            )
        return None

    def advice(self, extension_id: str) -> str:
        """How to get an extension: the command, or the people who can run it."""
        command = f"frontier plugins install {extension_id} --for"
        ways = []
        if self.can_install.get("user"):
            ways.append(f"Install it for yourself: {command} me")
        for key, label in (("team", "your team"), ("org", "the organisation")):
            people = [str(p) for p in self.can_install.get(key) or []]
            if people:
                more = f" and {len(people) - 5} more" if len(people) > 5 else ""
                ways.append(f"For {label}, ask: {', '.join(people[:5])}{more}")
        if not ways:
            return "Ask an administrator of your organisation to install it."
        return ". ".join(ways) + "."


def _same_version(left: str, right: str) -> bool:
    from frontier_plugins import same_version

    return left == right or same_version(left, right)


def parse(text: str) -> ExtensionSet:
    try:
        doc = json.loads(text)
        if doc["schema"] != SCHEMA:
            raise ValueError(f"schema {doc['schema']!r} is not {SCHEMA}")
        rows = tuple(
            Extension(
                id=str(row["id"]),
                dist=str(row["dist"]),
                version=str(row.get("version") or ""),
                digest=row.get("digest") or None,
                file=str(row.get("file") or ""),
                scope=str(row.get("scope") or ""),
                scope_name=str(row.get("scope_name") or ""),
            )
            for row in doc["extensions"]
        )
        return ExtensionSet(
            extensions=rows,
            included=frozenset(normalize(str(n)) for n in doc.get("included", [])),
            can_install=dict(doc.get("can_install") or {}),
            # a server before `shared` marked what it brings by the scope of its rows
            shared=bool(doc.get("shared", any(row.scope == "server" for row in rows))),
            hidden=frozenset(str(h) for h in doc.get("hidden") or []),
        )
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ExtensionSetError(f"{ENV} cannot be read: {exc}") from exc


def dump(extensions: ExtensionSet) -> str:
    """The set as the value of ``FRONTIER_EXTENSIONS``."""
    return json.dumps(
        {
            "schema": SCHEMA,
            "included": sorted(extensions.included),
            "extensions": [vars(e) for e in extensions.extensions],
            "can_install": extensions.can_install,
            "shared": extensions.shared,
            "hidden": sorted(extensions.hidden),
        },
        sort_keys=True,
    )


@functools.lru_cache(maxsize=4)
def _parsed(text: str) -> ExtensionSet:
    return parse(text)


def current() -> ExtensionSet | None:
    """The set of this job, or None when no server handed one out."""
    text = os.environ.get(ENV)
    return None if text is None else _parsed(text)


def extension_id(dist: Any) -> str | None:
    """The id of the extension a distribution holds; None when it holds none."""
    return next((ep.name for ep in dist.entry_points if ep.group == "frontier.plugins"), None)


def refusal(ep: Any) -> str | None:
    """Why this job must not use an installed entry point, or None when it may. Reads
    metadata only. A distribution without a ``frontier.plugins`` entry point is part of the
    environment, not an extension somebody installs."""
    extensions = current()
    dist = getattr(ep, "dist", None)
    if extensions is None or dist is None:
        return None
    found = extension_id(dist)
    if found is None:
        return None
    return extensions.refusal(dist.metadata["Name"], dist.version, found)


def require(ep: Any) -> None:
    """Raise :class:`NotInstalledError` when this job must not use the entry point."""
    if reason := refusal(ep):
        raise NotInstalledError(reason)


def applicable(entries: Iterable[Any]) -> list[Any]:
    """The entry points this job may use."""
    return [ep for ep in entries if refusal(ep) is None]
