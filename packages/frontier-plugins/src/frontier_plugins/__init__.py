# SPDX-License-Identifier: Apache-2.0
"""Public compatibility contract shared by Frontier's Python extension loaders.

Discovery reads metadata and TOML without importing the extension. API versions here
describe public interfaces, not the Frontier application or the plugin's release.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import tomllib
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

__version__ = "1.9.0"

API_VERSIONS: dict[str, str] = dict.fromkeys(
    (
        "connectors",
        "importers",
        "exporters",
        "ops",
        "benchmarks",
        "geometry",
        "converters",
        "hosts",
        "models",
        "profilers",
        "views",
        "data_adapters",
        "dashboards",
        "solvers",
        "problems",
        "frameworks",
    ),
    "1.0.0",
)
ENTRY_POINT_APIS = {
    "frontier.connectors": "connectors",
    "frontier.importers": "importers",
    "frontier.exporters": "exporters",
    "frontier.ops": "ops",
    "frontier_eval.benchmarks": "benchmarks",
    "frontier_data.geometry": "geometry",
    "frontier_hub.converters": "converters",
    "frontier_deploy.hosts": "hosts",
    "frontier_train.models": "models",
    "frontier.profilers": "profilers",
    "frontier.views": "views",
    "frontier.data_adapters": "data_adapters",
    # Learned-solver architectures, and physics problems defined by an energy they minimise.
    "frontier.solvers": "solvers",
    "frontier.problems": "problems",
    # Physics-AI frameworks: a `framework.toml` and the lifecycle of `frontier.frameworks`.
    "frontier.frameworks": "frameworks",
}
#: The plugin kind (``plugin.toml`` ``kind``) of each entry-point family.
FAMILY_KINDS: dict[str, str] = {
    "connectors": "connector",
    "importers": "importer",
    "exporters": "exporter",
    "ops": "operation",
    "benchmarks": "benchmark",
    "geometry": "geometry",
    "converters": "converter",
    "hosts": "host",
    "models": "model",
    "profilers": "profiler",
    "views": "profiler",
    "data_adapters": "data-adapter",
    "dashboards": "dashboard",
    "solvers": "solver",
    "problems": "problem",
    "frameworks": "framework",
}
#: The name of the Frontier SDK in an ``[api]`` table: what of ``frontier`` an extension may
#: import. Its version is a number in the SDK's own code (``frontier/_version.py``).
SDK = "sdk"
#: What an SDK from before it carried a number counts as.
SDK_BEFORE_NUMBERS = "1.0"
_STATED = re.compile(r"""^(SDK_API|__version__)\s*(?::[^=]+)?=\s*["']([^"']+)["']""", re.M)
log = logging.getLogger("frontier.plugins")


def _code_folder(module: str) -> Path | None:
    """The folder of a top-level package as an import would find it; nothing is imported."""
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    folders = list(spec.submodule_search_locations or []) if spec else []
    return Path(folders[0]) if folders else None


def _stated(folder: Path, name: str) -> str | None:
    """The value of ``SDK_API`` or ``__version__`` written in a package's source."""
    for file in ("_version.py", "__init__.py"):
        try:
            text = (folder / file).read_text(encoding="utf-8")
        except OSError:
            continue
        for found, value in _STATED.findall(text):
            if found == name:
                return value
    return None


def sdk_level() -> str | None:
    """The number of the Frontier SDK this Python would import, from its source; None when
    there is no SDK here."""
    folder = _code_folder("frontier")
    if folder is None or not (folder / "__init__.py").is_file():
        return None
    return _stated(folder, "SDK_API") or SDK_BEFORE_NUMBERS


def host_apis() -> dict[str, str]:
    """Every interface this Python offers to extensions, with its version."""
    level = sdk_level()
    return {**API_VERSIONS, **({SDK: level} if level else {})}


def _sdk_problem(spec: str, accepted: SpecifierSet, current: str | None) -> str:
    if current is None:
        return f"It needs the Frontier SDK {spec}, and there is none in this environment."
    said = f"It needs the Frontier SDK {spec}, and this environment runs {current}."
    # an upper bound that is passed means the extension is the older of the two
    newer = [s for s in accepted if s.operator in ("<", "<=") and not s.contains(current)]
    if newer:
        return f"{said} Install a newer version of the extension."
    return (
        f"{said} Update Frontier where the extension runs, or install an older version of the "
        "extension."
    )


@dataclass
class Compatibility:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def compatible(self) -> bool:
        return not self.errors


class IncompatiblePluginError(RuntimeError):
    pass


def check_api(
    required: Any, *, available: dict[str, str] | None = None, family: str | None = None
) -> Compatibility:
    """Check PEP 440 ranges before loading code, including unknown required interfaces."""
    result = Compatibility()
    available = host_apis() if available is None else available
    if required is None or required == {}:
        result.warnings.append("No API compatibility declared; using the legacy v1 interface.")
        return result
    if not isinstance(required, dict):
        result.errors.append("api must be a table of API names and version ranges")
        return result
    if family and family not in required:
        result.errors.append(f"api.{family} must declare the interface this entry point uses")
    for name, spec in required.items():
        if not isinstance(spec, str) or not spec.strip():
            result.errors.append(f"api.{name} must be a nonempty version range")
            continue
        try:
            accepted = SpecifierSet(spec)
        except InvalidSpecifier:
            result.errors.append(f"api.{name} has an invalid version range: {spec}")
            continue
        current = available.get(name)
        if name == SDK:
            if current is None or not accepted.contains(current):
                result.errors.append(_sdk_problem(spec, accepted, current))
        elif current is None:
            result.errors.append(f"Required API {name} is not available")
        elif not accepted.contains(current):
            result.errors.append(f"Requires {name} API {spec}; this host provides {current}")
    return result


def running_version(name: str) -> str:
    """The version of an installed distribution. For Frontier's own packages it is the
    version of the code this Python would import: with sources in front of the installed
    packages, the metadata names a release that does not run."""
    module = re.sub(r"[-.]+", "_", name).lower()
    if module.split("_", 1)[0] != "frontier" or (folder := _code_folder(module)) is None:
        return metadata.version(name)
    try:
        dist = metadata.distribution(name)
        if Path(str(dist.locate_file(""))).resolve() == folder.resolve().parent:
            return dist.version
    except metadata.PackageNotFoundError:
        dist = None
    # a source tree: `<package>/pyproject.toml` beside `<package>/src/<module>`
    try:
        project = tomllib.loads((folder.parents[1] / "pyproject.toml").read_text())["project"]
        if re.sub(r"[-.]+", "_", str(project["name"])).lower() == module:
            return str(project["version"])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    if stated := _stated(folder, "__version__"):
        return stated
    if dist is None:
        raise metadata.PackageNotFoundError(name)
    return dist.version


def check_requirement(text: str) -> dict[str, Any]:
    """Validate an installed dependency, respecting environment markers and ranges."""
    row: dict[str, Any] = {"requirement": text, "installed": None, "ok": False}
    try:
        req = Requirement(text)
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            return row | {"ok": True, "skipped": True}
        installed = running_version(req.name)
        row["installed"] = installed
        row["ok"] = not req.specifier or req.specifier.contains(installed)
        if not row["ok"]:
            row["error"] = f"Requires {text}; installed {installed}"
    except metadata.PackageNotFoundError:
        row["error"] = f"Missing requirement {text}"
    except (InvalidRequirement, InvalidVersion, ValueError) as exc:
        row["error"] = f"Invalid requirement metadata {text}: {exc}"
    return row


def same_version(left: str, right: str) -> bool:
    try:
        return Version(left) == Version(right)
    except InvalidVersion:
        return False


def manifest_for_distribution(dist: Any) -> dict[str, Any] | None:
    """Find the manifest advertised by the distribution, without importing its package."""
    entries = [e for e in dist.entry_points if e.group == "frontier.plugins"]
    if not entries:
        return None
    manifests = []
    for ep in entries:
        module = ep.value.split(":", 1)[0].strip()
        # Resolve only the top-level package; find_spec on a dotted module imports parents.
        top, *tail = module.split(".")
        spec = importlib.util.find_spec(top)
        roots = list(spec.submodule_search_locations or []) if spec else []
        path = next(
            (
                Path(root).joinpath(*tail, "plugin.toml")
                for root in roots
                if Path(root).joinpath(*tail, "plugin.toml").is_file()
            ),
            None,
        )
        if path is None:
            raise ValueError(f"Manifest for {module} is missing")
        manifests.append(tomllib.loads(path.read_text()))
    if len(manifests) != 1:
        raise ValueError("A distribution must advertise one Frontier plugin manifest")
    return manifests[0]


def check_entry_point(ep: Any) -> Compatibility:
    """Shared preflight for all extension families; no plugin code is executed."""
    dist = getattr(ep, "dist", None)
    if dist is None:
        return Compatibility(warnings=["Entry point has no distribution metadata (legacy API)."])
    try:
        doc = manifest_for_distribution(dist)
        result = check_api((doc or {}).get("api"), family=ENTRY_POINT_APIS.get(ep.group))
        if doc and not same_version(str(doc.get("version", "")), dist.version):
            result.errors.append(
                "Plugin manifest version differs from its installed package version"
            )
        declared = (doc or {}).get("requires", [])
        if not isinstance(declared, list) or not all(isinstance(r, str) for r in declared):
            result.errors.append("requires must be a list of dependency specifiers")
            return result
        requirements: list[str] = [*(dist.requires or []), *declared]
        for requirement in dict.fromkeys(requirements):
            row = check_requirement(requirement)
            if not row["ok"]:
                result.errors.append(row["error"])
        return result
    except (ValueError, OSError, ImportError, AttributeError) as exc:
        return Compatibility(errors=[f"Cannot read plugin metadata: {exc}"])


def require_compatible(ep: Any) -> None:
    from frontier_plugins.extension_set import refusal

    if reason := refusal(ep):
        raise IncompatiblePluginError(f"{ep.name}: {reason}")
    result = check_entry_point(ep)
    if not result.compatible:
        raise IncompatiblePluginError(f"{ep.name}: " + "; ".join(result.errors))
    for warning in result.warnings:
        log.debug("%s: %s", ep.name, warning)
    state_file = (
        Path(os.environ.get("FRONTIER_HOME", str(Path.home() / ".frontier"))) / "plugins.toml"
    )
    if state_file.is_file():
        state = tomllib.loads(state_file.read_text())
        disabled = state.get("disabled", {})
        dist = getattr(ep, "dist", None)
        doc = manifest_for_distribution(dist) if dist else None
        plugin_id = (doc or {}).get("id") or getattr(dist, "metadata", {}).get("Name", "")
        family = ENTRY_POINT_APIS.get(ep.group, "")
        if plugin_id in disabled.get("plugins", []) or ep.name in disabled.get(family, []):
            raise IncompatiblePluginError(f"{ep.name}: plugin is disabled")
    _require_capability(ep)


def _require_capability(ep: Any) -> None:
    """A plugin whose manifest names a `capability` loads only when the organization's plan
    includes it (``FRONTIER_ENTITLEMENTS``; unrestricted without it)."""
    from frontier_plugins.entitlements import allows

    dist = getattr(ep, "dist", None)
    doc = manifest_for_distribution(dist) if dist else None
    capability = (doc or {}).get("capability")
    if isinstance(capability, str) and capability and not allows(capability):
        raise IncompatiblePluginError(
            f"{ep.name}: your organization's plan does not include {capability}"
        )


def load_entry_point(ep: Any) -> Any:
    require_compatible(ep)
    return ep.load()
