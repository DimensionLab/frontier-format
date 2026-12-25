# SPDX-License-Identifier: Apache-2.0
"""Portable subprocess execution over Frontier's authenticated outbound HTTPS API.

The board stays on its owning server. Each remote tool receives immutable input blobs;
its output directory is verified and synchronized before the board advances.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

PROTOCOL = 1
#: What a job expects of its runtime image: bumped when the overlay layout, the extras and
#: extension spec formats or the tools a job start needs change. Images carry theirs in the
#: `org.dimensionlab.frontier.runtime-contract` label and `FRONTIER_RUNTIME_CONTRACT`.
#: 2: extras accept git extensions and uploaded wheels; images may bake extras folders.
RUNTIME_CONTRACT = 2
#: Where an image keeps the extras folders it was built with (Frontier runtime images).
BAKED_EXTRAS = Path("/opt/frontier/extras")
MAX_UNPACKED_BYTES = 100 * 1024**3


def restore_file(source: Path, destination: Path) -> None:
    try:
        source.replace(destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        # Container /tmp and persistent volumes are different filesystems. Publish on
        # the destination filesystem only after the complete file has been copied.
        # The temporary file is closed before the rename: Windows refuses to rename or
        # delete a file that is still open.
        stream = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
        temporary = Path(stream.name)
        try:
            with stream, source.open("rb") as content:
                shutil.copyfileobj(content, stream)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        source.unlink()


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(archive: Path, root: Path) -> None:
    """Reject links, special files, duplicate members and traversal before writing."""
    with tarfile.open(archive, "r:") as tar:
        members = tar.getmembers()
        names: set[str] = set()
        size = 0
        for member in members:
            path = Path(member.name)
            if (
                path.is_absolute()
                or PurePosixPath(member.name).is_absolute()
                or PureWindowsPath(member.name).is_absolute()
                or ".." in path.parts
                or ".." in PurePosixPath(member.name).parts
                or not path.parts
                or not (member.isfile() or member.isdir())
                or member.name in names
            ):
                raise ValueError(f"Unsafe transfer member: {member.name}")
            names.add(member.name)
            size += member.size
            if size > MAX_UNPACKED_BYTES:
                raise ValueError("Transfer expands beyond the unpacked size limit")
        # Fresh extraction roots only: existing links must never redirect archive writes.
        root.mkdir(parents=True, exist_ok=False)
        tar.extractall(root, members=members, filter="data")


def _input_name(path: str) -> str:
    """The last component of an input path from either platform, or "file" when it has none."""
    name = re.split(r"[\\/]", path)[-1]
    return "file" if name in ("", ".", "..") else name


def pack(source: Path, archive: Path) -> str:
    # dereference: a versioned dataset keeps unchanged files as hard links between versions;
    # each one travels as a regular file, which is the only kind the other side accepts
    with tarfile.open(archive, "w", dereference=True) as tar:
        paths = sorted(source.rglob("*")) if source.is_dir() else [source]
        for path in paths:
            if path.name == ".remote-job.json":
                continue
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError(f"Transfer requires regular files: {path}")
            name = path.relative_to(source) if source.is_dir() else Path("file")
            info = tar.gettarinfo(str(path), str(name))
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            info.mode = 0o755 if info.isdir() else 0o644
            if info.isfile():
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
            else:
                tar.addfile(info)
    return digest_file(archive)


def replace(value: Any, mappings: dict[str, str]) -> Any:
    if isinstance(value, str):
        if not mappings:
            return value
        sources = "|".join(re.escape(s) for s in sorted(mappings, key=len, reverse=True))
        pattern = rf"(?<![\w/.-])(?:{sources})(?=$|[/\s\"'\],}}):])"
        return re.sub(pattern, lambda match: mappings[match.group()], value)
    if isinstance(value, list):
        return [replace(v, mappings) for v in value]
    if isinstance(value, dict):
        return {k: replace(v, mappings) for k, v in value.items()}
    return value


def paths_in(value: Any) -> set[Path]:
    if isinstance(value, str):
        if (value.startswith("/") or Path(value).is_absolute()) and "\n" not in value:
            try:
                path = Path(value)
                if path.exists():
                    return {path.absolute()}
            except OSError:
                pass
        try:
            parsed = json.loads(value.split("=", 1)[-1])
        except (ValueError, TypeError):
            return set()
        return paths_in(parsed) if parsed != value else set()
    if isinstance(value, list):
        return set().union(*(paths_in(v) for v in value))
    if isinstance(value, dict):
        return set().union(*(paths_in(v) for v in value.values()))
    return set()


#: seconds between snapshots of a running job's output when no checkpoint event asked for one
SNAPSHOT_SECS = 900.0
#: the least time between two snapshots, whatever asks for them
SNAPSHOT_MIN_SECS = 60.0
#: what a snapshot leaves out: the log travels as the job's log, changed inputs at the end
SNAPSHOT_SKIP = frozenset({"remote-tool.log", ".frontier-input-changes", ".remote-job.json"})
_EVENT_PREFIX = "frontier-event: "
#: the SDK's switch and line prefix for metrics a run prints instead of posting
#: (``frontier._server.METRICS_ECHO_ENV`` / ``METRICS_ECHO_PREFIX``)
METRICS_ECHO_ENV = "FRONTIER_METRICS_ECHO"
METRICS_PREFIX = "frontier-metrics: "
#: most metric records the relay posts in one request
METRICS_BATCH = 500


def _checkpoint_event(line: str) -> bool:
    if not line.startswith(_EVENT_PREFIX):
        return False
    try:
        event = json.loads(line[len(_EVENT_PREFIX) :])
    except ValueError:
        return False
    return isinstance(event, dict) and event.get("type") == "step.checkpoint"


def readable(path: Path) -> None:
    """Let the runtime's server read a file a job stored for it, whatever the job's umask."""
    path.chmod(0o644)


def one_line_of(exc: BaseException) -> str:
    text = " ".join(str(exc).split())[:300]
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


class Snapshots:
    """Copies of a running job's output that its client downloads while the job runs, so
    checkpoints survive an environment that ends before the job does.

    A snapshot is the whole output directory at one moment (JSON paths mapped back to the
    owner's), stored like a transfer under its digest and announced in the job's log as
    ``{"protocol": 1, "snapshot": <digest>}``. One is taken after each checkpoint event of the
    tool and every :data:`SNAPSHOT_SECS` while the output changes, at most one per
    :data:`SNAPSHOT_MIN_SECS`. The two newest are kept: the client may still be reading the
    one before. Snapshots are taken on a thread and never fail the job."""

    def __init__(self, output: Path, root: Path, reverse: dict[str, str]) -> None:
        self.output = output
        self.root = root
        self.reverse = reverse
        self.kept: list[str] = []
        self.warned = False
        self.signature: tuple[Any, ...] = ()
        self.last = time.monotonic()
        self.wanted = threading.Event()
        self.closed = threading.Event()
        self.lock = threading.Lock()
        #: the tool's lines and the announcements share stdout, a line at a time
        self.out = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def echo(self, line: str) -> None:
        with self.out:
            sys.stdout.write(line)
            sys.stdout.flush()

    def after(self, line: str) -> None:
        if _checkpoint_event(line):
            self.wanted.set()

    def close(self) -> None:
        """Stop taking snapshots and remove the stored ones: the job's result replaces them."""
        self.closed.set()
        self.wanted.set()
        self.thread.join()
        with self.lock:
            for digest in self.kept:
                (self.root / digest).unlink(missing_ok=True)
            self.kept.clear()

    def _loop(self) -> None:
        while not self.closed.is_set():
            asked = self.wanted.wait(timeout=SNAPSHOT_SECS)
            if self.closed.is_set():
                return
            wait = self.last + SNAPSHOT_MIN_SECS - time.monotonic()
            if wait > 0 and self.closed.wait(wait):
                return
            self.wanted.clear()
            self.warn_low_disk()
            try:
                self.take(force=asked)
            except Exception as exc:  # noqa: BLE001 - a file being written; the next one counts
                self.echo(f"Snapshot of the output skipped: {one_line_of(exc)}\n")

    def warn_low_disk(self) -> None:
        """Say once that the disk is nearly full: a full one stops the environment's
        database and loses what the job writes."""
        with contextlib.suppress(OSError):
            free = shutil.disk_usage(self.root).free
            if free < LOW_DISK_BYTES and not self.warned:
                self.warned = True
                self.echo(
                    f"The environment's disk is nearly full: {free / 1e9:.1f} GB free. The job "
                    "fails when it is full; write less, or use an environment with more disk.\n"
                )

    def _files(self) -> list[Path]:
        return [
            path
            for path in sorted(self.output.rglob("*"))
            if path.is_file()
            and not path.is_symlink()
            and path.relative_to(self.output).parts[0] not in SNAPSHOT_SKIP
        ]

    def take(self, force: bool = True) -> str | None:
        """Store a snapshot and announce it; None when the output did not change."""
        self.last = time.monotonic()
        files = self._files()
        signature = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files)
        if not files or (signature == self.signature and not force):
            return None
        handle, name = tempfile.mkstemp(prefix="snapshot-", suffix=".tar", dir=self.root)
        os.close(handle)
        archive = Path(name)
        # mkstemp makes the file private to the job's user, and the runtime's server may run
        # as another one (frontier-standalone: the server as `frontier`, jobs as root): it
        # could not serve the snapshot, and every download of it failed
        readable(archive)
        try:
            with tarfile.open(archive, "w") as tar:
                for path in files:
                    info = tarfile.TarInfo(str(path.relative_to(self.output)))
                    info.mode = 0o644
                    if path.suffix != ".json":
                        # streamed: a checkpoint may be larger than the memory to spare
                        info.size = path.stat().st_size
                        with path.open("rb") as stream:
                            tar.addfile(info, stream)
                        continue
                    data = path.read_bytes()
                    with contextlib.suppress(ValueError, UnicodeError):
                        data = json.dumps(replace(json.loads(data), self.reverse)).encode()
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            digest = digest_file(archive)
            archive.replace(self.root / digest)
        finally:
            archive.unlink(missing_ok=True)
        self.signature = signature
        with self.lock:
            if self.closed.is_set():
                (self.root / digest).unlink(missing_ok=True)
                return None
            if digest not in self.kept:
                self.kept.append(digest)
            while len(self.kept) > 2:
                (self.root / self.kept.pop(0)).unlink(missing_ok=True)
        self.echo(json.dumps({"protocol": PROTOCOL, "snapshot": digest}) + "\n")
        return digest


#: free space below which old transfers are removed, and the job's log warns
LOW_DISK_BYTES = 5 * 10**9
#: a transfer younger than this may still be on its way to or from its client
TRANSFER_MIN_AGE = 600.0
#: names the process group of a job's tool inside its work folder
_TOOL_PID = "tool.pid"


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return False


def tidy(root: Path, keep: set[str], low: int = LOW_DISK_BYTES) -> None:
    """Remove what earlier jobs left in the transfer folder: the work folders of runners that
    were killed (their tools are stopped first; they would hold the GPU), and, while the disk
    is short of space, the oldest inputs and results that this job does not use."""
    for left in root.glob("execute-*") if os.name == "posix" else ():
        owner = left.name.split("-")[1]
        if not owner.isdigit() or not _gone(int(owner)):
            continue
        with contextlib.suppress(OSError, ValueError):
            os.killpg(int((left / _TOOL_PID).read_text()), signal.SIGKILL)
            print(f"Stopped the tool of an earlier job whose runner was killed ({left.name})")
        shutil.rmtree(left, ignore_errors=True)
    now = time.time()
    old: list[tuple[float, Path]] = []
    for path in root.iterdir():
        with contextlib.suppress(OSError):
            age = now - path.stat().st_mtime
            if path.name.startswith("snapshot-") and age > TRANSFER_MIN_AGE:
                path.unlink()
            elif valid_digest(path.name) and path.name not in keep and age > TRANSFER_MIN_AGE:
                old.append((-age, path))
    for _, path in sorted(old):
        if shutil.disk_usage(root).free >= low:
            return
        size = path.stat().st_size
        path.unlink(missing_ok=True)
        print(f"Removed an old transfer to free {size / 1e9:.2f} GB")


def execute(
    request: dict[str, Any], root: Path, cancel_event: threading.Event | None = None
) -> dict[str, Any]:
    """Worker-side tool runner. Credentials and local server URLs never enter its child."""
    if request.get("protocol") != PROTOCOL:
        raise ValueError("Unsupported cloud execution protocol")
    root.mkdir(parents=True, exist_ok=True)
    keep = {str(item["digest"]) for item in request["inputs"]} | {str(request.get("code") or "")}
    keep |= {
        name.split(":")[1] for name in request.get("extras") or [] if name.startswith("wheel:")
    }
    try:
        tidy(root, keep)
    except OSError as exc:  # a folder that cannot be read does not stop the job
        print(f"The transfer folder could not be tidied: {one_line_of(exc)}")
    with tempfile.TemporaryDirectory(prefix=f"execute-{os.getpid()}-", dir=root) as temporary:
        work = Path(temporary)
        mappings: dict[str, str] = {}
        for index, item in enumerate(request["inputs"]):
            digest = item["digest"]
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Invalid input digest")
            archive = root / digest
            if digest_file(archive) != digest:
                raise ValueError("Input checksum mismatch")
            dest = work / f"input-{index}"
            unpack(archive, dest)
            if item["file"]:
                # A file travels as "file"; it runs under its own name, which tools may read
                # (a model file is told apart by its suffix).
                named = dest / _input_name(item["path"])
                if named.name != "file":
                    (dest / "file").rename(named)
                mappings[item["path"]] = str(named)
            else:
                mappings[item["path"]] = str(dest)
        output = work / "output"
        output.mkdir()
        if request["output"] in mappings:
            shutil.copytree(mappings[request["output"]], output, dirs_exist_ok=True)
        mappings[request["output"]] = str(output)
        # Model and dataset manifests may themselves contain absolute source paths.
        for directory in work.glob("input-*"):
            for manifest in directory.rglob("*.json"):
                try:
                    data = json.loads(manifest.read_text())
                except (ValueError, UnicodeError):
                    continue
                manifest.write_text(json.dumps(replace(data, mappings)))
        before = {
            str(path): digest_file(path)
            for directory in work.glob("input-*")
            for path in directory.rglob("*")
            if path.is_file()
        }
        argv = replace(request["argv"], mappings)
        argv[0] = sys.executable
        if refused := unsupported_tool(argv):
            raise ValueError(refused)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("FRONTIER_")
            and not any(part in k.upper() for part in ("TOKEN", "SECRET", "PASSWORD", "API_KEY"))
        }
        # the tool's run cannot reach the owning server: it prints its metrics, and the
        # client relays them to the run from this job's log (MetricsRelay)
        env.update(
            PYTHONUNBUFFERED="1", FRONTIER_PIPELINE_STEP=request["step"], **{METRICS_ECHO_ENV: "1"}
        )
        if request.get("extensions"):
            env["FRONTIER_EXTENSIONS"] = str(request["extensions"])
        # the machine's own worker may be older than this code and set nothing, or one thread
        # for a job that asked for no processors; this job is the machine's work
        from frontier._threads import OWN, limits

        add, said = limits({**env, OWN: os.environ.get(OWN, "")}, afresh=True)
        env.update(add)
        print(said, flush=True)
        report = extensions_in_use(env, argv)
        if refused := [r["problem"] for r in report if r.get("problem") and r.get("asked")]:
            # said by a process in the tool's place, so the job ends like any that failed
            # (a runner that gave no result would be started again)
            argv = [sys.executable, "-c", "import sys; sys.exit(sys.argv[1])", " ".join(refused)]
        (output / EXTENSIONS_FILE).write_text(json.dumps(report, indent=1))
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=cancel_event is not None,
        )
        if cancel_event is not None:
            (work / _TOOL_PID).write_text(str(proc.pid))
        finished = threading.Event()
        if cancel_event is not None:

            def watch_cancel() -> None:
                while not finished.is_set():
                    if cancel_event.wait(0.1):
                        if proc.poll() is None:
                            if os.name == "posix":
                                with contextlib.suppress(ProcessLookupError):
                                    os.killpg(proc.pid, signal.SIGTERM)
                            else:
                                proc.terminate()
                            try:
                                proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                if os.name == "posix":
                                    with contextlib.suppress(ProcessLookupError):
                                        os.killpg(proc.pid, signal.SIGKILL)
                                else:
                                    proc.kill()
                        return

            threading.Thread(target=watch_cancel, daemon=True).start()
        assert proc.stdout is not None
        reverse = {v: k for k, v in mappings.items()}
        snapshots = Snapshots(output, root, reverse)
        with (output / "remote-tool.log").open("w") as log:
            for line in _extension_lines(report):
                snapshots.echo(line)
                log.write(line)
            for line in proc.stdout:
                line = replace(line, reverse)
                snapshots.echo(line)
                if METRICS_PREFIX not in line:
                    log.write(line)
                snapshots.after(line)
        code = proc.wait()
        finished.set()
        snapshots.close()
        for index, item in enumerate(request["inputs"]):
            directory = work / f"input-{index}"
            for path in directory.rglob("*"):
                if not path.is_file() or before.get(str(path)) == digest_file(path):
                    continue
                relative = Path("file") if item["file"] else path.relative_to(directory)
                changed = output / ".frontier-input-changes" / str(index) / relative
                changed.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, changed)
        # Restore original paths before synchronizing manifests back to the owner.
        for manifest in output.rglob("*.json"):
            try:
                data = json.loads(manifest.read_text())
            except (ValueError, UnicodeError):
                continue
            manifest.write_text(json.dumps(replace(data, reverse)))
        archive = work / "result.tar"
        digest = pack(output, archive)
        readable(archive)
        archive.replace(root / digest)
        return {"protocol": PROTOCOL, "digest": digest, "exit_code": code}


#: The extensions a job used, with version and path, beside its other output.
EXTENSIONS_FILE = "extensions.json"


def extensions_in_use(env: dict[str, str], argv: Iterable[str] = ()) -> list[dict[str, Any]]:
    """The extensions a tool started with ``env`` loads, asked from the same Python, with
    ``problem`` for one its Frontier code cannot run and ``asked`` when ``argv`` names that one.
    A runtime that cannot say (an older ``frontier-plugins``) must not stop the job."""
    try:
        done = subprocess.run(
            [sys.executable, "-m", "frontier_data.remote", "extensions"]
            + ["--json", json.dumps(list(argv))],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        rows = json.loads(done.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return []
    return rows if isinstance(rows, list) else []


def _asked(rows: list[dict[str, Any]], argv: list[str]) -> list[dict[str, Any]]:
    """Mark the rows with a ``problem`` that a command asks for."""
    from importlib import metadata

    from frontier_data.carried import config_of
    from frontier_plugins import needs

    if not any(r.get("problem") for r in rows):
        return rows
    names = needs.named(config_of(argv), argv)
    for row in rows:
        if row.get("problem"):
            groups: dict[str, dict[str, str]] = {}
            for ep in metadata.distribution(row["dist"]).entry_points:
                groups.setdefault(ep.group, {})[ep.name] = ep.value
            row["asked"] = needs.uses(names, groups)
    return rows


def _extension_lines(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    from frontier_plugins import loaded

    return [line + "\n" for line in loaded.lines(rows)]


def progress(step: str, message: str, done: int = 0, total: int = 0) -> None:
    from frontier_data.board_run import emit

    data: dict[str, Any] = {"message": message}
    if total:
        data.update(done=done, total=total, fraction=min(1.0, done / total))
    emit("step.progress", step, data=data)


#: The modules a remote job may run (``python -m <module> ...``).
REMOTE_TOOLS = frozenset(
    {
        "frontier_train",
        "frontier_eval",
        "frontier_data",
        "frontier_prep",
        "frontier_data.board_run",
        "frontier_train.field_study",
        # simulation, verification and path-traced rendering of a learned-solver showcase
        "frontier_showcase.pipeline",
    }
)


def unsupported_tool(argv: Sequence[str]) -> str | None:
    """Why an environment does not run this command, or None when it does."""
    if len(argv) >= 3 and argv[1] == "-m" and argv[2] in REMOTE_TOOLS:
        return None
    named = argv[2] if len(argv) >= 3 and argv[1] == "-m" else " ".join(argv[:3])
    return (
        f"An environment does not run {named!r}. It runs these modules: "
        f"{', '.join(sorted(REMOTE_TOOLS))}. An extension's own work is started as a task: "
        "`python -m frontier_train train --config <file>` with `task: <its task>`."
    )


#: Optional libraries an environment can add to its runtime, by name. The names are fixed
#: here so that a request cannot make the runtime install an arbitrary package.
EXTRAS: dict[str, list[str]] = {
    "physicsnemo": ["nvidia-physicsnemo>=2.2,<3", "torch_geometric>=2.6", "safetensors>=0.4"],
    # articulated bodies (NVIDIA Newton) for extension problems such as airbag/dummy: what
    # frontier-nedo's own `articulated` extra holds
    "articulated": ["newton>=1.9"],
    # a renderer, not a library: see TOOLS
    "render": [],
    # ffmpeg with libx264 in a wheel, to encode rendered frames where they are
    "video": ["imageio-ffmpeg>=0.5,<1"],
}

#: Programs an extra adds, downloaded from a fixed URL and checked against a fixed SHA-256,
#: then linked into the extras folder's ``bin`` (which the worker puts on ``PATH``). Blender
#: is the official Linux x64 LTS build (Cycles with CUDA and OptiX); the same version as the
#: renders the showcase pipeline was tuned on, so a cloud render matches a local one.
TOOLS: dict[str, dict[str, Any]] = {
    "render": {
        "name": "blender",
        "url": "https://download.blender.org/release/Blender5.2/blender-5.2.3-linux-x64.tar.xz",
        "sha256": "78486c018b4443efe5e75ab54c290ed8c15abafd249b862c2c9ce2530a918eec",
        "binary": "blender-5.2.3-linux-x64/blender",
    },
}
_CODE_SKIP = {"__pycache__", "tests", ".pytest_cache", ".ruff_cache", "node_modules"}

#: An extension the runtime may install besides the named extras: a distribution from an
#: https git repository, pinned to a commit (what `installed_extensions` sends).
_EXTENSION = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._,-]+\])? @ git\+https://[A-Za-z0-9.-]+"
    r"/[A-Za-z0-9._/-]+\.git@[0-9a-f]{40}(#subdirectory=[A-Za-z0-9._/-]+)?"
)
#: An extension installed on the server from an uploaded wheel (`frontier plugins install
#: <file> --remote`, `frontier plugins dev`): the wheel travels to the environment as a
#: transfer and is named by its digest and file name.
_WHEEL = re.compile(r"wheel:([0-9a-f]{64}):([A-Za-z0-9][A-Za-z0-9._+-]*\.whl)")
#: A package the installer's dry run would add: `name==version` or `name @ url`.
_PLANNED = re.compile(r"^\s*\+\s+(\S+==\S+|\S+ @ \S+)\s*$", re.M)
#: What the installer says when requirements contradict each other or cannot be met, and when
#: a wheel is built for another platform (another system, processor or a newer glibc).
_CONFLICTS = ("No solution found", "incompatible with the current platform")
#: The compiled part of the runtime. It is no extension, but a job needs the server's: the
#: image has an older one or none.
NATIVE = "frontier-native"


def _sent_from_here(dist: Any) -> bool:
    """Whether a job sends this installed distribution from the server's own environment: an
    extension, and when the server named the job's set (``FRONTIER_EXTENSIONS``), one that is
    in it without a stored package."""
    from frontier_plugins import extension_set

    if extension_set.extension_id(dist) is None:
        return False
    current = extension_set.current()
    if current is None:
        return True
    found = current.find(str(dist.metadata["Name"]))
    return found is not None and not found.digest


def installed_extensions() -> list[str]:
    """The extensions installed here from a git repository, as requirements pinned to the
    installed commit (`name @ git+https://host/owner/repo.git@<commit>`). A job sent to an
    environment installs them there, so a problem an extension registers runs the same
    code on the GPU machine. Editable and index installs are not listed: a source checkout
    sends its packages as the code overlay, and an index package is in the image or not."""
    from importlib import metadata

    out: set[str] = set()
    for dist in metadata.distributions():
        if not _sent_from_here(dist):
            continue
        try:
            direct = json.loads(dist.read_text("direct_url.json") or "{}")
        except ValueError:
            continue
        vcs = direct.get("vcs_info") or {}
        url = str(direct.get("url", ""))
        commit = str(vcs.get("commit_id", ""))
        if vcs.get("vcs") != "git" or not url.startswith("https://") or not commit:
            continue
        repo = url.removesuffix(".git") + ".git"
        spec = f"{dist.metadata['Name']} @ git+{repo}@{commit}"
        if sub := direct.get("subdirectory"):
            spec += f"#subdirectory={sub}"
        if _EXTENSION.fullmatch(spec):
            out.add(spec)
    return sorted(out)


def _installed_from_wheels() -> dict[Path, tuple[str, str]]:
    """The wheel files the extensions of this environment were installed from, with the name
    and version of each. The file may be gone."""
    from importlib import metadata
    from urllib.parse import unquote, urlparse

    out: dict[Path, tuple[str, str]] = {}
    for dist in metadata.distributions():
        if not _sent_from_here(dist):
            continue
        try:
            direct = json.loads(dist.read_text("direct_url.json") or "{}")
        except ValueError:
            continue
        url = urlparse(str(direct.get("url", "")))
        if url.scheme != "file" or (direct.get("dir_info") or {}).get("editable"):
            continue
        path = Path(unquote(url.path))
        if path.suffix == ".whl" and _WHEEL.fullmatch(f"wheel:{'0' * 64}:{path.name}"):
            out[path] = (str(dist.metadata["Name"]), dist.version)
    return out


def uploaded_extensions() -> list[Path]:
    """The extensions installed here from a wheel file (an uploaded archive or a dev build),
    as the wheel paths, when the file is still there. A job sent to an environment sends
    these wheels and installs them there, like the git extensions of
    :func:`installed_extensions`; :func:`missing_wheels` names the others."""
    return sorted(path for path in _installed_from_wheels() if _readable(path))


def missing_wheels(sent: Iterable[Path] = ()) -> list[str]:
    """What a job has to say about the extensions of this server it cannot send: their wheel
    file is gone or cannot be read, and none of the ``sent`` wheels holds the same package. What
    depends on such an extension is left out on the environment too."""
    from frontier_plugins.extension_set import normalize

    there = {_wheel_name(wheel.name) for wheel in sent}
    return [
        f"The extension {name} {version} is installed on this server, but its file {path} is gone"
        " or cannot be read, so this job runs without it. Install the extension again."
        for path, (name, version) in sorted(_installed_from_wheels().items())
        if not _readable(path) and normalize(name) not in there
    ]


def native_wheel(folder: Path) -> tuple[Path | None, str]:
    """The server's compiled kernels (:data:`NATIVE`) as a wheel a job can send, and what the
    job says about it: which build it sends, or why it sends none.

    Nothing is sent unless the server's setting ``compute.send_kernels`` is on: the package
    holds compiled code that then leaves the server with every job. With it on, it is the
    file the package was installed from when that is still there, else the same
    wheel put together again in ``folder`` from the installed files, which are checked
    against their recorded digests. Environments are Linux machines with an x86-64 processor,
    so a server on another system has nothing to send. The environment's installer checks the
    wheel's glibc and leaves it out, by name, when the image is too old for it."""
    import base64
    import zipfile
    from importlib import metadata
    from urllib.parse import unquote, urlparse

    def none(why: str) -> tuple[None, str]:
        return None, (
            f"{NATIVE} is not sent with this job: {why}. Compiled solvers and kernels run from "
            "the environment's image if it has them; without them the slower paths are used."
        )

    from frontier.config import get_config

    # asked first: with the setting off nothing of the package is read, packed or sent
    if not get_config().bool("compute.send_kernels"):
        return none("the setting compute.send_kernels is off")
    try:
        dist = metadata.distribution(NATIVE)
    except metadata.PackageNotFoundError:
        return none("it is not installed on this server")
    tags = [
        line[4:].strip()
        for line in (dist.read_text("WHEEL") or "").splitlines()
        if line.startswith("Tag:")
    ]
    fitting = [t for t in tags if "linux" in t and t.endswith("x86_64")]
    if not fitting:
        return none(f"this server's build is for {', '.join(tags) or 'an unknown platform'}")
    said = f"Sending {NATIVE} {dist.version} of this server ({fitting[0]})"
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
    except ValueError:
        direct = {}
    if (direct.get("dir_info") or {}).get("editable"):
        return none("it is installed from a source checkout; install its wheel")
    url = urlparse(str(direct.get("url", "")))
    original = Path(unquote(url.path))
    if url.scheme == "file" and original.suffix == ".whl" and _readable(original):
        return original, said
    left = {"RECORD", "INSTALLER", "REQUESTED", "direct_url.json"}
    contents: dict[str, bytes] = {}
    for file in dist.files or []:
        name = file.as_posix()
        own = file.parent.name.endswith(".dist-info") and file.name in left
        if own or file.suffix == ".pyc" or name.startswith(("../", "/")):
            continue
        try:
            data = Path(str(dist.locate_file(file))).read_bytes()
        except OSError as exc:
            return none(f"its file {name} cannot be read ({exc.strerror})")
        digest = hashlib.sha256(data).digest()
        recorded = file.hash
        if recorded is not None and recorded.mode == "sha256":
            if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != recorded.value:
                return none(f"its file {name} was changed after the installation")
        contents[name] = data
    info = next((n.split("/")[0] for n in contents if n.endswith(".dist-info/WHEEL")), "")
    if not info or not any(n.endswith(".so") for n in contents):
        return none("its installation is incomplete")
    record = [
        f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(d).digest()).rstrip(b'=').decode()}"
        f",{len(d)}"
        for name, d in sorted(contents.items())
    ]
    contents[f"{info}/RECORD"] = "\n".join([*record, f"{info}/RECORD,,", ""]).encode()
    head = {t.rsplit("-", 1)[0] for t in fitting}
    platforms = ".".join(t.rsplit("-", 1)[1] for t in fitting if t.rsplit("-", 1)[0] == min(head))
    folder.mkdir(parents=True, exist_ok=True)
    wheel = folder / f"{info.removesuffix('.dist-info')}-{min(head)}-{platforms}.whl"
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as z:
        # fixed times and order: the same build has the same digest and travels once
        for name, data in sorted(contents.items(), key=lambda i: (".dist-info/" in i[0], i[0])):
            entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.compress_type, entry.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(entry, data)
    return wheel, said


def _readable(path: Path) -> bool:
    """A wheel this process can send: a file it may read. A wheel installed from a folder
    the server's account cannot open (an operator's home) is left out, not an error, and
    the environment keeps that package from its image."""
    try:
        return path.is_file() and os.access(path, os.R_OK)
    except OSError:
        return False


def _wheel_name(filename: str) -> str:
    return re.sub(r"[-_.]+", "-", filename.split("-")[0]).lower()


def code_root() -> Path | None:
    """The `packages/` folder of a source checkout this module runs from, or None when the
    packages are installed as wheels (then the runtime keeps the code of its image)."""
    packages = Path(__file__).resolve().parents[3]
    return packages if (packages / "frontier-data" / "src" / "frontier_data").is_dir() else None


def _distribution_info(project: Path) -> tuple[str, dict[str, bytes]] | None:
    """The `.dist-info` folder name and files that announce a package's entry points.

    The runtime runs the sent code from the module path without installing it, so without
    these its plugins (solvers, problems, examples, ...) would not be found. They are read
    from `pyproject.toml`; a package without a name there gets none."""
    import tomllib

    try:
        meta = tomllib.loads(project.read_text()).get("project", {})
    except (OSError, ValueError):
        return None
    name, version = meta.get("name"), meta.get("version", "0")
    if not isinstance(name, str) or not name:
        return None
    files = {"METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode()}
    groups = meta.get("entry-points", {})
    if groups:
        lines: list[str] = []
        for group in sorted(groups):
            lines.append(f"[{group}]")
            lines += [f"{key} = {value}" for key, value in sorted(groups[group].items())]
            lines.append("")
        files["entry_points.txt"] = "\n".join(lines).encode()
    folder = f"{re.sub(r'[-_.]+', '_', name).lower()}-{version}.dist-info"
    return folder, files


def _installed_elsewhere() -> set[str]:
    """Names of the extensions the server's environment has from a repository or a wheel:
    they are sent as such, pinned to what is installed."""
    from frontier_plugins.extension_set import normalize

    found = {normalize(re.split(r"[\[ @]", spec, maxsplit=1)[0]) for spec in installed_extensions()}
    return found | {_wheel_name(wheel.name) for wheel in uploaded_extensions()}


def _left_out_of_code(project: Path, elsewhere: set[str]) -> bool:
    """Whether a package of the source checkout stays out of the code a job sends. A job runs
    the installed version of an extension whatever its source, and the sent code comes first
    on the module path: so an extension is left out when it is not in the job's set, when it
    travels as a stored package, and when the server's environment has it from a repository
    or a wheel (``elsewhere``) and not from this checkout. A package that is private
    (``private = true`` in ``[tool.frontier]``) stays out unless the set names it: neither an
    organisation that shares the server's extensions nor a job without a set brings it."""
    import tomllib

    from frontier_plugins import extension_set

    current = extension_set.current()
    try:
        doc = tomllib.loads(project.read_text())
    except (OSError, ValueError):
        return False
    meta = doc.get("project", {})
    name = str(meta.get("name", ""))
    if doc.get("tool", {}).get("frontier", {}).get("private") is True:
        found = None if current is None else current.find(name)
        return found is None or bool(found.digest) or extension_set.normalize(name) in elsewhere
    if current is None:
        return False
    if "frontier.plugins" not in meta.get("entry-points", {}):
        return False
    if extension_set.normalize(name) in current.included:
        return False
    found = current.find(name)
    if extension_set.normalize(name) in elsewhere:
        return True
    if found is None:
        extension_ids = meta["entry-points"]["frontier.plugins"]
        return not current.brought(name, next(iter(extension_ids), ""))
    return bool(found.digest)


def pack_code(packages: Path, archive: Path) -> str:
    """Archive the `src` tree of every package under `packages` as `<package>/src/...`,
    without caches and tests, with fixed metadata: the same code gives the same digest.
    Each package also gets `<package>/src/<name>-<version>.dist-info` with its entry points,
    so the runtime finds its plugins on the module path."""
    from frontier_plugins import extension_set

    elsewhere = _installed_elsewhere() if extension_set.current() is not None else set()
    with tarfile.open(archive, "w", dereference=True) as tar:
        for source in sorted(packages.glob("*/src")):
            if _left_out_of_code(source.parent / "pyproject.toml", elsewhere):
                continue
            info_files = _distribution_info(source.parent / "pyproject.toml")
            if info_files is not None:
                folder, files = info_files
                base = source.relative_to(packages) / folder
                entry = tarfile.TarInfo(base.as_posix())
                entry.type, entry.mode = tarfile.DIRTYPE, 0o755
                tar.addfile(entry)
                for file_name, data in files.items():
                    entry = tarfile.TarInfo((base / file_name).as_posix())
                    entry.size, entry.mode = len(data), 0o644
                    tar.addfile(entry, io.BytesIO(data))
            for path in sorted(source.rglob("*")):
                relative = path.relative_to(packages)
                if _CODE_SKIP.intersection(relative.parts) or path.suffix in (
                    ".pyc",
                    ".so",
                    ".dylib",
                ):
                    continue
                if path.is_symlink() or not (path.is_file() or path.is_dir()):
                    continue
                info = tar.gettarinfo(str(path), relative.as_posix())
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                info.mode = 0o755 if info.isdir() else 0o644
                if info.isfile():
                    with path.open("rb") as stream:
                        tar.addfile(info, stream)
                else:
                    tar.addfile(info)
    return digest_file(archive)


def install_extras(root: Path, names: list[str]) -> Path:
    """Install the named extras next to the transfer store and return the folder to put on
    the module path. Only what the runtime's environment lacks is installed, so its own
    torch stays in use. The folder is on the environment's volume: a later machine with the
    same image reuses it."""
    import fcntl
    import subprocess

    extensions = [n for n in names if _EXTENSION.fullmatch(n)]
    wheels = [m for n in names if (m := _WHEEL.fullmatch(n))]
    unknown = [
        n for n in names if n not in EXTRAS and n not in extensions and not _WHEEL.fullmatch(n)
    ]
    if unknown:
        raise ValueError(
            f"Unknown extra {unknown[0]!r}; known: {', '.join(sorted(EXTRAS))}, an "
            "extension from an https git repository pinned to a commit, or an uploaded wheel"
        )
    # an uploaded wheel arrives as a transfer named by its digest; the installer needs the
    # wheel's own file name
    wheel_paths: list[str] = []
    for match in wheels:
        digest, filename = match.group(1), match.group(2)
        blob = root / digest
        if not blob.is_file() or digest_file(blob) != digest:
            raise ValueError(f"The wheel {filename} did not arrive intact")
        named = root.parent / "wheels" / digest / filename
        if not named.is_file():
            named.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(blob, named)
        wheel_paths.append(str(named))
    specs = sorted(
        {s for n in names if n in EXTRAS for s in EXTRAS[n]} | set(extensions) | set(wheel_paths)
    )
    tools = [TOOLS[n] for n in sorted(set(names)) if n in TOOLS]
    key = hashlib.sha256(
        json.dumps([specs, [t["sha256"] for t in tools], sys.version]).encode()
    ).hexdigest()[:16]
    # the image may carry this very folder already: built by this function at image build
    baked = BAKED_EXTRAS / f"extras-{key}"
    if (baked / ".frontier-extras.json").is_file():
        return baked
    target = root.parent / f"extras-{key}"
    done = target / ".frontier-extras.json"
    with (root.parent / f"extras-{key}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if done.is_file():
            return target
        pins: list[str] = []
        base: list[str] = []
        planned = ""
        left_out: dict[str, str] = {}
        if specs:
            uv = shutil.which("uv")
            if not uv:
                raise ValueError("Installing extras needs uv on the runtime image")
            base = [uv, "pip", "install", "--python", sys.executable]
            plan = subprocess.run([*base, "--dry-run", *specs], capture_output=True, text=True)
            planned = plan.stdout + plan.stderr
            if plan.returncode != 0:
                carried = {n: n for n in extensions}
                carried |= dict(zip([m.group(0) for m in wheels], wheel_paths, strict=True))
                fixed = [s for s in specs if s not in carried.values()]
                left_out = _unresolvable(base, fixed, carried, plan.stderr)
                if not left_out:
                    raise ValueError(f"Cannot resolve the extras: {plan.stderr.strip()[-800:]}")
        if left_out:
            for name, why in left_out.items():
                shown = name.split(":")[2] if _WHEEL.fullmatch(name) else name.split(" @")[0]
                # stderr: the last line of stdout is the folder the job reads
                print(
                    f"The extension {shown} is left out of this job, this environment cannot "
                    f"install it: {why}",
                    file=sys.stderr,
                    flush=True,
                )
            # a folder of its own, so a later image that can install them starts clean
            return install_extras(root, [n for n in names if n not in left_out])
        if specs:
            pins = _PLANNED.findall(planned)
            # the wheels themselves, not whatever the plan printed for them
            own = {_wheel_name(Path(w).name) for w in wheel_paths}
            pins = [
                p
                for p in pins
                if re.sub(r"[-_.]+", "-", re.split(r"[=@ \[]", p)[0]).lower() not in own
            ]
            pins += wheel_paths
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        for tool in tools:
            install_tool(target, tool)
        if pins:
            installed = subprocess.run(
                [*base, "--target", str(target), "--no-deps", *pins],
                capture_output=True,
                text=True,
            )
            if installed.returncode != 0:
                shutil.rmtree(target, ignore_errors=True)
                raise ValueError(f"Cannot install the extras: {installed.stderr.strip()[-800:]}")
        done.write_text(json.dumps({"extras": sorted(names), "installed": pins}, indent=1))
    return target


def _conflicts(error: str) -> bool:
    """Whether the installer stopped because a requirement cannot be met here."""
    return any(sign in " ".join(error.split()) for sign in _CONFLICTS)


def _unresolvable(
    base: list[str], fixed: list[str], carried: dict[str, str], error: str
) -> dict[str, str]:
    """The extensions this environment cannot install, with the resolver's reason.

    A job carries every extension of its server, also those its run does not use, so one
    whose requirements this image cannot meet must not stop the others. ``fixed`` are the
    extras the job names, which have to resolve; ``carried`` maps an extension's name in
    the job to its requirement. Extensions are added one at a time until none more fits, so
    one that needs another is tried again once that one is in. Empty when the failure is not
    a conflict between requirements or platforms (a network or git error), or the named extras
    fail."""
    import subprocess

    def conflict(specs: list[str]) -> str:
        plan = subprocess.run([*base, "--dry-run", *specs], capture_output=True, text=True)
        if plan.returncode == 0:
            return ""
        if not _conflicts(plan.stderr):
            raise ValueError(f"Cannot resolve the extras: {plan.stderr.strip()[-800:]}")
        return " ".join(plan.stderr.split())[-400:]

    if not _conflicts(error) or not carried or (fixed and conflict(fixed)):
        return {}
    kept: list[str] = []
    waiting = dict(carried)
    while True:
        reasons: dict[str, str] = {}
        for name, spec in waiting.items():
            if why := conflict([*fixed, *kept, spec]):
                reasons[name] = why
            else:
                kept.append(spec)
        if len(reasons) == len(waiting):
            return reasons
        if not reasons:
            return {}
        waiting = {n: carried[n] for n in reasons}


def install_tool(target: Path, tool: dict[str, Any]) -> Path:
    """Download ``tool["url"]``, check its SHA-256, unpack it under ``target/tools`` and link
    its binary into ``target/bin``. Returns the link."""
    import tarfile
    import urllib.request

    archive = target / "tools" / Path(tool["url"]).name
    archive.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with urllib.request.urlopen(tool["url"], timeout=60) as response, archive.open("wb") as out:
        while block := response.read(4 * 1024**2):
            digest.update(block)
            out.write(block)
    if digest.hexdigest() != tool["sha256"]:
        shutil.rmtree(target, ignore_errors=True)
        raise ValueError(f"Checksum mismatch for {tool['url']}")
    with tarfile.open(archive) as tar:
        tar.extractall(archive.parent, filter="tar")
    archive.unlink()
    binary = archive.parent / tool["binary"]
    if not binary.is_file():
        shutil.rmtree(target, ignore_errors=True)
        raise ValueError(f"{tool['binary']} is not in {tool['url']}")
    link = target / "bin" / tool["name"]
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(binary)
    return link


def stale_image(contract: int, overlay: bool, extras: list[str]) -> str | None:
    """Why the environment's image cannot run this job, or None. An image older than
    RUNTIME_CONTRACT installs named extras only; extensions and uploaded wheels need a newer
    one, unless this server sends its own code (then the newer installer runs from it)."""
    if overlay or contract >= RUNTIME_CONTRACT:
        return None
    newer = [e for e in extras if _EXTENSION.fullmatch(e) or _WHEEL.fullmatch(e)]
    if not newer:
        return None
    return (
        f"The environment's image (runtime contract {contract}) cannot install extensions; "
        f"this job needs contract {RUNTIME_CONTRACT} for {newer[0].split(' @')[0]}. Use an "
        "current Frontier runtime image (compute.image), or run the server from "
        "a source checkout so environments receive its code."
    )


#: Packages a job always runs from the code of the server that sent it, whatever its wheels
#: hold: the runtime itself.
RUNTIME_PACKAGES = frozenset(
    {
        "frontier",
        "frontier-agent",
        "frontier-connectors",
        "frontier-data",
        "frontier-deploy",
        "frontier-eval",
        "frontier-hub",
        "frontier-plugins",
        "frontier-prep",
        "frontier-train",
    }
)


def _package_of(source: Path) -> str:
    """The distribution a ``src`` folder of the sent code holds, from the metadata
    :func:`pack_code` puts there, else from the name of its package folder."""
    for info in source.glob("*.dist-info/METADATA"):
        for line in info.read_text(encoding="utf-8").splitlines():
            if line.startswith("Name: "):
                return re.sub(r"[-_.]+", "-", line[6:].strip()).lower()
    return re.sub(r"[-_.]+", "-", source.parent.name).lower()


def module_path(sent: list[str], extra: Path) -> tuple[list[str], list[str]]:
    """The module path of a job with the server's code (``sent``) and its installed extras,
    and the packages whose sent copy it leaves out.

    An extension that arrived as a wheel is the version the project installed, so the
    server's copy of the same package must not come before it. Only wheels that were
    installed count: one this environment could not install leaves the server's copy in use.
    The runtime's own packages always come from the server's code. Extensions installed from
    a git repository keep their place behind the sent code."""
    try:
        record = json.loads((extra / ".frontier-extras.json").read_text(encoding="utf-8"))
        names = [str(n) for n in record.get("extras", [])]
    except (OSError, ValueError):
        names = []
    brought = {_wheel_name(m.group(2)) for n in names if (m := _WHEEL.fullmatch(n))}
    brought -= RUNTIME_PACKAGES
    hidden = {entry: _package_of(Path(entry)) for entry in sent if entry}
    kept = [entry for entry, name in hidden.items() if name not in brought]
    return [*kept, str(extra)], sorted({n for n in hidden.values() if n in brought})


def worker_command(
    root: str, payload: dict[str, Any], code: str | None, extras: list[str]
) -> list[str]:
    """The command of a remote job. Without an overlay it starts the worker of the image.
    With one, a shell first unpacks the uploaded code once per digest and puts it in front
    of the image's own packages, so the worker itself and the tool it starts both run the
    code of the server that sent the job. An extension that comes as a wheel runs from that
    wheel instead (:func:`module_path`)."""
    import shlex

    worker = ["-m", "frontier_data.remote", "worker", "--root", root, "--json", json.dumps(payload)]
    if not code and not extras:
        return ["python", *worker]
    lines = [
        "set -e",
        f"root={shlex.quote(root)}",
        'py=/opt/venv/bin/python; [ -x "$py" ] || py=$(command -v python3 || command -v python)',
    ]
    if code:
        lines += [
            f'code="$root/code-{code}"',
            'if [ ! -d "$code" ]; then rm -rf "$code.$$"; mkdir -p "$code.$$"; '
            f'tar xf "$root/{code}" -C "$code.$$"; '
            'mv "$code.$$" "$code" 2>/dev/null || rm -rf "$code.$$"; fi',
            'for d in "$code"/*/src; do PYTHONPATH="$d${PYTHONPATH:+:$PYTHONPATH}"; done',
            "export PYTHONPATH",
        ]
    if extras:
        lines += [
            f'extra=$("$py" -m frontier_data.remote extras --root "$root" '
            f"--json {shlex.quote(json.dumps(extras))} | tail -n 1)",
            # without sent code the runtime of the image decides, and it has no second copy
            'path=$("$py" -m frontier_data.remote path --root "$extra" --json "[]" | tail -n 1)'
            if code
            else 'path="${PYTHONPATH:+$PYTHONPATH:}$extra"',
            '[ -n "$path" ] || { echo "The module path of this job is empty" >&2; exit 1; }',
            'export PYTHONPATH="$path"',
            '[ -d "$extra/bin" ] && export PATH="$extra/bin:$PATH"',
        ]
    lines.append('exec "$py" ' + " ".join(shlex.quote(a) for a in worker))
    return ["bash", "-c", "\n".join(lines)]


#: seconds between polls of a remote job that cannot be reached, and download attempts
RECONNECT_SECS = 2.0
#: how long a relay waits for an environment whose server stopped answering altogether (a
#: proxy's 404 for every path, ``frontier-standalone`` starting the server again) before the
#: job counts as lost. A job that its server no longer knows is lost at once.
OUTAGE_SECS = 900.0
#: polls in a row on which a server that answers must not know a job before it is lost
LOST_CONFIRMATIONS = 3
DOWNLOAD_ATTEMPTS = 6
#: statuses a proxy or a busy runtime returns for a moment; the request is worth repeating
TRANSIENT_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
#: how long a stopped job's runtime may take to stop its tool and pack what it wrote; past
#: it the newest snapshot is kept instead. A worker's stop grace has to cover this wait
#: and the download after it.
STOP_WAIT_SECS = 90.0


#: records of a job's log in one answer (the most a server gives), and answers per poll
LOG_PAGE = 500
LOG_PAGES = 40
#: how often a job that its environment lost is started again from its last checkpoint
MAX_RESTARTS = 3
#: how long a server that answers again is asked for its record of the outage
RECORD_WAIT_SECS = 60.0


class NoResultError(RuntimeError):
    """The remote job is over and its runner never reported a result: it was cancelled, or
    the runner, its worker or the machine was lost. A tool that fails has a result."""

    def __init__(self, job: str, state: str, error: str, tail: str) -> None:
        self.state = state
        self.error = error
        why = f" ({error})" if error else ""
        super().__init__(f"Remote job {job} ended without results: {state}{why}\n{tail}")


class MetricsRelay:
    """Posts the metrics a remote job's run prints (``frontier-metrics:`` lines of its log)
    to the run on this server, while the job runs.

    The SDK numbers a process's records from 0 under a stream id (``s``); the relay posts
    them in order, in batches, each with an ``Idempotency-Key`` derived from the stream and
    the batch's first and last number. Its cursor (``state``: the last number posted per
    stream, the batch being posted and the log offset read up to) is saved through ``save``
    before and after each post, so a relay that restarts reads the log again from that
    offset, posts the batch it may have posted already with the same key (the server keeps
    it once) and skips what it posted. ``post(records, key)`` raises on failure; a failed
    post is tried again on the next poll, a rejected one is dropped."""

    def __init__(
        self,
        post: Any,
        scope: str,
        state: dict[str, Any] | None = None,
        save: Any = None,
        batch: int = METRICS_BATCH,
    ) -> None:
        state = state or {}
        self.post = post
        self.scope = scope
        self.save = save
        self.batch = batch
        posted = state.get("posted")
        self.posted: dict[str, int] = (
            {str(k): int(v) for k, v in posted.items()} if isinstance(posted, dict) else {}
        )
        pending = state.get("pending")
        self.pending: list[Any] | None = (
            pending if isinstance(pending, list) and len(pending) == 3 else None
        )
        self.log_offset = int(state.get("log_offset") or 0)
        #: records read and not posted, by stream and number
        self.buffer: dict[str, dict[int, dict[str, Any]]] = {}
        self.sent = 0
        self.skipped = 0
        self.failures = 0
        self._warned = ""

    def feed(self, line: str) -> bool:
        """Take the records of one log line; False when it holds none."""
        at = line.find(METRICS_PREFIX)
        if at < 0:
            return False
        try:
            message = json.loads(line[at + len(METRICS_PREFIX) :])
            stream = str(message.get("s") or "")
            first = int(message["seq"])
            records = message["records"]
        except (ValueError, KeyError, TypeError, AttributeError):
            return True  # a damaged line: its numbers are skipped when later ones arrive
        if not isinstance(records, list):
            return True
        done = self.posted.get(stream, -1)
        held = self.buffer.setdefault(stream, {})
        for offset, record in enumerate(records):
            if first + offset > done and isinstance(record, dict):
                held[first + offset] = record
        return True

    def key(self, stream: str, first: int, last: int) -> str:
        import uuid

        name = f"frontier-metrics:{self.scope}:{stream}:{first}:{last}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, name))

    def state(self) -> dict[str, Any]:
        return {"posted": dict(self.posted), "pending": self.pending, "log_offset": self.log_offset}

    def _save(self) -> None:
        if self.save is not None:
            try:
                self.save(self.state())
            except OSError as exc:
                self._warn(f"the metrics cursor could not be saved: {one_line_of(exc)}")

    def _warn(self, text: str) -> None:
        if text != self._warned:
            self._warned = text
            print(f"Metrics relay: {text}", flush=True)

    def _send(self, stream: str, first: int, last: int) -> bool:
        """Post records ``first..last`` of ``stream``; False to try again later."""
        held = self.buffer.get(stream, {})
        records = [held[n] for n in range(first, last + 1) if n in held]
        self.pending = [stream, first, last]
        self._save()
        try:
            if records:
                self.post(records, self.key(stream, first, last))
        except Exception as exc:  # noqa: BLE001 - the run's metrics never fail the job
            status = getattr(exc, "status", None)
            if status is None or status in TRANSIENT_STATUS:
                # held, not dropped: the batch goes when the server takes it; said once per
                # kind of failure, and again with how much waits every so often
                self.failures += 1
                if self.failures == 1 or self.failures % 30 == 0:
                    waiting = sum(len(h) for h in self.buffer.values())
                    print(
                        f"Metrics relay: posting metrics failed {self.failures} times, trying "
                        f"again ({waiting} records waiting): {one_line_of(exc)}",
                        flush=True,
                    )
                return False
            self._warn(f"the server rejected {len(records)} metric records: {one_line_of(exc)}")
            self.skipped += len(records)
        else:
            self.sent += len(records)
            self.failures = 0
        for n in range(first, last + 1):
            held.pop(n, None)
        self.posted[stream] = last
        self.pending = None
        return True

    def flush(self, log_offset: int | None = None, final: bool = False) -> None:
        """Post what was read: the batch a restarted relay left pending first, then each
        stream's records in order. A number missing while later ones were read is lost
        (a damaged line) and skipped. ``log_offset`` is where the log has been read to; it
        is saved once everything read before it is posted."""
        if self.pending is not None:
            stream, first, last = str(self.pending[0]), int(self.pending[1]), int(self.pending[2])
            held = self.buffer.get(stream, {})
            if not final and not all(n in held for n in range(first, last + 1)):
                if not held or max(held) < last:
                    return  # not read again yet
            if not self._send(stream, first, last):
                return
        for stream, held in self.buffer.items():
            while held:
                start = self.posted.get(stream, -1) + 1
                if start not in held:
                    lowest = min(held)
                    self.skipped += lowest - start
                    self._warn(f"metric records {start}..{lowest - 1} were not readable")
                    start = lowest
                end = start
                while end + 1 in held and end + 1 - start < self.batch:
                    end += 1
                if not self._send(stream, start, end):
                    return
        if log_offset is not None:
            self.log_offset = log_offset
        self._save()


class Stopped(KeyboardInterrupt):
    """The relay was asked to stop (SIGTERM, SIGINT) and has stopped the remote job; what
    the job wrote until then is in the output directory."""


def transient(exc: BaseException) -> bool:
    """Whether a failed request to a remote runtime is worth repeating: the connection
    dropped, or a proxy in front of it answered with a passing error."""
    import httpx

    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in TRANSIENT_STATUS
    return False


class Dedicated:
    def __init__(self, http: Any) -> None:
        self.http = http
        self.step = ""
        #: the next log record of the remote job to print, and whether any was printed
        self.log_offset = 0
        self.streamed = False
        #: the newest snapshot of the job's output its log announced
        self.snapshot = ""
        #: posts the metrics the job's run prints to the run here, when there is one
        self.metrics: MetricsRelay | None = None

    def call(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self.http.request(method, "/api/v1" + path, **kwargs)
        response.raise_for_status()
        return response.json()

    def info(self, digest: str) -> dict[str, Any]:
        return self.call("GET", f"/compute/transfers/{digest}")

    def upload(self, digest: str, path: Path) -> None:
        def chunks():
            size = path.stat().st_size
            done = 0
            with path.open("rb") as stream:
                while block := stream.read(4 * 1024**2):
                    yield block
                    done += len(block)
                    progress(self.step, "Staging inputs", done, size)

        self.call("PUT", f"/compute/transfers/{digest}", content=chunks())

    def submit(self, payload: dict[str, Any]) -> str:
        root = self.info("0" * 64)["root"]
        return self.call(
            "POST",
            "/jobs",
            json={
                "name": f"Remote: {payload['step']}",
                "backend": "local",
                "command": worker_command(
                    root,
                    {k: v for k, v in payload.items() if k not in ("code", "extras")},
                    payload.get("code"),
                    payload.get("extras") or [],
                ),
            },
        )["id"]

    def status(self, job: str) -> dict[str, Any]:
        status = self.call("GET", f"/jobs/{job}")
        if status["state"] not in {"succeeded", "failed", "cancelled"}:
            return {"finished": False, "state": status["state"]}
        response = self.http.get(f"/api/v1/jobs/{job}/log")
        response.raise_for_status()
        for line in reversed(response.text.splitlines()):
            try:
                result = json.loads(line)
            except ValueError:
                continue
            if (
                isinstance(result, dict)
                and result.get("protocol") == PROTOCOL
                and "snapshot" not in result
            ):
                return {"finished": True, "result": result}
        # the runtime's own words: without them a failure there cannot be understood here
        tail = "\n".join(response.text.strip().splitlines()[-25:])[-3000:]
        raise NoResultError(job, str(status["state"]), str(status.get("error") or ""), tail)

    def cancel(self, job: str) -> None:
        self.call("POST", f"/jobs/{job}/cancel")

    def exited(self, job: str) -> bool:
        """Whether the job's process has ended: its worker reported an exit code. A
        cancelled job is marked so at once; its process may still be packing its output."""
        return self.call("GET", f"/jobs/{job}").get("exit_code") is not None

    def stream(self, job: str) -> int:
        """Print the records of the remote job's log written since the last call and relay
        its metrics; returns how many records were read. While the job runs, its last
        record is held back: lines may still continue it."""
        page = self.call(
            "GET",
            f"/jobs/{job}/log",
            params={
                "format": "json",
                "raw": "1",
                "offset": self.log_offset,
                "limit": LOG_PAGE,
            },
        )
        rows = page.get("lines") or []
        if page.get("running") and rows:
            rows = rows[:-1]
        for row in rows:
            for line in [row.get("text", ""), *row.get("more", [])]:
                if self.metrics is not None and self.metrics.feed(line):
                    continue
                if METRICS_PREFIX in line:
                    continue  # metrics for a run this relay does not post to
                if not line.startswith('{"protocol"'):
                    print(line, flush=True)
                    continue
                with contextlib.suppress(ValueError):
                    announced = json.loads(line)
                    if isinstance(announced, dict) and valid_digest(announced.get("snapshot")):
                        self.snapshot = announced["snapshot"]
            self.streamed = True
        self.log_offset = int(page.get("offset", self.log_offset)) + len(rows)
        if self.metrics is not None:
            self.metrics.flush(self.log_offset, final=not page.get("running"))
        return len(rows)

    def drain(self, job: str, limit: int = 10_000) -> None:
        """Read the rest of a finished job's log (a page holds at most 500 records)."""
        for _ in range(limit):
            if not self.stream(job):
                return

    def download(self, digest: str, path: Path) -> None:
        with self.http.stream("GET", f"/api/v1/compute/transfers/{digest}/content") as response:
            response.raise_for_status()
            with path.open("wb") as stream:
                for chunk in response.iter_bytes():
                    stream.write(chunk)


class Serverless:
    chunk_size = 4 * 1024**2

    def __init__(self, http: Any) -> None:
        self.http = http
        self.step = ""
        self.active: str | None = None

    def call(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self.http.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()

    def submit(self, payload: dict[str, Any]) -> str:
        return self.call(
            "POST", "/run", json={"input": {"execution": {"op": "execute", "request": payload}}}
        )["id"]

    def status(self, job: str) -> dict[str, Any]:
        value = self.call("GET", f"/status/{job}")
        if value["status"] not in {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}:
            return {"finished": False, "state": value["status"]}
        if value["status"] != "COMPLETED":
            raise RuntimeError(f"Serverless job {job}: {value['status']}")
        output = value.get("output")
        if isinstance(output, list):
            output = output[-1] if output else {}
        if not isinstance(output, dict) or output.get("status") != 200:
            raise RuntimeError(f"Serverless worker rejected the request: {output}")
        return {"finished": True, "result": output["json"]}

    def cancel(self, job: str) -> None:
        self.call("POST", f"/cancel/{job}")

    def operation(self, **request: Any) -> dict[str, Any]:
        job = self.call("POST", "/run", json={"input": {"execution": request}})["id"]
        self.active = job
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                status = self.status(job)
                if status["finished"]:
                    return status["result"]
                time.sleep(1)
            raise TimeoutError("Serverless transfer timed out")
        except BaseException:
            self.cancel(job)
            raise
        finally:
            self.active = None

    def info(self, digest: str) -> dict[str, Any]:
        return self.operation(op="status", digest=digest)

    def upload(self, digest: str, path: Path) -> None:
        import base64

        with path.open("rb") as stream:
            offset = 0
            while data := stream.read(self.chunk_size):
                self.operation(
                    op="put", digest=digest, offset=offset, data=base64.b64encode(data).decode()
                )
                offset += len(data)
                progress(self.step, "Staging inputs", offset, path.stat().st_size)
        self.operation(op="commit", digest=digest, size=path.stat().st_size)

    def download(self, digest: str, path: Path) -> None:
        import base64

        size = self.info(digest)["size"]
        with path.open("wb") as stream:
            for offset in range(0, size, self.chunk_size):
                chunk = self.operation(op="get", digest=digest, offset=offset)
                stream.write(base64.b64decode(chunk["data"], validate=True))


def valid_digest(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def restore_output(restored: Path, output: Path) -> int:
    """Move the files of an unpacked result or snapshot into ``output``; returns how many."""
    count = 0
    for path in sorted(restored.rglob("*")):
        destination = output / path.relative_to(restored)
        if path.is_file():
            if not destination.resolve().is_relative_to(output.resolve()):
                raise ValueError("Result destination leaves the job output directory")
            destination.parent.mkdir(parents=True, exist_ok=True)
            restore_file(path, destination)
            count += 1
    return count


def keep_snapshot(transport: Any, digest: str, output: Path, temporary: Path) -> int:
    """Download a snapshot the remote job announced and put its files into ``output``.
    Returns how many files it held. Raises like a download."""
    archive = temporary / "snapshot.tar"
    transport.download(digest, archive)
    if digest_file(archive) != digest:
        raise ValueError("Snapshot checksum mismatch")
    restored = temporary / "snapshot"
    shutil.rmtree(restored, ignore_errors=True)
    try:
        unpack(archive, restored)
        return restore_output(restored, output)
    finally:
        archive.unlink(missing_ok=True)
        shutil.rmtree(restored, ignore_errors=True)


#: what an environment's diagnostics are kept as in the job's output (attached to its run)
DIAGNOSTICS_FILE = "environment-diagnostics.json"
#: the environment's outages a job survived (its server stopped and came back)
EVENTS_FILE = "environment-events.json"
#: files of an output that the relay wrote: no result of the job
KEPT_HERE = frozenset({".remote-job.json", DIAGNOSTICS_FILE, EVENTS_FILE})
#: how long the probe job of a diagnosis may take
PROBE_SECS = 60.0
#: Runs on the environment with the interpreter of its image (the sent code may be gone with
#: a restarted container): what the container knows of its own start, memory and GPU.
PROBE = r"""
import json, os, subprocess, time
def read(path, limit=4000):
    try:
        with open(path, errors="replace") as f:
            return f.read()[-limit:]
    except OSError as exc:
        return f"unreadable: {exc}"
def run(*argv):
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=20).stdout[-4000:]
    except Exception as exc:
        return f"failed: {exc}"
up = float(read("/proc/uptime").split()[0]) if os.path.exists("/proc/uptime") else None
ticks = os.sysconf("SC_CLK_TCK")
try:
    start = int(read("/proc/1/stat").rsplit(")", 1)[1].split()[19]) / ticks
except Exception:
    start = None
work = os.environ.get("FRONTIER_WORKDIR", "/workspace")
def listing(root):
    out = []
    for base, dirs, files in os.walk(root):
        if base.count(os.sep) - root.count(os.sep) >= 2:
            dirs[:] = []
        for name in files[:20]:
            path = os.path.join(base, name)
            try:
                out.append([path, os.path.getsize(path), int(os.path.getmtime(path))])
            except OSError:
                pass
        if len(out) > 200:
            break
    return out
print("frontier-diagnostics: " + json.dumps({
    "now": int(time.time()),
    "host_uptime_s": up,
    "container_started_s_ago": None if up is None or start is None else round(up - start),
    "memory_events": read("/sys/fs/cgroup/memory.events"),
    "memory_max": read("/sys/fs/cgroup/memory.max"),
    "memory_peak": read("/sys/fs/cgroup/memory.peak"),
    "memory_v1_oom": read("/sys/fs/cgroup/memory/memory.oom_control"),
    "meminfo": read("/proc/meminfo", 600),
    "processes": run("ps", "-eo", "pid,etimes,rss,args", "--sort=-rss"),
    "gpu": run("nvidia-smi", "--query-gpu=name,memory.used,memory.total,temperature.gpu",
               "--format=csv"),
    "kernel_log": run("dmesg", "--ctime"),
    "max_uptime_s": os.environ.get("FRONTIER_ENVIRONMENT_MAX_UPTIME_S"),
    # what frontier-standalone recorded about exits of the server and the worker
    "supervisor_events": read(os.path.join(".frontier-standalone", "events.jsonl"), 8000),
    "server_log": read(os.path.join(".frontier-standalone", "server.log"), 8000),
    "postgres_log": read(os.path.join(
        os.path.dirname(os.environ.get("FRONTIER_DB") or "x"), "postgres", "data", "start.log")),
    "disk": run("df", "-B1", work, "/", "/tmp"),
    "largest": run("sh", "-c", 'du -xb --max-depth=4 "$0" 2>/dev/null | sort -rn | head -25', work),
    "workdir": listing(work),
}))
"""


def answered_by(exc: BaseException) -> dict[str, Any]:
    """Who gave an error answer: its body and the headers that name a proxy. The Frontier
    server answers JSON (``{"error": ...}``); a provider's proxy, when nothing listens behind
    it, answers a page of its own."""
    response = getattr(exc, "response", None)
    if response is None:
        return {}
    try:
        body = response.text[:300]
    except Exception:  # noqa: BLE001 - a streamed body that was not read
        body = ""
    headers = {
        k: v
        for k, v in response.headers.items()
        if k.lower() in {"server", "content-type", "via", "cf-ray", "x-runpod-proxy"}
    }
    return {"body": body, "headers": headers}


def answering(transport: Any) -> bool:
    """Whether the environment's server answers at all, about anything: a 404 for the job
    from a server that answers means the job is gone; from one that does not (the pod's
    proxy answers for it), that the server is down for now."""
    call = getattr(transport, "call", None)
    if call is None:
        return True
    try:
        call("GET", "/server")
    except Exception:  # noqa: BLE001 - any failure is an answer to the question
        return False
    return True


def _epoch(stamp: Any) -> float:
    """Seconds since the epoch of an ISO time ``...Z``; 0 for anything else."""
    import calendar

    try:
        return float(calendar.timegm(time.strptime(str(stamp), "%Y-%m-%dT%H:%M:%SZ")))
    except ValueError:
        return 0.0


def describe_exit(event: dict[str, Any]) -> str:
    """One line for an exit the environment's supervisor recorded."""
    if "status" not in event and event.get("note"):
        return f"the {event.get('process', 'process')} {event['note']}"
    text = f"the {event.get('process', 'process')} exited with status {event.get('status', '?')}"
    if event.get("signal"):
        text += f" (signal {event['signal']})"
    if event.get("uptime_s") is not None:
        text += f" after {event['uptime_s']} s"
    counters = (event.get("memory") or {}).get("events") or {}
    if counters.get("oom_kill"):
        text += f"; out-of-memory kills in the container: {counters['oom_kill']}"
    return text


def note_outage(transport: Any, output: Path, seconds: float) -> None:
    """The environment's server answers again after ``seconds``: say what its supervisor
    recorded about the exit and keep it in :data:`EVENTS_FILE` of the output. Never raises."""
    found: dict[str, Any] = {}
    # a server that has just come back may fail the next request again
    until = time.monotonic() + RECORD_WAIT_SECS
    while True:
        try:
            found = transport.call("GET", "/server") or {}
            break
        except Exception as exc:  # noqa: BLE001 - the job goes on; this is only the record
            found = {"error": one_line_of(exc)}
        if time.monotonic() >= until:
            break
        time.sleep(RECONNECT_SECS)
    exits = found.get("supervisor") if isinstance(found, dict) else None
    # the exits during this outage (the two clocks may differ by a little)
    since = time.time() - seconds - 120
    recent = [
        e
        for e in (exits if isinstance(exits, list) else [])
        if isinstance(e, dict) and _epoch(e.get("at")) >= since
    ]
    if recent:
        said = "; its supervisor recorded that " + "; then ".join(map(describe_exit, recent))
    elif isinstance(exits, list):
        said = "; its supervisor recorded no exit: the server kept running, the way to it failed"
    else:
        said = ""
    free = found.get("free_disk_bytes") if isinstance(found, dict) else None
    if isinstance(free, int | float):
        said += f"; {free / 1e9:.1f} GB of its disk are free"
    print(f"The environment's server answered again after {seconds:.0f} s{said}", flush=True)
    try:
        path = output / EVENTS_FILE
        held = json.loads(path.read_text()) if path.exists() else {}
        outages = held.get("outages", []) if isinstance(held, dict) else []
        outages.append(
            {
                "recovered_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "seconds": round(seconds),
                "server": found,
            }
        )
        path.write_text(json.dumps({"outages": outages[-20:]}, indent=2, default=str))
    except (OSError, ValueError) as exc:
        print(f"The outage could not be recorded: {one_line_of(exc)}", flush=True)


def lost(exc: BaseException) -> bool:
    """Whether the remote job is gone while the relay follows it: its runtime no longer
    knows it (404), or no longer answers."""
    import httpx

    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 404
    return isinstance(exc, httpx.TransportError)


def diagnose(transport: Any, job: str, wait: float = PROBE_SECS) -> dict[str, Any]:
    """What an environment says about itself and the job: its server (start, jobs), the
    job's record, and a probe job's view of the container (uptime, out-of-memory kills,
    GPU, processes, files). Each part that cannot be had says why."""
    call = getattr(transport, "call", None)
    if call is None:
        return {"error": "this runtime is not a dedicated environment"}
    found: dict[str, Any] = {}

    def ask(key: str, path: str, **kwargs: Any) -> Any:
        try:
            found[key] = call("GET", path, **kwargs)
        except Exception as exc:  # noqa: BLE001 - a diagnosis records what it cannot reach
            found[key] = {"error": one_line_of(exc), **answered_by(exc)}
        return found[key]

    ask("server", "/server")
    ask("job", f"/jobs/{job}")
    ask("jobs", "/jobs", params={"limit": 20})
    if isinstance(found["server"], dict) and "error" in found["server"]:
        return found  # nothing answers: no probe can run
    try:
        probe = call(
            "POST",
            "/jobs",
            json={
                "name": "Remote: diagnostics",
                "backend": "local",
                "command": [
                    "bash",
                    "-c",
                    'exec "$(command -v python3 || command -v python)" -c "$0"',
                    PROBE,
                ],
            },
        )["id"]
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            state = call("GET", f"/jobs/{probe}").get("state")
            if state in {"succeeded", "failed", "cancelled"}:
                break
            time.sleep(RECONNECT_SECS)
        response = transport.http.get(f"/api/v1/jobs/{probe}/log")
        response.raise_for_status()
        for line in response.text.splitlines():
            if line.startswith("frontier-diagnostics: "):
                found["container"] = json.loads(line[len("frontier-diagnostics: ") :])
                break
        else:
            found["container"] = {
                "error": "the probe printed nothing",
                "log": response.text[-3000:],
            }
    except Exception as exc:  # noqa: BLE001 - a diagnosis records what it cannot reach
        found["container"] = {"error": one_line_of(exc)}
    return found


def record_diagnostics(transport: Any, job: str, output: Path, reason: str) -> None:
    """Keep what the environment says about itself in the job's output, so the run that
    lost its job carries the evidence. Never raises."""
    try:
        found = diagnose(transport, job)
        found["reason"] = reason
        found["recorded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (output / DIAGNOSTICS_FILE).write_text(json.dumps(found, indent=2, default=str))
        container = found.get("container") or {}
        server = found.get("server")
        exits = (server.get("supervisor") if isinstance(server, dict) else None) or []
        print(
            f"Kept the environment's diagnostics ({DIAGNOSTICS_FILE}): "
            f"container started {container.get('container_started_s_ago', '?')} s ago, "
            f"memory events {str(container.get('memory_events', '?')).split()!r}"
            + (
                f"; its supervisor recorded that {describe_exit(exits[-1])}"
                if exits and isinstance(exits[-1], dict)
                else ""
            ),
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001 - the run's own failure is what matters
        print(f"The environment's diagnostics could not be kept: {one_line_of(exc)}", flush=True)


def fetch_result(transport: Any, result: dict[str, Any], temporary: Path, step: str) -> Path:
    """Download and unpack the result a remote job announced; returns the unpacked folder."""
    import httpx

    digest = result.get("digest", "")
    if result.get("protocol") != PROTOCOL or not valid_digest(digest):
        raise ValueError("Invalid remote result manifest")
    archive = temporary / "result.tar"
    progress(step, "Synchronizing remote results")
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            transport.download(digest, archive)
        except httpx.HTTPError as exc:
            if not transient(exc) or attempt == DOWNLOAD_ATTEMPTS - 1:
                raise
            progress(step, "Retrying the download of the results")
            time.sleep(RECONNECT_SECS * (attempt + 1))
            continue
        if digest_file(archive) == digest:
            break
        if attempt == DOWNLOAD_ATTEMPTS - 1:
            raise ValueError("Result checksum mismatch")
    restored = temporary / "restored"
    shutil.rmtree(restored, ignore_errors=True)
    unpack(archive, restored)
    archive.unlink(missing_ok=True)
    return restored


def restore_result(restored: Path, inputs: list[dict[str, Any]], output: Path) -> int:
    """Put an unpacked result in place: changed inputs back to their sources, the rest into
    ``output``. Returns how many output files it held."""
    changes = restored / ".frontier-input-changes"
    if changes.exists():
        for group in changes.iterdir():
            index = int(group.name)
            if index < 0 or index >= len(inputs):
                raise ValueError("Unexpected changed input")
            item = inputs[index]
            source = Path(item["path"])
            for path in group.rglob("*"):
                if not path.is_file():
                    continue
                relative = path.relative_to(group)
                destination = (
                    source if item["file"] and str(relative) == "file" else source / relative
                )
                allowed = source.parent if item["file"] else source
                if not destination.resolve().is_relative_to(allowed.resolve()):
                    raise ValueError("Changed input leaves its source root")
                destination.parent.mkdir(parents=True, exist_ok=True)
                restore_file(path, destination)
        shutil.rmtree(changes)
    return restore_output(restored, output)


def stop_job(
    transport: Any,
    job: str,
    keep: Any,
    collect: Any,
    wait: float = STOP_WAIT_SECS,
) -> None:
    """Stop a remote job and bring back what it wrote. The job's runtime stops its tool and
    packs the output as the job's result; that result is collected when it comes within
    ``wait`` seconds, else the newest snapshot the job announced is kept. Never raises: the
    caller is stopping, and the environment may already be gone."""
    import httpx

    try:
        transport.cancel(job)
    except Exception as exc:  # noqa: BLE001 - gone already: what was kept stays
        print(f"Stopping remote job {job}: {one_line_of(exc)}", flush=True)
    stream = getattr(transport, "stream", None)
    exited = getattr(transport, "exited", None)
    if stream is not None and exited is not None:
        print(f"Remote job {job}: stopping, collecting what it wrote", flush=True)
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            with contextlib.suppress(httpx.HTTPError, ValueError):
                stream(job)
            try:
                status = transport.status(job)
            except httpx.HTTPError as exc:
                if transient(exc):
                    time.sleep(RECONNECT_SECS)
                    continue
                break  # the environment is gone
            except RuntimeError:
                # cancelled, its result not (yet) in its log: wait while the process packs
                try:
                    if exited(job):
                        break
                except httpx.HTTPError:
                    break
                time.sleep(RECONNECT_SECS)
                continue
            if status["finished"]:
                try:
                    count = collect(status["result"])
                except (httpx.HTTPError, OSError, ValueError, tarfile.TarError) as exc:
                    print(f"The stopped job's output could not be kept: {one_line_of(exc)}")
                    break
                print(f"Kept the {count} output files of the stopped job", flush=True)
                return
            time.sleep(RECONNECT_SECS)
    keep(final=True)


def working_folder(output: Path) -> tempfile.TemporaryDirectory[str]:
    """Where a job's inputs are packed and its results unpacked: beside ``output``, so on the
    file system that has to hold the results anyway. The system's temporary folder is often
    kept in memory and smaller than one 3D result. Folders of processes that were killed
    before they could remove them are removed here."""
    parent = output.parent
    if not os.access(parent, os.W_OK | os.X_OK):
        return tempfile.TemporaryDirectory()
    prefix = f".{output.name}.transfer-"
    # Windows has no signal 0: there os.kill would end the process it asks about
    for left in parent.glob(f"{prefix}*") if os.name == "posix" else ():
        owner = left.name.removeprefix(prefix).split("-")[0]
        if not owner.isdigit():
            continue
        try:
            os.kill(int(owner), 0)
        except ProcessLookupError:
            shutil.rmtree(left, ignore_errors=True)
        except OSError:
            continue
    return tempfile.TemporaryDirectory(prefix=f"{prefix}{os.getpid()}-", dir=parent)


def client(request: dict[str, Any], metrics: Any = None) -> int:
    """Run ``request`` on its environment and bring its output back. ``metrics(state,
    save)``, when given, makes the :class:`MetricsRelay` that posts the job's metrics to
    its run, from the cursor ``state`` a relay before this one saved."""
    import httpx

    from frontier_data import carried
    from frontier_plugins import extension_set

    target = request["target"]
    connections = json.loads(os.environ.get("FRONTIER_REMOTE_ENVIRONMENTS", "{}"))
    connection = connections.get(target)
    if not connection:
        raise ValueError(
            "Remote credentials unavailable; use a trusted worker and a ready environment"
        )
    if why := connection.get("refused"):
        raise ValueError(f"The run did not get to its machine: {why}. Start it again.")
    # said before anything is sent: refused there, the job would be started again and again
    if refused := unsupported_tool(request["argv"]):
        raise ValueError(refused)
    serverless = connection["url"].startswith("https://api.runpod.ai/v2/")
    if serverless and request["argv"][1:4] != ["-m", "frontier_train", "infer"]:
        raise ValueError(
            "This serverless target supports inference. Choose a dedicated GPU for this step."
        )
    # Preserve the spelling in argv (macOS /tmp aliases /private/tmp). Resolving only
    # discovered paths would leave the original command pointing at the owner's disk.
    output = Path(request["output"]).absolute()
    output.mkdir(parents=True, exist_ok=True)
    with (
        httpx.Client(
            base_url=connection["url"].rstrip("/"),
            headers={"Authorization": f"Bearer {connection['token']}"},
            timeout=120,
        ) as http,
        working_folder(output) as temporary,
    ):
        transport = Serverless(http) if serverless else Dedicated(http)
        transport.step = request["step"]
        job: str | None = None
        stopping = threading.Event()

        def cancel(_signum: int, _frame: Any) -> None:
            # a second signal waits for the stop the first one started
            if stopping.is_set():
                return
            stopping.set()
            raise Stopped("Remote execution cancelled")

        kept = {"digest": "", "failed": ""}
        #: held while files are put into the output; the job's result is the last to do so
        keeping = threading.Lock()
        complete = threading.Event()

        def keep_meanwhile() -> None:
            """Bring the newest snapshot home on a thread: a large one takes minutes, and
            the job's log and metrics go on meanwhile."""
            if getattr(transport, "snapshot", "") in ("", kept["digest"]) or keeping.locked():
                return
            threading.Thread(target=keep, daemon=True).start()

        def keep(final: bool = False) -> None:
            with keeping:
                if not complete.is_set():
                    keep_newest(final)

        def keep_newest(final: bool) -> None:
            """Download the newest snapshot the job announced, once. A snapshot that
            cannot be read now is tried again on the next poll (its first failure is
            reported); the run's files so far stay in ``output`` whatever happens to the
            environment later."""
            digest = getattr(transport, "snapshot", "")
            if not digest or digest == kept["digest"]:
                return
            try:
                count = keep_snapshot(transport, digest, output, Path(temporary))
            except (httpx.HTTPError, OSError, ValueError, tarfile.TarError) as exc:
                if final:
                    print(f"The last snapshot could not be kept: {one_line_of(exc)}", flush=True)
                elif kept["failed"] != digest:
                    kept["failed"] = digest
                    print(f"A snapshot could not be downloaded yet: {one_line_of(exc)}", flush=True)
                return
            kept["digest"] = digest
            print(f"Kept a copy of the {count} output files so far", flush=True)

        inputs: list[dict[str, Any]] = []
        record = output / ".remote-job.json"
        previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            candidates = paths_in([request["argv"][1:], request.get("context", {})])
            roots = sorted(p for p in candidates if p != output and not p.is_relative_to(output))
            roots = [p for p in roots if not any(p != q and p.is_relative_to(q) for q in roots)]
            prior = json.loads(record.read_text()) if record.exists() else {}
            # files a job's snapshots put into an output it did not receive are not inputs:
            # staging them would start the job again rather than follow it
            resumed = prior.get("target") == target and prior.get("output_staged") is False
            staged = not resumed and any(
                p.is_file() and p.name != ".remote-job.json" for p in output.rglob("*")
            )
            if staged:
                roots.append(output)
            # what the environment's image offers: an image without the field predates it
            contract = (
                RUNTIME_CONTRACT
                if serverless
                else int(transport.info("0" * 64).get("runtime_contract") or 1)
            )
            for index, path in enumerate(roots):
                archive = Path(temporary) / f"{index}.tar"
                print(f"Staging {path.name}", flush=True)
                digest = pack(path, archive)
                info = transport.info(digest)
                if not serverless and info.get("protocol") != PROTOCOL:
                    raise ValueError("Remote runtime does not support this execution protocol")
                if not info["exists"]:
                    transport.upload(digest, archive)
                inputs.append({"path": str(path), "digest": digest, "file": path.is_file()})
            payload = {
                "protocol": PROTOCOL,
                "inputs": inputs,
                "output": str(output),
                "argv": request["argv"],
                "step": request["step"],
            }
            # The environment runs this server's code, not the code its image was built
            # with: the package sources travel like any other input, once per content.
            packages = None if serverless or connection.get("overlay") is False else code_root()
            if packages is not None:
                # the code that runs there is the code here: nothing is sent for a run it
                # cannot do
                asked, _ = carried.unusable(request["argv"], Path(temporary) / "packages")
                if asked:
                    raise ValueError(" ".join(asked))
                archive = Path(temporary) / "code.tar"
                payload["code"] = pack_code(packages, archive)
                if not transport.info(payload["code"])["exists"]:
                    print("Staging the code of this server", flush=True)
                    transport.upload(payload["code"], archive)
            # extras and extensions apply with or without an overlay: a server installed
            # from wheels sends no code, and its extensions still have to be there
            if not serverless:
                wanted = [*(connection.get("extras") or []), *installed_extensions()]
                sent = [(digest_file(wheel), wheel) for wheel in uploaded_extensions()]
                sent += carried.wheels(Path(temporary) / "packages") or []
                # an image too old to install wheels keeps what it has; its jobs still run
                able = packages is not None or contract >= RUNTIME_CONTRACT
                native, said = native_wheel(Path(temporary) / "native")
                if native is not None and not able:
                    native = None
                    said = (
                        f"{NATIVE} is not sent with this job: the environment's image (runtime "
                        f"contract {contract}) cannot install it and keeps its own, if it has one."
                    )
                print(said, flush=True)
                if native is not None:
                    sent.append((digest_file(native), native))
                for missing in missing_wheels(wheel for _, wheel in sent):
                    print(missing, flush=True)
                for digest, wheel in sent:
                    if not transport.info(digest)["exists"]:
                        print(f"Staging the package {wheel.name}", flush=True)
                        transport.upload(digest, wheel)
                    wanted.append(f"wheel:{digest}:{wheel.name}")
                if wanted:
                    payload["extras"] = sorted(set(wanted))
                stale = stale_image(contract, packages is not None, payload.get("extras", []))
                if stale:
                    raise ValueError(stale)
            if extension_set.current() is not None:
                payload["extensions"] = os.environ[extension_set.ENV]
            fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            if prior.get("fingerprint") == fingerprint and prior.get("target") == target:
                job = prior["job"]
            else:
                job = transport.submit(payload)
                record.write_text(
                    json.dumps(
                        {
                            "job": job,
                            "target": target,
                            "fingerprint": fingerprint,
                            "output_staged": staged,
                        }
                    )
                )
            if not isinstance(job, str) or not job:
                raise ValueError("Remote runtime did not return a valid job identifier")
            if metrics is not None and isinstance(transport, Dedicated):
                cursor = prior.get("metrics") if prior.get("job") == job else None

                def save_cursor(state: dict[str, Any]) -> None:
                    held = json.loads(record.read_text()) if record.exists() else {}
                    if held.get("job") == job:
                        record.write_text(json.dumps({**held, "metrics": state}))

                relay = metrics(cursor if isinstance(cursor, dict) else {}, save_cursor)
                transport.metrics = relay
                # what was read and relayed before a restart is not printed or posted again
                if relay.log_offset:
                    transport.log_offset = relay.log_offset
                    transport.streamed = True
            print(f"Remote job {job}: queued on {target}", flush=True)
            deadline = time.monotonic() + connection.get("timeout_secs", 3600)
            last_state = ""
            #: since when the environment's server has not answered, while it does not
            outage: float | None = None
            #: whether the server answered nothing at all during it (not only a proxy's 5xx)
            silent = False
            #: polls in a row that the answering server said it does not know the job
            missing = 0
            #: how often the environment lost the job and it was started again
            restarts = 0

            def start_again() -> str:
                """Submit the job once more with the output kept here as its start."""
                again = [dict(item) for item in inputs if item["path"] != str(output)]
                sources = [(item["digest"], Path(item["path"])) for item in again]
                if any(p.is_file() and p.name not in KEPT_HERE for p in output.rglob("*")):
                    sources.append(("", output))
                for digest, path in sources:
                    if digest and transport.info(digest)["exists"]:
                        continue
                    archive = Path(temporary) / "again.tar"
                    sent = pack(path, archive)
                    if not transport.info(sent)["exists"]:
                        transport.upload(sent, archive)
                    archive.unlink(missing_ok=True)
                    if not digest:
                        again.append({"path": str(path), "digest": sent, "file": False})
                if payload.get("code") and not transport.info(payload["code"])["exists"]:
                    archive = Path(temporary) / "code.tar"
                    if packages is None or pack_code(packages, archive) != payload["code"]:
                        raise ValueError("the code of the job is no longer on the environment")
                    transport.upload(payload["code"], archive)
                fresh = transport.submit({**payload, "inputs": again})
                if isinstance(transport, Dedicated):
                    transport.snapshot = ""
                    transport.log_offset = 0
                    if transport.metrics is not None:
                        transport.metrics.log_offset = 0
                return fresh

            try:
                while time.monotonic() < deadline:
                    try:
                        status = transport.status(job)
                    except NoResultError as exc:
                        # The job's tool did not fail: its environment lost it (a worker that
                        # was killed, a full disk). What its snapshots brought here is the
                        # start of the next attempt.
                        keep(final=True)
                        record_diagnostics(transport, job, output, one_line_of(exc))
                        if exc.state != "failed" or restarts >= MAX_RESTARTS:
                            raise
                        restarts += 1
                        lost_job, job = job, start_again()
                        start = "last checkpoint" if kept["digest"] else "beginning"
                        print(
                            f"The environment lost the job ({exc.error or 'no reason given'}). "
                            f"Started it again from the {start} as remote job {job}, "
                            f"attempt {restarts + 1} of {MAX_RESTARTS + 1}",
                            flush=True,
                        )
                        held = json.loads(record.read_text()) if record.exists() else {}
                        record.write_text(json.dumps({**held, "job": job, "lost": lost_job}))
                        last_state = ""
                        continue
                    except httpx.HTTPError as exc:
                        # a dropped connection or a proxy's 5xx does not end a job that may
                        # have run for hours: keep polling until the deadline. Nor does a
                        # server that answers nothing at all for a while (it is started
                        # again on the environment, and the job runs on meanwhile).
                        if not transient(exc):
                            if not lost(exc):
                                raise
                            if answering(transport):
                                # the server answers and does not know the job; a proxy's
                                # stray 404 is not repeated, a lost job is
                                missing += 1
                                if missing >= LOST_CONFIRMATIONS:
                                    raise
                                time.sleep(RECONNECT_SECS)
                                continue
                            if outage is not None and time.monotonic() - outage > OUTAGE_SECS:
                                raise
                            if not silent:
                                print(
                                    "The environment's server does not answer "
                                    f"({one_line_of(exc)}; answer {answered_by(exc)}); "
                                    f"waiting up to {OUTAGE_SECS / 60:.0f} min for it",
                                    flush=True,
                                )
                            silent = True
                        if outage is None:
                            outage = time.monotonic()
                        progress(request["step"], "Reconnecting to remote job")
                        time.sleep(RECONNECT_SECS)
                        continue
                    missing = 0
                    if outage is not None:
                        down = time.monotonic() - outage
                        if silent or down >= 10 * RECONNECT_SECS:
                            note_outage(transport, output, down)
                        outage, silent = None, False
                    if status.get("state") != last_state:
                        last_state = status.get("state", "")
                        progress(request["step"], f"Remote job: {last_state or 'synchronizing'}")
                    stream = getattr(transport, "stream", None)
                    if stream is not None:
                        # a log that cannot be read now is read on the next poll, or at the end;
                        # a tool that writes more than a page per poll is caught up with
                        with contextlib.suppress(httpx.HTTPError, ValueError):
                            for _ in range(LOG_PAGES):
                                if (stream(job) or 0) < LOG_PAGE - 1:
                                    break
                    if status["finished"]:
                        drain = getattr(transport, "drain", None)
                        if drain is not None:
                            with contextlib.suppress(httpx.HTTPError, ValueError):
                                drain(job)
                        break
                    keep_meanwhile()
                    time.sleep(2)
                else:
                    # the environment's lifetime is about to end: what it says goes first
                    record_diagnostics(transport, job, output, "the remote job timed out")
                    transport.cancel(job)
                    raise TimeoutError("Remote job timed out")
            except Exception as exc:
                # the job or its environment is gone: what its snapshots hold is the result
                keep(final=True)
                if lost(exc):
                    record_diagnostics(transport, job, output, one_line_of(exc))
                raise
            result = status["result"]
            restored = fetch_result(transport, result, Path(temporary), request["step"])
            with keeping:
                complete.set()
                restore_result(restored, inputs, output)
            log = output / "remote-tool.log"
            streamed = getattr(transport, "streamed", False)
            if log.exists() and not streamed:
                print(log.read_text(), end="", flush=True)
            record.unlink(missing_ok=True)
            return int(result["exit_code"])
        except KeyboardInterrupt:
            stopping.set()
            if job:
                # stopped: the job's output so far is the result, and the job ends with it

                def collect(result: dict[str, Any]) -> int:
                    restored = fetch_result(transport, result, Path(temporary), request["step"])
                    with keeping:
                        complete.set()
                        return restore_result(restored, inputs, output)

                stop_job(transport, job, keep, collect)
                record.unlink(missing_ok=True)
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("worker", "client", "extras", "path", "extensions"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--json", required=True)
    args = parser.parse_args()
    request = json.loads(args.json)
    if args.mode == "extras":
        print(install_extras(args.root, request), flush=True)
        return
    if args.mode == "path":
        path, hidden = module_path(os.environ.get("PYTHONPATH", "").split(os.pathsep), args.root)
        for name in hidden:
            # stderr: the last line of stdout is the path the job reads
            print(f"{name}: this job's own package is used, not the server's", file=sys.stderr)
        print(os.pathsep.join(path), flush=True)
        return
    if args.mode == "extensions":
        from frontier_plugins import loaded

        rows: list[dict[str, Any]] = [dict(row) for row in loaded.extensions()]
        print(json.dumps(_asked(rows, [str(a) for a in request])), flush=True)
        return
    if args.mode == "worker":
        # a cancelled job stops its tool and still returns what the tool wrote until then
        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda _signum, _frame: stop.set())
        result = execute(request, args.root, stop)
        print(json.dumps(result), flush=True)
        raise SystemExit(result["exit_code"])
    else:
        raise SystemExit(client(request))


if __name__ == "__main__":
    main()
