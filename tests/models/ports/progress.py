"""The log of a registered comparison: what it judged, as it judged it.

A comparison on published weights is run once. ``ProgressLog`` appends to
``<output>.progress.jsonl``, each line flushed to the disk (``fsync``) before
anything else is done:

- ``started``: the commit, the references, the planned items, the command and the
  environment;
- ``item``: an item with its verdict, written by the process that computed it;
- ``exception``: the kind of an error, where it was raised (``phase``), the items
  it left without a verdict, and whether its cause is outside the code.

Nothing is taken over from an earlier start. When a log exists already, either the
comparison is final (``final``: an item was judged, the code raised, or the log
cannot be read) and ``report`` gives what the log holds; or nothing was judged, and
the comparison may start afresh: the earlier log is kept as
``<output>.progress.<n>.jsonl`` and listed in ``attempts``.

No line holds a path, an error's message or a time."""

import contextlib
import fcntl
import hashlib
import json
import os
import platform
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import torch
import transformers

Item = dict[str, Any]
Error = Mapping[str, str]

SAME = ("schema", "name", "code", "references", "planned")
"""What an earlier log must share with the comparison that is started."""
EXTERNAL = (
    "torch.OutOfMemoryError",
    f"{BrokenProcessPool.__module__}.{BrokenProcessPool.__qualname__}",
)
"""The errors whose cause is outside the code: no memory, a killed worker."""
EXCUSABLE = ("loading", "reference")
"""The phases whose errors an operator may name external: files are read there."""
EXTERNAL_HELP = (
    "start again after an error while a model was loaded, whose cause was outside "
    "the code: name the cause (no path); it is written in the log and the result"
)


def progress_path(output: Path) -> Path:
    return output.with_name(output.name + ".progress.jsonl")


def environment_summary() -> dict[str, Any]:
    """The environment, without a check and without starting the GPU."""
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "visible_gpus": torch.cuda.device_count(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "threads": torch.get_num_threads(),
    }


def _error_type(error: BaseException) -> str:
    kind = type(error)
    if isinstance(error, torch.OutOfMemoryError):
        return EXTERNAL[0]
    return f"{kind.__module__}.{kind.__qualname__}"


def _read(data: bytes) -> tuple[list[dict[str, Any]], bool]:
    """The lines of a log up to one that cannot be read, and whether all could."""
    lines: list[dict[str, Any]] = []
    *whole, rest = data.split(b"\n")
    for text in whole:
        try:
            line = json.loads(text)
            line["event"]
        except (ValueError, KeyError, TypeError):
            return lines, False
        lines.append(line)
    return lines, not rest and bool(lines) and lines[0]["event"] == "started"


def _failures(lines: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [line for line in lines if line["event"] == "exception"]


def _final(lines: Sequence[dict[str, Any]], readable: bool, excused: bool) -> str:
    """Why the comparison of a log is final, or nothing."""
    if not readable:
        return "the log is cut or cannot be read"
    if any(line["event"] == "item" for line in lines):
        return "interrupted after an item was judged"
    failures = [line for line in _failures(lines) if not line["external"]]
    if excused:
        failures = [line for line in failures if line["phase"] not in EXCUSABLE]
    return "the code raised an error" if failures else ""


class ProgressLog:
    """The log at ``path``, or none (``None``).

    Args:
        path: The file.
        started: The content of the first line, with the fields of ``SAME``.
        external_failure: The operator's statement that the loading error of the
            earlier start had this cause outside the code.

    Raises:
        SystemExit: If the log is of another comparison, a comparison holds it,
            or ``external_failure`` is given and no loading error is recorded.
    """

    def __init__(
        self,
        path: Path | None = None,
        started: Mapping[str, Any] | None = None,
        external_failure: str | None = None,
    ) -> None:
        self.path = path
        self.final = ""
        self.attempts: list[dict[str, Any]] = []
        self.started = json.loads(json.dumps(started or {}))
        self._lines: list[dict[str, Any]] = []
        self._held: int | None = None
        self._logged: BaseException | None = None
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = path.with_name(path.name + ".lock")
        self._held = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
        try:
            self._begin(path, external_failure)
        except BaseException:
            self.close()
            raise

    def _begin(self, path: Path, external_failure: str | None) -> None:
        assert self._held is not None
        try:
            fcntl.flock(self._held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("a comparison holds the progress log") from None
        if path.is_symlink():
            raise SystemExit("the progress log is a symbolic link")
        lines: list[dict[str, Any]] = []
        if path.exists():
            lines, readable = _read(path.read_bytes())
            if lines and any(lines[0].get(k) != self.started.get(k) for k in SAME):
                raise SystemExit("the progress log is of another comparison")
            self.final = _final(lines, readable, external_failure is not None)
        if external_failure is not None and not self.final:
            if not any(
                line["phase"] in EXCUSABLE and not line["external"]
                for line in _failures(lines)
            ):
                raise SystemExit("no loading error is recorded that could be external")
            self._append([{"event": "external_failure", "cause": external_failure}])
        if self.final:
            self._lines = lines
            return
        if path.exists():
            path.rename(self._numbered(path))
        self.attempts = self._earlier(path)
        # Written beside and renamed, so that no cut first line is left.
        new = path.with_name(path.name + ".new")
        new.write_text("")
        self._append([{"event": "started", **self.started}], new)
        new.rename(path)
        directory = os.open(path.parent, os.O_RDONLY)
        os.fsync(directory)
        os.close(directory)

    def _numbered(self, path: Path) -> Path:
        stem = path.name.removesuffix(".jsonl")
        number = 1
        while (kept := path.with_name(f"{stem}.{number}.jsonl")).exists():
            number += 1
        return kept

    def _earlier(self, path: Path) -> list[dict[str, Any]]:
        """The numbered logs, each with its hash and why it ended."""
        found = []
        end = self._numbered(path)
        number = 1
        stem = path.name.removesuffix(".jsonl")
        while (kept := path.with_name(f"{stem}.{number}.jsonl")) != end:
            data = kept.read_bytes()
            lines, _ = _read(data)
            causes = [li["cause"] for li in lines if li["event"] == "external_failure"]
            found.append(
                {
                    "file": kept.name,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "exceptions": _failures(lines),
                    "named_external_by_the_operator": causes,
                }
            )
            number += 1
        return found

    def _append(
        self, lines: Sequence[Mapping[str, Any]], path: Path | None = None
    ) -> None:
        """Opened for each write and locked, so that workers can write too."""
        path = path or self.path
        if path is None:
            return
        data = "".join(json.dumps(line) + "\n" for line in lines).encode()
        file = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        try:
            fcntl.flock(file, fcntl.LOCK_EX)
            while data:
                data = data[os.write(file, data) :]
            os.fsync(file)
        finally:
            os.close(file)

    def judged(self, items: Mapping[str, Item]) -> None:
        """Keep the items by name, each with its verdict."""
        self._append(
            [{"event": "item", "name": n, "item": item} for n, item in items.items()]
        )

    def failed(self, phase: str, error: Error, names: Sequence[str] = ()) -> None:
        """Keep the kind of ``error`` (``type``; nothing is judged in the phase
        ``preflight``, before the code under test runs) and the items it left
        without a verdict."""
        kind = error.get("type", "")
        external = phase == "preflight" or kind in EXTERNAL
        line = {"event": "exception", "phase": phase, "error": dict(error)}
        self._append([{**line, "external": external, "items": list(names)}])

    @contextlib.contextmanager
    def during(self, phase: str) -> Generator[None]:
        """Keep what is raised, once, and raise it on."""
        try:
            yield
        except (Exception, SystemExit) as error:
            if error is not self._logged:
                self.failed(phase, {"type": _error_type(error)})
                self._logged = error
            raise

    def report(self, missing: Sequence[str]) -> dict[str, Any]:
        """What the log of a final comparison holds. It is never a pass.

        Args:
            missing: What the report of a completed run has and this one lacks.
        """
        judged = {li["name"]: li["item"] for li in self._lines if li["event"] == "item"}
        errors = {
            name: line["error"]
            for line in _failures(self._lines)
            for name in line["items"]
        }
        items = []
        for name in self.started["planned"]:
            item: Item = {"name": name, "verdict": "not_run", "reason": "interrupted"}
            if name in judged:
                item = {"name": name, **judged[name]}
            elif name in errors:
                item |= {"reason": "execution_error", "error": errors[name]}
            items.append(item)
        failed = any(item["verdict"] == "fail" for item in items)
        assert self.path is not None
        return {
            **(self._lines[0] if self._lines else self.started),
            "event": "report of an interrupted comparison",
            "interrupted": self.final,
            "items": items,
            "exceptions": _failures(self._lines),
            "attempts": self._earlier(self.path),
            "missing": list(missing),
            "verdict": "fail" if failed else "not_run",
        }

    def close(self) -> None:
        if self._held is not None:
            os.close(self._held)
            self._held = None
