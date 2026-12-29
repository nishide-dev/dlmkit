"""The log of a registered comparison: what it judged, as it judged it.

``ProgressLog`` appends to ``<output>.progress.jsonl``, each line flushed to the disk
(``fsync``) before anything else is done:

- ``started``: the commit, the references, the planned items, the command and the
  environment;
- ``item``: an item with its verdict, written by the process that computed it;
- ``exception``: the kind of an error, where it was raised (``phase``) and the items
  it left without a verdict.

A comparison may be made again, and no attempt is hidden: the result and the log of
the earlier ones are kept beside the new, with a number at the end of their names, and
``attempts`` says what each judged. Nothing is taken over from them.

No line holds a path, an error's message or a time."""

import contextlib
import fcntl
import hashlib
import json
import os
import platform
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import transformers

from tests.models.ports.published_gate import (
    execution_error,
    existing_entries,
    partial_path,
    write_json,
)

Item = dict[str, Any]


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


def _readable(data: bytes) -> tuple[list[Any], bool]:
    """The lines up to one that cannot be read, and whether there is none."""
    lines = []
    for text in data.splitlines():
        try:
            lines.append(json.loads(text))
        except ValueError:
            return lines, False
    return lines, True


def _attempt(number: int, log: Path) -> dict[str, Any]:
    """What the earlier log ``number`` holds, up to a line that cannot be read."""
    log = log.with_name(f"{log.name}.{number}")
    if not log.exists():
        return {"attempt": number, "log": None}
    data = log.read_bytes()
    lines, readable = _readable(data)
    return {
        "attempt": number,
        "log": hashlib.sha256(data).hexdigest(),
        "readable": readable,
        "started": next((li for li in lines if li["event"] == "started"), None),
        "judged": {
            li["name"]: li["item"]["verdict"] for li in lines if li["event"] == "item"
        },
        "exceptions": [li for li in lines if li["event"] == "exception"],
    }


class ProgressLog:
    """The log beside the result ``output``, or none (``None``). ``started`` is the
    content of the first line.

    Raises:
        SystemExit: If a running comparison has the same output.
    """

    def __init__(
        self, output: Path | None = None, started: Mapping[str, Any] | None = None
    ) -> None:
        self.output = output
        self.path = None if output is None else progress_path(output)
        self.attempts: list[dict[str, Any]] = []
        self._held: int | None = None
        self._logged: BaseException | None = None
        if output is None or self.path is None:
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_name(self.path.name + ".lock")
        self._held = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
        try:
            fcntl.flock(self._held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._keep_the_earlier(output, self.path)
            self._append({"event": "started", **(started or {})})
        except BlockingIOError:
            self.close()
            raise SystemExit("a running comparison has the same output") from None
        except BaseException:
            self.close()
            raise

    def _keep_the_earlier(self, output: Path, log: Path) -> None:
        present = existing_entries(output) + ([log] if log.exists() else [])
        number = 1
        names = (output.name, partial_path(output).name, log.name)
        while any(os.path.lexists(output.with_name(f"{n}.{number}")) for n in names):
            self.attempts.append(_attempt(number, log))
            number += 1
        for path in present:
            path.rename(path.with_name(f"{path.name}.{number}"))
        if present:
            self.attempts.append(_attempt(number, log))

    def _append(self, *lines: Mapping[str, Any]) -> None:
        """Opened for each write and locked, so that workers can write too."""
        if self.path is None:
            return
        data = "".join(json.dumps(line) + "\n" for line in lines).encode()
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
        file = os.open(self.path, flags, 0o644)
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
            *({"event": "item", "name": n, "item": item} for n, item in items.items())
        )

    def items(self) -> dict[str, Item]:
        """The items kept so far, those of every worker."""
        if self.path is None:
            return {}
        lines, _ = _readable(self.path.read_bytes())
        return {li["name"]: li["item"] for li in lines if li["event"] == "item"}

    def failed(
        self, phase: str, error: Mapping[str, str], names: Sequence[str] = ()
    ) -> None:
        """Keep the kind of ``error`` and the items it left without a verdict."""
        line = {"event": "exception", "phase": phase, "error": dict(error)}
        self._append({**line, "items": list(names)})

    @contextlib.contextmanager
    def during(self, phase: str) -> Generator[None]:
        """Keep what is raised, once, and raise it on."""
        try:
            yield
        except (Exception, SystemExit) as error:
            if error is not self._logged:
                self.failed(phase, execution_error(phase, error))
                self._logged = error
            raise

    def publish(self, result: Mapping[str, Any]) -> None:
        """Write the result, and only then let another comparison have the output."""
        try:
            if self.output is not None:
                write_json(self.output, result)
        finally:
            self.close()

    def close(self) -> None:
        if self._held is not None:
            os.close(self._held)
            self._held = None
