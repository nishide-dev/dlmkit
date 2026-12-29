"""What a registered comparison has judged, kept as it is judged.

A judged item is final, so a comparison that is interrupted must be able to tell
what it had judged. ``Progress`` appends one line of JSON per item to a file
beside the report, flushed to the disk (``fsync``) before the next item begins. A
comparison that is started again with the same output reads the file, gives the
recorded items as they were and judges only the others.

The first line says what is compared (``subject``: the commit, the target, the
references); a file about something else is refused, and so is one whose last line
is cut, since which verdict was lost is then not known. The other lines are
``opened`` (one per start), ``begun`` (an item, or a group of them, is about to be
computed), ``failed`` (nothing was judged, for instance because the loading raised)
and ``item``. No line holds a path or a time."""

import fcntl
import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

Item = dict[str, Any]


def progress_path(output: Path) -> Path:
    return output.with_name(output.name + ".progress.jsonl")


def out_of_memory(item: Mapping[str, Any]) -> bool:
    """Whether ``item`` was not judged for lack of memory, a cause outside the
    code: it may be computed again."""
    return item.get("error", {}).get("type", "").endswith(".OutOfMemoryError")


class Progress:
    """The record in the file ``path``, or in memory only (``None``).

    Raises:
        SystemExit: If the file is of another subject, is cut or damaged, is
            not a regular file, or is held by a running comparison.
    """

    def __init__(
        self, path: Path | None = None, subject: Mapping[str, Any] | None = None
    ) -> None:
        self.items: dict[str, Item] = {}
        self.starts = 1
        self._file: int | None = None
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
        try:
            self._file = os.open(path, flags, 0o644)
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.close()
            raise SystemExit(
                "the progress file cannot be opened, or a comparison holds it"
            ) from None
        # The file's own entry in its directory.
        directory = os.open(path.parent, os.O_RDONLY)
        os.fsync(directory)
        os.close(directory)
        try:
            self._read(path.read_text(), dict(subject or {}))
        except BaseException:
            self.close()
            raise

    def _read(self, text: str, subject: dict[str, Any]) -> None:
        first = {"event": "subject", **json.loads(json.dumps(subject))}
        whole, _, cut = text.rpartition("\n")
        if not whole:
            # New, or cut in its first line: nothing was judged.
            assert self._file is not None
            os.ftruncate(self._file, 0)
            self._write(first)
            self._write({"event": "opened"})
            return
        if cut:
            raise SystemExit(
                "the progress file ends in the middle of a line: a verdict may be "
                "lost, so what it does not hold is not run"
            )
        lines = [json.loads(line) for line in whole.split("\n")]
        if lines[0] != first:
            raise SystemExit("the progress file is of another comparison")
        for line in lines[1:]:
            if line["event"] == "item":
                self.items[line["name"]] = line["item"]
            self.starts += line["event"] == "opened"
        self._write({"event": "opened"})

    def _write(self, line: Mapping[str, Any]) -> None:
        if self._file is None:
            return
        data = (json.dumps(line) + "\n").encode()
        while data:
            data = data[os.write(self._file, data) :]
        os.fsync(self._file)

    def begin(self, name: str) -> None:
        self._write({"event": "begun", "name": name})

    def failed(self, name: str, error: Mapping[str, Any]) -> None:
        self._write({"event": "failed", "name": name, "error": error})

    def record(self, name: str, item: Item) -> None:
        """Keep the final ``item``.

        Raises:
            RuntimeError: If the name has one.
        """
        if name in self.items:
            raise RuntimeError(f"judged twice: {name}")
        self._write({"event": "item", "name": name, "item": item})
        self.items[name] = item

    def judge(self, name: str, make: Callable[[], Item]) -> Item:
        """The recorded item of ``name``, else the one ``make`` gives, which is
        recorded unless memory ran out."""
        if name in self.items:
            return self.items[name]
        self.begin(name)
        item = make()
        if out_of_memory(item):
            self.failed(name, item["error"])
        else:
            self.record(name, item)
        return item

    def close(self) -> None:
        if self._file is not None:
            os.close(self._file)
            self._file = None
