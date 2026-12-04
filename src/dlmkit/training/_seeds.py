"""Seeds derived from a run's seed and the position of a step in the run."""

import hashlib
import json
import re
from collections.abc import Generator
from contextlib import contextmanager

import torch

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")


def _encode(part: int | str) -> str:
    """An integer in decimal; a name (a letter or ``_``, then letters,
    digits, ``_``, ``.`` or ``-``) as itself; any other string as a JSON
    string (quoted, escaped, ASCII). The three forms start differently and
    none of the first two contains ``/``, so joined with ``/`` they decode
    one way only."""
    if isinstance(part, bool) or not isinstance(part, int | str):
        raise TypeError(f"seed parts must be int or str, got {part!r}")
    if isinstance(part, int):
        return str(part)
    return part if _NAME.fullmatch(part) else json.dumps(part, ensure_ascii=True)


def derive_seed(*parts: int | str) -> int:
    """A seed for ``torch.Generator.manual_seed`` determined by ``parts``.

    The parts are written as text and joined with ``/``: an integer in
    decimal, a name such as ``"train"`` (a letter or ``_``, then letters,
    digits, ``_``, ``.`` or ``-``) as itself, any other string as a quoted
    JSON string, so that different tuples of parts never give the same text
    (``("a/b",)`` and ``("a", "b")``, ``("1",)`` and ``(1,)`` differ). The
    seed is the first 8 bytes, little-endian, of the BLAKE2b digest of that
    text: an integer in ``[0, 2**64)``. Hashing keeps the seeds of
    neighbouring parts unrelated (a sum such as ``seed + step`` would give
    seed 1 at step 0 the numbers of seed 0 at step 1). Different texts can
    still collide in 64 bits, with the probability of a random collision.

    Args:
        *parts: Integers and strings, such as ``("train", seed, step,
            rank)``.

    Raises:
        TypeError: If a part is not an ``int`` or a ``str`` (``bool``
            included).
    """
    text = "/".join(_encode(part) for part in parts).encode("ascii")
    return int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "little")


@contextmanager
def seeded_step(
    seed_parts: tuple[int | str, ...], device: torch.device
) -> Generator[torch.Generator]:
    """The randomness of one step, determined by ``seed_parts``.

    Yields a generator on ``device`` seeded with ``derive_seed(*seed_parts,
    "generator")``, for the code that takes one (the objective). Inside the
    block, torch's default generators (the CPU's and, on a CUDA device, that
    device's) are seeded with ``derive_seed(*seed_parts, "default")``, for the
    code that draws from them (dropout), and restored on exit, also when the
    block raises. The two streams differ, so the objective's draws and
    dropout's are not correlated.
    """
    devices = []
    if device.type == "cuda":
        devices = [
            torch.cuda.current_device() if device.index is None else device.index
        ]
    with torch.random.fork_rng(devices=devices, device_type="cuda"):
        default = derive_seed(*seed_parts, "default")
        torch.random.default_generator.manual_seed(default)
        for index in devices:
            with torch.cuda.device(index):
                torch.cuda.manual_seed(default)
        generator = torch.Generator(device=device)
        generator.manual_seed(derive_seed(*seed_parts, "generator"))
        yield generator
