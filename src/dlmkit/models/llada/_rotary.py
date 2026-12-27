"""The rotary table of the LLaDA networks (private).

Both LLaDA network classes, the one with transformers' Llama names and the
one with the publishers' names, compute the rotary embedding's sine and
cosine table the same way: once in float32 on the CPU, for
``max_position_embeddings`` positions, moved to the activations' device
(CPU and CUDA give different last bits for sin and cos).
"""

from typing import Any

import torch
from torch import Tensor


def _rotate_half(x: Tensor) -> Tensor:
    """``(-x2, x1)`` for the halves ``x1, x2`` of the last dimension."""
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class LLaDARotary:
    """The rotary table of a LLaDA network (a mixin of the network class).

    The network sets ``self._rotary = {}`` in its ``__init__``; the table is
    built on first use and kept there (not a buffer: it is computed on the
    CPU, whatever device the network is built or loaded on).
    """

    # The network's configuration: LLaDA's fields under transformers' names
    # (hidden_size, num_attention_heads, rope_theta, max_position_embeddings),
    # directly or through its attribute map.
    config: Any
    _rotary: dict[Any, tuple[Tensor, Tensor]]

    def _cpu_rotary(self, start: int, stop: int) -> tuple[Tensor, Tensor]:
        """The rotary sine and cosine ``[1, 1, stop - start, head_dim]`` of the
        positions ``start .. stop - 1``, computed in float32 on the CPU."""
        dim = self.config.hidden_size // self.config.num_attention_heads
        with torch.autocast("cpu", enabled=False):
            exponents = torch.arange(0, dim, 2, dtype=torch.float) / dim
            inv_freq = 1.0 / (self.config.rope_theta**exponents)
            positions = torch.arange(start, stop, dtype=torch.float)
            angles = torch.outer(positions, inv_freq)
            angles = torch.cat((angles, angles), dim=-1)
            return angles.sin()[None, None], angles.cos()[None, None]

    def rotary_table(self, length: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """The rotary sine and cosine ``[1, 1, length, head_dim]`` in float32,
        on ``device``, computed on the CPU for at least
        ``max_position_embeddings`` positions."""
        size = max(length, self.config.max_position_embeddings)
        table = self._rotary.get(("cpu", size))
        if table is None:
            table = self._cpu_rotary(0, size)
            self._rotary[("cpu", size)] = table
        key = (device, size)
        if key not in self._rotary:
            self._rotary[key] = (table[0].to(device), table[1].to(device))
        sin, cos = self._rotary[key]
        return sin[:, :, :length], cos[:, :, :length]

    def rotary_at(
        self, position_ids: Tensor, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """The rotary sine and cosine ``[B, 1, L, head_dim]`` in float32, on
        ``device``, at the positions ``position_ids`` ``[B, L]``.

        Positions within ``0 .. max_position_embeddings - 1`` take the rows of
        the cached default table (:meth:`rotary_table`), so the positions
        ``0 .. L - 1`` give its values bit for bit. Otherwise a table is
        computed for this call only, and not kept: from position 0 up to the
        largest position (the table the default call of that length builds,
        row for row), or, with a negative position, from the lowest one.
        """
        index = position_ids.to(device=device, dtype=torch.long)
        low, high = int(index.min()), int(index.max()) + 1
        if low >= 0 and high <= self.config.max_position_embeddings:
            sin, cos = self.rotary_table(high, device)
        else:
            start = min(low, 0)
            sin, cos = self._cpu_rotary(start, high)
            sin, cos = sin.to(device), cos.to(device)
            index = index - start
        return sin[0, 0][index].unsqueeze(1), cos[0, 0][index].unsqueeze(1)
