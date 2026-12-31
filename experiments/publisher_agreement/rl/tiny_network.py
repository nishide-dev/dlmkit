"""The small network that both sides evaluate: plain torch, no DLMKit and no
transformers, so that it runs in the publishers' environments too."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor, nn


class TinyNetwork(nn.Module):
    """Tokens ``[B, L]`` to logits ``[B, L, V]``: embeddings with positions,
    one bidirectional attention over every position, a linear head. It reads
    no attention mask, as the publishers' estimators pass none."""

    def __init__(self, vocab_size: int, length: int, width: int) -> None:
        super().__init__()
        self.tokens = nn.Parameter(torch.zeros(vocab_size, width))
        self.positions = nn.Parameter(torch.zeros(length, width))
        self.query = nn.Parameter(torch.zeros(width, width))
        self.key = nn.Parameter(torch.zeros(width, width))
        self.value = nn.Parameter(torch.zeros(width, width))
        self.head = nn.Parameter(torch.zeros(width, vocab_size))

    def forward(self, input_ids: Tensor) -> SimpleNamespace:
        h = self.tokens[input_ids] + self.positions
        scores = (h @ self.query) @ (h @ self.key).transpose(-1, -2)
        mixed = scores.softmax(-1) @ (h @ self.value)
        return SimpleNamespace(logits=torch.tanh(h + mixed) @ self.head)


def network_from(inputs: dict, policy: str) -> TinyNetwork:
    """The network with the recorded weights of ``policy`` (``current``,
    ``old`` or ``reference``)."""
    network = TinyNetwork(inputs["vocab_size"], inputs["length"], inputs["width"])
    weights = {name: torch.tensor(v) for name, v in inputs["policies"][policy].items()}
    network.load_state_dict(weights)
    return network


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, record: dict) -> None:
    """One line per top-level entry. A float32 is written as the shortest
    decimal of its float64 value, so it is read back exactly."""
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in record.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
