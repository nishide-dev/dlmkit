"""A deterministic stand-in network shared by both sides of the chain
comparison: pure PyTorch, no DLMKit and no publisher code, no random
numbers. Its weights are fixed trigonometric functions of their indices, so
both environments build the same float32 values.

``stub_logits(x, sigma, vocab_size)`` takes token ids ``[B, L]`` and the
time input ``sigma`` ``[B]`` (the total noise ``-log alpha_t``) and returns
float32 logits ``[B, L, V]``. Each position sees its own token, the mean of
the sequence's embeddings (so the positions depend on each other) and the
time; the logits span a few units so that every token keeps some mass.
"""

import torch

HIDDEN = 8


def _weights(vocab_size: int) -> tuple[torch.Tensor, ...]:
    v = torch.arange(vocab_size, dtype=torch.float64)[:, None]
    d = torch.arange(HIDDEN, dtype=torch.float64)[None, :]
    embedding = torch.sin(0.7 * (v + 1.0) * (d + 1.0) + 0.3)
    head = 1.5 * torch.cos(0.45 * (v + 2.0) * (d + 1.0))
    bias = 0.4 * torch.sin(1.3 * torch.arange(vocab_size, dtype=torch.float64))
    time = 0.6 * torch.cos(0.9 * torch.arange(HIDDEN, dtype=torch.float64))
    return tuple(w.float() for w in (embedding, head, bias, time))


def stub_logits(x: torch.Tensor, sigma: torch.Tensor, vocab_size: int) -> torch.Tensor:
    embedding, head, bias, time = _weights(vocab_size)
    h = embedding[x]
    pooled = h.mean(dim=1, keepdim=True)
    t = torch.tanh(sigma.float())[:, None, None] * time
    z = torch.tanh(h + 0.5 * pooled + t)
    return z @ head.T + bias
