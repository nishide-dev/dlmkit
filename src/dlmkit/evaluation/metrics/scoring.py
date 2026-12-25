"""Scoring texts with a loaded scorer."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import GPT2LMHeadModel

from dlmkit._devices import model_device
from dlmkit.evaluation.metrics.scorer import Scorer

PADDING_ID = -1


@dataclass(frozen=True)
class ScoredTexts:
    """Per-position scores of ``N`` texts, padded to the longest (``L``).

    Row ``i`` describes text ``i`` after re-tokenising and truncation; the
    positions from ``lengths[i]`` on are padding.

    Attributes:
        ids: ``[N, L]`` int64 scorer ids, ``-1`` in padding.
        nll: ``[N, L]`` float64 negative log-likelihood in nats of the
            token at each position ``j >= 1`` given the positions before it,
            computed in float32 by the model; ``nan`` at position 0 (no
            prediction) and in padding. Unscored targets keep their value.
        mask: ``[N, L]`` bool, true at the scored targets.
        nll_sum: ``[N]`` float64 sum of ``nll`` over the scored targets
            (0 when there are none).
        count: ``[N]`` int64 number of scored targets (may be 0).
        lengths: ``[N]`` int64 number of scorer ids after truncation.
        truncated: ``[N]`` bool, true if the text had more than
            ``max_length`` ids.
        encoded_lengths: ``[N]`` int64 number of scorer ids before
            truncation; ``encoded_lengths - lengths`` ids were dropped.
    """

    ids: Tensor
    nll: Tensor
    mask: Tensor
    nll_sum: Tensor
    count: Tensor
    lengths: Tensor
    truncated: Tensor
    encoded_lengths: Tensor


@contextmanager
def _pinned_numerics() -> Generator[None]:
    # TF32 off, deterministic algorithms, no gradients; restored afterwards.
    saved = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    try:
        with torch.no_grad():
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved[0]
        torch.backends.cudnn.allow_tf32 = saved[1]
        torch.use_deterministic_algorithms(saved[2], warn_only=saved[3])


@contextmanager
def _scoring(model: GPT2LMHeadModel, device: torch.device) -> Generator[None]:
    # Eval mode, the pinned numerics and autocast off on the model's device;
    # every module's training mode is restored afterwards, as is the
    # enclosing autocast state.
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with _pinned_numerics(), torch.autocast(device.type, enabled=False):
            yield
    finally:
        for module, training in modes:
            module.train(training)


def _named_output(
    module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    return args, {**kwargs, "return_dict": True}


@contextmanager
def _named_base_outputs(model: GPT2LMHeadModel) -> Generator[None]:
    # The language model reads its base model's output by name but does not
    # pass return_dict on to it, so under a configuration with
    # return_dict=False its own forward fails. A hook asks the base model for
    # the named output; the configuration is not changed.
    handle = model.transformer.register_forward_pre_hook(
        _named_output, with_kwargs=True
    )
    try:
        yield
    finally:
        handle.remove()


def _check_arguments(
    scorer: Scorer, texts: Sequence[str], max_length: int
) -> torch.device:
    """The model's device once ``max_length``, ``texts`` and the model's
    precision are valid for scoring."""
    model = scorer.model
    limit = model.config.n_positions
    if (
        isinstance(max_length, bool)
        or not isinstance(max_length, int)
        or not (1 <= max_length <= limit)
    ):
        raise ValueError(
            f"max_length must be an integer in [1, {limit}], got {max_length!r}"
        )
    if isinstance(texts, str):
        raise TypeError("texts must be a sequence of strings, not a string")
    if any(not isinstance(text, str) for text in texts):
        raise TypeError("every text must be a string")
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("the scorer's model must be float32")
    return model_device(model)


def _encode(scorer: Scorer, texts: Sequence[str]) -> list[list[int]]:
    # The scorer's tokenizer without added special tokens: a literal
    # <|endoftext|> becomes the end-of-text id.
    return [
        scorer.tokenizer.encode(text, add_special_tokens=False).ids for text in texts
    ]


def _mask(ids: list[int], eos_id: int, eos_targets: str) -> list[bool]:
    mask = [j >= 1 and token != eos_id for j, token in enumerate(ids)]
    if eos_targets == "first" and eos_id in ids:
        first = ids.index(eos_id)
        if first >= 1:
            mask[first] = True
    return mask


def score_texts(
    scorer: Scorer,
    texts: Sequence[str],
    *,
    max_length: int = 1024,
    eos_targets: Literal["exclude", "first"],
) -> ScoredTexts:
    """Score each text by the scorer's negative log-likelihood.

    Each text is encoded with the scorer's tokenizer without added special
    tokens (a literal ``<|endoftext|>`` becomes the end-of-text id), cut to
    its first ``max_length`` ids, and run through the model alone (batch 1,
    no padding, no attention mask, no BOS added) in float32, eval mode,
    without gradients, with TF32 off, ``torch.use_deterministic_algorithms
    (True)`` and autocast disabled on the model's device, so that an
    enclosing autocast context does not lower the precision. Afterwards the
    previous settings, the enclosing autocast state and every module's
    training mode are restored. On CUDA, the
    deterministic setting needs ``CUBLAS_WORKSPACE_CONFIG`` set as torch
    describes. The target at position ``j >= 1`` is scored from the
    positions before it; position 0 is never a target. Which targets count:

    - ``"exclude"``: the targets that are not the end-of-text id.
    - ``"first"``: those, plus the first end-of-text id of the sequence,
      counting position 0 when looking for it; if position 0 is the first,
      no end-of-text target is scored.

    A text with no scored target (empty, one id, or only excluded targets)
    is returned with count 0; nothing is dropped.

    Raises:
        ValueError: If ``eos_targets`` is unknown, ``max_length`` is not an
            integer in ``[1, n_positions]``, or the model is not float32.
        TypeError: If ``texts`` is a string or holds a non-string.
    """
    if eos_targets not in ("exclude", "first"):
        raise ValueError(
            f"eos_targets must be 'exclude' or 'first', got {eos_targets!r}"
        )
    model = scorer.model
    device = _check_arguments(scorer, texts, max_length)
    encoded = _encode(scorer, texts)
    width = min(max([len(row) for row in encoded], default=0), max_length)
    count = len(encoded)
    ids = torch.full((count, width), PADDING_ID, dtype=torch.int64)
    nll = torch.full((count, width), torch.nan, dtype=torch.float64)
    mask = torch.zeros((count, width), dtype=torch.bool)
    lengths = torch.zeros(count, dtype=torch.int64)
    truncated = torch.zeros(count, dtype=torch.bool)
    with _scoring(model, device), _named_base_outputs(model):
        _score_rows(
            model,
            encoded,
            scorer.eos_id,
            eos_targets,
            max_length,
            device,
            ids,
            nll,
            mask,
            lengths,
            truncated,
        )
    scored = torch.where(mask, nll, torch.zeros_like(nll))
    return ScoredTexts(
        ids=ids,
        nll=nll,
        mask=mask,
        nll_sum=scored.sum(dim=1),
        count=mask.sum(dim=1),
        lengths=lengths,
        truncated=truncated,
        encoded_lengths=torch.tensor([len(row) for row in encoded], dtype=torch.int64),
    )


def _score_rows(
    model: GPT2LMHeadModel,
    encoded: list[list[int]],
    eos_id: int,
    eos_targets: str,
    max_length: int,
    device: torch.device,
    ids: Tensor,
    nll: Tensor,
    mask: Tensor,
    lengths: Tensor,
    truncated: Tensor,
) -> None:
    # Fills the padded outputs row by row, one text per forward pass.
    for i, row in enumerate(encoded):
        kept = row[:max_length]
        length = len(kept)
        lengths[i] = length
        truncated[i] = len(row) > max_length
        if length == 0:
            continue
        ids[i, :length] = torch.tensor(kept)
        mask[i, :length] = torch.tensor(_mask(kept, eos_id, eos_targets))
        if length < 2:
            continue
        inputs = torch.tensor([kept], device=device)
        logits = model(input_ids=inputs, use_cache=False, return_dict=True).logits[0]
        losses = F.cross_entropy(logits[:-1], inputs[0, 1:], reduction="none")
        nll[i, 1:length] = losses.to(device="cpu", dtype=torch.float64)


@dataclass(frozen=True)
class TextFeatures:
    """Features of ``N`` texts: what :func:`text_features` returns.

    Attributes:
        features: ``[N, D]`` float32 on the CPU, the final hidden state (after
            the base model's last layer norm, ``D`` its width) at the last
            scorer id of each text after truncation.
        lengths: ``[N]`` int64 number of scorer ids after truncation.
        truncated: ``[N]`` bool, true if the text had more than
            ``max_length`` ids.
        encoded_lengths: ``[N]`` int64 number of scorer ids before
            truncation; ``encoded_lengths - lengths`` ids were dropped.
    """

    features: Tensor
    lengths: Tensor
    truncated: Tensor
    encoded_lengths: Tensor


def text_features(
    scorer: Scorer,
    texts: Sequence[str],
    *,
    max_length: int = 1024,
    batch_size: int = 1,
) -> TextFeatures:
    """The feature of each text: the scorer's final hidden state at its last
    token, the features MAUVE compares (:func:`dlmkit.evaluation.mauve_score`).

    Each text is encoded and cut to its first ``max_length`` ids as in
    :func:`dlmkit.evaluation.score_texts` (no special tokens added, a literal
    ``<|endoftext|>`` is the end-of-text id), and run through the scorer's
    base model (``scorer.model.transformer``) under the same pinned numerics:
    float32, eval mode, no gradients, TF32 off, deterministic algorithms,
    autocast off on the model's device, every setting and module mode
    restored afterwards. The feature is the base model's last hidden state
    (after its final layer norm, the state the scoring head reads) at the
    text's last id. A truncated text is featurised on its prefix; the counts
    are returned, nothing is refused.

    ``batch_size`` texts go through the model at once, in order. With 1 each
    text is run alone, without padding or attention mask, as in scoring.
    With more, the shorter texts of a batch are padded on the right and
    masked out of attention, and each row's feature is read at its own last
    id; the values then agree with those of ``batch_size=1`` up to float32
    rounding (the shapes of the matrix products differ), not bit for bit.

    Raises:
        ValueError: If ``max_length`` is not an integer in
            ``[1, n_positions]``, ``batch_size`` is not a positive integer,
            the model is not float32, or a text has no scorer id (it has no
            last token).
        TypeError: If ``texts`` is a string or holds a non-string.
    """
    model = scorer.model
    device = _check_arguments(scorer, texts, max_length)
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    encoded = _encode(scorer, texts)
    empty = [i for i, row in enumerate(encoded) if not row]
    if empty:
        raise ValueError(f"text(s) {empty} have no scorer id and so no last token")
    kept = [row[:max_length] for row in encoded]
    features = torch.empty((len(kept), model.config.n_embd), dtype=torch.float32)
    with _scoring(model, device):
        for start in range(0, len(kept), batch_size):
            rows = kept[start : start + batch_size]
            features[start : start + len(rows)] = _final_states(
                model, rows, scorer.eos_id, device
            )
    lengths = torch.tensor([len(row) for row in kept], dtype=torch.int64)
    encoded_lengths = torch.tensor([len(row) for row in encoded], dtype=torch.int64)
    return TextFeatures(
        features=features,
        lengths=lengths,
        truncated=encoded_lengths > lengths,
        encoded_lengths=encoded_lengths,
    )


def _final_states(
    model: GPT2LMHeadModel, rows: list[list[int]], pad_id: int, device: torch.device
) -> Tensor:
    # [len(rows), D] on the CPU: each row's final hidden state at its last id.
    if len(rows) == 1:
        inputs = torch.tensor(rows, device=device)
        states = model.transformer(input_ids=inputs, use_cache=False, return_dict=True)
        return states.last_hidden_state[0, -1:].to("cpu")
    width = max(len(row) for row in rows)
    # Right padding: the real ids keep positions 0, 1, ...; the padding id is
    # masked out of attention and never read.
    inputs = torch.tensor(
        [row + [pad_id] * (width - len(row)) for row in rows], device=device
    )
    attention = torch.tensor(
        [[1] * len(row) + [0] * (width - len(row)) for row in rows], device=device
    )
    last = torch.tensor([len(row) - 1 for row in rows], device=device)
    states = model.transformer(
        input_ids=inputs, attention_mask=attention, use_cache=False, return_dict=True
    ).last_hidden_state
    return states[torch.arange(len(rows), device=device), last].to("cpu")
