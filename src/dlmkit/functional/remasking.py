"""The steps of the published generation routines of LLaDA and Dream, as pure
functions.

Both routines start from masks after a prompt and, at each step, predict every
position, choose some masked positions by a confidence and fill them with
chosen tokens. Each function below states, in its docstring, what it computes
(the specification it was written from) and the rules on ties and edges that
decide which tokens come out. The outputs depend bit for bit on computing in
the network's dtype (a softmax in bfloat16 ranks many positions equally, and
the order of equal values decides which are revealed), so some numerical
operations and their order are fixed by agreement with the published
routines; a comment says so at each such place. Every random number is drawn
from the ``generator`` given, in the order the routines draw from torch's
global generator.

Writable positions. A position may be written only if it is free (not fixed
by the prompt or its padding) and currently holds the mask token. The
functions take the free positions explicitly (``free``), so that padding or a
prompt whose token happens to be the mask token is never generated or
counted.

Neither routine excludes the mask token from the tokens it chooses: a
position whose chosen token is the mask token stays masked (it is "revealed"
as a mask), and the counts of later steps do not make up for it.

References: Nie et al. (2025), "Large Language Diffusion Models" (low-confidence
and random remasking, semi-autoregressive blocks, classifier-free guidance);
Ye et al. (2025), "Dream 7B: Diffusion Large Language Models"; Chang et al.
(2022), "MaskGIT" (confidence-ordered decoding); Holtzman et al. (2020),
"The Curious Case of Neural Text Degeneration" (nucleus sampling).
"""

from typing import Literal

import torch
from torch import Tensor

from dlmkit._time_shapes import (
    PER_ROW,
    PER_ROW_KINDS,
    SINGLE,
    layout_of,
    read_times,
)

__all__ = [
    "ENTROPY_EPSILON",
    "DreamConfidence",
    "dream_confidence_step",
    "dream_origin_step",
    "dream_tokens",
    "dream_transfer_count",
    "guided_logits",
    "gumbel_scores",
    "llada_step",
    "top_k_filter",
    "top_p_filter",
    "transfer_counts",
    "writable_positions",
]

DreamConfidence = Literal["maskgit_plus", "topk_margin", "entropy"]

ENTROPY_EPSILON = 1e-10
"""Added to the probabilities before their log in Dream's negative entropy."""


def writable_positions(x: Tensor, mask_token_id: int, free: Tensor | None) -> Tensor:
    """``[B, L]`` bool: the positions that are free (all, for ``free`` None)
    and hold the mask token."""
    masked = x == mask_token_id
    return masked if free is None else masked & free


def transfer_counts(num_masked: Tensor, num_steps: int) -> Tensor:
    """Split each sequence's ``n`` masked positions over ``num_steps`` steps.

    Specification: step ``j`` (0-based) of a sequence with ``n`` masked
    positions reveals ``floor(n / steps) + [j < n mod steps]``, so the counts
    differ by at most one, the larger ones come first, and they sum to ``n``
    (LLaDA's schedule within a block).

    Args:
        num_masked: ``[B]`` integer.
        num_steps: At least 1.

    Returns:
        ``[B, num_steps]`` int64.
    """
    n = num_masked.to(torch.int64)[:, None]
    step = torch.arange(num_steps, device=num_masked.device)[None, :]
    return torch.div(n, num_steps, rounding_mode="floor") + (
        step < n.remainder(num_steps)
    ).to(torch.int64)


def gumbel_scores(
    logits: Tensor, temperature: float, *, generator: torch.Generator | None = None
) -> Tensor:
    """Scores whose argmax is a draw from ``softmax(logits / temperature)``.

    Specification: for ``temperature`` 0 the logits themselves (the argmax is
    the mode). Otherwise, with one uniform ``U`` per entry, the score
    ``exp(l) / (-log U)^temperature``: since ``-log U`` is exponential,
    ``log score = l + temperature * G`` with ``G`` standard Gumbel, and the
    argmax of ``l / temperature + G`` is distributed as the tempered softmax
    (the Gumbel-max trick).
    """
    if temperature == 0:
        return logits
    # Fixed by bitwise agreement with LLaDA's routine: the uniforms are drawn
    # in float64 over the full logits tensor, and the score is exp(l) divided
    # by (-log U) to the power of the temperature, in float64.
    wide = logits.to(torch.float64)
    uniform = torch.rand(
        wide.shape, dtype=torch.float64, device=wide.device, generator=generator
    )
    return wide.exp() / (-uniform.log()) ** temperature


def _rowwise_top(scores: Tensor, counts: Tensor, eligible: Tensor) -> Tensor:
    """``[B, L]`` bool: in each row ``b``, the ``counts[b]`` highest scores,
    restricted to ``eligible`` positions."""
    chosen = torch.zeros_like(eligible)
    for row, count in enumerate(counts.tolist()):
        if count > 0:
            # One topk per row: fixed by bitwise agreement (the tie order of
            # a row's topk is the one the published routine uses).
            chosen[row, scores[row].topk(count).indices] = True
    return chosen & eligible


def llada_step(
    logits: Tensor,
    x: Tensor,
    counts: Tensor,
    beyond: Tensor,
    mask_token_id: int,
    *,
    free: Tensor | None = None,
    temperature: float = 0.0,
    remasking: Literal["low_confidence", "random"] = "low_confidence",
    generator: torch.Generator | None = None,
) -> Tensor:
    """One step of LLaDA's generation.

    Specification: every position gets a candidate token, the argmax of
    :func:`gumbel_scores` at ``temperature``. The eligible positions are the
    writable ones (free and masked) not marked ``beyond`` (after the current
    block). Their confidence is the candidate's probability under the
    softmax of the logits (``"low_confidence"``; no temperature) or a uniform
    draw (``"random"``); the others rank below every eligible one. Sequence
    ``b`` reveals, among its eligible positions, the ``counts[b]`` with the
    highest confidence (ties as ``torch.topk`` of the row breaks them) and
    gives them their candidates. A candidate that is the mask token leaves
    its position masked.

    Edge: when a sequence has fewer eligible positions than ``counts[b]``,
    only those are revealed. (The published routine would also write
    candidates at masked positions beyond the block in that case, which
    needs an earlier step to have chosen the mask token.)

    Draws: the Gumbel uniforms (temperature above 0), then the random
    confidences (``"random"``).

    Args:
        logits: Raw logits ``[B, L, V]``.
        x: Current tokens ``[B, L]``.
        counts: ``[B]`` integer, the positions to reveal in each sequence.
        beyond: ``[B, L]`` bool, positions that may not be revealed.
        mask_token_id: The mask token.
        free: ``[B, L]`` bool, the positions that are not fixed; ``None`` for
            all.
        temperature: The sampling temperature (0: the argmax).
        remasking: ``"low_confidence"`` or ``"random"``.
        generator: The random number generator.

    Returns:
        The tokens after the step, ``[B, L]``.
    """
    if remasking not in ("low_confidence", "random"):
        raise ValueError(f"unknown remasking {remasking!r}")
    eligible = writable_positions(x, mask_token_id, free) & ~beyond
    candidates = gumbel_scores(logits, temperature, generator=generator).argmax(-1)
    if remasking == "random":
        # A float32 uniform per position, drawn after the Gumbel uniforms.
        confidence = torch.rand(x.shape, device=x.device, generator=generator)
    else:
        # Fixed by bitwise agreement: the softmax is taken in the logits'
        # dtype (bfloat16 for the published network), whose ties decide.
        probabilities = logits.softmax(dim=-1)
        confidence = probabilities.gather(-1, candidates.unsqueeze(-1)).squeeze(-1)
    confidence = confidence.masked_fill(~eligible, -torch.inf)
    chosen = _rowwise_top(confidence, counts, eligible)
    return torch.where(chosen, candidates, x)


def guided_logits(conditional: Tensor, unconditional: Tensor, scale: float) -> Tensor:
    """Classifier-free guidance as LLaDA applies it: ``u + (s + 1)(c - u)``
    for conditional logits ``c``, unconditional ``u`` and scale ``s``,
    computed in the logits' dtype in that order (fixed by bitwise
    agreement)."""
    return unconditional + (scale + 1) * (conditional - unconditional)


def top_p_filter(logits: Tensor, top_p: float) -> Tensor:
    """Nucleus filtering.

    Specification: order each row's tokens by decreasing logit (``torch.sort``,
    ties in its order) and accumulate their probabilities (a softmax in the
    logits' dtype). A token is kept when the probability of the tokens
    before it in that order is at most ``top_p``; the first is always kept.
    The other tokens get the dtype's lowest finite value.
    """
    ordered, order = logits.sort(dim=-1, descending=True)
    # Fixed by bitwise agreement with Dream's routine: the mass before a
    # token is the cumulative sum (in the logits' dtype) up to the previous
    # token, not the cumulative sum minus the token's own probability.
    cumulative = ordered.softmax(dim=-1).cumsum(dim=-1)
    first = torch.ones_like(cumulative[..., :1], dtype=torch.bool)
    keep_ordered = torch.cat([first, cumulative[..., :-1] <= top_p], dim=-1)
    keep = keep_ordered.gather(-1, order.argsort(dim=-1))
    # The routine's fill value, which the following filters and the softmax
    # then see.
    return logits.where(keep, torch.finfo(logits.dtype).min)


def top_k_filter(logits: Tensor, top_k: int) -> Tensor:
    """Top-k filtering.

    Specification: the threshold of a row is its ``min(top_k, V)``-th largest
    logit; tokens strictly below it get the dtype's lowest finite value
    (tokens equal to it are kept, so ties may keep more than ``top_k``).
    """
    count = min(top_k, logits.shape[-1])
    threshold = logits.topk(count, dim=-1).values.amin(dim=-1, keepdim=True)
    return logits.where(logits >= threshold, torch.finfo(logits.dtype).min)


def _probabilities(
    logits: Tensor, temperature: float, top_p: float | None, top_k: int | None
) -> Tensor:
    # Fixed by bitwise agreement with Dream's routine: divide by the
    # temperature, then the nucleus filter, then top-k, then the softmax, all
    # in the logits' dtype.
    if temperature > 0:
        logits = logits / temperature
    if top_p is not None and top_p < 1:
        logits = top_p_filter(logits, top_p)
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    return logits.softmax(dim=-1)


def _categorical_draw(
    probabilities: Tensor, generator: torch.Generator | None
) -> Tensor | None:
    """One token per row drawn as ``torch.distributions.Categorical`` draws it,
    or ``None`` when Categorical refuses the probabilities (or the draw
    fails)."""
    try:
        # Constructed for its validation only: the published routine's draw
        # goes through it, and its refusal decides the fallback.
        torch.distributions.Categorical(probs=probabilities, validate_args=True)
        # Categorical normalises by the row sums and draws with replacement.
        normalised = probabilities / probabilities.sum(-1, keepdim=True)
        draws = torch.multinomial(
            normalised.reshape(-1, normalised.shape[-1]),
            num_samples=1,
            replacement=True,
            generator=generator,
        )
    except (ValueError, RuntimeError):
        return None
    return draws.reshape(probabilities.shape[:-1])


def dream_tokens(
    logits: Tensor,
    *,
    temperature: float,
    top_p: float | None,
    top_k: int | None,
    confidence: DreamConfidence = "maskgit_plus",
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Dream's token and confidence for each row of ``logits`` ``[N, V]``.

    Specification: the distribution of a row is the softmax of its logits
    divided by ``temperature`` (when above 0), filtered by
    :func:`top_p_filter` (``top_p`` below 1) and :func:`top_k_filter`
    (``top_k`` given). At ``temperature`` 0 the token is the most probable.
    Above 0 it is drawn from the distribution, one draw per row; if the draw
    cannot be made (``torch.distributions.Categorical`` refuses the
    probabilities, which can happen in low precision), every row takes its
    most probable token instead, as the published routine does. The
    confidence is, by ``confidence``: the token's probability
    (``"maskgit_plus"``), the gap between the two largest probabilities
    (``"topk_margin"``), or the negative entropy ``sum_v p_v log(p_v +
    1e-10)`` (``"entropy"``).

    Returns:
        ``(confidence, tokens)``, each ``[N]``.
    """
    if confidence not in ("maskgit_plus", "topk_margin", "entropy"):
        raise ValueError(f"unknown confidence {confidence!r}")
    probabilities = _probabilities(logits, temperature, top_p, top_k)
    drawn = _categorical_draw(probabilities, generator) if temperature > 0 else None
    if drawn is None:
        largest, tokens = probabilities.max(dim=-1)
    else:
        tokens = drawn
        largest = probabilities.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    if confidence == "topk_margin":
        two = probabilities.topk(2, dim=-1).values
        return two[..., 0] - two[..., 1], tokens
    if confidence == "entropy":
        # Fixed by bitwise agreement: p * log(p + 1e-10), summed, in the
        # probabilities' dtype.
        plogp = probabilities * (probabilities + ENTROPY_EPSILON).log()
        return plogp.sum(dim=-1), tokens
    return largest, tokens


def dream_origin_step(
    logits: Tensor,
    x: Tensor,
    transfer_probability: Tensor | float,
    mask_token_id: int,
    *,
    free: Tensor | None = None,
    temperature: float,
    top_p: float | None,
    top_k: int | None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """One step of Dream's ``"origin"`` algorithm (ancestral masked diffusion).

    ``transfer_probability`` is a float, a single value or one value per row
    (the time-shape rule of ``docs/architecture.md``; one per position is
    refused).

    Specification: each writable position (free and masked) is unmasked
    independently with probability ``transfer_probability`` (one float32
    uniform per writable position, in row-major order, compared with ``<``),
    and the unmasked positions take tokens from :func:`dream_tokens` (rows in
    row-major order).
    """
    probability: Tensor | float = transfer_probability
    per_row = False
    if isinstance(transfer_probability, Tensor):
        kind, read = read_times(
            {"transfer_probability": transfer_probability},
            *layout_of(x),
            accept=PER_ROW_KINDS,
            function="dream_origin_step",
        )
        probability, per_row = read["transfer_probability"], kind == PER_ROW
        if not per_row:
            # A single value, compared as given (0-dimensional or [1]).
            probability = transfer_probability
    writable = writable_positions(x, mask_token_id, free)
    uniforms = torch.rand(int(writable.sum()), device=x.device, generator=generator)
    if per_row:
        # The probability of each writable position is its row's.
        assert isinstance(probability, Tensor)
        probability = probability[:, None].expand(x.shape)[writable]
    unmasked = writable.masked_scatter(writable, uniforms < probability)
    _, tokens = dream_tokens(
        logits[unmasked],
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        generator=generator,
    )
    return x.masked_scatter(unmasked, tokens)


def dream_transfer_count(
    x: Tensor,
    mask_token_id: int,
    t: Tensor,
    s: Tensor,
    last: bool,
    *,
    free: Tensor | None = None,
) -> int:
    """How many positions each sequence reveals in a step of Dream's
    confidence algorithms.

    Specification: with ``m`` the mean number of writable positions per
    sequence (a float32 mean over the batch), ``floor(m (1 - s / t))``, or
    ``floor(m)`` in the last step. The same count applies to every sequence.
    """
    # Fixed by bitwise agreement: the mean is a float32 division of the
    # total by the batch size, multiplied by (1 - s / t) in float32, then
    # truncated.
    for name, value in (("t", t), ("s", s)):
        if isinstance(value, Tensor):
            # The count is the same for every row, so the step time is a
            # single value (the time-shape rule of docs/architecture.md).
            read_times(
                {name: value},
                *layout_of(x),
                accept=frozenset({SINGLE}),
                function="dream_transfer_count",
            )
    mean = writable_positions(x, mask_token_id, free).sum() / x.shape[0]
    return int(mean if last else mean * (1 - s / t))


def dream_confidence_step(
    logits: Tensor,
    x: Tensor,
    count: int,
    mask_token_id: int,
    *,
    free: Tensor | None = None,
    confidence: DreamConfidence,
    temperature: float,
    top_p: float | None,
    top_k: int | None,
    algorithm_temperature: float | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """One step of Dream's confidence algorithms.

    Specification: every writable position gets a token and a confidence
    (:func:`dream_tokens`, positions in row-major order). Each sequence then
    reveals ``count`` of its writable positions: the most confident ones, or,
    with ``algorithm_temperature`` above 0, a draw without replacement with
    weights ``softmax(confidence / algorithm_temperature)`` over the
    sequence. Confidences are held in the logits' dtype, and positions that
    are not writable have confidence ``-inf`` (weight 0).

    When every sequence has at least ``count`` writable positions (the case
    of the published routine's use: prompts of one length, or left-padded,
    and no chosen mask token), the selection is the routine's: one
    ``torch.topk`` (or one ``torch.multinomial``) over the whole batch,
    whose ties and draws decide. Otherwise a sequence with fewer writable
    positions reveals all of them (in a ``topk`` or draw of its own) and
    one with none is left as it is. There the published routine would
    select ``count`` positions in every sequence, writing the mask token
    over positions that are not writable (prompt or padding included) or
    failing in its draw; this function never writes a position that is not
    writable.
    """
    writable = writable_positions(x, mask_token_id, free)
    value, tokens = dream_tokens(
        logits[writable],
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        confidence=confidence,
        generator=generator,
    )
    if count <= 0:
        return x
    scores = torch.full(x.shape, -torch.inf, dtype=logits.dtype, device=x.device)
    scores = scores.masked_scatter(writable, value.to(logits.dtype))
    available = writable.sum(-1)
    chosen = torch.zeros_like(writable)
    if bool((available >= count).all()):
        picked = _select(scores, count, algorithm_temperature, generator)
        chosen.scatter_(-1, picked, True)
    else:
        for row, size in enumerate(available.tolist()):
            if size > 0:
                picked = _select(
                    scores[row], min(count, size), algorithm_temperature, generator
                )
                chosen[row, picked] = True
    chosen &= writable
    return torch.where(chosen, x.masked_scatter(writable, tokens), x)


def _select(
    scores: Tensor,
    count: int,
    algorithm_temperature: float | None,
    generator: torch.Generator | None,
) -> Tensor:
    """The indices of ``count`` positions along the last dimension: the
    highest scores, or a draw without replacement by
    ``softmax(scores / algorithm_temperature)`` (in the scores' dtype, fixed
    by bitwise agreement)."""
    if not algorithm_temperature:
        return scores.topk(count, dim=-1).indices
    weights = (scores / algorithm_temperature).softmax(dim=-1)
    return torch.multinomial(weights, count, replacement=False, generator=generator)
