"""The steps of the published generation routines of LLaDA and Dream, as pure
functions.

Both routines start from masks after a prompt and, at each step, predict every
position, choose some masked positions by a confidence and fill them with the
chosen tokens. They compute on the network's raw logits in the network's
dtype, and their outputs depend on it bit for bit (a softmax in bfloat16
ranks many positions equally, and the order of equal values decides which are
revealed). These functions reproduce those computations, as described in
``docs/architecture.md`` (5), with every random number drawn from the
``generator`` given instead of torch's global generator.

Neither routine excludes the mask token from the tokens it chooses: a
position whose chosen token is the mask token stays masked (it is "revealed"
as a mask), and the counts of later steps do not make up for it.

References: Nie et al. (2025), "Large Language Diffusion Models" (low-confidence
and random remasking, semi-autoregressive blocks, classifier-free guidance);
Ye et al. (2025), "Dream 7B: Diffusion Large Language Models"; Chang et al.
(2022), "MaskGIT" (confidence-ordered decoding).
"""

from typing import Literal

import torch
from torch import Tensor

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
]

DreamConfidence = Literal["maskgit_plus", "topk_margin", "entropy"]

ENTROPY_EPSILON = 1e-10
"""Added to the probabilities before their log in Dream's negative entropy."""


def transfer_counts(num_masked: Tensor, num_steps: int) -> Tensor:
    """How many positions each of ``num_steps`` steps reveals, per sequence:
    ``num_masked // num_steps`` each, and one more in the first
    ``num_masked % num_steps`` steps (LLaDA's schedule within a block).

    Args:
        num_masked: ``[B]`` integer, the masked positions of each sequence.
        num_steps: The number of steps, at least 1.

    Returns:
        ``[B, num_steps]`` int64; each row sums to its ``num_masked``. Steps
        may reveal nothing when ``num_steps`` exceeds ``num_masked``.
    """
    num_masked = num_masked.to(torch.int64)
    base = num_masked // num_steps
    remainder = num_masked % num_steps
    steps = torch.arange(num_steps, device=num_masked.device)
    return base[:, None] + (steps[None, :] < remainder[:, None]).to(torch.int64)


def gumbel_scores(
    logits: Tensor, temperature: float, *, generator: torch.Generator | None = None
) -> Tensor:
    """Scores whose argmax is a draw from ``softmax(logits / temperature)``.

    With ``temperature`` 0 the logits themselves (the argmax is the mode).
    Otherwise ``exp(l) / E^temperature`` in float64 with ``E = -log U`` for
    uniforms ``U`` drawn in float64 for every entry of ``logits``: since ``E``
    is exponential, ``l / temperature - log E`` is ``l / temperature`` plus
    Gumbel noise, whose argmax is distributed as the softmax at that
    temperature (the Gumbel-max trick; LLaDA draws in float64).
    """
    if temperature == 0:
        return logits
    scores = logits.to(torch.float64)
    uniform = torch.rand(
        scores.shape, dtype=torch.float64, device=scores.device, generator=generator
    )
    return scores.exp() / (-torch.log(uniform)) ** temperature


def llada_step(
    logits: Tensor,
    x: Tensor,
    counts: Tensor,
    beyond: Tensor,
    mask_token_id: int,
    *,
    temperature: float = 0.0,
    remasking: Literal["low_confidence", "random"] = "low_confidence",
    generator: torch.Generator | None = None,
) -> Tensor:
    """One step of LLaDA's generation: reveal ``counts[b]`` masked positions of
    each sequence ``b``.

    The candidate token at every position is the argmax of
    :func:`gumbel_scores`. Its confidence is, for ``"low_confidence"``, the
    probability of that token under ``softmax(logits)`` computed in the
    logits' dtype (without the temperature), and for ``"random"`` a uniform
    float32 draw. Positions marked ``beyond`` (after the current block) and
    positions that are not masked have confidence ``-inf``; each sequence
    reveals its ``counts[b]`` most confident positions (``torch.topk`` of the
    sequence's row; ties as torch breaks them), taking their candidate
    tokens. A candidate that is the mask token leaves its position masked.

    Draws: the Gumbel uniforms (with a temperature above 0), then the random
    confidences (with ``"random"``), from ``generator``.

    Args:
        logits: Raw logits ``[B, L, V]``.
        x: Current tokens ``[B, L]``.
        counts: ``[B]`` integer, the positions to reveal in each sequence.
        beyond: ``[B, L]`` bool, True at positions that may not be revealed
            in this step whatever their confidence.
        mask_token_id: The mask token.
        temperature: The sampling temperature (0: the argmax).
        remasking: The confidence: ``"low_confidence"`` or ``"random"``.
        generator: The random number generator.

    Returns:
        The tokens after the step, ``[B, L]``.
    """
    is_masked = x == mask_token_id
    candidates = gumbel_scores(logits, temperature, generator=generator).argmax(-1)
    if remasking == "low_confidence":
        probs = torch.softmax(logits, dim=-1)
        confidence = torch.gather(probs, -1, candidates[..., None])[..., 0]
    elif remasking == "random":
        confidence = torch.rand(x.shape, device=x.device, generator=generator)
    else:
        raise ValueError(f"unknown remasking {remasking!r}")
    confidence = confidence.masked_fill(beyond, -torch.inf)
    candidates = torch.where(is_masked, candidates, x)
    confidence = torch.where(is_masked, confidence, -torch.inf)
    reveal = torch.zeros_like(is_masked)
    for row in range(x.shape[0]):
        chosen = torch.topk(confidence[row], k=int(counts[row])).indices
        reveal[row, chosen] = True
    return torch.where(reveal, candidates, x)


def guided_logits(conditional: Tensor, unconditional: Tensor, scale: float) -> Tensor:
    """LLaDA's classifier-free guidance: ``u + (scale + 1) (c - u)``, in the
    logits' dtype."""
    return unconditional + (scale + 1) * (conditional - unconditional)


def top_p_filter(logits: Tensor, top_p: float) -> Tensor:
    """Keep the smallest set of most probable tokens whose probability (from a
    softmax in the logits' dtype) exceeds ``top_p``, the first token always
    kept; the others get the dtype's lowest value."""
    ordered, order = torch.sort(logits, descending=True)
    cumulative = torch.cumsum(torch.softmax(ordered, dim=-1), dim=-1)
    remove = cumulative > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, order, remove)
    return logits.masked_fill(mask, torch.finfo(logits.dtype).min)


def top_k_filter(logits: Tensor, top_k: int) -> Tensor:
    """Give the dtype's lowest value to every token below the ``top_k``-th
    largest logit (ties with it are kept)."""
    k = min(top_k, logits.shape[-1])
    kth = torch.topk(logits, k)[0][..., -1, None]
    return logits.masked_fill(logits < kth, torch.finfo(logits.dtype).min)


def dream_tokens(
    logits: Tensor,
    *,
    temperature: float,
    top_p: float | None,
    top_k: int | None,
    confidence: DreamConfidence = "maskgit_plus",
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Dream's choice of a token and its confidence for each row of
    ``logits`` ``[N, V]``.

    The logits are divided by ``temperature`` (when above 0), filtered by
    :func:`top_p_filter` (when ``top_p`` is below 1) and :func:`top_k_filter`
    (when ``top_k`` is given), and turned into probabilities with a softmax
    in their dtype. With ``temperature`` 0 the token is the most probable and
    the confidence its probability. Above 0, the token is drawn from the
    probabilities as ``torch.distributions.Categorical`` does (normalised
    again, validated as a simplex, one ``torch.multinomial`` draw per row
    from ``generator``) and the confidence is its probability. When that
    validation (or the draw) fails, which can happen with low-precision
    probabilities, the published routine falls back to the most probable
    token for every row, and so does this function. ``confidence`` then
    replaces the confidence: ``"maskgit_plus"`` keeps it, ``"topk_margin"``
    is the difference of the two largest probabilities, ``"entropy"`` is the
    negative entropy ``sum p log(p + 1e-10)``.

    Returns:
        ``(confidence, tokens)``, each ``[N]``.
    """
    if temperature > 0:
        logits = logits / temperature
    if top_p is not None and top_p < 1:
        logits = top_p_filter(logits, top_p)
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    probs = torch.softmax(logits, dim=-1)
    tokens: Tensor
    if temperature > 0:
        try:
            # Built for its validation of the normalised probabilities,
            # which decides between the draw and the fallback.
            torch.distributions.Categorical(probs=probs, validate_args=True)
            normalised = probs / probs.sum(-1, keepdim=True)
            flat = normalised.reshape(-1, probs.shape[-1])
            tokens = torch.multinomial(flat, 1, True, generator=generator).T.reshape(
                probs.shape[:-1]
            )
            value = torch.gather(probs, -1, tokens[..., None])[..., 0]
        except (ValueError, RuntimeError):
            value, tokens = probs.max(dim=-1)
    else:
        value, tokens = probs.max(dim=-1)
    if confidence == "topk_margin":
        ordered, _ = torch.sort(probs, dim=-1, descending=True)
        value = ordered[:, 0] - ordered[:, 1]
    elif confidence == "entropy":
        value = torch.sum(probs * torch.log(probs + ENTROPY_EPSILON), dim=-1)
    elif confidence != "maskgit_plus":
        raise ValueError(f"unknown confidence {confidence!r}")
    return value, tokens


def dream_origin_step(
    logits: Tensor,
    x: Tensor,
    transfer_probability: Tensor | float,
    mask_token_id: int,
    *,
    temperature: float,
    top_p: float | None,
    top_k: int | None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """One step of Dream's ``"origin"`` algorithm (ancestral masked
    diffusion): each masked position is unmasked with probability
    ``transfer_probability`` (one float32 uniform per masked position, in
    row-major order), taking a token from :func:`dream_tokens`.
    """
    is_masked = x == mask_token_id
    masked_logits = logits[is_masked]
    tokens = torch.full_like(x[is_masked], mask_token_id)
    chosen = (
        torch.rand(tokens.shape, device=x.device, generator=generator)
        < transfer_probability
    )
    _, tokens[chosen] = dream_tokens(
        masked_logits[chosen],
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        generator=generator,
    )
    x = x.clone()
    x[is_masked] = tokens
    return x


def dream_confidence_step(
    logits: Tensor,
    x: Tensor,
    count: int,
    mask_token_id: int,
    *,
    confidence: DreamConfidence,
    temperature: float,
    top_p: float | None,
    top_k: int | None,
    algorithm_temperature: float | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """One step of Dream's confidence algorithms: choose a token and a
    confidence for every masked position (:func:`dream_tokens`), then reveal
    ``count`` positions in every sequence: the most confident ones
    (``torch.topk`` over the batch's rows, ties as torch breaks them), or with
    ``algorithm_temperature`` above 0 a draw without replacement from
    ``softmax(confidence / algorithm_temperature)`` over each row (in the
    logits' dtype; positions that are not masked have confidence ``-inf``).
    """
    is_masked = x == mask_token_id
    value, tokens = dream_tokens(
        logits[is_masked],
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        confidence=confidence,
        generator=generator,
    )
    if count <= 0:
        return x
    full = torch.full_like(x, -torch.inf, dtype=logits.dtype)
    full[is_masked] = value
    if algorithm_temperature is None or algorithm_temperature == 0:
        _, chosen = torch.topk(full, count)
    else:
        weights = torch.softmax(full / algorithm_temperature, dim=-1)
        chosen = torch.multinomial(weights, num_samples=count, generator=generator)
    candidates = torch.full_like(x, mask_token_id)
    candidates[is_masked] = tokens
    rows = torch.arange(x.shape[0], device=x.device)[:, None].expand_as(chosen)
    x = x.clone()
    x[rows, chosen] = candidates[rows, chosen]
    return x


def dream_transfer_count(is_masked: Tensor, t: Tensor, s: Tensor, last: bool) -> int:
    """How many positions each sequence reveals in a step of Dream's
    confidence algorithms: ``int(m (1 - s / t))`` for ``m`` the mean number
    of masked positions per sequence (float32), all of them (``int(m)``) in
    the last step."""
    mean = is_masked.sum() / is_masked.shape[0]
    return int(mean) if last else int(mean * (1 - s / t))
