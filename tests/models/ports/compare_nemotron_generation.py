"""Compare ``NemotronDiffusionSampler`` on the published weights with the
publisher's generation routine, as recorded by
``generate_nemotron_generation_references.py``.

Not run by the test suite; it runs in this repository's environment and
reads the publisher's record (the repository's JSON file) and its whole
logits tensors (the git-ignored directory the recording wrote)::

    CUDA_VISIBLE_DEVICES="" uv run python \\
        tests/models/ports/compare_nemotron_generation.py cpu \\
        --weights <directory of the published files> \\
        --tensors outputs/nemotron-generation/tensors \\
        --record tests/models/ports/references \\
        --output tests/models/ports/references

For each run of the set and each form of the sampler (``cached``:
``use_cache=True``; ``uncached``), it computes:

- the run itself: the sampler on the run's prompt with the run's setting,
  EOS 11 and a generator seeded with the run's seed, each model call
  recorded (kind, tokens up to the end of the call, the cache's length
  before it, logits at the call's input positions);
- tokens and ``nfe``, each reported literally: the routine's output (cut
  one past its first EOS) against the sampler's ``tokens[:, :lengths]``, and
  the sampler's ``nfe`` against the routine's corrected for the two counts'
  known differences (the sampler counts its call on the prompt; the routine
  makes and counts a causal call after the last block it runs; when a seed
  is EOS and blocks hold more than one position, the routine still calls
  that block once and the sampler does not);
- teacher forcing: every call of the routine is made again on the sampler's
  side with the routine's state and cache history (with the cache, the same
  sequence of prompt, block and causal calls on one ``DynamicCache``), also
  after the two runs part, and the logits are compared as whole tensors
  (bit for bit, the largest difference of the logits and of the confidence,
  the decision margins);
- the decisions under teacher forcing: each call's decision (the seed, or a
  block call's reveals) made by the sampler's own operations on both
  sides' logits from the same generator state, and against the decision the
  routine's next call shows;
- a behavioural class (``classify``): ``match``, ``numerically explained``
  (tokens or ``nfe`` differ, and the first differing decision flips with the
  same operation when the publisher's inputs are given the measured
  difference), ``unexplained`` (any other difference, including ties and
  non-finite values), or ``out of scope`` (a mask left before an EOS, where
  the correspondence of the two routines does not hold);
- the strict criterion, for the cached form (``strict``): the sampler's calls
  paired with the routine's by kind, tokens and cache length, every paired
  logits tensor equal bit for bit. Whether it applies is the set's (the CPU
  set in float32 with one thread); it is reported apart from the class.

A fixed set compares only the library code at
``nemotron_generation_cases.DLMKIT_COMMIT`` (the script refuses otherwise);
``--allow-unpinned`` runs a development set on any code. The output is one
JSON file per set.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from safetensors import safe_open
from torch import Tensor
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemotron_generation_cases as cases

KINDS = ("prompt", "block", "commit")


def sha256(tensor: Tensor) -> str:
    """SHA-256 of the tensor's bytes (contiguous, on the CPU, in its dtype),
    as the recording computes it."""
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


# --- calls ---------------------------------------------------------------------


@dataclass(frozen=True)
class Call:
    """A model call of one row: its kind, the tokens up to the end of the
    call (the cache's positions and the call's input together) and the
    number of positions before its input (the cache's length; with no
    cache, the positions the call reads from)."""

    kind: str
    tokens: tuple[int, ...]
    start: int

    @property
    def end(self) -> int:
        return len(self.tokens)


def publisher_calls(record: dict[str, Any]) -> list[Call]:
    """The routine's calls of a recorded run, each with the tokens of the
    cache's history before it."""
    history: list[int] = []
    calls = []
    for call in record["calls"]:
        if call["cache_length"] != len(history):
            raise ValueError("the recorded cache lengths do not follow the calls")
        calls.append(
            Call(call["kind"], tuple(history + call["input_ids"]), len(history))
        )
        if call["kind"] != "block":
            history += call["input_ids"]
    return calls


@dataclass
class Pairing:
    """The sampler's calls paired with the routine's, in order."""

    pairs: list[tuple[int, int]]
    # The first sampler call that does not pair (the runs part there).
    diverged_at: int | None
    # Routine calls after the sampler's last one when nothing diverged.
    publisher_only: list[int] = field(default_factory=list)
    # Whether those are the ones the routine makes by design: its causal
    # call after the last block, preceded by one block call when the
    # sampler's run ended at a seed that is EOS in a block of more than one
    # position.
    publisher_only_expected: bool = True


def pair_calls(
    dlmkit: Sequence[Call], publisher: Sequence[Call], eos_seed_extra_block: bool
) -> Pairing:
    """Pair the calls in order while kind, tokens and start agree."""
    pairs = []
    index = 0
    while (
        index < len(dlmkit)
        and index < len(publisher)
        and dlmkit[index] == publisher[index]
    ):
        pairs.append((index, index))
        index += 1
    if index < len(dlmkit):
        return Pairing(pairs, diverged_at=index, publisher_only_expected=False)
    rest = list(range(index, len(publisher)))
    kinds = [publisher[i].kind for i in rest]
    expected = ["block", "commit"] if eos_seed_extra_block else ["commit"]
    return Pairing(pairs, None, rest, kinds == expected)


# --- tokens and nfe ------------------------------------------------------------


def cut_at_eos(tokens: Sequence[int], prompt_length: int, eos: int) -> list[int]:
    """The tokens up to and including the first EOS after the prompt, or all
    of them."""
    for position in range(prompt_length, len(tokens)):
        if tokens[position] == eos:
            return list(tokens[: position + 1])
    return list(tokens)


def mask_before_eos(
    tokens: Sequence[int], prompt_length: int, eos: int, mask: int
) -> bool:
    """Whether a generated position before the first generated EOS holds the
    mask token (``False`` without an EOS)."""
    generated = list(tokens[prompt_length:])
    if eos not in generated:
        return False
    return mask in generated[: generated.index(eos)]


def ending(
    output: Sequence[int],
    prompt_length: int,
    block_length: int,
    eos: int,
    masked_seeds: set[int],
) -> str:
    """How the routine's run ended: ``"no_eos"``, ``"eos_seed"`` (its first
    EOS is a seed: at a block's first position, from a causal call) or
    ``"eos_reveal"`` (revealed by a block call). ``masked_seeds`` holds the
    blocks whose seed was the mask token (their first position was then
    revealed by a block call)."""
    generated = list(output[prompt_length:])
    if eos not in generated:
        return "no_eos"
    offset = generated.index(eos)
    if offset % block_length == 0 and offset // block_length not in masked_seeds:
        return "eos_seed"
    return "eos_reveal"


def masked_seed_blocks(
    calls: Sequence[Call], prompt_length: int, block_length: int, mask: int
) -> set[int]:
    """The blocks whose first block call saw the mask token at the block's
    first position (a seed that was the mask token)."""
    blocks = set()
    for call in calls:
        if call.kind == "block" and call.tokens[call.start] == mask:
            blocks.add((call.start - prompt_length) // block_length)
    return blocks


def expected_nfe(publisher_nfe: int, end: str, block_length: int) -> int:
    """The sampler's ``nfe`` for a run whose decisions are the routine's and
    that keeps no mask before its EOS: the routine's count, plus the call on
    the prompt (which it does not count), minus its causal call after the
    last block it runs (which the sampler does not make), minus its block
    call after a seed that is EOS when blocks hold more than one position
    (the sampler's row has ended at the seed)."""
    extra_block = end == "eos_seed" and block_length > 1
    return publisher_nfe + 1 - 1 - int(extra_block)


# --- decisions -----------------------------------------------------------------


@dataclass(frozen=True)
class Operations:
    """The sampler's decision operations, given to the analysis so that it
    uses the very functions the sampler uses: ``seed(last_logits [1, V],
    temperature, generator) -> [1]`` and ``reveal(block_logits [1, n, V],
    block [1, n], counts [1], temperature, threshold, generator) -> [1, n]``."""

    seed: Callable[[Tensor, float, torch.Generator | None], Tensor]
    reveal: Callable[
        [Tensor, Tensor, Tensor, float, float | None, torch.Generator | None], Tensor
    ]


def sampler_operations(mask: int) -> Operations:
    from dlmkit.functional.remasking import llada_step
    from dlmkit.samplers.nemotron_diffusion import _seed

    def reveal(
        logits: Tensor,
        block: Tensor,
        counts: Tensor,
        temperature: float,
        threshold: float | None,
        generator: torch.Generator | None,
    ) -> Tensor:
        return llada_step(
            logits,
            block,
            counts,
            torch.zeros_like(block, dtype=torch.bool),
            mask,
            temperature=temperature,
            threshold=threshold,
            generator=generator,
        )

    return Operations(seed=_seed, reveal=reveal)


def _finite(*tensors: Tensor) -> bool:
    return all(bool(torch.isfinite(t).all()) for t in tensors)


def explain_seed(
    publisher: Tensor,
    dlmkit: Tensor,
    temperature: float,
    operations: Operations,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """A seed that differs, from the last position's logits ``[V]`` of each
    side: both sides' values at the two chosen tokens, and whether giving
    the publisher's logits the measured difference at those values (then at
    the whole position) flips the operation's result to the sampler's."""
    state = None if generator is None else generator.get_state()

    def seed(logits: Tensor) -> int:
        _restore(generator, state)
        return int(operations.seed(logits[None], temperature, generator)[0])

    chosen_publisher, chosen_dlmkit = seed(publisher), seed(dlmkit)
    tokens = [chosen_publisher, chosen_dlmkit]
    record: dict[str, Any] = {
        "decision": "seed",
        "operation": "argmax"
        if temperature == 0
        else "multinomial of softmax(logits / temperature)",
        "publisher_result": chosen_publisher,
        "dlmkit_result": chosen_dlmkit,
        "tokens": tokens,
        "publisher_values": [float(publisher[t]) for t in tokens],
        "dlmkit_values": [float(dlmkit[t]) for t in tokens],
    }
    reason = None
    if not _finite(publisher[tokens], dlmkit[tokens]):
        reason = "non-finite values"
    elif temperature == 0 and (_tied(publisher) or _tied(dlmkit)):
        reason = "tie at the largest logit"
    record["undecidable"] = reason
    record.update(
        _reproduce(
            publisher,
            dlmkit,
            [("values", (Ellipsis, tokens)), ("whole", (Ellipsis,))],
            seed,
            chosen_dlmkit,
        )
    )
    _restore(generator, state)
    return record


def _tied(logits: Tensor) -> bool:
    """Whether the two largest values of the last dimension are equal
    (anywhere)."""
    top = logits.topk(2, dim=-1).values
    return bool((top[..., 0] == top[..., 1]).any())


def _reproduce(
    publisher: Tensor,
    dlmkit: Tensor,
    levels: list[tuple[str, Any]],
    decide: Callable[[Tensor], Any],
    target: Any,
) -> dict[str, Any]:
    """Give the publisher's tensor the sampler's values at each level's index
    in turn (the measured difference there) and stop at the first level
    whose decision is the sampler's."""
    for level, index in levels:
        perturbed = publisher.clone()
        perturbed[index] = dlmkit[index]
        if _equal(decide(perturbed), target):
            return {"flip_reproduced": True, "flip_level": level}
    return {"flip_reproduced": False, "flip_level": None}


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, Tensor):
        return torch.equal(a, b)
    return a == b


def explain_reveal(
    publisher: Tensor,
    dlmkit: Tensor,
    block: Tensor,
    counts: Tensor,
    temperature: float,
    threshold: float | None,
    mask: int,
    operations: Operations,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """A block call's reveals that differ, from the block's logits ``[n, V]``
    of each side and the block ``[n]`` before the call: what differs first
    (a candidate, the order of the confidences, or a comparison with the
    threshold), both sides' candidates, logits and confidences at the
    positions involved, and whether the publisher's logits with the
    measured difference (at the values of the two candidates, at the
    positions involved, then everywhere) flip the operation's result to the
    sampler's."""
    state = None if generator is None else generator.get_state()

    def reveal(logits: Tensor) -> Tensor:
        _restore(generator, state)
        return operations.reveal(
            logits[None], block[None], counts, temperature, threshold, generator
        )[0]

    result_publisher, result_dlmkit = reveal(publisher), reveal(dlmkit)
    masked = block == mask
    candidate_publisher = publisher.argmax(-1)
    candidate_dlmkit = dlmkit.argmax(-1)
    confidence_publisher = publisher.softmax(-1).gather(
        -1, candidate_publisher[:, None]
    )[:, 0]
    confidence_dlmkit = dlmkit.softmax(-1).gather(-1, candidate_dlmkit[:, None])[:, 0]
    revealed_publisher = masked & (result_publisher != mask)
    revealed_dlmkit = masked & (result_dlmkit != mask)
    candidates_differ = masked & (candidate_publisher != candidate_dlmkit)
    involved = (candidates_differ | (revealed_publisher != revealed_dlmkit)).nonzero()[
        :, 0
    ]
    if temperature == 0 and bool(candidates_differ.any()):
        decision = "candidate"
    elif threshold is not None and _same_order(
        confidence_publisher, confidence_dlmkit, masked
    ):
        decision = "threshold"
    else:
        decision = "topk_order"
    positions = involved.tolist()
    record: dict[str, Any] = {
        "decision": decision,
        "operation": "llada_step (argmax candidate, softmax confidence, topk"
        + (", confidence < threshold drops)" if threshold is not None else ")"),
        "threshold": threshold,
        "counts": counts.tolist(),
        "publisher_result": result_publisher.tolist(),
        "dlmkit_result": result_dlmkit.tolist(),
        "positions": positions,
        "publisher_candidates": candidate_publisher[involved].tolist(),
        "dlmkit_candidates": candidate_dlmkit[involved].tolist(),
        "publisher_confidences": confidence_publisher[involved].tolist(),
        "dlmkit_confidences": confidence_dlmkit[involved].tolist(),
        "publisher_logits": [
            [
                float(publisher[p, int(candidate_publisher[p])]),
                float(publisher[p, int(candidate_dlmkit[p])]),
            ]
            for p in positions
        ],
        "dlmkit_logits": [
            [
                float(dlmkit[p, int(candidate_publisher[p])]),
                float(dlmkit[p, int(candidate_dlmkit[p])]),
            ]
            for p in positions
        ],
    }
    reason = None
    if not _finite(publisher[involved], dlmkit[involved]):
        reason = "non-finite values"
    elif temperature == 0 and (_tied(publisher[involved]) or _tied(dlmkit[involved])):
        reason = "tie at the largest logit"
    elif _confidence_tie(confidence_publisher, masked, involved) or _confidence_tie(
        confidence_dlmkit, masked, involved
    ):
        reason = "tie between confidences"
    record["undecidable"] = reason
    pairs = torch.stack([candidate_publisher, candidate_dlmkit], -1)
    levels: list[tuple[str, Any]] = []
    if decision == "candidate":
        levels.append(("values", (involved[:, None], pairs[involved])))
    levels += [("positions", (involved,)), ("whole", (Ellipsis,))]
    record.update(_reproduce(publisher, dlmkit, levels, reveal, result_dlmkit))
    _restore(generator, state)
    return record


def _same_order(a: Tensor, b: Tensor, masked: Tensor) -> bool:
    """Whether the masked positions rank the same under both confidences."""
    rows = masked.nonzero()[:, 0]
    return torch.equal(
        rows[a[rows].argsort(descending=True, stable=True)],
        rows[b[rows].argsort(descending=True, stable=True)],
    )


def _confidence_tie(confidence: Tensor, masked: Tensor, involved: Tensor) -> bool:
    """Whether a position involved in a differing reveal has the same
    confidence as another masked position (the order of equal confidences
    is ``torch.topk``'s, which nothing fixes)."""
    for position in involved.tolist():
        others = masked.clone()
        others[position] = False
        if bool((confidence[others] == confidence[position]).any()):
            return True
    return False


# --- classification --------------------------------------------------------------


def classify(
    publisher_tokens: Sequence[int],
    publisher_nfe: int,
    dlmkit_tokens: Sequence[int],
    dlmkit_nfe: int,
    *,
    prompt_length: int,
    block_length: int,
    eos: int,
    mask: int,
    masked_seeds: set[int],
    first_difference: dict[str, Any] | None,
) -> dict[str, Any]:
    """The behavioural class of a run of one form.

    ``publisher_tokens`` is the routine's output (it cuts one past its first
    EOS), ``dlmkit_tokens`` the sampler's ``tokens[:, :lengths]`` of the row;
    ``first_difference`` is the first decision that differs under teacher
    forcing (``None`` when none does), as ``explain_seed`` or
    ``explain_reveal`` give it with ``"consistent"``: whether the operation on
    the publisher's logits gives the decision the routine's next call shows.
    """
    publisher_tokens = cut_at_eos(publisher_tokens, prompt_length, eos)
    end = ending(publisher_tokens, prompt_length, block_length, eos, masked_seeds)
    corrected = expected_nfe(publisher_nfe, end, block_length)
    tokens_equal = list(publisher_tokens) == list(dlmkit_tokens)
    result: dict[str, Any] = {
        "tokens_equal": tokens_equal,
        "publisher_nfe": publisher_nfe,
        "publisher_nfe_corrected": corrected,
        "dlmkit_nfe": dlmkit_nfe,
        "nfe_equal": corrected == dlmkit_nfe,
        "ending": end,
    }
    if tokens_equal:
        result["first_token_difference"] = None
    else:
        result["first_token_difference"] = next(
            (
                i
                for i, (a, b) in enumerate(
                    zip(publisher_tokens, dlmkit_tokens, strict=False)
                )
                if a != b
            ),
            min(len(publisher_tokens), len(dlmkit_tokens)),
        )
    reasons = []
    if mask_before_eos(publisher_tokens, prompt_length, eos, mask):
        reasons.append("the routine's output holds a mask before its EOS")
    if mask_before_eos(dlmkit_tokens, prompt_length, eos, mask):
        reasons.append("the sampler's output holds a mask before its EOS")
    if reasons:
        result.update(classification="out of scope", reason="; ".join(reasons))
        return result
    if tokens_equal and result["nfe_equal"]:
        result.update(classification="match", reason=None)
        return result
    if first_difference is None:
        result.update(
            classification="unexplained",
            reason="no decision differs under teacher forcing",
        )
    elif not first_difference.get("consistent", False):
        result.update(
            classification="unexplained",
            reason="the operation on the routine's logits does not give the "
            "routine's decision",
        )
    elif first_difference.get("undecidable"):
        result.update(
            classification="unexplained", reason=first_difference["undecidable"]
        )
    elif not first_difference.get("flip_reproduced"):
        result.update(
            classification="unexplained",
            reason="the measured difference does not flip the decision",
        )
    else:
        result.update(
            classification="numerically explained",
            reason=f"{first_difference['decision']} flips at call "
            f"{first_difference['call']} ({first_difference['flip_level']})",
        )
    return result


# --- running the sampler and teacher forcing ------------------------------------


def _cache_length(cache: DynamicCache | None) -> int:
    if cache is None:
        return 0
    from dlmkit.models._prefix_cache import layer_lengths

    lengths = set(layer_lengths(cache))
    if len(lengths) > 1:
        raise ValueError(f"the cache's layers hold {sorted(lengths)} positions")
    return lengths.pop() if lengths else 0


def _input_logits(logits: Tensor, start: int, end: int, cached: bool) -> Tensor:
    """The logits at a call's input positions ``start .. end - 1``."""
    return logits if cached else logits[:, start:end]


def run_sampler(
    model: Any,
    prompt: Tensor,
    max_new_tokens: int,
    setting: cases.Setting,
    cached: bool,
    eos: int = cases.EOS_TOKEN_ID,
) -> tuple[Any, list[Call], list[Tensor]]:
    """The sampler's run (with ``eos`` as the EOS and the padding) and its
    calls, with the logits at each call's input positions."""
    from dlmkit.samplers import NemotronDiffusionSampler

    class Observed(NemotronDiffusionSampler):
        """Tells the causal calls (prompt, commit) from the block calls."""

        causal = False

        def _causal_seed(self, *args: Any, **kwargs: Any) -> Tensor:
            self.causal = True
            try:
                return super()._causal_seed(*args, **kwargs)
            finally:
                self.causal = False

    sampler = Observed(
        setting.block_length,
        threshold=setting.threshold,
        temperature=setting.temperature,
        eos_token_id=eos,
        pad_token_id=eos,
        use_cache=cached,
    )
    calls: list[Call] = []
    logits: list[Tensor] = []
    original = model.predict
    prompt_length = prompt.shape[1]

    def predict(state: Any, **options: Any) -> Any:
        cache = options.get("cache")
        before = _cache_length(cache)
        prediction = original(state, **options)
        tokens = tuple(state.x[0].tolist())
        end = len(tokens)
        if not sampler.causal:
            kind, start = "block", end - setting.block_length
        elif end == prompt_length:
            kind, start = "prompt", 0
        else:
            kind, start = "commit", end - setting.block_length
        if cached and before != start:
            raise ValueError(
                f"a {kind} call starts at {start}, its cache holds {before}"
            )
        calls.append(Call(kind, tokens, start))
        logits.append(
            _input_logits(prediction.logits, start, end, cached).detach().cpu().clone()
        )
        return prediction

    generator = torch.Generator(device=prompt.device)
    generator.manual_seed(setting.seed or 0)
    model.predict = predict
    try:
        output = sampler.sample(
            model,
            prompt_ids=prompt,
            seq_len=prompt_length + max_new_tokens,
            generator=generator,
        )
    finally:
        del model.predict
    return output, calls, logits


def teacher_forced(
    model: Any,
    calls: Sequence[Call],
    prompt_length: int,
    max_new_tokens: int,
    block_length: int,
    cached: bool,
) -> list[Tensor]:
    """The sampler's predictions on the routine's states, in the routine's
    order; with the cache, on one ``DynamicCache`` that the prompt and
    causal calls fill as the routine's did."""
    from dlmkit.samplers.llada import _masked_time
    from dlmkit.samplers.nemotron_diffusion import (
        NemotronDiffusionSampler,
        _block_structure,
        _causal,
    )
    from dlmkit.types import DiffusionState

    process = model.process
    mask = process.mask_token_id
    device = next(model.parameters()).device
    length = prompt_length + max_new_tokens
    free = (torch.arange(length, device=device) >= prompt_length)[None]
    cache = DynamicCache() if cached else None
    out = []
    with torch.no_grad():
        for call in calls:
            tokens = torch.tensor([call.tokens], device=device)
            end = call.end
            if cached and _cache_length(cache) != call.start:
                raise ValueError("the replayed cache does not follow the routine's")
            canvas = torch.full((1, length), mask, device=device)
            canvas[:, :end] = tokens
            positions = torch.arange(end, device=device)[None]
            if call.kind == "block":
                state = DiffusionState(
                    x=tokens,
                    t=_masked_time(process, canvas, free),
                    attention_structure=_block_structure(call.start, end, device),
                    position_ids=positions,
                )
                keep = None
            else:
                state = DiffusionState(
                    x=tokens,
                    t=torch.zeros(1, device=device),
                    attention_structure=_causal(end, device),
                    position_ids=positions,
                )
                keep = end
            logits = NemotronDiffusionSampler._logits(model, state, cache, keep)
            out.append(_input_logits(logits, call.start, end, cached).cpu().clone())
    return out


# --- per-call statistics and decisions ------------------------------------------


def call_statistics(
    publisher: Tensor, dlmkit: Tensor, call: Call, threshold: float | None, mask: int
) -> dict[str, Any]:
    """Whole-tensor agreement of one call's logits ``[1, n, V]`` and the
    margins of its decisions (on the routine's logits)."""
    stats: dict[str, Any] = {
        "kind": call.kind,
        "start": call.start,
        "end": call.end,
        "dlmkit_sha256": sha256(dlmkit),
        "bitwise_equal": publisher.dtype == dlmkit.dtype
        and torch.equal(publisher, dlmkit),
    }
    a, b = publisher[0].double(), dlmkit[0].double()
    stats["max_abs_logit_difference"] = float((a - b).abs().max())
    candidate = publisher[0].argmax(-1, keepdim=True)
    confidence_publisher = publisher[0].softmax(-1).gather(-1, candidate)[:, 0]
    confidence_dlmkit = dlmkit[0].softmax(-1).gather(-1, candidate)[:, 0]
    stats["max_abs_confidence_difference"] = float(
        (confidence_publisher.double() - confidence_dlmkit.double()).abs().max()
    )
    if call.kind == "block":
        rows = torch.tensor(call.tokens[call.start :]) == mask
    else:
        rows = torch.zeros(publisher.shape[1], dtype=torch.bool)
        rows[-1] = True
    if bool(rows.any()):
        top = publisher[0][rows].double().topk(2, dim=-1).values
        stats["argmax_margin"] = float((top[:, 0] - top[:, 1]).min())
        if call.kind == "block":
            confidences = (
                confidence_publisher[rows].double().sort(descending=True).values
            )
            if len(confidences) > 1:
                stats["rank_margin"] = float((confidences[:-1] - confidences[1:]).min())
            if threshold is not None:
                stats["threshold_margin"] = float((confidences - threshold).abs().min())
    return stats


def decisions(
    publisher_logits: Sequence[Tensor],
    dlmkit_logits: Sequence[Tensor],
    calls: Sequence[Call],
    setting: cases.Setting,
    mask: int,
    operations: Operations,
    skip: set[int],
    device: torch.device | str = "cpu",
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Each call's decision on both sides' logits, from the same generator
    state, with the generator then left where the routine's draws leave it;
    each against the decision the routine's next call shows; and the first
    call whose decisions differ or whose operation on the routine's logits
    does not give the routine's decision (``skip``: calls whose decisions
    only reach past the run's end). The operations run on ``device``, with a
    generator there, as the routine's draws do."""
    generator = None
    if setting.temperature > 0:
        generator = torch.Generator(device=device).manual_seed(setting.seed or 0)
    records = []
    first = None
    step = 0
    counts = torch.zeros(1, setting.block_length, dtype=torch.long)
    for index, call in enumerate(calls):
        state = None if generator is None else generator.get_state()
        following = calls[index + 1] if index + 1 < len(calls) else None
        publisher = publisher_logits[index][0].to(device)
        dlmkit = dlmkit_logits[index][0].to(device)
        block = torch.tensor(call.tokens[call.start :], device=device)
        count = torch.zeros(1, dtype=torch.long, device=device)
        if call.kind == "block":
            if index == 0 or calls[index - 1].kind != "block":
                step = 0
                counts = _block_counts(block, setting.block_length, mask)
            count = (
                counts[:, step]
                if setting.threshold is None
                else (block == mask).sum()[None]
            )
            step += 1
            decide = _reveal_operation(
                operations, setting, block, count, generator, state
            )
            observed = (
                None
                if following is None
                else torch.tensor(
                    following.tokens[call.start : call.end], device=device
                )
            )
        else:
            decide = _seed_operation(operations, setting, generator, state)
            observed = (
                None
                if following is None or following.end <= call.end
                else torch.tensor(
                    following.tokens[call.end : call.end + 1], device=device
                )
            )
        result_publisher = decide(publisher)
        result_dlmkit = decide(dlmkit)
        consistent = observed is None or torch.equal(result_publisher, observed)
        differs = not torch.equal(result_publisher, result_dlmkit)
        records.append(
            {
                "call": index,
                "kind": call.kind,
                "publisher": result_publisher.tolist(),
                "dlmkit": result_dlmkit.tolist(),
                "observed": None if observed is None else observed.tolist(),
                "consistent": consistent,
                "differs": differs,
            }
        )
        if first is None and index not in skip and (differs or not consistent):
            if not differs:
                first = {
                    "call": index,
                    "decision": "seed" if call.kind != "block" else "reveal",
                    "consistent": False,
                }
            elif call.kind == "block":
                _restore(generator, state)
                first = {
                    "call": index,
                    "consistent": consistent,
                    **explain_reveal(
                        publisher,
                        dlmkit,
                        block,
                        count,
                        setting.temperature,
                        setting.threshold,
                        mask,
                        operations,
                        generator,
                    ),
                }
            else:
                _restore(generator, state)
                first = {
                    "call": index,
                    "consistent": consistent,
                    **explain_seed(
                        publisher[-1],
                        dlmkit[-1],
                        setting.temperature,
                        operations,
                        generator,
                    ),
                }
        # Leave the generator where the routine's draws leave it.
        decide(publisher)
    return records, first


def _restore(generator: torch.Generator | None, state: Tensor | None) -> None:
    if generator is not None and state is not None:
        generator.set_state(state)


def _reveal_operation(
    operations: Operations,
    setting: cases.Setting,
    block: Tensor,
    count: Tensor,
    generator: torch.Generator | None,
    state: Tensor | None,
) -> Callable[[Tensor], Tensor]:
    """A block call's reveals from its logits ``[n, V]``, drawn from the
    generator state ``state``."""

    def decide(logits: Tensor) -> Tensor:
        _restore(generator, state)
        return operations.reveal(
            logits[None],
            block[None],
            count,
            setting.temperature,
            setting.threshold,
            generator,
        )[0]

    return decide


def _seed_operation(
    operations: Operations,
    setting: cases.Setting,
    generator: torch.Generator | None,
    state: Tensor | None,
) -> Callable[[Tensor], Tensor]:
    """A causal call's seed from its logits ``[n, V]`` (the last position),
    drawn from the generator state ``state``."""

    def decide(logits: Tensor) -> Tensor:
        _restore(generator, state)
        return operations.seed(logits[-1:], setting.temperature, generator)

    return decide


def _block_counts(block: Tensor, size: int, mask: int) -> Tensor:
    """The reveals of each call of a block without a threshold, ``[1,
    size]``, from the block at its start."""
    from dlmkit.functional.remasking import transfer_counts

    return transfer_counts((block == mask).sum()[None], size)


def skipped_calls(calls: Sequence[Call], end: str, block_length: int) -> set[int]:
    """The routine's calls whose decisions reach past the run's end only: its
    last call (the causal call after the last block, whose seed no block
    reads) and, when the run ended at a seed that is EOS in blocks of more
    than one position, the block calls of that last block."""
    skip = {len(calls) - 1}
    if end == "eos_seed" and block_length > 1:
        last_start = calls[-1].start
        skip |= {
            i
            for i, call in enumerate(calls)
            if call.kind == "block" and call.start == last_start
        }
    return skip


# --- the script -----------------------------------------------------------------


def _load_tensors(path: Path) -> list[Tensor]:
    with safe_open(str(path), framework="pt") as handle:
        keys = sorted(handle.keys())
        return [handle.get_tensor(key) for key in keys]


def _check_commit(allow_unpinned: bool, fixed: bool) -> str:
    root = Path(__file__).resolve().parents[3]
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not fixed and allow_unpinned:
        return head
    pinned = cases.DLMKIT_COMMIT
    if pinned is None:
        raise SystemExit(
            "DLMKIT_COMMIT is not set: set it to the commit under comparison, "
            "commit that, then run (or --allow-unpinned for a development set)"
        )
    changed = subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", pinned, "--", "src", "uv.lock"],
        check=False,
    )
    if changed.returncode != 0:
        raise SystemExit(f"src/ or uv.lock differ from DLMKIT_COMMIT {pinned}")
    return head


def compare_run(
    model: Any,
    name: str,
    setting: cases.Setting,
    max_new_tokens: int,
    record: dict[str, Any],
    tensors: list[Tensor],
    forms: Sequence[str],
    strict_applies: bool,
    *,
    eos: int = cases.EOS_TOKEN_ID,
) -> dict[str, Any]:
    """The comparison of one recorded run (see the module), for each form."""
    prompt_length = len(record["input_ids"])
    mask = model.process.mask_token_id
    pub_calls = publisher_calls(record)
    if len(pub_calls) != len(tensors):
        raise ValueError(f"{name}: {len(pub_calls)} calls, {len(tensors)} tensors")
    masked_seeds = masked_seed_blocks(
        pub_calls, prompt_length, setting.block_length, mask
    )
    publisher_tokens = cut_at_eos(record["output_ids"], prompt_length, eos)
    end = ending(
        publisher_tokens, prompt_length, setting.block_length, eos, masked_seeds
    )
    device = next(model.parameters()).device
    prompt = torch.tensor([record["input_ids"]], device=device)
    operations = sampler_operations(mask)
    result: dict[str, Any] = {"name": name, "ending": end, "forms": {}}
    for form in forms:
        cached = form == "cached"
        output, calls, logits = run_sampler(
            model, prompt, max_new_tokens, setting, cached, eos
        )
        assert output.lengths is not None
        length = int(output.lengths[0])
        dlmkit_tokens = output.tokens[0, :length].tolist()
        forced = teacher_forced(
            model,
            pub_calls,
            prompt_length,
            max_new_tokens,
            setting.block_length,
            cached,
        )
        statistics = [
            call_statistics(
                tensors[i], forced[i], pub_calls[i], setting.threshold, mask
            )
            for i in range(len(pub_calls))
        ]
        skip = skipped_calls(pub_calls, end, setting.block_length)
        records, first = decisions(
            tensors, forced, pub_calls, setting, mask, operations, skip, device
        )
        behaviour = classify(
            record["output_ids"],
            record["nfe"],
            dlmkit_tokens,
            int(output.nfe),
            prompt_length=prompt_length,
            block_length=setting.block_length,
            eos=eos,
            mask=mask,
            masked_seeds=masked_seeds,
            first_difference=first,
        )
        pairing = pair_calls(
            calls,
            pub_calls,
            eos_seed_extra_block=end == "eos_seed" and setting.block_length > 1,
        )
        paired_equal = [
            bool(
                tensors[j].dtype == logits[i].dtype
                and torch.equal(tensors[j], logits[i])
            )
            for i, j in pairing.pairs
        ]
        form_result: dict[str, Any] = {
            "dlmkit_tokens": dlmkit_tokens,
            "dlmkit_nfe": int(output.nfe),
            "dlmkit_num_masked": int(cast(Tensor, output.num_masked)[0]),
            "dlmkit_calls": [call.kind for call in calls],
            "behaviour": behaviour,
            "first_difference": first,
            "teacher_forced": {
                "calls": len(statistics),
                "bitwise_equal": sum(s["bitwise_equal"] for s in statistics),
                "max_abs_logit_difference": max(
                    s["max_abs_logit_difference"] for s in statistics
                ),
                "max_abs_confidence_difference": max(
                    s["max_abs_confidence_difference"] for s in statistics
                ),
                "per_call": statistics,
            },
            "decisions": records,
            "pairing": {
                "pairs": len(pairing.pairs),
                "diverged_at": pairing.diverged_at,
                "publisher_only": pairing.publisher_only,
                "publisher_only_expected": pairing.publisher_only_expected,
                "bitwise_equal": sum(paired_equal),
            },
        }
        if cached:
            form_result["strict"] = {
                "applies": strict_applies,
                "passed": bool(pairing.pairs)
                and all(paired_equal)
                and pairing.diverged_at is None
                and pairing.publisher_only_expected,
            }
        result["forms"][form] = form_result
        print(
            name,
            form,
            behaviour["classification"],
            "tokens",
            behaviour["tokens_equal"],
            "nfe",
            behaviour["nfe_equal"],
            "paired",
            len(pairing.pairs),
            "bitwise",
            sum(paired_equal),
            flush=True,
        )
    return result


def main() -> None:
    from dlmkit.models import DiffusionLanguageModel
    from dlmkit.models._published import known_checkpoint

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("set", choices=[*cases.SETS, *cases.DEVELOPMENT_SETS])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tensors", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--forms", default="cached,uncached")
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args()
    case_set = cases.case_set(args.set)
    fixed = cases.is_fixed(args.set)
    commit = _check_commit(args.allow_unpinned, fixed)
    record = json.loads(
        (args.record / f"{cases.NAME}.generation.{args.set}.json").read_text()
    )
    if record["revision"] != cases.REVISION or record["set"] != args.set:
        raise SystemExit("the record is not of this set and revision")
    if [run["name"] for run in record["runs"]] != [run.name for run in case_set.runs]:
        raise SystemExit("the record's runs are not the set's")

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[case_set.dtype]
    if case_set.threads is not None:
        torch.set_num_threads(case_set.threads)
    _, checkpoint = known_checkpoint(cases.NAME)
    model = DiffusionLanguageModel.from_pretrained(
        args.weights, preset=checkpoint.preset, dtype=dtype
    )
    model = model.to(case_set.device).eval()
    if model.process.mask_token_id != cases.MASK_TOKEN_ID:
        raise SystemExit(f"mask token {model.process.mask_token_id}")
    attention = model.network.config._attn_implementation
    if attention != cases.ATTENTION_IMPLEMENTATION:
        raise SystemExit(f"attention implementation {attention}")
    forms = args.forms.split(",")
    strict_applies = (
        args.set == "cpu" and case_set.dtype == "float32" and case_set.threads == 1
    )
    results = []
    with torch.no_grad():
        for run, run_record in zip(case_set.runs, record["runs"], strict=True):
            tensors = _load_tensors(args.tensors / args.set / run_record["tensors"])
            results.append(
                compare_run(
                    model,
                    run.name,
                    cases.setting_of(run),
                    run.max_new_tokens,
                    run_record,
                    tensors,
                    forms,
                    strict_applies,
                )
            )

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from generate_references import environment

    out = {
        "model": cases.NAME,
        "revision": cases.REVISION,
        "set": args.set,
        "fixed": fixed,
        "dlmkit_commit": commit,
        "pinned_commit": cases.DLMKIT_COMMIT,
        "device": case_set.device,
        "dtype": case_set.dtype,
        "attention_implementation": attention,
        "training": model.training,
        "environment": environment(case_set.device),
        "publisher_environment": record["environment"],
        "strict_criterion": cases.CPU_STRICT_CRITERION if strict_applies else None,
        "runs": results,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{cases.NAME}.generation-comparison.{args.set}.json"
    text = json.dumps(out, indent=1)
    text = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: re.sub(r"\s+", "", m.group()), text)
    path.write_text(text + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
