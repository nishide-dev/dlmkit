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
        --parts outputs/nemotron-generation/parts \\
        --output tests/models/ports/references [--runs <name>,<name>]

As for the recording, a set's runs may be split over several processes with
``--runs``; each finished run is published as a part under ``--parts`` and
never replaced, every existing part is checked against the current set and
against the routine's record it was computed from (a digest of the record
and of the run's entry) before a process started again skips its run, and
``--assemble`` writes the set's one comparison from the checked parts of all
its runs. Comparing a run again after deleting its part is not prevented by
the tooling and is ruled out by procedure.

For each run of the set and each form of the sampler (``cached``:
``use_cache=True``; ``uncached``), it computes:

- the run itself: the sampler on the run's prompt with the run's setting,
  EOS 11 and a generator seeded with the run's seed, each model call
  recorded (kind, tokens up to the end of the call, the cache's length
  before it, logits at the call's input positions);
- tokens and ``nfe``, each reported literally: the routine's output (cut
  one past its first EOS) against the sampler's ``tokens[:, :lengths]``, and
  both counts as they are. Where the two counts' known correspondence holds
  (the same decisions, no mask before an EOS), also the sampler's expected
  count: the routine's, corrected for their known differences (the sampler
  counts its call on the prompt; the routine makes and counts a causal call
  after the last block it runs; when a seed is EOS and blocks hold more than
  one position, the routine still calls that block once and the sampler
  does not); elsewhere the correspondence is marked unavailable, with the
  reason;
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
- a behavioural class of the two actual runs (``classify``): ``match``
  (the same tokens and the expected count, whatever teacher forcing shows;
  a decision that differs under teacher forcing is reported apart as an
  anomaly), ``numerically explained``
  (see ``classify``: at temperature 0 only, the first differing decision is
  the one at which the sampler's own run parted, the operation reproduces
  both sides' actual decisions, its inputs are finite and untied, and the
  measured difference at the decision's values or positions alone flips it;
  a flip reproduced only by the whole tensor is a diagnostic and does not
  explain), ``unexplained`` (any other difference; at a positive temperature
  no explanation is attempted), or ``out of scope`` (a mask left before an
  EOS, where the correspondence of the two routines does not hold);
- the strict criterion, for the cached form (``strict``): the sampler's calls
  paired with the routine's by kind, tokens and cache length, every paired
  logits tensor equal bit for bit (``bit_equal``: the same shape, dtype and
  bit pattern; so +0.0 and -0.0 differ). Whether it applies is the set's
  (``strict_applies``: the CPU sets, in float32 with one thread); it is
  reported apart from the class. Each paired call keeps the SHA-256, dtype
  and shape of the sampler's own logits and whether each side's are finite
  (``paired_evidence``), and each form each side's ``nfe`` against its
  observed calls (``counters``) and the sampler's calls as the routine's
  record gives the routine's (``dlmkit_call_inputs``).
- the GPU criterion, for a set that carries it (``judge_set``, written
  when the set's comparison is assembled): a judgement of every differing
  decision of every primary run and form, on top of the classes (which it
  does not change), and the set's verdict.
- the second GPU confirmation criterion, for a set that carries it
  (``judge_cached_bitwise``, written when the set's comparison is
  assembled, from the comparison and the routine's record): ``pass``,
  ``fail`` or ``inconclusive``, with what it reports beside the verdict;
  for such a set, the determinism probe (``dlmkit_determinism``) and the
  attention kernels of the first call of each route
  (``dlmkit_kernels``, from a separate replay) are recorded too.

Before loading the model, the script refuses to go on unless: the Python,
torch and transformers versions are those pinned for this side
(``DLMKIT_ENVIRONMENT``); the weights' safetensors files have the pinned
SHA-256; the routine's record is of the set as the cases define it (its
inputs and settings); each logits tensor has the dtype, shape and SHA-256
that the record gives for its call; and the tensors' directory is outside
the repository or ignored by git. For a fixed set, also: the cases and the
tooling are committed and unchanged since the set's pinned commit
(``nemotron_generation_cases.pinned_commit``; the pins and, for sets other
than ``gpu-confirmation``, the GPU criterion may differ), the library
(``src/``) and the lock file are those of that commit, the record and any
earlier comparison of the set carry the digest of the set's current
definition (and the record the set's pin), and, for ``gpu-confirmation``, the
exploratory set's records exist and ``GPU_CONFIRMATION_CRITERION`` is set,
and, for ``gpu-confirmation-2``, ``GPU_CONFIRMATION_2_CRITERION`` is set and
the pin has the port's change (``GPU_CONFIRMATION_2_AFTER``) among its
ancestors. A development set runs on any commit. The output is one JSON file per set.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
import transformers
from safetensors import safe_open
from torch import Tensor
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemotron_generation_cases as cases
import nemotron_generation_guard as guard

KINDS = ("prompt", "block", "commit")


def sha256(tensor: Tensor) -> str:
    """SHA-256 of the tensor's bytes (contiguous, on the CPU, in its dtype),
    as the recording computes it."""
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


# The integer type of each element width, to compare bit patterns.
_BIT_TYPES = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def bit_equal(a: Tensor, b: Tensor) -> bool:
    """Whether two tensors have the same shape, dtype and bit pattern: the
    elements, read as integers of their width, are all equal. Not numerical
    equality: ``+0.0`` and ``-0.0`` differ, and two NaN are equal only with
    the same bits."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    bits = _BIT_TYPES[a.element_size()]
    return torch.equal(
        a.detach().contiguous().view(bits), b.detach().contiguous().view(bits)
    )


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


NON_FINITE = (
    "non-finite values among the operation's inputs or results (any non-finite "
    "value, -inf included, is treated as undecidable)"
)
# The levels at which a reproduced flip explains a difference: the measured
# difference at the decision's values only, or at the positions involved
# only. A flip reproduced only by the whole tensor is recorded as a
# diagnostic and explains nothing.
EXPLAINING_LEVELS = ("values", "positions")


def explain_seed(
    publisher: Tensor, dlmkit: Tensor, operations: Operations
) -> dict[str, Any]:
    """A seed that differs at temperature 0, from the last position's logits
    ``[V]`` of each side: both sides' values at the two chosen tokens, the
    measured difference and the margins there, and whether giving the
    publisher's logits the measured difference at those two values (then,
    as a diagnostic only, everywhere) flips the operation's result to the
    sampler's."""

    def seed(logits: Tensor) -> int:
        return int(operations.seed(logits[None], 0.0, None)[0])

    chosen_publisher, chosen_dlmkit = seed(publisher), seed(dlmkit)
    tokens = [chosen_publisher, chosen_dlmkit]
    publisher_values = [float(publisher[t]) for t in tokens]
    dlmkit_values = [float(dlmkit[t]) for t in tokens]
    record: dict[str, Any] = {
        "decision": "seed",
        "operation": "argmax",
        "publisher_result": chosen_publisher,
        "dlmkit_result": chosen_dlmkit,
        "tokens": tokens,
        "publisher_values": publisher_values,
        "dlmkit_values": dlmkit_values,
        "measured_difference": [
            d - p for p, d in zip(publisher_values, dlmkit_values, strict=True)
        ],
        "max_abs_difference": float((dlmkit.double() - publisher.double()).abs().max()),
        "margins": {
            "publisher": publisher_values[0] - publisher_values[1],
            "dlmkit": dlmkit_values[1] - dlmkit_values[0],
        },
    }
    reason = None
    if not _finite(publisher, dlmkit):
        reason = NON_FINITE
    elif _tied(publisher) or _tied(dlmkit):
        reason = "tie at the largest logit"
    record["undecidable"] = reason
    # For the GPU criterion: whether, on each side, the logits of the two
    # tokens chosen are within one spacing (a third token does not count);
    # the judgement also reads the values for the bound on the other side.
    record["tie"] = {
        "publisher": near(*publisher_values, publisher.dtype),
        "dlmkit": near(*dlmkit_values, dlmkit.dtype),
    }
    record.update(
        _reproduce(
            publisher,
            dlmkit,
            [("values", (Ellipsis, tokens)), ("whole", (Ellipsis,))],
            seed,
            chosen_dlmkit,
        )
    )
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
    whose decision is the sampler's. ``flip_reproduced`` holds only for the
    explaining levels; ``flip_level`` names the level found, ``"whole"``
    included, as a diagnostic."""
    for level, index in levels:
        perturbed = publisher.clone()
        perturbed[index] = dlmkit[index]
        if _equal(decide(perturbed), target):
            return {
                "flip_reproduced": level in EXPLAINING_LEVELS,
                "flip_level": level,
            }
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
    threshold: float | None,
    mask: int,
    operations: Operations,
) -> dict[str, Any]:
    """A block call's reveals that differ at temperature 0, from the block's
    logits ``[n, V]`` of each side and the block ``[n]`` before the call:
    what differs (a candidate, the order of the confidences, or a comparison
    with the threshold), both sides' candidates, logits and confidences at
    the positions involved, the measured difference and the margins there,
    and whether the publisher's logits with the measured difference (at the
    values of the two candidates, then at the positions involved, then, as a
    diagnostic only, everywhere) flip the operation's result to the
    sampler's."""

    def reveal(logits: Tensor) -> Tensor:
        return operations.reveal(
            logits[None], block[None], counts, 0.0, threshold, None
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
    if bool(candidates_differ.any()):
        decision = "candidate"
    elif threshold is not None and _same_order(
        confidence_publisher, confidence_dlmkit, masked
    ):
        decision = "threshold"
    else:
        decision = "topk_order"
    positions = involved.tolist()
    top_publisher = publisher[involved].double().topk(2, dim=-1).values
    top_dlmkit = dlmkit[involved].double().topk(2, dim=-1).values
    margins: dict[str, Any] = {
        "publisher_argmax": (top_publisher[:, 0] - top_publisher[:, 1]).tolist(),
        "dlmkit_argmax": (top_dlmkit[:, 0] - top_dlmkit[:, 1]).tolist(),
    }
    if threshold is not None:
        # The comparison that decides is made in the confidences' dtype.
        in_dtype = threshold_in_dtype(threshold, confidence_publisher.dtype)
        margins["publisher_threshold"] = (
            confidence_publisher[involved].double() - in_dtype
        ).tolist()
        margins["dlmkit_threshold"] = (
            confidence_dlmkit[involved].double() - in_dtype
        ).tolist()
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
        "measured_difference": {
            "max_abs_per_position": (
                (dlmkit[involved].double() - publisher[involved].double())
                .abs()
                .amax(-1)
                .tolist()
            ),
            "confidence": (
                confidence_dlmkit[involved].double()
                - confidence_publisher[involved].double()
            ).tolist(),
        },
        "max_abs_difference": float((dlmkit.double() - publisher.double()).abs().max()),
        "margins": margins,
    }
    reason = None
    inputs_finite = _finite(
        publisher, dlmkit, confidence_publisher, confidence_dlmkit
    ) and (threshold is None or math.isfinite(threshold))
    if not inputs_finite:
        reason = NON_FINITE
    elif _tied(publisher[involved]) or _tied(dlmkit[involved]):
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
    # The above is what the behavioural classes use, as designed. The GPU
    # criterion judges the decision on what differs in its outputs instead.
    record["criterion"] = _output_respects(
        publisher,
        dlmkit,
        masked,
        mask,
        (result_publisher, result_dlmkit),
        (confidence_publisher, confidence_dlmkit),
        pairs,
        threshold,
        reveal,
    )
    return record


def _output_respects(
    publisher: Tensor,
    dlmkit: Tensor,
    masked: Tensor,
    mask: int,
    results: tuple[Tensor, Tensor],
    confidences: tuple[Tensor, Tensor],
    pairs: Tensor,
    threshold: float | None,
    reveal: Callable[[Tensor], Tensor],
) -> dict[str, Any]:
    """For the GPU criterion, a reveal decision judged on its differing
    outputs only: the positions whose revealed output differs (``positions``)
    and, for each respect in which they differ, its kind and whether each
    side ties there. A position revealed on both sides with different tokens
    is a ``candidate`` respect (tie: the two largest logits equal there); a
    position revealed on one side only is an order respect, ``threshold``
    when a threshold is set and both sides rank the masked positions alike
    (tie: a confidence there within one spacing of the threshold in the
    confidences' dtype), ``topk_order`` otherwise (tie: two of those
    positions with equal confidence). The flip is the publisher's logits
    given the measured difference at those positions only (at the two
    candidates' values first when only candidates differ)."""
    result_publisher, result_dlmkit = results
    confidence_publisher, confidence_dlmkit = confidences
    differ = masked & (result_publisher != result_dlmkit)
    unrevealed_publisher = result_publisher == mask
    unrevealed_dlmkit = result_dlmkit == mask
    both = differ & ~unrevealed_publisher & ~unrevealed_dlmkit
    one = differ & (unrevealed_publisher ^ unrevealed_dlmkit)
    positions = differ.nonzero()[:, 0]
    respects: list[dict[str, Any]] = []
    # One candidate respect per position: the two candidates' logits there,
    # on either side.
    for p in both.nonzero()[:, 0].tolist():
        a, b = int(pairs[p, 0]), int(pairs[p, 1])
        respects.append(
            {
                "kind": "candidate",
                "positions": [p],
                "tie": {
                    "publisher": near(
                        float(publisher[p, a]), float(publisher[p, b]), publisher.dtype
                    ),
                    "dlmkit": near(
                        float(dlmkit[p, a]), float(dlmkit[p, b]), dlmkit.dtype
                    ),
                },
            }
        )
    record: dict[str, Any] = {"positions": positions.tolist(), "respects": respects}
    if bool(one.any()):
        if threshold is not None and _same_order(
            confidence_publisher, confidence_dlmkit, masked
        ):
            # One threshold respect per position revealed on one side only.
            bound = threshold_in_dtype(threshold, confidence_publisher.dtype)
            step = spacing(bound, confidence_publisher.dtype)
            record.update(threshold_in_dtype=bound, spacing=step)
            for p in one.nonzero()[:, 0].tolist():
                respects.append(
                    {
                        "kind": "threshold",
                        "positions": [p],
                        "tie": {
                            side: bool(abs(float(values[p]) - bound) <= step)
                            for side, values in (
                                ("publisher", confidence_publisher),
                                ("dlmkit", confidence_dlmkit),
                            )
                        },
                    }
                )
        else:
            # One order respect: the positions revealed by the routine only
            # against those revealed by the sampler only, a tie only across
            # that boundary.
            only_publisher = (one & unrevealed_dlmkit).nonzero()[:, 0].tolist()
            only_dlmkit = (one & unrevealed_publisher).nonzero()[:, 0].tolist()
            matched = _boundary_matching(
                only_publisher,
                only_dlmkit,
                (confidence_publisher.tolist(), confidence_dlmkit.tolist()),
                confidence_publisher.dtype,
            )
            respects.append(
                {
                    "kind": "topk_order",
                    "positions": sorted(only_publisher + only_dlmkit),
                    "routine_only": only_publisher,
                    "sampler_only": only_dlmkit,
                    "matching": matched,
                    "tie": {"across": matched is not None},
                }
            )
    # What the judgement needs to rederive the kinds and ties: every masked
    # position and each side's confidence there (their ranking decides
    # between a threshold and a top-k order respect).
    record["masked"] = masked.nonzero()[:, 0].tolist()
    record["confidences"] = {
        "publisher": confidence_publisher[masked].tolist(),
        "dlmkit": confidence_dlmkit[masked].tolist(),
    }
    record["non_finite"] = not _finite(
        publisher, dlmkit, confidence_publisher, confidence_dlmkit
    )
    levels: list[tuple[str, Any]] = []
    if bool(both.any()) and not bool(one.any()):
        levels.append(("values", (positions[:, None], pairs[positions])))
    levels += [("positions", (positions,)), ("whole", (Ellipsis,))]
    record.update(_reproduce(publisher, dlmkit, levels, reveal, result_dlmkit))
    return record


def _boundary_matching(
    left: Sequence[int],
    right: Sequence[int],
    confidences: tuple[Any, Any],
    dtype: torch.dtype,
    bounded: bool = False,
) -> list[list[int]] | None:
    """A one-to-one matching of the positions revealed by the routine only
    (``left``) with those revealed by the sampler only (``right``) in which
    each pair's confidences are within one spacing of each other on at
    least one side (``near``), or, with ``bounded``, within one spacing on
    one side and within ``OTHER`` on the other (``within_bounds``), or
    ``None`` if there is none (always ``None`` for groups of unequal
    size)."""
    if len(left) != len(right) or not left:
        return None

    def tied(p: int, q: int) -> bool:
        if bounded:
            return within_bounds(
                [margin(side[p], side[q], dtype) for side in confidences]
            )
        return any(near(side[p], side[q], dtype) for side in confidences)

    partner: dict[int, int] = {}

    def augment(p: int, seen: set[int]) -> bool:
        for q in right:
            if q in seen or not tied(p, q):
                continue
            seen.add(q)
            if q not in partner or augment(partner[q], seen):
                partner[q] = p
                return True
        return False

    for p in left:
        if not augment(p, set()):
            return None
    return sorted([p, q] for q, p in partner.items())


def threshold_in_dtype(threshold: float, dtype: torch.dtype) -> float:
    """The threshold as the comparison that decides sees it: converted to
    the confidences' dtype."""
    return float(torch.tensor(threshold, dtype=dtype))


def spacing(value: float, dtype: torch.dtype) -> float:
    """The spacing of ``dtype``'s representable numbers at ``value``: the gap
    from ``|value|`` to the next representable number above it (below the
    smallest normal number, and at zero, the smallest subnormal one)."""
    info = torch.finfo(dtype)
    if abs(value) < info.tiny:
        return info.tiny * info.eps
    return math.ldexp(info.eps, math.frexp(abs(value))[1] - 1)


def near(a: float, b: float, dtype: torch.dtype) -> bool:
    """Whether two values of ``dtype`` are within one spacing of each other
    (inclusive), the spacing taken at the larger of their magnitudes; equal
    values are (the exact tie)."""
    return a == b or abs(a - b) <= spacing(max(abs(a), abs(b)), dtype)


# The GPU criterion's bounds on a respect, in spacings: within ``NEAR`` on
# at least one side and within ``OTHER`` on the other.
NEAR = 1
OTHER = 4


def margin(a: float, b: float, dtype: torch.dtype) -> float:
    """How far apart two values of ``dtype`` are, in spacings of ``dtype``
    at the larger of their magnitudes (0 for equal values). For values of
    ``dtype`` the quotient is exact: the difference of two such values and
    a power of two."""
    if a == b:
        return 0.0
    return abs(a - b) / spacing(max(abs(a), abs(b)), dtype)


def within_bounds(margins: Sequence[float]) -> bool:
    """Whether a respect's two sides' margins (in spacings) are within the
    bounds: one within ``NEAR`` and the other within ``OTHER``."""
    return min(margins) <= NEAR and max(margins) <= OTHER


def _duplicated(values: Sequence[float]) -> bool:
    """Whether two of ``values`` are exactly equal."""
    return len(set(values)) < len(values)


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
    divergence_call: int | None,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """The behavioural class of a run of one form.

    ``publisher_tokens`` is the routine's output (it cuts one past its first
    EOS), ``dlmkit_tokens`` the sampler's ``tokens[:, :lengths]`` of the row.
    ``first_difference`` is the first call (in the routine's order, the
    calls past the run's end excluded) whose decision differs under teacher
    forcing or whose operation on the routine's logits does not give the
    routine's decision (``None`` when there is none), as ``decisions`` gives
    it. ``divergence_call`` is the call whose decision the sampler's own run
    took differently: the last call before its calls stop pairing with the
    routine's, or its last call when it stopped where the routine went on
    (``None`` when the calls pair to the end as designed, and
    ``PARTED_AT_FIRST_CALL`` when the first calls already differ).

    The class is about the two actual runs only. Both counts are always
    reported. The count the sampler is expected to have (the routine's,
    corrected for the known differences of the two counts) is given only
    where that correspondence holds: the sampler's run followed the
    routine's calls throughout (``divergence_call`` is ``None``), the tokens
    are the same, and no mask is left before an EOS. Same tokens and the
    expected count are a match, whatever teacher forcing shows; a decision
    that differs under teacher forcing in a matching run is reported as
    ``teacher_forced_anomaly``.

    A difference is numerically explained only when all of these hold at the
    first differing decision: it is the decision at which the sampler's run
    parted (``divergence_call``); the operation on the routine's logits gives
    the routine's decision and on the sampler's teacher-forced logits the
    decision of the sampler's own run; its inputs are finite and untied; and
    the measured difference at the decision's values or positions alone
    flips it (the whole tensor does not count). Otherwise it is unexplained;
    at a positive temperature no explanation is attempted.
    """
    publisher_tokens = cut_at_eos(publisher_tokens, prompt_length, eos)
    end = ending(publisher_tokens, prompt_length, block_length, eos, masked_seeds)
    tokens_equal = list(publisher_tokens) == list(dlmkit_tokens)
    result: dict[str, Any] = {
        "tokens_equal": tokens_equal,
        "publisher_nfe": publisher_nfe,
        "dlmkit_nfe": dlmkit_nfe,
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
        result["nfe_correspondence"] = {
            "available": False,
            "reason": "a mask before an EOS",
        }
        result.update(classification="out of scope", reason="; ".join(reasons))
        return result
    if divergence_call is not None:
        result["nfe_correspondence"] = {
            "available": False,
            "reason": "the sampler's run parted from the routine's calls",
        }
    elif not tokens_equal:
        result["nfe_correspondence"] = {
            "available": False,
            "reason": "the tokens differ",
        }
    else:
        expected = expected_nfe(publisher_nfe, end, block_length)
        result["nfe_correspondence"] = {
            "available": True,
            "expected": expected,
            "equal": expected == dlmkit_nfe,
        }
    correspondence = result["nfe_correspondence"]
    if correspondence["available"] and correspondence["equal"]:
        anomaly = None
        if first_difference is not None:
            anomaly = {
                "call": first_difference["call"],
                "note": "a decision differs under teacher forcing although "
                "the two runs match",
            }
        result.update(
            classification="match", reason=None, teacher_forced_anomaly=anomaly
        )
        return result
    result.update(
        classification="unexplained",
        reason=_unexplained(first_difference, divergence_call, temperature),
    )
    if result["reason"] is None:
        assert first_difference is not None
        result.update(
            classification="numerically explained",
            reason=f"{first_difference['decision']} flips at call "
            f"{first_difference['call']} ({first_difference['flip_level']})",
        )
    return result


def _unexplained(
    first: dict[str, Any] | None, divergence_call: int | None, temperature: float
) -> str | None:
    """Why a difference is not numerically explained (``None`` if it is)."""
    if temperature > 0:
        return "no explanation attempted at positive temperature"
    if first is None:
        return "no decision differs under teacher forcing"
    if divergence_call is None or first["call"] != divergence_call:
        return (
            "the first differing decision is not the one at which the sampler's "
            "run parted from the routine's"
        )
    if not first.get("consistent", False):
        return (
            "the operation on the routine's logits does not give the routine's decision"
        )
    if not first.get("dlmkit_consistent", False):
        return (
            "the operation on the sampler's teacher-forced logits does not give "
            "the decision of the sampler's run"
        )
    if first.get("undecidable"):
        return first["undecidable"]
    if not first.get("flip_reproduced"):
        level = first.get("flip_level")
        if level == "whole":
            return "the flip is reproduced only by the whole tensor's difference"
        return "the measured difference does not flip the decision"
    return None


# --- the GPU criterion -------------------------------------------------------------
#
# A judgement on top of the classes above (which it does not change), for the
# sets that carry the GPU criterion (``CaseSet.gpu_criterion``). The rule is
# ``GPU_CONFIRMATION_CRITERION``; these functions apply it to a comparison
# record, step by step as that text states it. Everything they read is read
# through the guarded accessors below: a record malformed in shape (a key
# missing or of the wrong type, a list of the wrong length, an unknown string)
# makes the part that reads it unevaluable, naming what is wrong, and the
# rest is still judged.

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
UNEVALUABLE = "unevaluable"
FORMS_REPORTED = ("cached", "uncached")
CLASSES = ("match", "numerically explained", "unexplained", "out of scope")
ENDINGS = ("eos_reveal", "eos_seed", "no_eos")
CALL_KINDS = ("prompt", "block", "commit")
DECISIONS = ("seed", "candidate", "threshold", "topk_order")
RESPECT_KINDS = DECISIONS
FLIP_LEVELS = (*EXPLAINING_LEVELS, "whole", None)
UNDECIDABLE = (None, NON_FINITE, "tie at the largest logit", "tie between confidences")
NONE = type(None)
_MASK_REASONS = (
    "the routine's output holds a mask before its EOS",
    "the sampler's output holds a mask before its EOS",
)
OUT_OF_SCOPE = (*_MASK_REASONS, "; ".join(_MASK_REASONS))


class Malformed(Exception):
    """A record malformed in shape where the judgement reads it."""


def _is(value: Any, types: tuple[type, ...]) -> bool:
    if isinstance(value, bool) and bool not in types:
        return False
    return isinstance(value, types)


def _field(container: Any, key: str, types: tuple[type, ...], where: str) -> Any:
    """``container[key]``, required to be of one of ``types``."""
    if not isinstance(container, Mapping):
        raise Malformed(f"{where} is {type(container).__name__}, not a mapping")
    if key not in container:
        raise Malformed(f"{where} lacks {key!r}")
    value = container[key]
    if not _is(value, types):
        expected = "/".join(t.__name__ for t in types)
        raise Malformed(f"{where}.{key} is {type(value).__name__}, not {expected}")
    return value


def _choice(container: Any, key: str, allowed: Sequence[Any], where: str) -> Any:
    """``container[key]``, required to be one of ``allowed``."""
    if not isinstance(container, Mapping) or key not in container:
        raise Malformed(f"{where} lacks {key!r}")
    value = container[key]
    if not any(value == a and type(value) is type(a) for a in allowed):
        raise Malformed(f"{where}.{key} is {value!r}, not one of {list(allowed)}")
    return value


def _list(container: Any, key: str, item: tuple[type, ...] | None, where: str) -> list:
    """``container[key]``, a list whose items are of ``item`` (any if
    ``None``)."""
    value = _field(container, key, (list,), where)
    if item is not None:
        for index, element in enumerate(value):
            if not _is(element, item):
                raise Malformed(f"{where}.{key}[{index}] is {type(element).__name__}")
    return value


def recorded_divergence(form: Mapping[str, Any]) -> int | None:
    """``divergence_call`` from a form's recorded pairing."""
    pairing = _field(form, "pairing", (Mapping,), "form")
    diverged = _field(pairing, "diverged_at", (int, NONE), "pairing")
    expected = _field(pairing, "publisher_only_expected", (bool,), "pairing")
    if diverged is not None:
        return max(diverged - 1, PARTED_AT_FIRST_CALL)
    if not expected:
        calls = _list(form, "dlmkit_calls", (str,), "form")
        return max(len(calls) - 1, PARTED_AT_FIRST_CALL)
    return None


SIDES = ("publisher", "dlmkit")


def _ties(container: Any, kind: str, where: str) -> dict[str, bool]:
    """A respect's ties: one per side, or, for a top-k order, the one
    across the selection boundary."""
    tie = _field(container, "tie", (Mapping,), where)
    keys = ("across",) if kind == "topk_order" else SIDES
    if set(tie) != set(keys) or not all(_is(v, (bool,)) for v in tie.values()):
        raise Malformed(f"{where}.tie is not one boolean for each of {list(keys)}")
    return dict(tie)


def _ranking(positions: Sequence[int], values: Sequence[float]) -> list[int]:
    """The positions by descending value, equal values in position order
    (as a stable descending sort ranks them)."""
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    return [positions[i] for i in order]


def _derived_respects(
    explanation: Mapping[str, Any], threshold: float | None, dtype: torch.dtype
) -> list[dict[str, Any]]:
    """A reveal's respects, derived by the judgement from the recorded
    values, not read from the record: the positions whose recorded output
    differs; for each one revealed on both sides, a candidate respect whose
    tie compares, on each side, the recorded logits of the two tokens the
    sides revealed there; for those revealed on one side only, threshold
    respects (when the fixed setting has a threshold and the recorded
    confidences of the masked positions rank them alike on both sides),
    each tied when a side's recorded confidence there is within one
    spacing of the dtype of the setting's threshold in that dtype, or else
    one top-k order respect, tied when the routine-only and sampler-only
    positions match one to one in pairs of equal recorded confidence on a
    side."""
    mask = cases.MASK_TOKEN_ID
    publisher = _list(explanation, "publisher_result", (int,), "explanation")
    dlmkit = _list(explanation, "dlmkit_result", (int,), "explanation")
    if len(publisher) != len(dlmkit):
        raise Malformed("explanation's results differ in length")
    differ = [
        i for i, (a, b) in enumerate(zip(publisher, dlmkit, strict=True)) if a != b
    ]
    if not differ:
        raise Malformed("the decision's recorded outputs do not differ")
    involved = _list(explanation, "positions", (int,), "explanation")
    at = {p: i for i, p in enumerate(involved)}
    values: dict[str, dict[str, list]] = {}
    for side in SIDES:
        values[side] = {
            "candidates": _list(
                explanation, f"{side}_candidates", (int,), "explanation"
            ),
            "logits": _list(explanation, f"{side}_logits", (list,), "explanation"),
        }
        for name, found in values[side].items():
            if len(found) != len(involved):
                raise Malformed(f"explanation's {side} {name} are not one per position")
    respects: list[dict[str, Any]] = []
    one = []
    for p in differ:
        if publisher[p] == mask or dlmkit[p] == mask:
            one.append(p)
            continue
        if p not in at:
            raise Malformed(f"no values are recorded at differing position {p}")
        i = at[p]
        tie = {}
        margins = {}
        for side in SIDES:
            if (
                values[side]["candidates"][i]
                != (publisher if side == "publisher" else dlmkit)[p]
            ):
                raise Malformed(
                    f"the recorded {side} candidate at {p} is not its output"
                )
            pair = values[side]["logits"][i]
            if len(pair) != 2 or not all(_is(v, (int, float)) for v in pair):
                raise Malformed(
                    f"the recorded {side} logits at {p} are not two numbers"
                )
            tie[side] = near(pair[0], pair[1], dtype)
            margins[side] = margin(pair[0], pair[1], dtype)
        respects.append(
            {"kind": "candidate", "positions": [p], "tie": tie, "margins": margins}
        )
    if one:
        record = _field(explanation, "criterion", (Mapping,), "explanation")
        masked = _list(record, "masked", (int,), "criterion")
        recorded = _field(record, "confidences", (Mapping,), "criterion")
        confidence = {}
        for side in SIDES:
            found = _list(recorded, side, (int, float), "criterion.confidences")
            if len(found) != len(masked):
                raise Malformed(
                    f"criterion's {side} confidences are not one per masked position"
                )
            confidence[side] = dict(zip(masked, found, strict=True))
        if not set(one) <= set(masked):
            raise Malformed("a differing position is not among the masked ones")
        same = _ranking(
            masked, [confidence["publisher"][p] for p in masked]
        ) == _ranking(masked, [confidence["dlmkit"][p] for p in masked])
        if threshold is not None and same:
            bound = threshold_in_dtype(threshold, dtype)
            step = spacing(bound, dtype)
            for p in one:
                respects.append(
                    {
                        "kind": "threshold",
                        "positions": [p],
                        "tie": {
                            side: abs(confidence[side][p] - bound) <= step
                            for side in SIDES
                        },
                        "margins": {
                            side: abs(confidence[side][p] - bound) / step
                            for side in SIDES
                        },
                    }
                )
        else:
            only_publisher = [p for p in one if dlmkit[p] == mask]
            only_dlmkit = [p for p in one if publisher[p] == mask]
            sides = (confidence["publisher"], confidence["dlmkit"])
            matched = _boundary_matching(only_publisher, only_dlmkit, sides, dtype)
            bounded = _boundary_matching(
                only_publisher, only_dlmkit, sides, dtype, bounded=True
            )
            respects.append(
                {
                    "kind": "topk_order",
                    "positions": sorted(one),
                    "tie": {"across": matched is not None},
                    "accepted": bounded is not None,
                }
            )
    return respects


def _criterion_respects(
    explanation: Mapping[str, Any], threshold: float | None, dtype: torch.dtype
) -> dict[str, Any]:
    """A reveal's respects derived from the recorded values, required to be
    exactly those the record states (positions, kinds, ties), with the
    flip level and the non-finite flag the comparison records."""
    derived = _derived_respects(explanation, threshold, dtype)
    record = _field(explanation, "criterion", (Mapping,), "explanation")
    positions = _list(record, "positions", (int,), "criterion")
    expected = sorted(p for r in derived for p in r["positions"])
    if sorted(positions) != expected:
        raise Malformed(
            f"criterion's positions {sorted(positions)} are not the differing "
            f"outputs {expected}"
        )
    stated = []
    for index, respect in enumerate(_list(record, "respects", (Mapping,), "criterion")):
        where = f"criterion.respects[{index}]"
        kind = _choice(respect, "kind", RESPECT_KINDS, where)
        stated.append(
            (
                kind,
                tuple(sorted(_list(respect, "positions", (int,), where))),
                _ties(respect, kind, where),
            )
        )
    computed = [(r["kind"], tuple(r["positions"]), r["tie"]) for r in derived]
    key = lambda item: (item[1], item[0])  # noqa: E731
    if [(k, p) for k, p, _ in sorted(stated, key=key)] != [
        (k, p) for k, p, _ in sorted(computed, key=key)
    ]:
        raise Malformed("criterion's respects are not the kinds the outputs show")
    if sorted(stated, key=key) != sorted(computed, key=key):
        raise Malformed("criterion's recorded ties disagree with the recorded values")
    return {
        "respects": derived,
        "non_finite": _field(record, "non_finite", (bool,), "criterion"),
        "flip_level": _choice(record, "flip_level", FLIP_LEVELS, "criterion"),
    }


def _legacy_respects(
    explanation: Mapping[str, Any], threshold: float | None, dtype: torch.dtype
) -> dict[str, Any] | None:
    """The criterion's reading of a reveal explanation recorded before the
    outputs-based record existed: possible only when the positions it
    records are exactly those whose revealed output differs (``None``
    otherwise)."""
    publisher = _list(explanation, "publisher_result", (int,), "explanation")
    dlmkit = _list(explanation, "dlmkit_result", (int,), "explanation")
    if len(publisher) != len(dlmkit):
        raise Malformed("explanation's results differ in length")
    differ = [
        i for i, (a, b) in enumerate(zip(publisher, dlmkit, strict=True)) if a != b
    ]
    decision = _choice(explanation, "decision", DECISIONS, "explanation")
    recorded = _list(explanation, "positions", (int,), "explanation")
    if recorded != differ or decision == "candidate" or not differ:
        return None
    confidence = {}
    for side in ("publisher", "dlmkit"):
        values = _list(explanation, f"{side}_confidences", (int, float), "explanation")
        if len(values) != len(differ):
            raise Malformed(
                f"explanation's {side} confidences are not one per position"
            )
        confidence[side] = dict(zip(differ, values, strict=True))
    respects: list[dict[str, Any]] = []
    if decision == "threshold":
        if threshold is None:
            raise Malformed("a threshold decision in a setting without a threshold")
        bound = threshold_in_dtype(threshold, dtype)
        step = spacing(bound, dtype)
        for p in differ:
            respects.append(
                {
                    "kind": "threshold",
                    "tie": {
                        side: abs(confidence[side][p] - bound) <= step
                        for side in confidence
                    },
                    "margins": {
                        side: abs(confidence[side][p] - bound) / step
                        for side in confidence
                    },
                }
            )
    else:
        unrevealed = cases.MASK_TOKEN_ID
        only_publisher = [p for p in differ if dlmkit[p] == unrevealed]
        only_dlmkit = [p for p in differ if publisher[p] == unrevealed]
        if sorted(only_publisher + only_dlmkit) != differ:
            return None
        sides = (confidence["publisher"], confidence["dlmkit"])
        matched = _boundary_matching(only_publisher, only_dlmkit, sides, dtype)
        bounded = _boundary_matching(
            only_publisher, only_dlmkit, sides, dtype, bounded=True
        )
        respects.append(
            {
                "kind": "topk_order",
                "tie": {"across": matched is not None},
                "accepted": bounded is not None,
            }
        )
    return {
        "respects": respects,
        "non_finite": _choice(explanation, "undecidable", UNDECIDABLE, "explanation")
        == NON_FINITE,
        "flip_level": _choice(explanation, "flip_level", FLIP_LEVELS, "explanation"),
    }


def _seed_respects(
    explanation: Mapping[str, Any], dtype: torch.dtype
) -> dict[str, Any]:
    """A seed's one respect, its near-tie recomputed from the recorded
    logits of the two tokens chosen; a recorded tie must agree with it."""
    tokens = _list(explanation, "tokens", (int,), "explanation")
    chosen = (
        _field(explanation, "publisher_result", (int,), "explanation"),
        _field(explanation, "dlmkit_result", (int,), "explanation"),
    )
    if len(tokens) != 2 or tuple(tokens) != chosen or chosen[0] == chosen[1]:
        raise Malformed("the seed's recorded tokens are not two different choices")
    tie = {}
    margins = {}
    for side in SIDES:
        values = _list(explanation, f"{side}_values", (int, float), "explanation")
        if len(values) != 2:
            raise Malformed(f"explanation's {side} values are not two")
        tie[side] = near(values[0], values[1], dtype)
        margins[side] = margin(values[0], values[1], dtype)
    if "tie" in explanation and _ties(explanation, "seed", "explanation") != tie:
        raise Malformed("the seed's recorded tie disagrees with its recorded values")
    return {
        "respects": [{"kind": "seed", "tie": tie, "margins": margins}],
        "non_finite": _choice(explanation, "undecidable", UNDECIDABLE, "explanation")
        == NON_FINITE,
        "flip_level": _choice(explanation, "flip_level", FLIP_LEVELS, "explanation"),
    }


def judge_decision(
    entry: Mapping[str, Any],
    explanation: Any,
    threshold: float | None,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """One decision that differs under teacher forcing: ``near_tie`` (every
    respect within one spacing on one side and within four on the other,
    with the other conditions), ``failing`` (not), or ``unevaluable`` (the
    record holds no explanation the criterion can read, or holds a
    malformed one)."""
    call = entry.get("call") if isinstance(entry, Mapping) else None

    def verdict(kind: str, reason: str | None = None) -> dict[str, Any]:
        return {"call": call, "judgement": kind, "reason": reason}

    if not isinstance(explanation, Mapping):
        return verdict(UNEVALUABLE, "no explanation of this decision is recorded")
    try:
        decision = _choice(explanation, "decision", DECISIONS, "explanation")
        undecidable = _choice(explanation, "undecidable", UNDECIDABLE, "explanation")
        dlmkit_consistent = _field(
            explanation, "dlmkit_consistent", (bool, NONE), "explanation"
        )
        consistent = _field(entry, "consistent", (bool,), "decision")
        respects: Mapping[str, Any] | None
        if decision == "seed":
            respects = _seed_respects(explanation, dtype)
        elif "criterion" in explanation:
            respects = _criterion_respects(explanation, threshold, dtype)
        else:
            respects = _legacy_respects(explanation, threshold, dtype)
    except Malformed as malformed:
        return verdict(UNEVALUABLE, str(malformed))
    if respects is None:
        return verdict(
            UNEVALUABLE,
            "the recorded explanation does not separate the outputs that differ",
        )
    if respects["non_finite"]:
        return verdict("failing", NON_FINITE)
    if not consistent:
        return verdict(
            "failing",
            "the operation on the routine's logits does not give the routine's "
            "decision",
        )
    if dlmkit_consistent is False:
        return verdict(
            "failing",
            "the sampler's own decision is not the one its teacher-forced logits give",
        )
    if respects["flip_level"] not in EXPLAINING_LEVELS:
        if respects["flip_level"] == "whole":
            return verdict("failing", "the flip is reproduced only by the whole tensor")
        return verdict("failing", "the measured difference does not flip it")
    # Every respect must be within the bounds (one side within one spacing,
    # the other within four), however the existing rule classes the decision
    # (``undecidable`` is still read and checked, and reported with the
    # class, but decides nothing here).
    del undecidable
    outside = [str(r["kind"]) for r in respects["respects"] if not _within(r)]
    if not outside:
        return verdict("near_tie")
    return verdict(
        "failing",
        f"not a near-tie in {', '.join(outside)} (not within one spacing on one "
        "side and four on the other)",
    )


def _within(respect: Mapping[str, Any]) -> bool:
    """Whether a respect is within the criterion's bounds: for a top-k
    order, a matching across the selection boundary whose every pair is;
    otherwise its two sides' margins."""
    if respect["kind"] == "topk_order":
        return bool(respect["accepted"])
    return within_bounds(list(respect["margins"].values()))


def recorded_skipped(
    form: Mapping[str, Any], ending: str | None, block_length: int
) -> set[int]:
    """The routine's calls whose decisions only reach past the run's end,
    derived from the record itself (the routine's ending as the comparison
    recorded it and its calls' kinds and starts), never from a flag: its
    last call and, when it ended at an EOS seed in blocks of more than one
    position, the block calls of that last block. With no recorded ending,
    none (every decision is judged)."""
    tf = _field(form, "teacher_forced", (Mapping,), "form")
    calls = _list(tf, "per_call", (Mapping,), "teacher_forced")
    kinds = [
        _choice(c, "kind", CALL_KINDS, f"per_call[{i}]") for i, c in enumerate(calls)
    ]
    starts = [_field(c, "start", (int,), f"per_call[{i}]") for i, c in enumerate(calls)]
    if ending is None or not calls:
        return set()
    skipped = {len(calls) - 1}
    if ending == "eos_seed" and block_length > 1:
        skipped |= {
            i
            for i, (kind, start) in enumerate(zip(kinds, starts, strict=True))
            if kind == "block" and start == starts[-1]
        }
    return skipped


def _decisions(form: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], list[str]]:
    """The routine's well-formed decisions, and every defect: an entry that
    is malformed is left out (each reported on its own), and the coverage
    of ``per_call`` (one entry per call, in order) is checked apart, so
    that one defect hides nothing else."""
    problems: list[str] = []
    try:
        records = _field(form, "decisions", (list,), "form")
    except Malformed as problem:
        return [], [str(problem)]
    try:
        tf = _field(form, "teacher_forced", (Mapping,), "form")
        calls = _field(tf, "per_call", (list,), "teacher_forced")
        if len(records) != len(calls):
            problems.append(f"{len(records)} decisions for {len(calls)} calls")
    except Malformed as problem:
        problems.append(str(problem))
    valid = []
    for index, entry in enumerate(records):
        where = f"decisions[{index}]"
        try:
            call = _field(entry, "call", (int,), where)
            _field(entry, "differs", (bool,), where)
            _field(entry, "consistent", (bool,), where)
        except Malformed as problem:
            problems.append(str(problem))
            continue
        if call != index:
            problems.append(f"{where} is not that of call {index}")
        valid.append(entry)
    return valid, problems


def judge_form(
    form: Mapping[str, Any],
    setting: cases.Setting,
    dtype: torch.dtype,
    ending: str | None = None,
    legacy: bool = False,
) -> dict[str, Any]:
    """One form of one run under the criterion, every check made and every
    reason kept; a part of the record malformed in shape makes that part
    unevaluable (``malformed`` lists them) and the rest is still judged.
    ``ending``: the routine's ending as the comparison recorded it, from
    which the calls past the run's end are derived. ``legacy``: the record
    may predate explanations recorded per decision (a record without a
    verdict); only then is a differing decision without its own explanation
    read through ``first_difference``, and only one of that exact call."""
    malformed: list[str] = []

    def guard(read: Callable[[], Any], default: Any) -> Any:
        try:
            return read()
        except Malformed as problem:
            malformed.append(str(problem))
            return default

    behaviour = guard(lambda: _field(form, "behaviour", (Mapping,), "form"), {})
    classification = guard(
        lambda: _choice(behaviour, "classification", CLASSES, "behaviour"), None
    )
    tokens_equal = guard(
        lambda: _field(behaviour, "tokens_equal", (bool,), "behaviour"), None
    )
    publisher_nfe = guard(
        lambda: _field(behaviour, "publisher_nfe", (int,), "behaviour"), None
    )
    dlmkit_nfe = guard(
        lambda: _field(behaviour, "dlmkit_nfe", (int,), "behaviour"), None
    )
    tf = guard(lambda: _field(form, "teacher_forced", (Mapping,), "form"), {})
    largest = {
        key: guard(
            lambda key=key: _field(tf, key, (int, float), "teacher_forced"), None
        )
        for key in ("max_abs_logit_difference", "max_abs_confidence_difference")
    }
    records, problems = _decisions(form)
    malformed += problems
    skipped = guard(lambda: recorded_skipped(form, ending, setting.block_length), set())
    first = guard(
        lambda: _field(form, "first_difference", (Mapping, NONE), "form"), None
    )
    differing = [e for e in records if e["differs"] and e["call"] not in skipped]
    judged = []
    if setting.primary:
        for entry in differing:
            explanation = entry.get("explanation")
            if explanation is None and legacy and first is not None:
                found = guard(
                    lambda: (
                        _field(first, "call", (int,), "first_difference"),
                        _field(first, "consistent", (bool,), "first_difference"),
                    ),
                    None,
                )
                if found is not None and found[0] == entry["call"]:
                    if found[1] is not entry["consistent"]:
                        malformed.append(
                            "first_difference.consistent does not agree with "
                            f"decisions[{entry['call']}]"
                        )
                    else:
                        explanation = first
            judged.append(judge_decision(entry, explanation, setting.threshold, dtype))
    counts = {
        kind: sum(j["judgement"] == kind for j in judged)
        for kind in ("near_tie", "failing", UNEVALUABLE)
    }
    failing: list[str] = []
    open_: list[str] = []
    sampler_failing, sampler_open = _sampler_evidence(form, setting.primary)
    failing += sampler_failing
    open_ += sampler_open
    divergence = guard(lambda: recorded_divergence(form), None)
    if setting.primary:
        failing += [
            f"call {entry['call']}: the operation on the routine's logits does not "
            "give the routine's decision"
            for entry in records
            if not entry["consistent"] and entry["call"] not in skipped
        ]
        if divergence == PARTED_AT_FIRST_CALL:
            failing.append("the runs parted at their first call, before any decision")
        elif divergence is not None and divergence not in {
            e["call"] for e in differing
        }:
            failing.append(
                f"the sampler's run parted at call {divergence}, whose decision does "
                "not differ under teacher forcing"
            )
        if classification == "out of scope":
            reason = guard(
                lambda: _choice(behaviour, "reason", OUT_OF_SCOPE, "behaviour"),
                None,
            )
            failing.append("out of scope" + ("" if reason is None else f": {reason}"))
        if classification not in (None, "match") and not differing:
            failing.append(
                "the behaviour differs but no decision differs under teacher forcing"
            )
        failing += [
            f"call {j['call']}: {j['reason']}"
            for j in judged
            if j["judgement"] == "failing"
        ]
        open_ += [
            f"call {j['call']}: {j['reason']}"
            for j in judged
            if j["judgement"] == UNEVALUABLE
        ]
    open_ += [f"malformed record: {problem}" for problem in malformed]
    result: dict[str, Any] = {
        "decides": setting.primary,
        "class": classification,
        "tokens_equal": tokens_equal,
        "publisher_nfe": publisher_nfe,
        "dlmkit_nfe": dlmkit_nfe,
        "differing_decisions": counts,
        "decisions": judged,
        **largest,
        "malformed": malformed,
    }
    reasons = failing + [f"{UNEVALUABLE}: {reason}" for reason in open_]
    if not setting.primary:
        # Reported, not deciding; only a malformed record counts (for the
        # sampler's checks of such a run, only their shape is verified).
        shape = malformed + sampler_open
        verdict = UNEVALUABLE if shape else None
        reasons = [f"{UNEVALUABLE}: malformed record: {p}" for p in shape] or [
            "a positive temperature does not decide the verdict"
        ]
    elif failing:
        verdict = "not accepted"
    elif open_:
        verdict = UNEVALUABLE
    else:
        verdict = "accepted"
    result.update(verdict=verdict, reasons=reasons)
    return result


def _sampler_evidence(
    form: Mapping[str, Any], deciding: bool = True
) -> tuple[list[str], list[str]]:
    """The sampler's actual-decision checks, verified from the record: one
    entry per call of its run, in order, with that call's index, kind and
    span as the form records its calls; whether each call's decision is
    observable is derived again (every call before the last is followed by
    another, which shows it; the last call's decision shows only if the
    sampler's output reaches past the start of its block, or past its end
    for a seed) and must agree with the entry. Returns the failing checks
    and what is missing or unverifiable. For a run that does not decide
    (``deciding`` false), only the record's shape is verified."""
    failing: list[str] = []
    missing: list[str] = []

    def read(key: str, item: tuple[type, ...] | None) -> list | None:
        try:
            return _list(form, key, item, "form")
        except Malformed as problem:
            missing.append(
                f"the sampler's actual decisions are not recorded ({problem})"
            )
            return None

    checks = read("sampler_decisions", None)
    kinds = read("dlmkit_calls", (str,))
    spans = read("dlmkit_call_spans", None)
    output = read("dlmkit_tokens", (int,))
    if checks is None or kinds is None:
        return failing, missing
    if len(checks) != len(kinds) or (spans is not None and len(spans) != len(kinds)):
        missing.append(
            f"{len(checks)} sampler checks and "
            f"{'no' if spans is None else len(spans)} spans for {len(kinds)} calls"
        )
    last = len(kinds) - 1
    for index in range(min(len(checks), len(kinds))):
        where = f"sampler check {index}"
        has_span = spans is not None and index < len(spans)
        span: Any = spans[index] if has_span else None
        try:
            check = checks[index]
            if has_span and (
                not isinstance(span, list)
                or len(span) != 2
                or not all(_is(v, (int,)) for v in span)
            ):
                raise Malformed(f"the span of sampler call {index} is not two integers")
            if kinds[index] not in CALL_KINDS:
                raise Malformed(
                    f"sampler call {index} is of unknown kind {kinds[index]!r}"
                )
            found = (
                _field(check, "call", (int,), where),
                _choice(check, "kind", CALL_KINDS, where),
                _field(check, "start", (int,), where),
                _field(check, "end", (int,), where),
            )
            expected = (index, kinds[index], *(span or found[2:]))
            if found != expected:
                raise Malformed(f"{where} is not that of the run's call {index}")
            observed = _field(check, "observable", (bool,), where)
            decision = _field(check, "decision", (list, NONE), where)
            if decision is not None and not all(_is(t, (int,)) for t in decision):
                raise Malformed(f"{where}.decision is not a list of tokens")
            consistent = _field(check, "consistent", (bool, NONE), where)
            operation = _field(check, "operation", (list, NONE), where)
        except Malformed as problem:
            missing.append(str(problem))
            continue
        span = [found[2], found[3]]
        if index == last and (output is None or not has_span):
            # Nothing to derive observability or the shown decision from
            # (already reported); a failing check is still reported.
            if deciding and consistent is False:
                failing.append(
                    f"sampler call {index}: its run did not take the decision "
                    "the operation gives on its own logits"
                )
            continue
        if index < last:
            observable = True
        elif kinds[index] == "block":
            observable = len(cast(list, output)) > span[0]
        else:
            observable = len(cast(list, output)) > span[1]
        if observed is not observable:
            missing.append(
                f"sampler call {index}: its record of whether its decision shows "
                "does not agree with the run"
            )
            continue
        if not observable:
            continue
        if not decision:
            missing.append(f"sampler call {index}: no decision is recorded")
            continue
        if index == last:
            # The last call's decision is what the output shows.
            tokens = cast(list, output)
            shown = (
                tokens[span[0] : span[1]]
                if kinds[index] == "block"
                else tokens[span[1] : span[1] + 1]
            )
            if decision != shown:
                missing.append(
                    f"sampler call {index}: its recorded decision is not what "
                    "the run's output shows"
                )
                continue
        if not deciding:
            # At a positive temperature the operation is not replayed.
            if operation is not None or consistent is not None:
                missing.append(
                    f"sampler call {index}: a check is recorded where none is made"
                )
            continue
        if consistent is None or not (
            isinstance(operation, list) and all(_is(t, (int,)) for t in operation)
        ):
            missing.append(f"sampler call {index}: no check is recorded")
            continue
        if consistent is not (operation[: len(decision)] == decision):
            missing.append(
                f"sampler call {index}: its recorded check does not agree with "
                "its recorded operation and decision"
            )
            continue
        if consistent is False:
            failing.append(
                f"sampler call {index}: its run did not take the decision the "
                "operation gives on its own logits"
            )
    return failing, missing


def required_cases(
    comparison: Mapping[str, Any], runs: Sequence[Any] | None = None
) -> dict[str, list[str]]:
    """The runs, by the routine's ending, in which each required case arose
    (an empty list: not run); runs malformed where this reads them are
    left out."""
    found: dict[str, list[str]] = {name: [] for name in cases.REQUIRED}
    settings = _settings(comparison["set"])
    if runs is None:
        held = comparison.get("runs")
        runs = held if isinstance(held, list) else []
    for run in runs:
        if not isinstance(run, Mapping):
            continue
        name, end = run.get("name"), run.get("ending")
        setting = settings.get(name) if isinstance(name, str) else None
        if setting is None:
            continue
        if end in ("eos_reveal", "eos_seed"):
            found["ends_by_eos"].append(name)
        if end == "no_eos":
            found["reaches_last_block"].append(name)
        if end == "eos_seed":
            key = (
                "eos_seed_block_length_1"
                if setting.block_length == 1
                else "eos_seed_block_length_above_1"
            )
            found[key].append(name)
    return found


def _complete(comparison: Mapping[str, Any], runs: Sequence[Any]) -> list[str]:
    """Every way a comparison does not hold exactly the set's fixed runs,
    each in both forms (empty when it does)."""
    defects = []
    names = []
    for index, run in enumerate(runs):
        if not isinstance(run, Mapping) or not isinstance(run.get("name"), str):
            defects.append(f"runs[{index}] has no name")
            continue
        names.append(run["name"])
        forms = run.get("forms")
        held = [repr(k) for k in forms] if isinstance(forms, Mapping) else []
        if sorted(held) != sorted(repr(f) for f in FORMS_REPORTED):
            defects.append(f"{run['name']} holds forms {sorted(held)}, not both forms")
    fixed = list(_settings(comparison["set"]))
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        defects.append(f"recorded more than once: {twice}")
    missing = sorted(set(fixed) - set(names))
    if missing:
        defects.append(f"missing runs: {missing}")
    extra = sorted(set(names) - set(fixed))
    if extra:
        defects.append(f"runs that are not the set's: {extra}")
    return defects


def judge_set(
    comparison: Mapping[str, Any], binding: bool | None = None
) -> dict[str, Any]:
    """The criterion's verdict for a set's comparison: ``pass`` only if the
    record holds exactly the set's fixed runs in both forms, well formed
    where the judgement reads it, and every primary run (as the fixed cases
    give it) is accepted in both forms; ``fail`` otherwise, with every
    reason kept (``unevaluable`` among them for an incomplete or malformed
    record or an unevaluable form). Each occurrence of a run is judged, a
    repeated one labelled ``name#2`` and so on. Only for a set that does not
    carry the criterion (a record without a verdict) is an unevaluable
    record reported as ``unevaluable`` rather than ``fail``. Everything else
    is reported beside the verdict, deciding nothing. As a last resort, an
    error raised by the judgement itself gives ``fail``, naming it.

    ``binding`` overrides whether the set carries the criterion (by default
    its ``gpu_criterion``): the second confirmation set reports the
    criterion's result beside its own verdict, as for a set that carries
    it."""
    base: dict[str, Any] = {
        "criterion": cases.GPU_CONFIRMATION_CRITERION,
        "reporting": cases.GPU_CONFIRMATION_REPORTING,
    }
    runs: dict[str, dict[str, Any]] = {}
    try:
        return {**base, **_judge_set(comparison, runs, binding)}
    except Exception as error:  # the last resort the docstring states
        return {
            **base,
            "verdict": "fail",
            "reasons": [
                f"{UNEVALUABLE}: the judgement raised {type(error).__name__}: {error}"
            ],
            "runs": runs,
            "tokens_equal": None,
            "runs_total": None,
            "required_cases": None,
        }


def _judge_set(
    comparison: Mapping[str, Any],
    runs: dict[str, dict[str, Any]],
    binding: bool | None = None,
) -> dict[str, Any]:
    """``judge_set``'s work, filling ``runs`` as each run is judged (so that
    the last resort keeps what was judged before an error)."""
    name = comparison.get("set") if isinstance(comparison, Mapping) else None
    if not isinstance(name, str) or not (
        name in cases.SETS or name in cases.DEVELOPMENT_SETS
    ):
        return {
            "verdict": "fail",
            "reasons": [f"{UNEVALUABLE}: the comparison's set is {name!r}"],
            "runs": runs,
            "tokens_equal": None,
            "runs_total": None,
            "required_cases": None,
        }
    if binding is None:
        binding = cases.case_set(name).gpu_criterion
    problems: list[str] = []
    raw_runs = comparison.get("runs")
    if not isinstance(raw_runs, list):
        problems.append("the comparison holds no list of runs")
        raw_runs = []
    dtype_name = comparison.get("dtype")
    if not isinstance(dtype_name, str) or dtype_name not in DTYPES:
        problems.append(f"the comparison's dtype is {dtype_name!r}")
        dtype_name = "float32"
    dtype = DTYPES[dtype_name]
    problems += _complete(comparison, raw_runs)
    settings = _settings(name)
    seen: dict[str, int] = {}
    for run in raw_runs:
        if not isinstance(run, Mapping):
            continue
        name = run.get("name")
        setting = settings.get(name) if isinstance(name, str) else None
        if setting is None:
            continue
        seen[name] = seen.get(name, 0) + 1
        label = name if seen[name] == 1 else f"{name}#{seen[name]}"
        ending = run.get("ending")
        if ending not in ENDINGS:
            problems.append(f"{label}: its ending is {ending!r}")
            ending = None
        forms = run.get("forms") if isinstance(run.get("forms"), Mapping) else {}
        runs[label] = {
            form: judge_form(
                forms[form] if isinstance(forms[form], Mapping) else {},
                setting,
                dtype,
                ending,
                legacy=not binding,
            )
            for form in FORMS_REPORTED
            if form in forms
        }
    judged = [
        (label, form, result)
        for label, forms in runs.items()
        for form, result in forms.items()
    ]
    reasons = [f"{UNEVALUABLE}: {problem}" for problem in problems] + [
        f"{label} {form}: {reason}"
        for label, form, result in judged
        if result["verdict"] not in ("accepted", None)
        for reason in result["reasons"]
    ]
    if any(r["decides"] and r["verdict"] == "not accepted" for _, _, r in judged):
        verdict = "fail"
    elif problems or any(r["verdict"] == UNEVALUABLE for _, _, r in judged):
        verdict = "fail" if binding else UNEVALUABLE
    else:
        verdict = "pass"
    return {
        "verdict": verdict,
        "reasons": reasons,
        "runs": runs,
        "tokens_equal": {
            form: sum(
                forms[form]["tokens_equal"] is True
                for forms in runs.values()
                if form in forms
            )
            for form in FORMS_REPORTED
        },
        "runs_total": len(raw_runs),
        "required_cases": required_cases(comparison, raw_runs),
    }


def _settings(name: str) -> dict[str, cases.Setting]:
    """A set's settings by run name."""
    return {run.name: cases.setting_of(run) for run in cases.case_set(name).runs}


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
    around: Callable[[Call], AbstractContextManager[Any]] | None = None,
) -> tuple[Any, list[Call], list[Tensor]]:
    """The sampler's run (with ``eos`` as the EOS and the padding) and its
    calls, with the logits at each call's input positions. ``around`` gives
    a context entered around each model call (the call's kind, tokens and
    start known beforehand)."""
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
        tokens = tuple(state.x[0].tolist())
        end = len(tokens)
        if not sampler.causal:
            kind, start = "block", end - setting.block_length
        elif end == prompt_length:
            kind, start = "prompt", 0
        else:
            kind, start = "commit", end - setting.block_length
        if around is None:
            prediction = original(state, **options)
        else:
            with around(Call(kind, tokens, start)):
                prediction = original(state, **options)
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
        output = sampler.sample_bound(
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
    publisher: Tensor,
    dlmkit: Tensor,
    call: Call,
    threshold: float | None,
    mask: int,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Whole-tensor agreement of one call's logits ``[1, n, V]`` and the
    margins of its decisions (on the routine's logits). The logit
    differences are taken on the tensors as stored; the confidences behind
    the decisions are computed on ``device``, where the decisions are made,
    in the logits' dtype, and the threshold margin is measured against the
    threshold in that dtype, as the comparison that decides is made."""
    stats: dict[str, Any] = {
        "kind": call.kind,
        "start": call.start,
        "end": call.end,
        "dlmkit_sha256": sha256(dlmkit),
        "bitwise_equal": bit_equal(publisher, dlmkit),
    }
    a, b = publisher[0].double(), dlmkit[0].double()
    stats["max_abs_logit_difference"] = float((a - b).abs().max())
    on_device_publisher = publisher[0].to(device)
    on_device_dlmkit = dlmkit[0].to(device)
    candidate = on_device_publisher.argmax(-1, keepdim=True)
    confidence_publisher = on_device_publisher.softmax(-1).gather(-1, candidate)[:, 0]
    confidence_dlmkit = on_device_dlmkit.softmax(-1).gather(-1, candidate)[:, 0]
    stats["max_abs_confidence_difference"] = float(
        (confidence_publisher.double() - confidence_dlmkit.double()).abs().max()
    )
    if call.kind == "block":
        rows = torch.tensor(call.tokens[call.start :], device=device) == mask
    else:
        rows = torch.zeros(publisher.shape[1], dtype=torch.bool, device=device)
        rows[-1] = True
    if bool(rows.any()):
        top = on_device_publisher[rows].double().topk(2, dim=-1).values
        stats["argmax_margin"] = float((top[:, 0] - top[:, 1]).min())
        if call.kind == "block":
            confidences = (
                confidence_publisher[rows].double().sort(descending=True).values
            )
            if len(confidences) > 1:
                stats["rank_margin"] = float((confidences[:-1] - confidences[1:]).min())
            if threshold is not None:
                in_dtype = torch.tensor(
                    threshold, dtype=confidence_publisher.dtype, device=device
                ).double()
                stats["threshold_margin"] = float((confidences - in_dtype).abs().min())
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
    own_logits: Sequence[Tensor | None] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Each call's decision on both sides' logits, from the same generator
    state, with the generator then left where the routine's draws leave it;
    each against the decision the routine's next call shows; and the first
    call whose decisions differ or whose operation on the routine's logits
    does not give the routine's decision (``skip``: calls whose decisions
    only reach past the run's end). The operations run on ``device``, with a
    generator there, as the routine's draws do.

    ``own_logits`` holds, for each of the routine's calls that the sampler's
    own run made too (paired by kind, tokens and cache length), the logits
    of that run's call (``None`` or missing for the others): at temperature
    0, the first difference also tells whether the operation on the
    teacher-forced logits gives the decision of the sampler's own run
    (``dlmkit_consistent``). At temperature 0, every decision that differs
    carries the same explanation record as the first (``explanation``), with
    ``dlmkit_consistent`` ``None`` where the sampler's run did not make that
    call. At a positive temperature, the first difference is located but not
    explained.
    """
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
        entry: dict[str, Any] = {
            "call": index,
            "kind": call.kind,
            "publisher": result_publisher.tolist(),
            "dlmkit": result_dlmkit.tolist(),
            "observed": None if observed is None else observed.tolist(),
            "consistent": consistent,
            "differs": differs,
            "skipped": index in skip,
        }
        own = own_logits[index] if index < len(own_logits) else None
        explained: dict[str, Any] | None = None
        if differs and setting.temperature == 0:
            # Every differing decision gets the same record as the first:
            # whether the sampler's own run, where it made this call too,
            # took the decision its teacher-forced logits give (``None``
            # where it did not make the call), and the explanation attempt.
            explained = {
                "dlmkit_consistent": None
                if own is None
                else bool(torch.equal(decide(own[0].to(device)), result_dlmkit)),
                **(
                    explain_reveal(
                        publisher,
                        dlmkit,
                        block,
                        count,
                        setting.threshold,
                        mask,
                        operations,
                    )
                    if call.kind == "block"
                    else explain_seed(publisher[-1], dlmkit[-1], operations)
                ),
            }
            entry["explanation"] = explained
        records.append(entry)
        if first is None and index not in skip and (differs or not consistent):
            if not differs:
                first = {
                    "call": index,
                    "decision": "seed" if call.kind != "block" else "reveal",
                    "consistent": False,
                }
            elif setting.temperature > 0:
                first = {
                    "call": index,
                    "decision": "seed" if call.kind != "block" else "reveal",
                    "consistent": consistent,
                    "explanation": "not attempted at positive temperature",
                }
            else:
                assert explained is not None
                first = {
                    "call": index,
                    "consistent": consistent,
                    **explained,
                    "dlmkit_consistent": bool(explained["dlmkit_consistent"]),
                }
        # Leave the generator where the routine's draws leave it.
        decide(publisher)
    return records, first


def sampler_decision(
    calls: Sequence[Call], index: int, output: Sequence[int], block: bool
) -> list[int] | None:
    """The decision the sampler's run took at its call ``index``, as its
    next state shows it: for a block call, the block's tokens after it (in
    the next call, or in the output after the last call, as far as the
    output reaches); for a causal call, the seed after its end. ``None``
    where nothing shows it (a seed past the output)."""
    call = calls[index]
    following = calls[index + 1] if index + 1 < len(calls) else None
    tokens = following.tokens if following is not None else tuple(output)
    if block:
        shown = list(tokens[call.start : call.end])
        return shown or None
    if len(tokens) > call.end:
        return [tokens[call.end]]
    return None


def sampler_checks(
    calls: Sequence[Call],
    logits: Sequence[Tensor],
    output: Sequence[int],
    setting: cases.Setting,
    mask: int,
    operations: Operations,
    device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """For every call of the sampler's own run, in its own order and
    independently of any pairing with the routine: the decision its next
    state shows (``decision``, ``None`` where nothing shows it), the
    operation applied to the logits that run computed for that call, from
    that call's own state and step (``operation``), and whether they agree
    (``consistent``; ``None`` where nothing shows the decision, and at a
    positive temperature, where the operation would need the run's draws)."""
    checks = []
    counts = torch.zeros(1, setting.block_length, dtype=torch.long)
    step = 0
    for index, call in enumerate(calls):
        is_block = call.kind == "block"
        observed = sampler_decision(calls, index, output, is_block)
        entry: dict[str, Any] = {
            "call": index,
            "kind": call.kind,
            "start": call.start,
            "end": call.end,
            "observable": observed is not None,
            "unobservable": None
            if observed is not None
            else "a seed past the sampler's output",
            "decision": observed,
            "operation": None,
            "consistent": None,
        }
        own = logits[index][0].to(device)
        block = torch.tensor(call.tokens[call.start :], device=device)
        count = torch.zeros(1, dtype=torch.long, device=device)
        if is_block:
            if index == 0 or calls[index - 1].kind != "block":
                step = 0
                counts = _block_counts(block, setting.block_length, mask)
            count = (
                counts[:, step].to(device)
                if setting.threshold is None
                else (block == mask).sum()[None]
            )
            step += 1
        if setting.temperature == 0:
            if is_block:
                result = operations.reveal(
                    own[None], block[None], count, 0.0, setting.threshold, None
                )[0]
            else:
                result = operations.seed(own[-1:], 0.0, None)
            entry["operation"] = result.tolist()
            if observed is not None:
                entry["consistent"] = entry["operation"][: len(observed)] == list(
                    observed
                )
        checks.append(entry)
    return checks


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


def load_tensors(path: Path, run: Mapping[str, Any]) -> list[Tensor]:
    """A run's logits tensors, each checked against the summary of the
    routine's record (number, dtype, shape and SHA-256)."""
    with safe_open(str(path), framework="pt") as handle:
        keys = sorted(handle.keys())
        tensors = [handle.get_tensor(key) for key in keys]
    calls = run["calls"]
    if keys != [f"call_{i:04d}" for i in range(len(calls))]:
        raise guard.Refused(f"{path}: {len(keys)} tensors for {len(calls)} calls")
    for index, (tensor, call) in enumerate(zip(tensors, calls, strict=True)):
        summary = call["logits"]
        found = (str(tensor.dtype).removeprefix("torch."), list(tensor.shape))
        if found != (summary["dtype"], summary["shape"]):
            raise guard.Refused(f"{path}: call {index} is {found}, recorded {summary}")
        if sha256(tensor) != summary["sha256"]:
            raise guard.Refused(f"{path}: call {index} does not hash as recorded")
    return tensors


def verify_record(record: Mapping[str, Any], name: str) -> None:
    """The routine's record is of the set as the cases define it: revision,
    EOS, runs, prompts, settings and new tokens (and, for a fixed set, the
    digest of the set's definition and the set's pinned commit)."""
    case_set = cases.case_set(name)
    if record.get("revision") != cases.REVISION or record.get("set") != name:
        raise guard.Refused("the record is not of this set and revision")
    if record.get("eos_token_id") != cases.EOS_TOKEN_ID:
        raise guard.Refused("the record's EOS is not the cases'")
    if cases.is_fixed(name):
        guard.check_digest(record, name)
        if record.get("dlmkit_commit") != cases.pinned_commit(name):
            raise guard.Refused("the record was not made at the set's pinned commit")
    if [run["name"] for run in record["runs"]] != [run.name for run in case_set.runs]:
        raise guard.Refused("the record's runs are not the set's")
    for recorded in record["runs"]:
        guard.check_run_inputs(name, recorded)


def strict_applies(case_set: cases.CaseSet) -> bool:
    """Whether the strict CPU criterion applies to a set's cached form: a set
    marked for it, on the CPU in float32 with one thread."""
    return (
        case_set.strict
        and case_set.device == "cpu"
        and case_set.dtype == "float32"
        and case_set.threads == 1
    )


def check_library(pinned: str, root: Path = guard.ROOT) -> None:
    """The library and the lock file are those of the pinned commit."""
    changed = subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", pinned, "--", "src", "uv.lock"],
        check=False,
    )
    if changed.returncode != 0:
        raise guard.Refused(f"src/ or uv.lock differ from the set's pin {pinned}")


def _head() -> str:
    return subprocess.run(
        ["git", "-C", str(guard.ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def counters(
    record: Mapping[str, Any], calls: Sequence[Call], dlmkit_nfe: int
) -> dict[str, Any]:
    """Each side's ``nfe`` against its own observed calls: the routine does
    not count its prompt call, so its count is its recorded calls less one;
    the sampler counts every ``predict`` call."""
    publisher_calls_made = len(record["calls"])
    return {
        "publisher_nfe": record["nfe"],
        "publisher_calls": publisher_calls_made,
        "publisher_equal": record["nfe"] == publisher_calls_made - 1,
        "dlmkit_nfe": dlmkit_nfe,
        "dlmkit_calls": len(calls),
        "dlmkit_equal": dlmkit_nfe == len(calls),
    }


def paired_evidence(
    dlmkit_index: int, publisher_index: int, publisher: Tensor, dlmkit: Tensor
) -> dict[str, Any]:
    """What a paired call keeps of the sampler's own logits: their SHA-256
    (of the bytes, as the routine's record hashes its own), dtype and shape,
    from which bit-pattern equality with the routine's call can be read
    again, and whether each side's logits are finite (which only the full
    tensors show)."""
    return {
        "dlmkit_call": dlmkit_index,
        "publisher_call": publisher_index,
        "sha256": sha256(dlmkit),
        "dtype": str(dlmkit.dtype).removeprefix("torch."),
        "shape": list(dlmkit.shape),
        "bit_equal": bit_equal(publisher, dlmkit),
        "publisher_finite": bool(torch.isfinite(publisher).all()),
        "dlmkit_finite": bool(torch.isfinite(dlmkit).all()),
    }


# The runs parted at their first call, before any decision: no call's
# decision explains it. Distinct from ``None`` (paired throughout).
PARTED_AT_FIRST_CALL = -1


def divergence_call(pairing: Pairing, dlmkit_calls: int) -> int | None:
    """The call whose decision the sampler's run took differently from the
    routine: the last paired call before the calls stop pairing, or the
    sampler's last call when it stopped where the routine did not;
    ``PARTED_AT_FIRST_CALL`` when the first calls already differ (or the
    sampler made none); ``None`` only when the calls pair to the end as
    designed."""
    if pairing.diverged_at is not None:
        return max(pairing.diverged_at - 1, PARTED_AT_FIRST_CALL)
    if not pairing.publisher_only_expected:
        return max(dlmkit_calls - 1, PARTED_AT_FIRST_CALL)
    return None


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
    probe: bool = False,
    diagnostics: bool = False,
) -> dict[str, Any]:
    """The comparison of one recorded run (see the module), for each form.
    With ``probe``, the cached run is made a second time in the same process
    and compared with the first (``determinism``); with ``diagnostics``, the
    attention kernels of the first call of each route of the cached run are
    recorded from a separate replay (``kernels``)."""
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
        if cached and probe:
            result["determinism"] = dlmkit_determinism(
                model,
                prompt,
                max_new_tokens,
                setting,
                eos,
                calls,
                logits,
                dlmkit_tokens,
            )
        if cached and diagnostics:
            result["kernels"] = dlmkit_kernels(
                model, prompt, max_new_tokens, setting, eos, calls
            )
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
                tensors[i], forced[i], pub_calls[i], setting.threshold, mask, device
            )
            for i in range(len(pub_calls))
        ]
        pairing = pair_calls(
            calls,
            pub_calls,
            eos_seed_extra_block=end == "eos_seed" and setting.block_length > 1,
        )
        own: list[Tensor | None] = [None] * len(pub_calls)
        for i, j in pairing.pairs:
            own[j] = logits[i]
        skip = skipped_calls(pub_calls, end, setting.block_length)
        records, first = decisions(
            tensors, forced, pub_calls, setting, mask, operations, skip, device, own
        )
        checks = sampler_checks(
            calls, logits, dlmkit_tokens, setting, mask, operations, device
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
            divergence_call=divergence_call(pairing, len(calls)),
            temperature=setting.temperature,
        )
        paired_equal = [bit_equal(tensors[j], logits[i]) for i, j in pairing.pairs]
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
            "sampler_decisions": checks,
            "dlmkit_call_spans": [[call.start, call.end] for call in calls],
            "dlmkit_call_inputs": [
                {
                    "kind": call.kind,
                    "cache_length": call.start,
                    "input_ids": list(call.tokens[call.start :]),
                }
                for call in calls
            ],
            "counters": counters(record, calls, int(output.nfe)),
            "pairing": {
                "pairs": len(pairing.pairs),
                "diverged_at": pairing.diverged_at,
                "publisher_only": pairing.publisher_only,
                "publisher_only_expected": pairing.publisher_only_expected,
                "bitwise_equal": sum(paired_equal),
                "paired": [
                    paired_evidence(i, j, tensors[j], logits[i])
                    for i, j in pairing.pairs
                ],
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
            behaviour["publisher_nfe"],
            behaviour["dlmkit_nfe"],
            behaviour["nfe_correspondence"],
            "paired",
            len(pairing.pairs),
            "bitwise",
            sum(paired_equal),
            flush=True,
        )
    return result


# --- the second GPU confirmation set ---------------------------------------------

ROUTES = tuple(cases.GPU_CONFIRMATION_2_ROUTES)
REQUIRED_ENDINGS = tuple(cases.GPU_CONFIRMATION_2_ENDINGS)
OUTCOMES = ("pass", "fail", "inconclusive")
MEETS, FAILS, OUT = "meets the criterion", "fails", "out of scope"
# Names of the operators and kernels that compute attention (on the CPU, the
# operators; on CUDA, the kernels too).
_ATTENTION_NAMES = ("attention", "attn", "sdpa", "flash", "fmha", "softmax")


def route_of(call: Call) -> str | None:
    """The route of a call (``GPU_CONFIRMATION_2_ROUTES``): the prompt call,
    a call of one position, a block call of more than one, or a commit call
    of more than one on a non-empty cache; ``None`` for none of them."""
    if call.kind == "prompt":
        return "prompt"
    if call.end - call.start == 1:
        return "single_query"
    if call.kind == "block":
        return "all_keys_block"
    if call.kind == "commit" and call.start > 0:
        return "causal_after_cache"
    return None


class StopReplay(Exception):
    """Ends a profiled replay once every route it was asked for is seen."""


@contextmanager
def attention_kernels(names: list[str]) -> Generator[None]:
    """Profiles the block it surrounds and appends to ``names`` the names of
    the attention operators and kernels that ran (in order, each once)."""
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as profiler:
        yield
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    for event in profiler.events():
        name = str(event.name)
        if any(part in name.lower() for part in _ATTENTION_NAMES) and name not in names:
            names.append(name)


def dlmkit_kernels(
    model: Any,
    prompt: Tensor,
    max_new_tokens: int,
    setting: cases.Setting,
    eos: int,
    calls: Sequence[Call],
) -> dict[str, Any]:
    """The attention operators and kernels of the first call of each route
    of the sampler's cached run, from a separate replay of that run (its
    logits are not compared, so the profiler cannot touch the compared
    ones); the replay stops once every route of ``calls`` has been seen."""
    wanted = {route for route in map(route_of, calls) if route is not None}
    found: dict[str, Any] = {}
    replayed: list[Call] = []

    @contextmanager
    def around(call: Call) -> Generator[None]:
        index = len(replayed)
        replayed.append(call)
        route = route_of(call)
        if route is None or route in found:
            yield
            return
        names: list[str] = []
        with attention_kernels(names):
            yield
        found[route] = {"call": index, "kind": call.kind, "kernels": names}
        if set(found) >= wanted:
            raise StopReplay

    with suppress(StopReplay):
        run_sampler(model, prompt, max_new_tokens, setting, True, eos, around=around)
    return {"replay": "separate, logits not compared", "routes": found}


def dlmkit_determinism(
    model: Any,
    prompt: Tensor,
    max_new_tokens: int,
    setting: cases.Setting,
    eos: int,
    calls: Sequence[Call],
    logits: Sequence[Tensor],
    tokens: Sequence[int],
) -> dict[str, Any]:
    """The cached run made again in the same process: its calls, the bits of
    their logits and its tokens against the first run's."""
    output, again, again_logits = run_sampler(
        model, prompt, max_new_tokens, setting, True, eos
    )
    assert output.lengths is not None
    again_tokens = output.tokens[0, : int(output.lengths[0])].tolist()
    same_calls = list(again) == list(calls)
    equal = sum(bit_equal(a, b) for a, b in zip(logits, again_logits, strict=False))
    return {
        "repeated": True,
        "calls": len(calls),
        "calls_again": len(again),
        "same_calls": same_calls,
        "calls_bit_equal": equal,
        "tokens_equal": list(again_tokens) == list(tokens),
        "bit_for_bit": same_calls
        and equal == len(calls)
        and list(again_tokens) == list(tokens),
    }


# The fields of the two records by their role in the judgement of the
# second GPU confirmation criterion. Verdict-bearing fields are read by the
# judgement (the routine's are covered by ``routine_evidence``, whose digest
# the comparison stores); reporting-only fields are read only for what is
# reported beside the verdict, and every other field of the records is read
# by neither. The uncached form is verdict-bearing only in that it must be
# present; its content is reporting-only.
EVIDENCE_ROLES: dict[str, tuple[str, ...]] = {
    "routine run": ("name", "input_ids", "output_ids", "nfe", "calls"),
    "routine call": ("kind", "cache_length", "input_ids", "logits"),
    "routine logits": ("sha256", "dtype", "shape"),
    "routine run reported": ("kernels", "determinism"),
    "comparison run": ("name", "ending", "forms", "publisher_run_evidence_sha256"),
    "comparison run reported": ("kernels", "determinism", "publisher_run_sha256"),
    "comparison forms": ("cached", "uncached"),
    "comparison cached": (
        "dlmkit_tokens",
        "dlmkit_nfe",
        "dlmkit_call_inputs",
        "pairing",
    ),
    "comparison cached reported": (
        "behaviour",
        "teacher_forced",
        "first_difference",
        "decisions",
        "sampler_decisions",
        "dlmkit_calls",
        "dlmkit_call_spans",
        "dlmkit_num_masked",
        "counters",
        "strict",
    ),
    "comparison uncached reported": ("behaviour", "teacher_forced"),
    "comparison pairing": ("paired",),
    "comparison pairing reported": (
        "pairs",
        "diverged_at",
        "publisher_only",
        "publisher_only_expected",
        "bitwise_equal",
    ),
    "comparison pair": (
        "dlmkit_call",
        "publisher_call",
        "sha256",
        "dtype",
        "shape",
        "publisher_finite",
        "dlmkit_finite",
    ),
    "comparison pair reported": ("bit_equal",),
}


def routine_evidence(run: Mapping[str, Any]) -> dict[str, Any]:
    """The verdict-bearing fields of a run of the routine's record
    (``EVIDENCE_ROLES``), and nothing else; the comparison stores their
    digest (``publisher_run_evidence_sha256``)."""
    roles = EVIDENCE_ROLES
    return {
        **{key: run[key] for key in roles["routine run"] if key != "calls"},
        "calls": [
            {
                **{k: call[k] for k in roles["routine call"] if k != "logits"},
                "logits": {k: call["logits"][k] for k in roles["routine logits"]},
            }
            for call in run["calls"]
        ],
    }


class _Malformed(Exception):
    """Evidence the judgement cannot read, or that disagrees with itself."""


def _need(container: Any, key: str, types: tuple[type, ...], where: str) -> Any:
    if not isinstance(container, Mapping) or key not in container:
        raise _Malformed(f"{where}: no {key}")
    value = container[key]
    if not _is(value, types):
        raise _Malformed(f"{where}: {key} is {type(value).__name__}")
    return value


def _ints(container: Any, key: str, where: str) -> list[int]:
    values = _need(container, key, (list,), where)
    if not all(_is(v, (int,)) for v in values):
        raise _Malformed(f"{where}: {key} holds other values than integers")
    return values


def _calls_of(raw: Any, where: str) -> list[Call]:
    """Calls in the record's format (kind, cache length, input ids), each
    with the cache's history before it."""
    if not isinstance(raw, list):
        raise _Malformed(f"{where}: the calls are not a list")
    for index, call in enumerate(raw):
        label = f"{where} call {index}"
        if _need(call, "kind", (str,), label) not in KINDS:
            raise _Malformed(f"{label}: kind {call['kind']!r}")
        _need(call, "cache_length", (int,), label)
        _ints(call, "input_ids", label)
    try:
        return publisher_calls({"calls": raw})
    except ValueError as error:
        raise _Malformed(f"{where}: {error}") from None


def judge_run_cached_bitwise(
    recorded: Mapping[str, Any],
    compared: Mapping[str, Any],
    setting: cases.Setting,
    *,
    eos: int = cases.EOS_TOKEN_ID,
    mask: int = cases.MASK_TOKEN_ID,
) -> dict[str, Any]:
    """One run's outcome under ``GPU_CONFIRMATION_2_CRITERION`` (its cached
    form), recomputed from the routine's record of the run and the
    comparison's: ``meets the criterion``, ``fails`` or ``out of scope``,
    with the reasons, the routes of its paired calls and its ending."""
    result: dict[str, Any] = {
        "outcome": FAILS,
        "reasons": [],
        "routes": [],
        "ending": None,
    }
    name = recorded.get("name") if isinstance(recorded, Mapping) else None
    try:
        prompt = _ints(recorded, "input_ids", f"{name} record")
        output = _ints(recorded, "output_ids", f"{name} record")
        nfe = _need(recorded, "nfe", (int,), f"{name} record")
        raw_calls = _need(recorded, "calls", (list,), f"{name} record")
        publisher = _calls_of(raw_calls, f"{name} record")
        if not publisher:
            raise _Malformed(f"{name} record: no call")
        summaries = []
        for index, call in enumerate(raw_calls):
            logits = _need(call, "logits", (Mapping,), f"{name} record call {index}")
            summaries.append(
                (
                    _need(logits, "sha256", (str,), f"{name} call {index} logits"),
                    _need(logits, "dtype", (str,), f"{name} call {index} logits"),
                    _ints(logits, "shape", f"{name} call {index} logits"),
                )
            )
        if compared.get("publisher_run_evidence_sha256") != guard.digest_of(
            routine_evidence(recorded)
        ):
            raise _Malformed(
                f"{name}: the comparison was not of this record of the run (its "
                "verdict-bearing evidence differs)"
            )
        forms = _need(compared, "forms", (Mapping,), f"{name} comparison")
        form = _need(forms, "cached", (Mapping,), f"{name} comparison")
        tokens = _ints(form, "dlmkit_tokens", f"{name} cached")
        dlmkit_nfe = _need(form, "dlmkit_nfe", (int,), f"{name} cached")
        dlmkit = _calls_of(
            _need(form, "dlmkit_call_inputs", (list,), f"{name} cached"),
            f"{name} cached",
        )
        stored = _need(
            _need(form, "pairing", (Mapping,), f"{name} cached"),
            "paired",
            (list,),
            f"{name} cached pairing",
        )
        prompt_length = len(prompt)
        if output[:prompt_length] != prompt or tokens[:prompt_length] != prompt:
            raise _Malformed(f"{name}: an output does not start with the prompt")
        cut = cut_at_eos(output, prompt_length, eos)
        masked_seeds = masked_seed_blocks(
            publisher, prompt_length, setting.block_length, mask
        )
        end = ending(cut, prompt_length, setting.block_length, eos, masked_seeds)
        result["ending"] = end
        if compared.get("ending") != end:
            raise _Malformed(
                f"{name}: the comparison's ending {compared.get('ending')!r} is not "
                f"the record's {end!r}"
            )
        pairing = pair_calls(
            dlmkit,
            publisher,
            eos_seed_extra_block=end == "eos_seed" and setting.block_length > 1,
        )
        entries = []
        for index, entry in enumerate(stored):
            label = f"{name} cached pair {index}"
            entries.append(
                (
                    _need(entry, "dlmkit_call", (int,), label),
                    _need(entry, "publisher_call", (int,), label),
                    _need(entry, "sha256", (str,), label),
                    _need(entry, "dtype", (str,), label),
                    _ints(entry, "shape", label),
                    _need(entry, "publisher_finite", (bool,), label),
                    _need(entry, "dlmkit_finite", (bool,), label),
                )
            )
        if [(e[0], e[1]) for e in entries] != list(pairing.pairs):
            raise _Malformed(
                f"{name}: the stored pairs are not those of the record's calls"
            )
        infinite = [e[1] for e in entries if not (e[5] and e[6])]
        if infinite:
            raise _Malformed(f"{name}: non-finite logits at routine calls {infinite}")
    except _Malformed as malformed:
        result["reasons"].append(f"malformed: {malformed}")
        return result
    reasons = []
    if pairing.diverged_at is not None:
        reasons.append(f"the sampler's call {pairing.diverged_at} does not pair")
    elif not pairing.publisher_only_expected:
        kinds = [publisher[j].kind for j in pairing.publisher_only]
        reasons.append(f"the routine's remaining calls are {kinds}")
    if not pairing.pairs:
        reasons.append("no pair")
    differing = [
        j
        for (_, j, sha, dtype, shape, _, _) in entries
        if (sha, dtype, shape) != summaries[j]
    ]
    if differing:
        reasons.append(f"the bits differ at routine calls {differing}")
    tokens_equal = cut == tokens
    if not tokens_equal:
        reasons.append("the tokens differ")
    if nfe != len(publisher) - 1:
        reasons.append(
            f"the routine's nfe {nfe} is not its {len(publisher)} calls less one"
        )
    if dlmkit_nfe != len(dlmkit):
        reasons.append(f"the sampler's nfe {dlmkit_nfe} is not its {len(dlmkit)} calls")
    out = mask_before_eos(cut, prompt_length, eos, mask) or mask_before_eos(
        tokens, prompt_length, eos, mask
    )
    corresponds = (
        pairing.diverged_at is None
        and pairing.publisher_only_expected
        and tokens_equal
        and not out
    )
    expected = expected_nfe(nfe, end, setting.block_length)
    if corresponds and expected != dlmkit_nfe:
        reasons.append(
            f"the corrected nfe {expected} is not the sampler's {dlmkit_nfe}"
        )
    result["routes"] = sorted(
        {r for _, j in pairing.pairs if (r := route_of(publisher[j])) is not None}
    )
    result["pairs"] = len(pairing.pairs)
    result["routine_only"] = [publisher[j].kind for j in pairing.publisher_only]
    result["corrected_nfe"] = expected if corresponds else None
    result["reasons"] = reasons
    if reasons:
        result["outcome"] = FAILS
    elif out:
        result["outcome"] = OUT
        result["reasons"] = ["a mask token before the first generated EOS"]
    else:
        result["outcome"] = MEETS
    return result


def _ending_key(end: str | None, setting: cases.Setting) -> str | None:
    if end == "eos_reveal" or end == "no_eos":
        return end
    if end == "eos_seed" and setting.block_length == 2:
        return "eos_seed_block_length_2"
    return None


def headline(verdict: str, reasons: Sequence[str], primary: int) -> str:
    """The headline ``GPU_CONFIRMATION_2_REPORTING`` prescribes for
    ``verdict`` (``GPU_CONFIRMATION_2_HEADLINES``): the first confirmation
    set's unchanged line, then the second set's, limited to the cached form
    on the fixed runs (``primary``: their number)."""
    texts = cases.GPU_CONFIRMATION_2_HEADLINES
    if verdict == "pass":
        second = texts["pass"].format(primary=primary)
    else:
        second = texts[verdict].format(reasons="; ".join(reasons))
    return f"{texts['first']} {second}"


def judge_cached_bitwise(
    comparison: Mapping[str, Any],
    record: Mapping[str, Any],
    case_set: cases.CaseSet | None = None,
    *,
    eos: int = cases.EOS_TOKEN_ID,
    mask: int = cases.MASK_TOKEN_ID,
) -> dict[str, Any]:
    """The verdict of ``GPU_CONFIRMATION_2_CRITERION`` (``pass``, ``fail`` or
    ``inconclusive``) for a set's comparison and the routine's record,
    recomputed from both; a stored verdict is never read. ``case_set``
    defaults to the comparison's set. As a last resort, an error raised by
    the judgement itself gives ``fail``, naming it. On both paths the verdict
    is complete before anything is reported beside it, and no ``Exception``
    raised while building the report reaches it (``_safe_report``): a
    failure in one item makes that item unavailable, a failure of the report
    as a whole makes it a single unavailable marker. Other exceptions
    (``KeyboardInterrupt``, ``SystemExit`` and the like) propagate."""
    base: dict[str, Any] = {
        "criterion": cases.GPU_CONFIRMATION_2_CRITERION,
        "reporting": cases.GPU_CONFIRMATION_2_REPORTING,
    }
    runs: dict[str, Any] = {}
    try:
        if case_set is None:
            name = comparison.get("set")
            if not isinstance(name, str):
                raise _Malformed(f"the comparison's set is {name!r}")
            case_set = cases.case_set(name)
        judged = _judge_cached_bitwise(comparison, record, case_set, runs, eos, mask)
    except Exception as error:  # the last resort the docstring states
        reasons = [f"malformed: the judgement raised {_describe(error)}"]
        primary = (
            sum(cases.setting_of(run).primary for run in case_set.runs)
            if case_set is not None
            else 0
        )
        verdict: dict[str, Any] = {
            **base,
            "verdict": "fail",
            "headline": headline("fail", reasons, primary),
            "reasons": reasons,
            "runs": runs,
        }
    else:
        verdict = {**base, **judged}
    # The verdict is complete; what is reported beside it is built after it,
    # and nothing raised there can reach it.
    verdict["reported"] = _safe_report(comparison, record, case_set)
    return verdict


def _describe(error: BaseException) -> str:
    """An exception's type and message, for a reason; an ``Exception``
    raised while formatting them is not passed on (a message that cannot be
    formatted is said to be so)."""
    try:
        kind = type(error).__name__
    except Exception:
        kind = "an exception"
    try:
        text = str(error)
    except Exception:
        text = "(its message cannot be formatted)"
    return f"{kind}: {text}"


def _safe_report(
    comparison: Any, record: Any, case_set: cases.CaseSet | None
) -> dict[str, Any]:
    """What is reported beside the verdict (``_reported_beside``), in which
    a failure in one item makes that item unavailable; or, if an
    ``Exception`` is raised while building the report as a whole, a single
    unavailable marker."""
    try:
        if case_set is None:
            return {"state": "unavailable", "reason": "the set is not known"}
        return _reported_beside(comparison, record, case_set)
    except Exception as error:
        try:
            reason = f"the report could not be built: {_describe(error)}"
        except Exception:
            reason = "the report could not be built"
        return {"state": "unavailable", "reason": reason}


def _judge_cached_bitwise(
    comparison: Mapping[str, Any],
    record: Mapping[str, Any],
    case_set: cases.CaseSet,
    runs: dict[str, Any],
    eos: int,
    mask: int,
) -> dict[str, Any]:
    name = comparison.get("set")
    problems: list[str] = []
    if record.get("set") != name:
        problems.append(f"the record is of {record.get('set')!r}, not {name!r}")
    raw = comparison.get("runs")
    raw = raw if isinstance(raw, list) else []
    settings = {run.name: cases.setting_of(run) for run in case_set.runs}
    names = [r.get("name") if isinstance(r, Mapping) else None for r in raw]
    twice = sorted({n for n in names if n is not None and names.count(n) > 1})
    if twice:
        problems.append(f"runs recorded more than once: {twice}")
    missing = [n for n in settings if n not in names]
    if missing:
        problems.append(f"missing runs: {missing}")
    extra = sorted({str(n) for n in names if n not in settings})
    if extra:
        problems.append(f"runs that are not the set's: {extra}")
    recorded_runs = record.get("runs")
    recorded_list = recorded_runs if isinstance(recorded_runs, list) else []
    if not isinstance(recorded_runs, list):
        problems.append("the routine's record holds no list of runs")
    record_names = [
        r.get("name") if isinstance(r, Mapping) else None for r in recorded_list
    ]
    twice = sorted({str(n) for n in record_names if record_names.count(n) > 1})
    if twice:
        problems.append(f"the routine's record holds runs more than once: {twice}")
    extra = sorted({str(n) for n in record_names if n not in settings})
    if extra:
        problems.append(
            f"the routine's record holds runs that are not the set's: {extra}"
        )
    missing = [n for n in settings if n not in record_names]
    if missing:
        problems.append(f"the routine's record has missing runs: {missing}")
    recorded = {r.get("name"): r for r in recorded_list if isinstance(r, Mapping)}
    for compared in raw:
        if not isinstance(compared, Mapping) or compared.get("name") not in settings:
            continue
        run_name = compared["name"]
        forms = compared.get("forms")
        if not (isinstance(forms, Mapping) and set(forms) == set(FORMS_REPORTED)):
            problems.append(f"{run_name} does not hold both forms")
        if run_name not in recorded:
            problems.append(f"{run_name} is not in the routine's record")
            continue
        if run_name in runs:
            continue
        runs[run_name] = judge_run_cached_bitwise(
            recorded[run_name], compared, settings[run_name], eos=eos, mask=mask
        )
        runs[run_name]["primary"] = settings[run_name].primary
    primary = {n: r for n, r in runs.items() if r["primary"]}
    failing = [n for n, r in primary.items() if r["outcome"] == FAILS]
    out = [n for n, r in primary.items() if r["outcome"] == OUT]
    routes = {route: [] for route in ROUTES}
    endings = {key: [] for key in REQUIRED_ENDINGS}
    for run_name, judged in primary.items():
        for route in judged["routes"]:
            routes[route].append(run_name)
        key = _ending_key(judged["ending"], settings[run_name])
        if key is not None:
            endings[key].append(run_name)
    unobserved = [r for r, found in routes.items() if not found] + [
        e for e, found in endings.items() if not found
    ]
    if problems or failing:
        verdict = "fail"
        reasons = [f"malformed: {problem}" for problem in problems] + [
            f"{n}: {reason}" for n in failing for reason in primary[n]["reasons"]
        ]
    elif out or unobserved:
        verdict = "inconclusive"
        reasons = [f"not observed: {item}" for item in unobserved] + [
            f"out of scope: {n}" for n in out
        ]
    else:
        verdict = "pass"
        reasons = []
    primary_runs = sum(setting.primary for setting in settings.values())
    return {
        "verdict": verdict,
        "headline": headline(verdict, reasons, primary_runs),
        "reasons": reasons,
        "runs": runs,
        "coverage": {"routes": routes, "endings": endings},
        "out_of_scope": out,
    }


class _Unread(Exception):
    """A value a reported item displays is missing or of another type."""


def _unavailable(reason: str) -> dict[str, Any]:
    return {"state": "unavailable", "reason": reason}


def _read(container: Any, key: str, types: tuple[type, ...], where: str) -> Any:
    """A value a reported item displays: present and of ``types``, or the
    item is unavailable, the reason naming the value."""
    if not isinstance(container, Mapping):
        raise _Unread(f"{where} is {type(container).__name__}, not a mapping")
    if key not in container:
        raise _Unread(f"{where}: no {key}")
    value = container[key]
    if not _is(value, types):
        raise _Unread(f"{where}: {key} is {type(value).__name__}")
    return value


def _guarded(build: Callable[[], Any]) -> Any:
    """``build()``, or the item marked unavailable with the reason it could
    not be built."""
    try:
        return build()
    except _Unread as unread:
        return _unavailable(_describe(unread).split(": ", 1)[1])
    except Exception as error:  # reported, never deciding
        return _unavailable(_describe(error))


def _state(positive: bool) -> str:
    return "positive" if positive else "negative"


_NUMBER = (int, float)


def _reported_beside(
    comparison: Mapping[str, Any],
    record: Mapping[str, Any],
    case_set: cases.CaseSet,
) -> dict[str, Any]:
    """What the criterion reports beside its verdict, deciding nothing,
    read only from reporting-only fields (``EVIDENCE_ROLES``). Each item and
    sub-item that carries a ``state`` is ``positive`` or ``negative`` when
    every value it displays is present and of its type, ``unavailable``
    (with the ``reason``, naming what is missing at that level) otherwise;
    aggregates give counts and leave the reasons to their parts. Runs that
    cannot be looked up by name (``_Runs``) are set aside and the others
    kept. The list of secondary runs, and the maps of runs, sides and routes,
    carry no state. Built after the verdict by ``_safe_report``, which turns
    an ``Exception`` raised while building it as a whole into a single
    unavailable marker."""
    return {
        "uncached": _guarded(lambda: _reported_uncached(comparison, case_set)),
        "corrected_nfe": _guarded(lambda: _reported_nfe(comparison, case_set)),
        "two_sided_criterion": _guarded(lambda: _reported_two_sided(comparison)),
        "secondary_runs": _guarded(
            lambda: [
                run.name for run in case_set.runs if not cases.setting_of(run).primary
            ]
        ),
        "determinism": _guarded(
            lambda: _reported_determinism(comparison, record, case_set)
        ),
        "teacher_forced_cross_check": _guarded(
            lambda: _reported_cross_check(comparison, case_set)
        ),
        "kernels": _guarded(lambda: _reported_kernels(comparison, record, case_set)),
    }


class _Runs:
    """The runs of a record by name, for reporting: a run without a usable
    name (not a string) and every occurrence of a name recorded more than
    once are set aside as unread, with the reason; the others are kept."""

    def __init__(self, container: Any, where: str) -> None:
        self.where = where
        self.found: dict[str, Mapping[str, Any]] = {}
        self.unread: dict[str, str] = {}
        runs = container.get("runs") if isinstance(container, Mapping) else None
        if not isinstance(runs, list):
            self.unread["runs"] = f"the {where} holds no list of runs"
            return
        seen: dict[str, int] = {}
        for index, run in enumerate(runs):
            name = run.get("name") if isinstance(run, Mapping) else None
            if not isinstance(name, str):
                self.unread[f"runs[{index}]"] = (
                    f"run {index} of the {where} has no usable name"
                )
                continue
            seen[name] = seen.get(name, 0) + 1
            self.found.setdefault(name, run)
        for name, count in seen.items():
            if count > 1:
                del self.found[name]
                self.unread[name] = f"{name} is recorded more than once in the {where}"

    def get(self, name: str) -> Mapping[str, Any]:
        """The run of that name, or ``_Unread`` with the reason."""
        if name in self.found:
            return self.found[name]
        raise _Unread(self.unread.get(name, f"the {self.where} has no run {name}"))


def two_sided_state(judged: Mapping[str, Any]) -> str:
    """The state of the earlier two-sided criterion's result: positive for a
    pass; negative for a fail with at least one primary form judged and not
    accepted (a failure on evaluated evidence); unavailable for any other
    fail (unevaluable or malformed evidence, or an error of the judgement)."""
    if judged["verdict"] == "pass":
        return "positive"
    for forms in judged.get("runs", {}).values():
        for result in forms.values():
            if result.get("decides") and result.get("verdict") == "not accepted":
                return "negative"
    return "unavailable"


def _reported_two_sided(comparison: Mapping[str, Any]) -> dict[str, Any]:
    """The earlier criterion's result, recomputed with ``judge_set`` on the
    comparison as stored (through its own reading of the runs, not the
    set-aside lookup of ``_Runs``); its state as ``two_sided_state`` gives
    it."""
    judged = judge_set(comparison, binding=True)
    state = two_sided_state(judged)
    result = {
        "state": state,
        "verdict": judged["verdict"],
        "reasons": judged["reasons"],
    }
    if state == "unavailable":
        result["reason"] = "; ".join(judged["reasons"]) or "unevaluable"
    return result


def _reported_uncached(
    comparison: Mapping[str, Any], case_set: cases.CaseSet
) -> dict[str, Any]:
    compared = _Runs(comparison, "comparison")

    def one(name: str) -> dict[str, Any]:
        where = f"{name} uncached"
        run = compared.get(name)
        form = _read(
            _read(run, "forms", (Mapping,), name),
            "uncached",
            (Mapping,),
            name,
        )
        behaviour = _read(form, "behaviour", (Mapping,), where)
        forced = _read(form, "teacher_forced", (Mapping,), where)
        kind = _read(behaviour, "classification", (str,), f"{where} behaviour")
        return {
            "state": _state(kind == "match"),
            "class": kind,
            "tokens_equal": _read(
                behaviour, "tokens_equal", (bool,), f"{where} behaviour"
            ),
            "max_abs_logit_difference": _read(
                forced, "max_abs_logit_difference", _NUMBER, f"{where} teacher_forced"
            ),
            "max_abs_confidence_difference": _read(
                forced,
                "max_abs_confidence_difference",
                _NUMBER,
                f"{where} teacher_forced",
            ),
        }

    return {
        run.name: _guarded(lambda name=run.name: one(name)) for run in case_set.runs
    }


def _reported_nfe(
    comparison: Mapping[str, Any], case_set: cases.CaseSet
) -> dict[str, Any]:
    compared = _Runs(comparison, "comparison")

    def one(name: str, form: str) -> dict[str, Any]:
        where = f"{name} {form}"
        forms = _read(compared.get(name), "forms", (Mapping,), name)
        behaviour = _read(
            _read(forms, form, (Mapping,), name), "behaviour", (Mapping,), where
        )
        found = _read(behaviour, "nfe_correspondence", (Mapping,), f"{where} behaviour")
        label = f"{where} nfe_correspondence"
        if not _read(found, "available", (bool,), label):
            return _unavailable(_read(found, "reason", (str,), label))
        return {
            "state": _state(_read(found, "equal", (bool,), label)),
            "expected": _read(found, "expected", (int,), label),
            "dlmkit_nfe": _read(behaviour, "dlmkit_nfe", (int,), f"{where} behaviour"),
        }

    return {
        run.name: {
            form: _guarded(lambda name=run.name, form=form: one(name, form))
            for form in FORMS_REPORTED
        }
        for run in case_set.runs
    }


# The values each side's probe result displays, with their types.
_PROBE_FIELDS = {
    "routine": {
        "repeated": (bool,),
        "calls": (int,),
        "calls_again": (int,),
        "same_calls": (bool,),
        "calls_bit_equal": (int,),
        "output_equal": (bool,),
        "nfe_equal": (bool,),
        "bit_for_bit": (bool,),
    },
    "sampler": {
        "repeated": (bool,),
        "calls": (int,),
        "calls_again": (int,),
        "same_calls": (bool,),
        "calls_bit_equal": (int,),
        "tokens_equal": (bool,),
        "bit_for_bit": (bool,),
    },
}


def _reported_determinism(
    comparison: Mapping[str, Any],
    record: Mapping[str, Any],
    case_set: cases.CaseSet,
) -> dict[str, Any]:
    """Each side's probe: positive or negative as its recorded
    ``bit_for_bit`` says (not reconciled with its other values), unavailable
    when any value it shows is missing. Overall: negative if either side is
    negative (even when the other is unavailable), else unavailable if either
    side is, else positive; no counts."""
    probe = case_set.probe
    if probe is None:
        return _unavailable("the set has no determinism probe")

    def side(runs: _Runs, name: str, where: str) -> dict[str, Any]:
        found = _read(
            runs.get(probe), "determinism", (Mapping,), f"{probe} in the {where}"
        )
        shown = {
            key: _read(found, key, types, f"{probe} determinism in the {where}")
            for key, types in _PROBE_FIELDS[name].items()
        }
        return {"state": _state(shown["bit_for_bit"]), **shown}

    routine = _guarded(
        lambda: side(_Runs(record, "routine's record"), "routine", "routine's record")
    )
    sampler = _guarded(
        lambda: side(_Runs(comparison, "comparison"), "sampler", "comparison")
    )
    states = {routine["state"], sampler["state"]}
    if "negative" in states:
        state = "negative"
    elif "unavailable" in states:
        state = "unavailable"
    else:
        state = "positive"
    result = {"state": state, "run": probe, "routine": routine, "sampler": sampler}
    if state == "unavailable":
        result["reason"] = "the probe's result is missing on a side"
    return result


def _reported_cross_check(
    comparison: Mapping[str, Any], case_set: cases.CaseSet
) -> dict[str, Any]:
    """For each paired call of the cached form, whether the SHA-256 of the
    sampler's own logits equals that of its teacher-forced logits for the
    same routine call (only the SHA-256 of the teacher-forced logits is
    stored): each pair as ``equal``, ``differs`` or ``unavailable`` (with
    the reason), every pair known to differ, and the counts. Negative if any
    pair is known to differ, else unavailable if any pair or any run cannot
    be read or no pair was read at all, else positive."""
    compared = _Runs(comparison, "comparison")
    pairs: list[dict[str, Any]] = []
    # Runs set aside for a name that cannot be used are listed too.
    runs_unread: dict[str, str] = {
        label: reason
        for label, reason in compared.unread.items()
        if label not in {run.name for run in case_set.runs}
    }
    for run in case_set.runs:
        name = run.name
        where = f"{name} cached"
        try:
            forms = _read(compared.get(name), "forms", (Mapping,), name)
            cached = _read(forms, "cached", (Mapping,), name)
            paired = _read(
                _read(cached, "pairing", (Mapping,), where), "paired", (list,), where
            )
        except _Unread as unread:
            runs_unread[name] = str(unread)
            continue
        forced: Any
        try:
            forced = _read(
                _read(cached, "teacher_forced", (Mapping,), where),
                "per_call",
                (list,),
                f"{where} teacher_forced",
            )
        except _Unread as unread:
            forced = unread
        for index, entry in enumerate(paired):
            label = f"{where} pair {index}"
            found: dict[str, Any] = {"run": name}
            try:
                found["dlmkit_call"] = _read(entry, "dlmkit_call", (int,), label)
                j = found["publisher_call"] = _read(
                    entry, "publisher_call", (int,), label
                )
                own = _read(entry, "sha256", (str,), label)
                if isinstance(forced, _Unread):
                    raise forced
                if not 0 <= j < len(forced):
                    raise _Unread(f"{where}: no teacher-forced call {j}")
                other = _read(
                    forced[j],
                    "dlmkit_sha256",
                    (str,),
                    f"{where} teacher-forced call {j}",
                )
                found["state"] = "equal" if own == other else "differs"
            except _Unread as unread:
                found["state"] = "unavailable"
                found["reason"] = str(unread)
            pairs.append(found)
    counts = {
        state: sum(p["state"] == state for p in pairs)
        for state in ("equal", "differs", "unavailable")
    }
    result: dict[str, Any] = {
        "counts": counts,
        "differences": [
            {k: p[k] for k in ("run", "dlmkit_call", "publisher_call")}
            for p in pairs
            if p["state"] == "differs"
        ],
        "pairs": pairs,
        "runs_unread": runs_unread,
    }
    if counts["differs"]:
        result["state"] = "negative"
    elif counts["unavailable"] or runs_unread:
        result["state"] = "unavailable"
        result["reason"] = (
            f"{counts['unavailable']} pairs and {len(runs_unread)} runs could not "
            "be read"
        )
    elif not pairs:
        # A positive needs at least one pair read and equal.
        result["state"] = "unavailable"
        result["reason"] = "no paired call to compare"
    else:
        result["state"] = "positive"
    return result


def _reported_kernels(
    comparison: Mapping[str, Any],
    record: Mapping[str, Any],
    case_set: cases.CaseSet,
) -> dict[str, dict[str, Any]]:
    """For each side and each route, the first call of that route in the
    first run, in the set's order, whose record of that route can be read:
    positive when it names attention kernels, negative when it names none.
    Runs set aside before it (a run that cannot be looked up, a kernel
    container that is missing or not a mapping, a route record that cannot
    be read) are listed in ``unread`` with their reasons; a run whose record
    simply lacks the route is passed over. Unavailable when no run's record
    of the route can be read, the reason quoting the first set-aside run's."""
    sides = {
        "routine": _Runs(record, "routine's record"),
        "sampler": _Runs(comparison, "comparison"),
    }
    kernels: dict[str, dict[str, Any]] = {}

    def entry_of(run: str, found: Any) -> dict[str, Any]:
        where = f"{run} kernels"
        names = _read(found, "kernels", (list,), where)
        if not all(isinstance(n, str) for n in names):
            raise _Unread(f"{where}: kernels holds other values than names")
        return {
            "state": _state(bool(names)),
            "run": run,
            "call": _read(found, "call", (int,), where),
            "kind": _read(found, "kind", (str,), where),
            "kernels": names,
        }

    for side, runs in sides.items():
        kernels[side] = {}
        for route in ROUTES:
            unread: dict[str, str] = {}
            chosen: dict[str, Any] | None = None
            for run in case_set.runs:
                try:
                    found = runs.get(run.name).get("kernels")
                except _Unread as error:
                    unread[run.name] = _describe(error).split(": ", 1)[1]
                    continue
                routes = found.get("routes") if isinstance(found, Mapping) else None
                if not isinstance(routes, Mapping):
                    unread[run.name] = (
                        f"{run.name} has no kernel record that can be read"
                    )
                    continue
                if route not in routes:
                    continue
                try:
                    chosen = entry_of(run.name, routes[route])
                except _Unread as error:
                    unread[run.name] = str(error)
                    continue
                break
            if chosen is None:
                chosen = _unavailable(
                    "no kernel record of this route can be read"
                    + (
                        f" ({len(unread)} runs set aside; the first: "
                        f"{next(iter(unread.values()))})"
                        if unread
                        else ""
                    )
                )
            if unread:
                chosen["unread"] = unread
            kernels[side][route] = chosen
    return kernels


def main() -> None:
    from complete_loading import IncompleteCheckpoint, check_complete

    from dlmkit.methods import nemotron_diffusion_method
    from dlmkit.models import NemotronLabsDiffusionModel

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("set", choices=[*cases.SETS, *cases.DEVELOPMENT_SETS])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tensors", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--forms", default="cached,uncached")
    parser.add_argument(
        "--runs", help="comma-separated run names of the set (default: all)"
    )
    parser.add_argument(
        "--assemble",
        action="store_true",
        help="build the set's comparison from the parts of all its runs",
    )
    args = parser.parse_args()
    case_set = cases.case_set(args.set)
    fixed = cases.is_fixed(args.set)
    record_path, _ = guard.record_paths(args.record, args.set)
    _, out_path = guard.record_paths(args.output, args.set)
    forms = args.forms.split(",")
    try:
        if fixed and forms != guard.FORMS:
            raise guard.Refused(f"a fixed set is compared in both forms {guard.FORMS}")
        parts = guard.check_tensor_path(args.parts)
        tensor_root = guard.check_tensor_path(args.tensors) / args.set
        if fixed:
            guard.check_pinned(cases.pinned_commit(args.set), args.set)
            check_library(cast(str, cases.pinned_commit(args.set)))
            guard.check_confirmation_order(
                args.set,
                cases.GPU_CONFIRMATION_CRITERION,
                guard.record_paths(args.record, "gpu-exploratory"),
            )
            guard.check_second_confirmation(
                args.set,
                cases.pinned_commit(args.set),
                cases.GPU_CONFIRMATION_2_CRITERION,
            )
            if out_path.is_file():
                guard.check_digest(json.loads(out_path.read_text()), args.set)
        record = json.loads(record_path.read_text())
        verify_record(record, args.set)
        if args.assemble:
            comparison = guard.assemble(parts, "comparison", args.set, record)
            if fixed:
                guard.check_digest(comparison, args.set)
            if comparison["pinned_commit"] != (
                cases.pinned_commit(args.set) if fixed else None
            ):
                raise guard.Refused("the parts were not made at the set's pin")
            if case_set.gpu_criterion:
                comparison["gpu_criterion"] = judge_set(comparison)
            if case_set.cached_bitwise:
                comparison["cached_bitwise_criterion"] = judge_cached_bitwise(
                    comparison, record
                )
            guard.write_json(out_path, comparison)
            print("wrote", out_path)
            return
        guard.check_versions(
            {
                "python": guard.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
            },
            cases.DLMKIT_ENVIRONMENT,
        )
        selected = guard.select_runs(args.set, args.runs)
        pending = guard.pending_runs(parts, "comparison", args.set, selected, record)
        if not pending:
            print("every selected run has its part")
            return
        weights = guard.check_weights(args.weights)
        tensors = {
            run["name"]: load_tensors(tensor_root / run["tensors"], run)
            for run in record["runs"]
            if run["name"] in pending
        }
    except guard.Refused as refused:
        raise SystemExit(f"refused: {refused}") from None

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[case_set.dtype]
    if case_set.threads is not None:
        torch.set_num_threads(case_set.threads)
    loaded: Any = NemotronLabsDiffusionModel.from_pretrained(
        args.weights, dtype=dtype, output_loading_info=True
    )
    network, info = loaded
    try:
        check_complete(info)
    except IncompleteCheckpoint as incomplete:
        raise SystemExit(f"refused: {incomplete}") from None
    method = nemotron_diffusion_method(mask_token_id=network.config.mask_token_id)
    model = method.bind(network).to(case_set.device).eval()
    if model.process.mask_token_id != cases.MASK_TOKEN_ID:
        raise SystemExit(f"mask token {model.process.mask_token_id}")
    attention = network.config._attn_implementation
    if attention != cases.ATTENTION_IMPLEMENTATION:
        raise SystemExit(f"attention implementation {attention}")
    applies = strict_applies(case_set)

    from generate_references import environment

    header = {
        "model": cases.NAME,
        "revision": cases.REVISION,
        "set": args.set,
        "fixed": fixed,
        "set_digest": guard.set_digest(args.set) if fixed else None,
        "dlmkit_commit": _head(),
        "pinned_commit": cases.pinned_commit(args.set) if fixed else None,
        "weights_sha256": weights,
        "device": case_set.device,
        "dtype": case_set.dtype,
        "forms": forms,
        "attention_implementation": attention,
        "training": model.training,
        "environment": environment(case_set.device),
        "publisher_environment": record["environment"],
        "publisher_record_sha256": guard.digest_of(record),
        "strict_criterion": cases.CPU_STRICT_CRITERION if applies else None,
    }
    with torch.no_grad():
        for run, run_record in zip(case_set.runs, record["runs"], strict=True):
            if run.name not in pending:
                continue
            result = compare_run(
                model,
                run.name,
                cases.setting_of(run),
                run.max_new_tokens,
                run_record,
                tensors[run.name],
                forms,
                applies,
                probe=run.name == case_set.probe,
                diagnostics=case_set.diagnostics,
            )
            result["publisher_run_sha256"] = guard.digest_of(run_record)
            result["publisher_run_evidence_sha256"] = guard.digest_of(
                routine_evidence(run_record)
            )
            guard.write_part(parts, "comparison", args.set, header, result)


if __name__ == "__main__":
    main()
