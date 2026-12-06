"""Set diffusion written outside the library, with its public API only.

Set diffusion (Arriola and Kuleshov, 2026, "Set Diffusion: Interpolating
Token Orderings Between Autoregression and Diffusion for Fast and Flexible
Decoding", arXiv:2607.01775) generates a sequence as an autoregressive sequence of
*token sets*: a generation order ``sigma = (sigma_1, ..., sigma_N)`` splits
the positions into disjoint sets, and each set is predicted given the clean
tokens of the earlier sets (Sec. 3.1, eq. 2). With an order distribution
``pi`` that does not depend on the data or the parameters, Jensen's
inequality gives the bound ``-log p(x) <= E_{sigma ~ pi} sum_n L(x^{sigma_n},
x^{<sigma_n})`` (eq. 3; derivation in Suppl. A, eqs. 11-14).

This file implements the variant that the paper trains, the sliding-window
set diffusion language model (SW-SetDLM, Sec. 5):

- The order distribution is induced by the position-offset schedule (Sec.
  4.2, eq. 7, and its shaped form, Suppl. H, eq. 46): position ``l`` gets a
  reveal time ``R^l = a^l + w u^(1/k)`` with ``u`` uniform (Suppl. J, eq.
  76) and the evenly spaced offsets ``a^l = (l - 1) / (L - 1) (1 - w)``
  (Suppl. F, eq. 40); sorting the reveal times gives the order (Sec. 4.1).
  The window ``w`` interpolates between the left-to-right order (``w <=
  1 / L``) and uniformly random orders (``w = 1``); the shape ``k``
  concentrates each position's reveal time early (``k < 1``) or late (``k >
  1``) in its window. Rounding the reveal times to a grid groups positions
  into sets (Sec. 4.1); without a grid every set is one position.
- Every set is predicted in one shot from the clean earlier sets, its own
  positions fully masked (masked diffusion with a single step, ``T = 1``,
  Sec. 5.1), each position independently. With one position per set the
  loss is eq. 9, ``-E_{sigma ~ pi} sum_n log p(x^{sigma_n} | x^{sigma_<n})``.
  No time is drawn, so no time per position is needed: the state's time is 1
  for every position.
- All the sets of a sequence are predicted in one forward pass over the
  noisy and the clean copy of the sequence (Sec. 3.3), under the set-causal
  attention structure of Suppl. K: a noisy position attends to the noisy
  positions of its own set (``M_SD``) and to the clean positions of earlier
  sets (``M_OSC``); a clean position attends to the clean positions of its
  own and earlier sets (``M_SC``); nothing attends to a noisy position from
  the clean copy. The paper concatenates the clean copy first; here the
  noisy copy comes first, the layout of the library's block diffusion, which
  does not change the attention pattern.

The tokens keep their places and both copies keep the positions ``0 .. L -
1``; the order enters only through a structure per row. (The paper, Sec. 5.2,
and the publisher's code permute the tokens into the generation order
instead, so that sets of one position need only a causal structure shared by
all rows.) Positions that are not scored (context and padding) are given to
every set: they come first in the order. The sampler calls the model without
a cache (Sec. 3.4 and Alg. 2 cache the keys and values of the committed
sets): each call holds the committed tokens in commit order followed by the
next set, at their original, non-contiguous positions.

Written from the paper's equations; no code of the publisher was copied. It
is an example validated against exact computations on tiny cases (the tests
in ``tests/test_set_diffusion_example.py``), not a port validated against the
publisher's network or weights, which it does not read.

What the script does: it trains a tiny SW-SetDLM on the CPU on cyclic letter
strings, samples from it, shows that contiguous, fixed-size, left-to-right
sets give the loss of ``BlockDiffusionObjective`` at ``t = 1``, and shows that
a built-in sampler that does not build the set-causal structure refuses the
model. The reduction to block diffusion holds under conditions: a network
that does not read the time (the state's time is 1 here, block diffusion's
is 1 on the noisy copy and 0 on the clean one), the linear schedule
``alpha_t = 1 - t`` of ``bd3lm_config`` (every scored position masked at
``t = 1``, weight 1), and no context positions (set diffusion gives them to
every set, block diffusion keeps them in their block); the predictions are
then equal bit for bit and the losses within float32 rounding (the tests of
``tests/test_set_diffusion_example.py``).

Assumptions behind the agreement of a sampler call with training: the state
carries time 1 everywhere, so with a time-conditioned network this is a
model at a fixed time, not the paper's network without time conditioning;
and a network's capabilities say that it accepts a structure and positions,
not that its outputs do not depend on the layout (the order of the entries,
entries no query may attend to, the sequence length). The agreement is
tested for DDiT without time conditioning.

Run: uv run python examples/set_diffusion.py
"""

import math
from typing import cast

import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional import sample_categorical
from dlmkit.functional.block import two_stream_position_ids
from dlmkit.models import DiffusionLanguageModel, bd3lm_config
from dlmkit.objectives import BlockDiffusionObjective, DenoisingModel, Objective
from dlmkit.objectives.base import check_target_mask, scored_positions
from dlmkit.protocols import HasMaskingSchedule, requires_structure
from dlmkit.registry import register, to_config
from dlmkit.samplers import (
    Canvas,
    MaskedAncestralSampler,
    Sampler,
    SamplerOutput,
    SamplingModel,
)
from dlmkit.schedules import ClippedUniformTimeSampler, LinearTimeGrid
from dlmkit.types import DiffusionState, LossOutput

# --- The order distribution ----------------------------------------------------------


def check_order_options(window: float, shape: float, grid: int | None) -> None:
    """Raise ``ValueError`` for options that define no position-offset order:
    ``0 < window <= 1`` (Sec. 4.2), ``shape > 0`` (Suppl. H), and ``grid`` a
    positive number of intervals or ``None``."""
    if not 0.0 < window <= 1.0:
        raise ValueError(f"window must lie in (0, 1], got {window}")
    if not shape > 0.0:
        raise ValueError(f"shape must be positive, got {shape}")
    if grid is not None and (isinstance(grid, bool) or int(grid) != grid or grid < 1):
        raise ValueError(f"grid must be a positive integer or None, got {grid!r}")


def offset_schedule(
    length: int, budget: float, lookahead: float
) -> tuple[float, float]:
    """The window and shape of the shaped schedule for an expected inference
    prediction budget ``C`` and a lookahead ``N_ov`` (Suppl. H):
    ``w = N_ov / (L + N_ov)`` (eq. 62) and ``k = C / (L w - C)`` (eq. 53).

    Block diffusion with blocks of ``S`` positions has the budget ``S / 2``
    (Suppl. I, eq. 69); the paper allows a lookahead of ``2 S``.

    Raises:
        ValueError: If ``L w <= C`` (no positive shape).
    """
    window = lookahead / (length + lookahead)
    if length * window <= budget:
        raise ValueError(
            f"the budget {budget} needs L w > budget, got L w = {length * window}"
        )
    return window, budget / (length * window - budget)


def position_offsets(
    length: int, window: float, *, device: torch.device | None = None
) -> Tensor:
    """``a^l = (l - 1) / (L - 1) (1 - w)`` for ``l = 1 .. L`` (Suppl. F, eq. 40),
    ``[L]`` float64; 0 for a single position."""
    positions = torch.arange(length, dtype=torch.float64, device=device)
    if length == 1:
        return torch.zeros_like(positions)
    return positions / (length - 1) * (1.0 - window)


def reveal_times(
    batch: int,
    length: int,
    *,
    window: float,
    shape: float,
    generator: torch.Generator | None = None,
    device: torch.device | None = None,
) -> Tensor:
    """``R^l = a^l + w u^(1/k)`` by inverse-CDF sampling of the shaped schedule
    (Suppl. J, eq. 76), ``[B, L]`` float64.

    One uniform ``u`` in ``[0, 1)`` is drawn per position with ``torch.rand``
    in float64, for every position (also those that are given), so the draws
    do not depend on which positions are given.
    """
    u = torch.rand(
        batch, length, dtype=torch.float64, generator=generator, device=device
    )
    return position_offsets(length, window, device=device) + window * u.pow(1.0 / shape)


def set_ranks(times: Tensor, given: Tensor, grid: int | None = None) -> Tensor:
    """The generation step of each position, ``[B, L]`` long.

    Given positions (context and padding) get 0. The other positions are
    ordered by increasing reveal time (Sec. 4.1, ``sigma = argsort(R)``) and
    numbered ``1, 2, ...``: without a grid each is its own set (equal times,
    which have probability 0, are ordered by position); with ``grid = m`` the
    times are rounded to ``i / m`` with ``i = argmin_i |i / m - R|`` (the
    lower ``i`` on a tie) and positions with the same rounded time form one
    set (Sec. 4.1).
    """
    key = times if grid is None else torch.ceil(times * grid - 0.5)
    key = key.masked_fill(given, -math.inf)
    sorted_key, order = torch.sort(key, dim=1, stable=True)
    sorted_given = given.gather(1, order)
    if grid is None:
        starts = ~sorted_given
    else:
        before = torch.cat(
            [torch.full_like(sorted_key[:, :1], -math.inf), sorted_key[:, :-1]], dim=1
        )
        starts = ~sorted_given & (sorted_key != before)
    # The given positions sort first (their key is -inf), so they count 0.
    sorted_ranks = starts.long().cumsum(dim=1)
    return torch.empty_like(sorted_ranks).scatter_(1, order, sorted_ranks)


def draw_ranks(
    given: Tensor,
    *,
    window: float,
    shape: float,
    grid: int | None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Draw an order from the position-offset schedule over the ``L``
    positions of each row and return its ranks (:func:`set_ranks`)."""
    batch, length = given.shape
    times = reveal_times(
        batch,
        length,
        window=window,
        shape=shape,
        generator=generator,
        device=given.device,
    )
    return set_ranks(times, given, grid)


# --- The attention structures and states --------------------------------------------


def set_causal_structure(ranks: Tensor) -> Tensor:
    """``[B, 1, N, N]``: each position attends to the positions of its own and
    earlier sets (``M_SC`` of Suppl. K); ``ranks`` is ``[B, N]``."""
    return (ranks[:, None, :] <= ranks[:, :, None])[:, None]


def set_diffusion_structure(ranks: Tensor) -> Tensor:
    """``[B, 1, 2L, 2L]``: the structure of the input ``z (+) x`` (noisy copy
    first) for ranks ``[B, L]`` (Suppl. K): ``M_SD`` (noisy to noisy, same
    set), ``M_OSC`` (noisy to clean, earlier sets), ``M_SC`` (clean to clean,
    same or earlier sets), and no attention from clean to noisy. Every query
    may attend to its own key."""
    query, key = ranks[:, :, None], ranks[:, None, :]
    noisy_noisy = key == query
    noisy_clean = key < query
    clean_clean = key <= query
    top = torch.cat([noisy_noisy, noisy_clean], dim=2)
    bottom = torch.cat([torch.zeros_like(clean_clean), clean_clean], dim=2)
    return torch.cat([top, bottom], dim=1)[:, None]


def training_state(
    x0: Tensor, ranks: Tensor, mask_token_id: int, attention_mask: Tensor | None
) -> DiffusionState:
    """The state that predicts every set in one forward pass: ``[B, 2L]``
    tokens, the noisy copy (the mask at every position of rank 1 or more, the
    clean token at the given ones) followed by the clean copy, both at the
    positions ``0 .. L - 1``, under :func:`set_diffusion_structure`, at time
    1, the padding mask repeated for both copies."""
    noisy = torch.where(ranks > 0, mask_token_id, x0)
    return DiffusionState(
        x=torch.cat([noisy, x0], dim=1),
        t=torch.ones(x0.shape[0], device=x0.device),
        attention_mask=(
            None
            if attention_mask is None
            else torch.cat([attention_mask, attention_mask], dim=1)
        ),
        attention_structure=set_diffusion_structure(ranks),
        position_ids=two_stream_position_ids(x0.shape[1], device=x0.device),
    )


def query_state(x: Tensor, ranks: Tensor, step: int) -> tuple[DiffusionState, Tensor]:
    """The sampler's call for the set of rank ``step``: the positions of rank
    at most ``step`` in commit order (by rank, then position), cut after the
    longest row, with their original positions and
    :func:`set_causal_structure`, at time 1. Returns the state and the
    canvas position of each of its entries, ``[B, n]``.

    A row with fewer positions of rank at most ``step`` is followed by
    positions of later sets, which hold the mask and are attended to by no
    position of rank at most ``step``.
    """
    order = torch.sort(ranks, dim=1, stable=True).indices
    width = int((ranks <= step).sum(dim=1).max())
    positions = order[:, :width]
    state = DiffusionState(
        x=x.gather(1, positions),
        t=torch.ones(x.shape[0], device=x.device),
        attention_structure=set_causal_structure(ranks.gather(1, positions)),
        position_ids=positions,
    )
    return state, positions


# --- The objective --------------------------------------------------------------------


@register("set_diffusion")
class SetDiffusionObjective(Objective):
    """The SW-SetDLM loss: every set fully masked and predicted in one shot
    from the clean earlier sets, under an order from the position-offset
    schedule.

    One call draws an order per row (:func:`draw_ranks` over the row's ``L``
    positions; the positions that are not scored, context and padding, are
    given and come first) and returns :meth:`loss_given_ranks`. With
    ``grid=None`` (sets of one position) the loss estimates eq. 9 per scored
    token: ``-sum_n log p(x^{sigma_n} | x^{sigma_<n})`` with one order per
    row, summed over the batch and divided by the number of scored tokens.
    With a grid, the sets are the positions with the same rounded reveal
    time and each set's positions are predicted independently (Sec. 5.1;
    eq. 3 with a one-shot, factorized prediction of each set). The
    publisher's code averages the loss per sequence and then over the batch;
    the two agree when every row has the same number of scored tokens.

    The time is not drawn: every scored position is masked (``T = 1``), so
    the process's schedule is not used, only its mask token.

    Arguments ``window`` (``w``), ``shape`` (``k``) and ``grid`` are those of
    :func:`reveal_times` and :func:`set_ranks`.

    Raises:
        ValueError: For options that define no order
            (:func:`check_order_options`).
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    # The state carries a structure and both copies at the positions 0 .. L - 1;
    # its time is one per row, so no time per position is needed.
    requires_network = ("attention_structure", "position_ids")

    def __init__(self, window: float, shape: float = 1.0, grid: int | None = None):
        super().__init__()
        check_order_options(window, shape, grid)
        self.window = float(window)
        self.shape = float(shape)
        self.grid = None if grid is None else int(grid)

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        """Draw an order per row and return :meth:`loss_given_ranks`."""
        check_target_mask(target_mask, input_ids)
        scored = scored_positions(attention_mask, target_mask)
        given = (
            torch.zeros_like(input_ids, dtype=torch.bool) if scored is None else ~scored
        )
        ranks = draw_ranks(
            given,
            window=self.window,
            shape=self.shape,
            grid=self.grid,
            generator=generator,
        )
        return self.loss_given_ranks(
            model, input_ids, ranks, attention_mask, target_mask
        )

    def loss_given_ranks(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        ranks: Tensor,
        attention_mask: Tensor | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        """The loss for given ranks: ``-sum log p(x^l | x^{<sigma_n(l)})`` over
        the scored positions ``l``, each predicted from the clean positions of
        lower rank and the masks of its own set, divided by the number of
        scored tokens. Metrics ``diffusion_loss`` and ``diffusion_loss_bits``
        (nats and bits per scored token).

        Args:
            model: The model (its process and ``predict``).
            input_ids: Clean tokens ``[B, L]``.
            ranks: ``[B, L]`` integers, the set of each position in the
                generation order: 0 exactly at the positions that are not
                scored (padding and context), at least 1 at the scored ones;
                lower ranks come first and equal ranks form one set.
            attention_mask: ``[B, L]`` bool, False at padding.
            target_mask: ``[B, L]`` bool, False at the context.

        Raises:
            ValueError: If the ranks do not fit the scored positions, the
                batch has no scored token, or a valid position holds the mask
                token.
        """
        check_target_mask(target_mask, input_ids)
        dtype = ranks.dtype
        if (
            ranks.shape != input_ids.shape
            or dtype == torch.bool
            or dtype.is_floating_point
            or dtype.is_complex
        ):
            raise ValueError(
                f"ranks must be integers of shape {list(input_ids.shape)}, got "
                f"{ranks.dtype} of shape {list(ranks.shape)}"
            )
        scored = scored_positions(attention_mask, target_mask)
        if scored is None:
            scored = torch.ones_like(input_ids, dtype=torch.bool)
        if bool((ranks < 0).any()) or not torch.equal(ranks > 0, scored):
            raise ValueError(
                "ranks must be 0 exactly at the positions that are not scored "
                "(padding and context) and at least 1 at the scored ones"
            )
        num_tokens = int(scored.sum())
        if num_tokens == 0:
            raise ValueError("the batch has no scored token")
        mask_id = cast(HasMaskingSchedule, model.process).mask_token_id
        valid = torch.ones_like(scored) if attention_mask is None else attention_mask
        if bool(((input_ids == mask_id) & valid).any()):
            raise ValueError("input_ids holds the mask token at a valid position")
        state = training_state(input_ids, ranks, mask_id, attention_mask)
        log_probs = model.predict(state).log_probs
        assert log_probs is not None  # `requires_prediction`; predict checks it
        length = input_ids.shape[1]
        nll = -log_probs[:, :length].gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
        # where (not multiplication) keeps inf at unscored positions out of the sum.
        loss = torch.where(scored, nll, 0.0).sum() / num_tokens
        diffusion_loss = loss.detach()
        return LossOutput(
            loss=loss,
            metrics={
                "diffusion_loss": diffusion_loss,
                "diffusion_loss_bits": diffusion_loss / math.log(2),
            },
        )


# --- The sampler ----------------------------------------------------------------------


@register("set_diffusion")
class SetDiffusionSampler(Sampler):
    """Ancestral sampling of token sets under the position-offset order,
    without a cache (Sec. 3.4, Alg. 2 with every candidate accepted).

    One order is drawn per row over the canvas (:func:`draw_ranks`, the
    prompt's positions given); then, for each step ``n`` in turn, the model is
    called on the committed tokens in commit order followed by the set of
    rank ``n`` (:func:`query_state`), and a token is drawn independently at
    each position of the set from the prediction there
    (:func:`dlmkit.functional.sample_categorical`). ``nfe`` is the number of
    steps, the most sets of a row. With predictions that are the exact
    conditionals of a distribution and sets of one position (``grid=None``),
    the output follows that distribution whatever the order.

    The paper's sampler accepts part of a candidate set by confidence and
    stops at an EOS token; neither is implemented. Every draw comes from
    ``generator``: the order's uniforms (float64), then one categorical draw
    per position of each set. Fixed positions may be anywhere; padding is not
    taken.

    Which models it samples. Besides the network's capabilities and a
    parameterization that guarantees ``zero_mask_probability``, it requires
    a model whose current objective requires an attention structure
    (:func:`dlmkit.protocols.requires_structure`): the calls are set-causal,
    partly committed states, which an objective without a structure (such as
    ``MDLMObjective``) never trains on. The refusal comes when sampling
    starts, before anything is drawn. The rule reads the objective's
    declaration, which is neither a proof of the training history nor of this
    set factorization: a block-diffusion model passes it, and sampling it
    with set orders is an experiment, not the factorization it was trained
    on. ``model.swap(objective=...)`` with a structured objective opts a
    model in.

    The predictions of a call equal those of training (``training_state``)
    only under assumptions: the state's time is 1 everywhere, so with a
    time-conditioned network this is a model at a fixed time, not the paper's
    network without time conditioning; and the network's capabilities say
    that it accepts a structure and positions, not that its outputs do not
    depend on the layout (the order of the entries, entries no query may
    attend to, the sequence length). The agreement is tested for DDiT
    without time conditioning.

    Raises:
        ValueError: For options that define no order
            (:func:`check_order_options`).
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    requires_network = ("attention_structure", "position_ids")
    supports_prompt = True

    def __init__(self, window: float, shape: float = 1.0, grid: int | None = None):
        check_order_options(window, shape, grid)
        self.window = float(window)
        self.shape = float(shape)
        self.grid = None if grid is None else int(grid)

    def check(self, model: SamplingModel) -> None:
        """The base checks, a model whose objective requires an attention
        structure, and a parameterization that never predicts the mask token
        at a masked position (``zero_mask_probability``)."""
        super().check(model)
        if not requires_structure(model):
            objective = type(getattr(model, "objective", None)).__name__
            raise IncompatibleComponentsError(
                "SetDiffusionSampler calls the model on set-causal states, but "
                f"the model's objective {objective} requires no attention "
                "structure, so its predictions were not trained under one; swap "
                "in an objective that requires the structure (model.swap("
                "objective=...)) if the network was trained that way"
            )
        guarantees = getattr(model.parameterization, "guarantees", ())
        if "zero_mask_probability" not in guarantees:
            raise IncompatibleComponentsError(
                "SetDiffusionSampler requires a parameterization that guarantees "
                f"zero_mask_probability, but {type(model.parameterization).__name__} "
                "does not"
            )

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        """Generate as :meth:`sample` does (call ``sample``)."""
        x = model.process.sample_prior(
            (canvas.batch_size, canvas.seq_len),
            device=canvas.device,
            generator=generator,
        )
        x = canvas.place(x)
        given = (
            torch.zeros_like(x, dtype=torch.bool)
            if canvas.prompt_mask is None
            else canvas.prompt_mask
        )
        ranks = draw_ranks(
            given,
            window=self.window,
            shape=self.shape,
            grid=self.grid,
            generator=generator,
        )
        steps = int(ranks.max())
        for step in range(1, steps + 1):
            state, positions = query_state(x, ranks, step)
            log_probs = model.predict(state).log_probs
            assert log_probs is not None  # `requires_prediction`
            query = ranks.gather(1, positions) == step
            tokens = sample_categorical(log_probs[query], generator=generator)
            rows = torch.arange(x.shape[0], device=x.device)[:, None].expand_as(query)
            x[rows[query], positions[query]] = tokens
        return SamplerOutput(tokens=x, nfe=steps)


# --- The script -----------------------------------------------------------------------

LETTERS, LENGTH = 8, 16
MASK = LETTERS  # the token after the letters


def cyclic_letters(batch: int, generator: torch.Generator) -> Tensor:
    """Strings that cycle through 8 letters from a random one (``2 3 4 5 6 7
    0 1 ...``): one visible letter determines the rest, so the entropy of a
    string is ``ln 8``."""
    start = torch.randint(0, LETTERS, (batch, 1), generator=generator)
    return (start + torch.arange(LENGTH)) % LETTERS


def rule_rate(tokens: Tensor) -> float:
    """The fraction of adjacent pairs that follow the cycle."""
    return float((tokens[:, 1:] == (tokens[:, :-1] + 1) % LETTERS).double().mean())


def main() -> None:
    # The budget of block diffusion with blocks of 4 (S / 2) and a lookahead
    # of 2 S, as the paper's models (Sec. 6).
    window, shape = offset_schedule(LENGTH, budget=2.0, lookahead=8.0)
    print(f"position-offset schedule: window {window:.4f}, shape {shape:.4f}")
    objective = SetDiffusionObjective(window, shape)
    sampler = SetDiffusionSampler(window, shape)
    torch.manual_seed(0)  # the network's initial weights
    model = DiffusionLanguageModel(
        bd3lm_config(
            vocab_size=LETTERS + 1,
            hidden_size=64,
            num_layers=2,
            num_heads=4,
            cond_dim=32,
            dropout=0.0,
            objective=objective,
            sampler=sampler,
        )
    )
    print("objective config:", to_config(model.objective))

    data = torch.Generator().manual_seed(0)
    draws = torch.Generator().manual_seed(1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    print(
        f"entropy of the data: ln 8 / {LENGTH} = {math.log(8) / LENGTH:.4f} nats/token"
    )
    for step in range(201):
        loss = model(input_ids=cyclic_letters(32, data), generator=draws).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(f"step {step:3d}: loss {loss.item():.4f}")

    out = sampler.sample(
        model, batch_size=64, seq_len=LENGTH, generator=torch.Generator().manual_seed(2)
    )
    rate = rule_rate(out.tokens)
    print(f"sampled with NFE {out.nfe}: pairs following the cycle {rate:.3f}")

    # Contiguous sets of 4, left to right, are the blocks of block diffusion at
    # t = 1 under the preset's linear schedule (every position of a block
    # masked, weight 1), for this network, which does not read the time, and
    # without context positions.
    batch = cyclic_letters(8, data)
    blocks = torch.arange(LENGTH) // 4 + 1
    with torch.no_grad():
        sets = objective.loss_given_ranks(model, batch, blocks.expand_as(batch)).loss
        block = BlockDiffusionObjective(4, ClippedUniformTimeSampler(1.0, 1.0))(
            model, batch, generator=torch.Generator().manual_seed(3)
        ).loss
    # Equal up to the order in which the float32 terms are summed.
    difference = abs(sets.item() - block.item()) / block.item()
    print(
        f"contiguous sets of 4: {sets.item():.6f}; block diffusion at t = 1: "
        f"{block.item():.6f} (relative difference {difference:.1e})"
    )

    try:
        MaskedAncestralSampler(LinearTimeGrid(LENGTH)).sample(
            model, batch_size=1, seq_len=LENGTH
        )
    except IncompatibleComponentsError as error:
        print(f"MaskedAncestralSampler refused: {error}")


if __name__ == "__main__":
    main()
