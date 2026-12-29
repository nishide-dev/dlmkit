"""The block-diffusion objective (Arriola et al., 2025): its exact relations to
MDLM (block size L) and to the autoregressive loss (block size 1), the
agreement of the two-stream forward with a call on the clean prefix and the
block, the refusals at assembly, the handling of padding and context, the
gradient, saving and reading back, and the clipping-variance function (the
times and the rejection resampling are tested in their own files)."""

import math
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import (
    block_causal_structure,
    block_diffusion_structure,
    two_stream_position_ids,
)
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    bd3lm_method,
    bd3lm_sampler,
    dream_method,
    llada_method,
)
from dlmkit.models import BD3LMConfig, DDiTConfig, DDiTModel
from dlmkit.objectives import (
    BlockDiffusionObjective,
    MDLMObjective,
    Objective,
    clipped_range_variance,
)
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import from_config, register, to_config
from dlmkit.schedules import (
    ClippedUniformTimeSampler,
    LogLinearInterpolatingSchedule,
    TimeSampler,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState, Prediction
from tests.support import published_layouts

V, MASK, B, L = 32, 31, 4, 16


def _model(
    dtype: torch.dtype = torch.float32,
    block_size: int = 4,
    *,
    time_conditioning: bool = False,
    seed: int = 0,
    time_sampler: TimeSampler | None = None,
) -> BoundMethod:
    config = DDiTConfig(
        vocab_size=V,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=16,
        dropout=0.0,
        time_conditioning=time_conditioning,
    )
    torch.set_default_dtype(dtype)
    try:
        model = DDiTModel(config).eval()
    finally:
        torch.set_default_dtype(torch.float32)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=g, dtype=parameter.dtype) * 0.3
            )
    return _method(block_size, time_sampler).bind(model)


def _method(
    block_size: int, time_sampler: TimeSampler | None = None
) -> DiffusionMethod:
    method = bd3lm_method(mask_token_id=MASK, block_size=block_size, time_range=None)
    return method.swap(objective=BlockDiffusionObjective(block_size, time_sampler))


def _swapped(model: BoundMethod, **components: Any) -> BoundMethod:
    """The same model bound to its method with components replaced."""
    return model.method.swap(**components).bind(model.model)


def _tokens(batch: int = B, length: int = L, seed: int = 1) -> Tensor:
    return torch.randint(
        0, MASK, (batch, length), generator=torch.Generator().manual_seed(seed)
    )


def _loss(model: BoundMethod, ids: Tensor, seed: int, **inputs: Any) -> Tensor:
    out = model(input_ids=ids, generator=torch.Generator().manual_seed(seed), **inputs)
    assert out.loss is not None
    return out.loss


# --- E1: block size L is MDLM -------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("seed", range(6))
def test_one_block_is_the_mdlm_loss_bit_for_bit(dtype: torch.dtype, seed: int) -> None:
    sampler = UniformTimeSampler(eps=1e-3, independent_strata=True)
    model = _model(dtype, block_size=L, time_sampler=sampler)
    ids = _tokens()
    with torch.no_grad():
        block = _loss(model, ids, seed)
        mdlm = _loss(_swapped(model, objective=MDLMObjective(sampler)), ids, seed)
    assert torch.equal(block, mdlm)


def test_one_block_is_the_mdlm_loss_with_padding_and_context() -> None:
    sampler = UniformTimeSampler(eps=1e-3, independent_strata=True)
    model = _model(block_size=L, time_sampler=sampler)
    ids = _tokens()
    mask = torch.ones(B, L, dtype=torch.long)
    mask[0, -3:] = 0
    labels = ids.clone()
    labels[:, :3] = -100
    labels[mask == 0] = -100
    with torch.no_grad():
        block = _loss(model, ids, 2, attention_mask=mask, labels=labels)
        model = _swapped(model, objective=MDLMObjective(sampler))
        mdlm = _loss(model, ids, 2, attention_mask=mask, labels=labels)
    assert torch.equal(block, mdlm)


# --- E2, E2b: block size 1 is the autoregressive loss --------------------------------


def _autoregressive_nll(model: BoundMethod, ids: Tensor) -> Tensor:
    """``-log p(x^i | m, x^{<i})`` for each position i (eq. 21), by one call
    per position on the clean prefix followed by a mask, attending
    block-causally (blocks of one)."""
    nll = torch.zeros(ids.shape, dtype=torch.float32)
    for i in range(ids.shape[1]):
        x = torch.cat([ids[:, :i], torch.full((ids.shape[0], 1), MASK)], dim=1)
        state = DiffusionState(
            x=x,
            t=torch.ones(ids.shape[0]),
            attention_structure=block_causal_structure(i + 1, 1),
            position_ids=torch.arange(i + 1)[None],
        )
        log_probs = model.predict(state).log_probs
        assert log_probs is not None
        nll[:, i] = -log_probs[:, -1].gather(-1, ids[:, i : i + 1])[:, 0]
    return nll


@pytest.mark.parametrize("seed", range(6))
def test_blocks_of_one_with_every_token_masked_are_the_autoregressive_loss(
    seed: int,
) -> None:
    model = _model(
        block_size=1, time_sampler=ClippedUniformTimeSampler(1.0, 1.0), seed=seed
    )
    ids = _tokens(seed=seed + 10)
    with torch.no_grad():
        loss = _loss(model, ids, 0)
        reference = _autoregressive_nll(model, ids).sum() / ids.numel()
    # The same quantity computed on matrices of other shapes: equal to float32
    # rounding (measured: at most 1.3e-7 relative over eight seeds).
    torch.testing.assert_close(loss, reference, rtol=1e-6, atol=0)


@pytest.mark.parametrize("seed", range(3))
def test_blocks_of_one_are_the_autoregressive_loss_with_padding_and_context(
    seed: int,
) -> None:
    model = _model(
        block_size=1, time_sampler=ClippedUniformTimeSampler(1.0, 1.0), seed=seed
    )
    ids = _tokens(seed=seed + 10)
    mask = torch.ones(B, L, dtype=torch.long)
    mask[0, -3:] = 0
    mask[2, -6:] = 0
    labels = ids.masked_fill(mask == 0, -100)
    labels[:, :3] = -100
    target = labels != -100
    assert bool(target.any())
    with torch.no_grad():
        loss = _loss(model, ids, 0, attention_mask=mask, labels=labels)
        # Padding follows every target, so each prefix call sees valid tokens.
        reference = _autoregressive_nll(model, ids)[target].sum() / target.sum()
    torch.testing.assert_close(loss, reference, rtol=1e-6, atol=0)


@pytest.mark.parametrize("seed", range(6))
def test_with_blocks_of_one_a_masked_position_sees_only_the_clean_prefix(
    seed: int,
) -> None:
    model = _model(block_size=1, seed=seed)
    ids = _tokens(seed=seed + 10)
    g = torch.Generator().manual_seed(seed)
    xt = ids.masked_fill(torch.rand(ids.shape, generator=g) < 0.5, MASK)
    state = DiffusionState(
        x=torch.cat([xt, ids], dim=1),
        t=torch.cat([torch.full((B, L), 0.5), torch.zeros(B, L)], dim=1),
        attention_structure=block_diffusion_structure(L, 1),
        position_ids=two_stream_position_ids(L),
    )
    with torch.no_grad():
        log_probs = model.predict(state).log_probs
        reference = _autoregressive_nll(model, ids)
    assert log_probs is not None
    nll = -log_probs[:, :L].gather(-1, ids[..., None])[..., 0]
    masked = xt == MASK
    assert bool(masked.any()) and not bool(masked.all())
    # A small value carries the rounding of the larger logits it comes from, so
    # the bound has an absolute part. Measured on several kernels of torch and
    # MKL, for these seeds: at most 9.3e-7 relative, except one value of 0.11
    # that is off by 2.2e-7.
    torch.testing.assert_close(nll[masked], reference[masked], rtol=1e-6, atol=1e-6)


# --- E4: the two-stream output is the call on prefix + block -------------------------


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("block_size", [2, 4, 8])
def test_the_two_stream_output_is_the_call_on_the_prefix_and_the_block(
    dtype: torch.dtype, block_size: int, seed: int
) -> None:
    model = _model(dtype, block_size=block_size, seed=seed)
    ids = _tokens(seed=seed + 10)
    g = torch.Generator().manual_seed(seed)
    xt = ids.masked_fill(torch.rand(ids.shape, generator=g) < 0.5, MASK)
    assert bool((xt == MASK).any()) and not bool((xt == MASK).all())
    two_stream = DiffusionState(
        x=torch.cat([xt, ids], dim=1),
        t=torch.cat([torch.full((B, L), 0.5), torch.zeros(B, L)], dim=1),
        attention_structure=block_diffusion_structure(L, block_size),
        position_ids=two_stream_position_ids(L),
    )
    with torch.no_grad():
        trained = model.predict(two_stream).log_probs
        assert trained is not None
        for block in range(L // block_size):
            lo, hi = block * block_size, (block + 1) * block_size
            call = DiffusionState(
                x=torch.cat([ids[:, :lo], xt[:, lo:hi]], dim=1),
                t=torch.cat([torch.zeros(B, lo), torch.full((B, block_size), 0.5)], 1),
                attention_structure=block_causal_structure(hi, block_size),
            )
            sampled = model.predict(call).log_probs
            assert sampled is not None
            # Other matrix shapes: to rounding in float32. Measured over eight
            # seeds and these block sizes: at most 2.0e-6 relative (5.7e-6
            # absolute), so 1e-6 does not hold; 5e-6 relative leaves a margin.
            # Bit for bit with float64 parameters on the CPU, where SUBS rounds
            # both to float32.
            torch.testing.assert_close(
                sampled[:, lo:hi], trained[:, lo:hi], rtol=5e-6, atol=0
            )
            if dtype == torch.float64:
                assert torch.equal(sampled[:, lo:hi], trained[:, lo:hi])


# --- E7: refusals at assembly ---------------------------------------------------------


def test_a_time_conditioned_ddit_is_refused() -> None:
    with pytest.raises(IncompatibleComponentsError, match="positionwise_time"):
        _model(time_conditioning=True)


def test_a_network_without_structured_attention_is_refused() -> None:
    # Dream with its published shift of the output declares no structure.
    method = dream_method(
        mask_token_id=published_layouts.MASK, objective=BlockDiffusionObjective(4)
    )
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        method.bind(published_layouts.tiny_model("dream"))


@pytest.mark.parametrize(
    ("family", "method", "options"),
    [
        ("llada", llada_method, {}),
        ("dream", dream_method, {"shift_logits": False}),
    ],
    ids=["llada", "dream_unshifted"],
)
def test_the_llada_and_unshifted_dream_ports_train_with_block_diffusion(
    family: str, method: Any, options: dict[str, Any]
) -> None:
    network = published_layouts.tiny_model(family, seed=0, **options)
    model = method(
        mask_token_id=published_layouts.MASK, objective=BlockDiffusionObjective(4)
    ).bind(network)
    model.train()
    ids = torch.randint(0, 63, (2, 8), generator=torch.Generator().manual_seed(0))
    mask = torch.ones(2, 8, dtype=torch.long)
    mask[0, -4:] = 0
    loss = _loss(model, ids, 0, attention_mask=mask)
    loss.backward()

    assert bool(loss.isfinite())
    grads = [p.grad for p in model.network.parameters()]
    assert all(g is not None and bool(g.isfinite().all()) for g in grads)
    assert any(bool((g != 0).any()) for g in grads if g is not None)


@register("test_block_old_process")
class _OldProcess(MaskedDiffusion):
    """A subclass from before 0.2.0 that overrides corrupt."""

    def corrupt(self, x0: Tensor, t: Tensor, **options: Any) -> Any:
        return super().corrupt(x0, t, **options)


def test_a_process_without_a_time_per_position_is_refused() -> None:
    model = _model()
    with pytest.raises(IncompatibleComponentsError, match="positionwise_time"):
        _swapped(
            model, process=_OldProcess(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        )


def test_a_length_that_is_not_a_whole_number_of_blocks_is_refused() -> None:
    model = _model(block_size=5)
    with pytest.raises(ValueError, match="block"):
        _loss(model, _tokens(), 0)


# --- the doubled input, padding, context, gradient ------------------------------------


def test_the_network_sees_the_doubled_input_with_padding_and_context() -> None:
    model = _model()
    seen: list[dict[str, Any]] = []
    model.network.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(dict(kwargs)), with_kwargs=True
    )
    ids = _tokens()
    mask = torch.ones(B, L, dtype=torch.long)
    mask[1, -5:] = 0
    labels = ids.masked_fill(mask == 0, -100)
    labels[:, :2] = -100
    loss = _loss(model, ids, 0, attention_mask=mask, labels=labels)
    assert math.isfinite(float(loss.detach()))
    inputs = seen[0]
    assert inputs["input_ids"].shape == (B, 2 * L)
    assert torch.equal(inputs["input_ids"][:, L:], ids)
    assert inputs["attention_mask"].shape == (B, 1, 2 * L, 2 * L)
    assert inputs["position_ids"].tolist() == [list(range(L)) * 2] * B
    assert inputs["timestep"].shape == (B, 2 * L)
    assert bool((inputs["timestep"][:, L:] == 0).all())
    allowed = inputs["attention_mask"][1, 0]
    padded = torch.cat([mask[1] == 0, mask[1] == 0])
    # No valid query attends to a padded key; a padded query keeps itself.
    assert not bool(allowed[~padded][:, padded].any())
    # Context positions (labels -100) are never masked.
    assert bool((inputs["input_ids"][:, :2] == ids[:, :2]).all())


def test_the_gradient_reaches_only_the_scored_masked_noisy_positions() -> None:
    model = _model().train()
    kept: list[Tensor] = []

    def keep(module: Any, args: Any, kwargs: Any, output: Any) -> None:
        output.logits.retain_grad()
        kept.append(output.logits)

    model.network.register_forward_hook(keep, with_kwargs=True)
    seen: list[Tensor] = []
    model.network.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs["input_ids"]), with_kwargs=True
    )
    ids = _tokens()
    mask = torch.ones(B, L, dtype=torch.long)
    mask[0, -4:] = 0
    labels = ids.masked_fill(mask == 0, -100)
    labels[:, :3] = -100
    _loss(model, ids, 0, attention_mask=mask, labels=labels).backward()
    grad = kept[0].grad
    assert grad is not None
    touched = grad.abs().sum(-1) != 0  # [B, 2L]
    xt = seen[0][:, :L]
    scored_masked = (xt == MASK) & (labels != -100)
    assert not bool(touched[:, L:].any())  # the clean stream is never scored
    assert torch.equal(touched[:, :L], scored_masked)


# --- saving, configuration ------------------------------------------------------


def test_the_objective_is_saved_and_read_back(tmp_path: Path) -> None:
    # A model is saved without its method: the objective goes through its
    # configuration, the model through its files.
    model = _model(time_sampler=ClippedUniformTimeSampler(0.3, 0.8))
    config = to_config(model.objective)
    assert config == {
        "type": "block_diffusion",
        "block_size": 4,
        "time_sampler": to_config(ClippedUniformTimeSampler(0.3, 0.8)),
        "resample": False,
    }
    cast(DDiTModel, model.network).save_pretrained(tmp_path)
    reloaded = model.method.swap(objective=from_config(config, kind=Objective)).bind(
        DDiTModel.from_pretrained(tmp_path)
    )
    ids = _tokens()
    with torch.no_grad():
        assert torch.equal(_loss(reloaded, ids, 5), _loss(model, ids, 5))


def test_the_preset_is_the_released_layout() -> None:
    network = BD3LMConfig()
    method = bd3lm_method(mask_token_id=50257, block_size=4, time_range=None)
    assert network.time_conditioning is False
    assert (network.hidden_dim, network.n_blocks) == (768, 12)
    assert to_config(method.process) == {
        "type": "masked",
        "mask_token_id": 50257,
        "schedule": {"type": "log_linear", "eps": 0.0},
    }
    assert to_config(method.objective)["block_size"] == 4
    assert to_config(bd3lm_sampler(block_size=4)) == {
        "type": "block_diffusion",
        "block_size": 4,
        "reveal": "first_hitting",
        "time_grid": None,
        "top_p": None,
        "sampling_dtype": "float64",
    }


# --- the clipping variance ------------------------------------------------------------


class _PositionModel:
    """A stand-in whose negative log-likelihood at noisy position ``i`` is
    ``c_i * t_i``; with ``alpha(t) = 1 - t`` the weight ``1 / t`` cancels the
    time, so a block's loss per position is ``sum_{masked i} c_i / block_size``."""

    def __init__(self, c: Tensor) -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        self.representation = None
        self.c = c

    def predict(self, state: DiffusionState) -> Prediction:
        assert isinstance(state.t, Tensor)
        batch, n = state.x.shape
        t = state.t[:, : n // 2]
        log_probs = torch.zeros(batch, n, V)
        log_probs[:, : n // 2] = (-self.c * t)[..., None]
        return Prediction(log_probs=log_probs)


def test_the_clipping_variance_against_an_independent_computation() -> None:
    block_size, length = 4, 16
    c = torch.linspace(0.5, 2.0, length)
    model = _PositionModel(c)
    batches = [_tokens(3, length, seed=s) for s in range(4)]
    candidates = [(1e-3, 1.0), (0.3, 0.8)]
    variances = clipped_range_variance(
        model,
        batches,
        candidates,
        block_size=block_size,
        generator=torch.Generator().manual_seed(0),
    )
    # The sample variance over the batches of the batch loss, each batch with
    # its own draws, in the documented order: per candidate, per batch, the
    # sampler's B * num_blocks times, the permutation of the cells, the
    # corruption. The stand-in's loss is the sum of c_i over the masked
    # positions divided by the number of tokens.
    g = torch.Generator().manual_seed(0)
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
    for low, high in candidates:
        losses = []
        for ids in batches:
            cells = ids.shape[0] * (length // block_size)
            drawn = ClippedUniformTimeSampler(low, high).sample(
                cells, device=torch.device("cpu"), generator=g
            )
            order = torch.randperm(cells, generator=g)
            t = drawn[order].view(ids.shape[0], -1).repeat_interleave(block_size, 1)
            xt = process.corrupt(ids, t, generator=g).state.x
            losses.append(float(torch.where(xt == MASK, c.double(), 0.0).sum()))
            losses[-1] /= ids.numel()
        mean = sum(losses) / len(losses)
        expected = sum((v - mean) ** 2 for v in losses) / (len(losses) - 1)
        assert variances[(low, high)] == pytest.approx(expected, rel=1e-6)


def test_the_clipping_variance_restores_every_module_mode() -> None:
    model = _model().train()
    model.network.eval()  # a deliberately mixed model
    before = [m.training for m in model.modules()]
    clipped_range_variance(
        model,
        [_tokens(), _tokens(seed=2)],
        [(0.3, 0.8)],
        block_size=4,
        generator=torch.Generator().manual_seed(0),
    )
    assert [m.training for m in model.modules()] == before
    # Also when a batch fails midway.
    broken = _tokens()
    broken[0, 0] = MASK
    with pytest.raises(ValueError, match="mask token"):
        clipped_range_variance(
            model,
            [_tokens(), broken],
            [(0.3, 0.8)],
            block_size=4,
            generator=torch.Generator().manual_seed(0),
        )
    assert [m.training for m in model.modules()] == before
    assert model.objective.block_size == 4  # the model is not changed


def test_the_clipping_variance_needs_two_batches() -> None:
    g = torch.Generator().manual_seed(0)
    state = g.get_state()
    with pytest.raises(ValueError, match="at least two batches"):
        clipped_range_variance(
            _model(), [_tokens()], [(0.3, 0.8)], block_size=4, generator=g
        )
    assert torch.equal(g.get_state(), state)


def test_the_clipping_variance_checks_every_batch_first() -> None:
    g = torch.Generator().manual_seed(0)
    state = g.get_state()
    with pytest.raises(ValueError, match="whole number of blocks"):
        clipped_range_variance(
            _model(),
            [_tokens(), _tokens(4, 6)],
            [(0.3, 0.8)],
            block_size=4,
            generator=g,
        )
    assert torch.equal(g.get_state(), state)
