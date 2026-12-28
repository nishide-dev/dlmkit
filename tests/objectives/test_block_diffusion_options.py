"""The options of the block-diffusion objective: the clean stream's structure,
one time per block or per row, and the autoregressive term on the clean
stream with the weights of the two terms.

On a tiny DDiT with random weights on the CPU: the options and their
refusals, the structure the objective predicts under, the draws of a time per
row, the autoregressive term against its definition (hand-written counting
rules with padding and context), the weighted sum, the refusal of the block
likelihood bound, saving and reading back, and that a time per row and a
time per block estimate the same expectation.
"""

import inspect
import math
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import check_masked_bound, masked_diffusion_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import (
    block_diffusion_structure,
    block_ids,
    two_stream_structure,
)
from dlmkit.methods import BoundMethod, DiffusionMethod, bd3lm_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.objectives import BlockDiffusionObjective, Objective, keep_context
from dlmkit.parameterizations import SoftmaxParameterization, SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import from_config, to_config
from dlmkit.schedules import (
    ClippedUniformTimeSampler,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState, LossOutput, Prediction

V, MASK, B, L, S = 32, 31, 3, 8, 2
CPU = torch.device("cpu")


def _model(*, seed: int = 0, softmax: bool = True, **options: Any) -> BoundMethod:
    config = DDiTConfig(
        vocab_size=V,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=16,
        dropout=0.0,
    )
    model = DDiTModel(config).eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.3)
    components: dict[str, Any] = {"objective": BlockDiffusionObjective(S, **options)}
    if softmax:
        components["parameterization"] = SoftmaxParameterization()
    method = bd3lm_method(mask_token_id=MASK, block_size=S, time_range=None)
    return method.swap(**components).bind(model)


def _tokens(seed: int = 1) -> Tensor:
    return torch.randint(0, MASK, (B, L), generator=torch.Generator().manual_seed(seed))


def _capture(
    monkeypatch: pytest.MonkeyPatch, model: BoundMethod
) -> list[tuple[DiffusionState, Prediction]]:
    """Record every state the model predicts on, with its prediction."""
    seen: list[tuple[DiffusionState, Prediction]] = []
    predict = model.predict

    def recording(state: DiffusionState, **kwargs: Any) -> Prediction:
        prediction = predict(state, **kwargs)
        seen.append((state, prediction))
        return prediction

    monkeypatch.setattr(model, "predict", recording)
    return seen


def _run(model: BoundMethod, ids: Tensor, seed: int = 2, **batch: Any) -> LossOutput:
    return model(input_ids=ids, generator=torch.Generator().manual_seed(seed), **batch)


# --- the options and their refusals ---------------------------------------------------


def test_the_defaults_are_block_diffusion() -> None:
    objective = BlockDiffusionObjective(4)
    assert objective.clean_stream == "block_causal"
    assert objective.time_per == "block"
    assert objective.ar_weight == 0
    assert objective.diffusion_weight == 1
    assert objective.requires_prediction == ("log_probs",)
    assert BlockDiffusionObjective.requires_prediction == ("log_probs",)


def test_the_options_are_keyword_only() -> None:
    parameters = inspect.signature(BlockDiffusionObjective).parameters
    for name in ("clean_stream", "time_per", "ar_weight", "diffusion_weight"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError):
        BlockDiffusionObjective(4, None, False, "causal")  # ty: ignore[too-many-positional-arguments]  # the options are keyword-only


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"clean_stream": "token"}, "clean_stream"),
        ({"time_per": "position"}, "time_per"),
        ({"ar_weight": -0.5, "clean_stream": "causal"}, "ar_weight"),
        ({"ar_weight": math.inf, "clean_stream": "causal"}, "ar_weight"),
        ({"ar_weight": math.nan, "clean_stream": "causal"}, "ar_weight"),
        ({"diffusion_weight": -1.0}, "diffusion_weight"),
        ({"diffusion_weight": math.nan}, "diffusion_weight"),
    ],
)
def test_an_unknown_option_value_is_refused(
    options: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        BlockDiffusionObjective(4, **options)


@pytest.mark.parametrize("value", [True, "1", None])
def test_a_weight_that_is_not_a_number_is_refused(value: object) -> None:
    for name in ("ar_weight", "diffusion_weight"):
        with pytest.raises(TypeError, match=name):
            options: dict[str, Any] = {name: value}
            BlockDiffusionObjective(4, clean_stream="causal", **options)


def test_the_autoregressive_term_needs_a_causal_clean_stream() -> None:
    # Under the block-causal clean stream a clean position sees the later
    # positions of its block, so its output is not a next-token prediction.
    with pytest.raises(ValueError, match="causal"):
        BlockDiffusionObjective(4, ar_weight=1.0)
    BlockDiffusionObjective(4, clean_stream="causal")  # no term: accepted


def test_the_autoregressive_term_requires_logits() -> None:
    objective = BlockDiffusionObjective(4, clean_stream="causal", ar_weight=0.5)
    assert objective.requires_prediction == ("log_probs", "logits")
    assert BlockDiffusionObjective.requires_prediction == ("log_probs",)
    assert BlockDiffusionObjective(
        4, clean_stream="causal", ar_weight=0.0
    ).requires_prediction == ("log_probs",)


def test_subs_is_refused_with_the_autoregressive_term() -> None:
    with pytest.raises(IncompatibleComponentsError, match="logits"):
        _model(softmax=False, clean_stream="causal", ar_weight=1.0)
    with pytest.raises(IncompatibleComponentsError, match="logits"):
        # Refused when the method is built, before a model is known.
        DiffusionMethod(
            MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK),
            SUBSParameterization(),
            BlockDiffusionObjective(S, clean_stream="causal", ar_weight=1.0),
        )
    _model(softmax=False, clean_stream="causal")  # no term: SUBS is accepted


# --- the structure --------------------------------------------------------------------


@pytest.mark.parametrize("clean_stream", ["block_causal", "causal"])
def test_the_structure_of_the_clean_stream(
    monkeypatch: pytest.MonkeyPatch, clean_stream: str
) -> None:
    model = _model(clean_stream=clean_stream)
    seen = _capture(monkeypatch, model)
    _run(model, _tokens())
    structure = seen[0][0].attention_structure
    assert structure is not None
    if clean_stream == "block_causal":
        expected = block_diffusion_structure(L, S)
    else:
        expected = two_stream_structure(block_ids(L, S)[None], torch.arange(L)[None])
    assert structure.dtype == expected.dtype and torch.equal(structure, expected)


# --- a time per row -------------------------------------------------------------------


def _replay_row_times(
    model: BoundMethod,
    sampler: UniformTimeSampler,
    ids: Tensor,
    attention_mask: Tensor | None,
    target_mask: Tensor | None,
    seed: int,
) -> tuple[Tensor, Tensor, torch.Generator]:
    """The draws of a time per row, in their stated order: ``B`` times from
    the sampler, no permutation, then the corruption at each row's time."""
    g = torch.Generator().manual_seed(seed)
    drawn = sampler.sample(B, device=CPU, generator=g)
    t = drawn[:, None].expand(B, L)
    xt = model.process.corrupt(
        ids, t, attention_mask=attention_mask, generator=g
    ).state.x
    xt = keep_context(DiffusionState(x=xt, t=t), ids, target_mask).x
    return t, xt, g


@pytest.mark.parametrize("padded", [False, True])
def test_a_time_per_row_is_drawn_once_per_row_without_a_permutation(
    monkeypatch: pytest.MonkeyPatch, padded: bool
) -> None:
    sampler = UniformTimeSampler(eps=1e-3, independent_strata=True)
    model = _model(time_sampler=sampler, time_per="row")
    seen = _capture(monkeypatch, model)
    ids = _tokens()
    mask = None
    labels = ids.clone()
    labels[:, :1] = -100
    if padded:
        mask = torch.ones(B, L, dtype=torch.bool)
        mask[1, -3:] = False
        labels[~mask] = -100
    g = torch.Generator().manual_seed(4)
    model(input_ids=ids, attention_mask=mask, labels=labels, generator=g)
    state = seen[0][0]
    t, xt, replayed = _replay_row_times(model, sampler, ids, mask, labels != -100, 4)
    assert torch.equal(state.t[:, :L], t.to(state.t.dtype))
    assert torch.equal(state.x[:, :L], xt)
    # Every block of a row has the row's time.
    assert bool((state.t[:, :L] == state.t[:, :1]).all())
    # Nothing else is drawn: the generator is where the replay left it.
    assert torch.equal(g.get_state(), replayed.get_state())


def test_a_time_per_block_differs_between_the_blocks_of_a_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model()
    seen = _capture(monkeypatch, model)
    _run(model, _tokens())
    t = seen[0][0].t[:, :L].view(B, L // S, S)
    assert bool((t == t[..., :1]).all())  # one time per block
    assert not bool((t[:, :, 0] == t[:, :1, 0]).all())  # not one per row


# --- the autoregressive term ----------------------------------------------------------


def _hand_cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """``log sum_v exp(z_v) - z_target`` at each position, in float64."""
    z = logits.double()
    return z.logsumexp(-1) - z.gather(-1, targets[..., None])[..., 0]


def test_the_autoregressive_term_by_its_definition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Row 0: context at positions 0 and 1 (the term counts j = 2 .. 7; the
    # context may be conditioned on). Row 1: padding at 5 .. 7 (j = 1 .. 4).
    # Row 2: nothing special (j = 1 .. 7).
    model = _model(clean_stream="causal", ar_weight=1.0, diffusion_weight=1.0)
    seen = _capture(monkeypatch, model)
    ids = _tokens()
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[1, 5:] = False
    labels = ids.masked_fill(~mask, -100)
    labels[0, :2] = -100
    out = _run(model, ids, attention_mask=mask, labels=labels)
    counted = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    logits = seen[0][1].logits
    assert logits is not None
    # The clean half's output at j - 1 predicts the token at j.
    nll = _hand_cross_entropy(logits[:, L : 2 * L - 1], ids[:, 1:])
    expected = nll[counted[:, 1:]].mean()
    ar = out.metrics["ar_loss"]
    torch.testing.assert_close(ar.double(), expected, rtol=1e-6, atol=0.0)
    assert float(out.metrics["ar_loss_bits"]) == float(ar / math.log(2))
    assert int(counted.sum()) == 17


def test_a_padded_previous_position_is_not_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A scored position whose previous position is padding (left padding
    # followed by text) is not counted: padding is never conditioned on.
    model = _model(clean_stream="causal", ar_weight=1.0)
    seen = _capture(monkeypatch, model)
    ids = _tokens()
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[0, :3] = False
    out = _run(model, ids, attention_mask=mask)
    logits = seen[0][1].logits
    assert logits is not None
    nll = _hand_cross_entropy(logits[:, L : 2 * L - 1], ids[:, 1:])
    counted = mask[:, 1:] & mask[:, :-1]
    assert counted[0].tolist() == [False, False, False, True, True, True, True]
    torch.testing.assert_close(
        out.metrics["ar_loss"].double(), nll[counted].mean(), rtol=1e-6, atol=0.0
    )


def test_a_batch_without_a_counted_position_is_refused() -> None:
    model = _model(clean_stream="causal", ar_weight=1.0)
    ids = _tokens()
    labels = torch.full_like(ids, -100)
    labels[:, 0] = ids[:, 0]  # only the first position is scored
    with pytest.raises(ValueError, match="autoregressive"):
        _run(model, ids, labels=labels)


@pytest.mark.parametrize(
    ("ar_weight", "diffusion_weight"), [(1.0, 0.3), (0.25, 1.0), (1.0, 0.0), (2, 1)]
)
def test_the_loss_is_the_weighted_sum_of_the_two_means(
    ar_weight: float, diffusion_weight: float
) -> None:
    model = _model(
        clean_stream="causal", ar_weight=ar_weight, diffusion_weight=diffusion_weight
    )
    ids = _tokens()
    out = _run(model, ids)
    diffusion = out.metrics["diffusion_loss"]
    ar = out.metrics["ar_loss"]
    assert torch.equal(out.loss.detach(), diffusion_weight * diffusion + ar_weight * ar)
    # The diffusion term is the objective's term without the option: the
    # same draws, the same predictions of the noisy half.
    alone = _model(clean_stream="causal")
    assert torch.equal(_run(alone, ids).metrics["diffusion_loss"], diffusion)
    assert set(out.metrics) == {
        "diffusion_loss",
        "diffusion_loss_bits",
        "ar_loss",
        "ar_loss_bits",
    }


def test_without_the_term_the_metrics_are_those_of_block_diffusion() -> None:
    cases: list[dict[str, Any]] = [
        {},
        {"clean_stream": "causal"},
        {"diffusion_weight": 0.5},
    ]
    for options in cases:
        out = _run(_model(**options), _tokens())
        assert set(out.metrics) == {"diffusion_loss", "diffusion_loss_bits"}
    out = _run(_model(diffusion_weight=0.5), _tokens())
    assert torch.equal(out.loss.detach(), 0.5 * out.metrics["diffusion_loss"])


def test_the_autoregressive_term_uses_one_forward_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(clean_stream="causal", ar_weight=1.0)
    seen = _capture(monkeypatch, model)
    _run(model, _tokens())
    assert len(seen) == 1


# --- the likelihood bound -------------------------------------------------------------


def test_the_block_bound_refuses_a_causal_clean_stream() -> None:
    model = _model(clean_stream="causal")
    with pytest.raises(IncompatibleComponentsError, match="causal"):
        check_masked_bound(model.model, method=model.method, block_size=S)
    with pytest.raises(IncompatibleComponentsError, match="causal"):
        masked_diffusion_nelbo(
            model.model,
            _tokens(),
            method=model.method,
            num_time_samples=1,
            num_replicates=2,
            generator=torch.Generator().manual_seed(0),
            block_size=S,
        )
    # The block-causal clean stream, with a time per row, is accepted.
    model = _model(time_per="row")
    check_masked_bound(model.model, method=model.method, block_size=S)


# --- saving and reading back ----------------------------------------------------------


def test_the_options_are_saved_and_read_back(tmp_path: Path) -> None:
    objective = BlockDiffusionObjective(
        S,
        UniformTimeSampler(eps=1e-3, low_discrepancy=False),
        clean_stream="causal",
        time_per="row",
        ar_weight=1.0,
        diffusion_weight=0.3,
    )
    config = to_config(objective)
    assert config["clean_stream"] == "causal"
    assert config["time_per"] == "row"
    assert config["ar_weight"] == 1.0 and config["diffusion_weight"] == 0.3
    rebuilt = from_config(config, kind=Objective)
    assert isinstance(rebuilt, BlockDiffusionObjective)
    assert to_config(rebuilt) == config
    assert rebuilt.requires_prediction == ("log_probs", "logits")

    model = _model(
        time_sampler=UniformTimeSampler(eps=1e-3, low_discrepancy=False),
        clean_stream="causal",
        time_per="row",
        ar_weight=1.0,
        diffusion_weight=0.3,
    )
    # A model is saved without its method: the objective is read back from its
    # configuration.
    cast(DDiTModel, model.network).save_pretrained(tmp_path)
    reloaded = model.method.swap(
        objective=from_config(to_config(model.objective), kind=Objective)
    ).bind(DDiTModel.from_pretrained(tmp_path))
    assert to_config(reloaded.objective) == to_config(model.objective)
    ids = _tokens()
    with torch.no_grad():
        first, second = _run(model, ids, 5), _run(reloaded, ids, 5)
    assert torch.equal(first.loss, second.loss)
    assert first.metrics.keys() == second.metrics.keys()


# The defaults are left out of configurations, so a configuration written
# before the options existed is read with them. If a default ever changed,
# those configurations would silently change meaning: these tests must keep
# failing in that case.


def test_the_defaults_of_the_options_stay_those_of_block_diffusion() -> None:
    parameters = inspect.signature(BlockDiffusionObjective).parameters
    assert parameters["clean_stream"].default == "block_causal"
    assert parameters["time_per"].default == "block"
    assert type(parameters["ar_weight"].default) is int
    assert parameters["ar_weight"].default == 0
    assert type(parameters["diffusion_weight"].default) is int
    assert parameters["diffusion_weight"].default == 1
    assert BlockDiffusionObjective._config_omitted_defaults == (
        "clean_stream",
        "time_per",
        "ar_weight",
        "diffusion_weight",
    )
    assert to_config(BlockDiffusionObjective(4)).keys() == {
        "type",
        "block_size",
        "time_sampler",
        "resample",
    }


def test_a_configuration_without_the_options_is_block_diffusion() -> None:
    old = {"type": "block_diffusion", "block_size": S, "resample": False}
    objective = from_config(old, kind=Objective)
    assert isinstance(objective, BlockDiffusionObjective)
    assert (objective.clean_stream, objective.time_per) == ("block_causal", "block")
    assert (objective.ar_weight, objective.diffusion_weight) == (0, 1)


# --- a time per row and per block estimate the same expectation -----------------------


def test_a_time_per_row_and_per_block_estimate_the_same_expectation() -> None:
    # For a fixed batch both are unbiased estimators of the sum of the
    # blocks' terms when each row's time is uniform over the range whatever
    # its position (here permute_strata; a time per row is not permuted
    # otherwise): the expectation is linear, and sharing a time only
    # correlates the terms. Seeded; the tolerance is four standard errors of
    # the difference of the two sample means.
    samples = 400
    ids = _tokens()
    sampler = ClippedUniformTimeSampler(0.2, 1.0, permute_strata=True)
    means, variances = [], []
    for time_per in ("block", "row"):
        model = _model(time_sampler=sampler, time_per=time_per)
        g = torch.Generator().manual_seed(11 if time_per == "block" else 12)
        with torch.no_grad():
            losses = torch.stack(
                [
                    model(input_ids=ids, generator=g).loss.double()
                    for _ in range(samples)
                ]
            )
        means.append(losses.mean())
        variances.append(losses.var() / samples)
    difference = abs(float(means[0] - means[1]))
    assert difference <= 4.0 * math.sqrt(float(variances[0] + variances[1]))


def _stratum(t: Tensor, low: float, high: float, rows: int) -> Tensor:
    """The stratum of each time among ``rows`` equal strata of ``[low, high]``
    (a time within float32 rounding of a boundary may land on either side;
    the draws below are far from the boundaries in practice)."""
    unit = (t.double() - low) / (high - low)
    return (unit * rows).floor().clamp(0, rows - 1).long()


def _row_strata(
    monkeypatch: pytest.MonkeyPatch, sampler: Any, low: float, high: float
) -> Tensor:
    """The stratum of each row's time over 30 calls of a time per row on a
    fixed, non-exchangeable batch (row i repeats token i), ``[30, B]``."""
    model = _model(time_sampler=sampler, time_per="row")
    seen = _capture(monkeypatch, model)
    ids = torch.arange(B)[:, None].expand(B, L).contiguous()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _ in range(30):
            model(input_ids=ids, generator=g)
    return torch.stack([_stratum(state.t[:, 0], low, high, B) for state, _ in seen])


@pytest.mark.parametrize(
    ("sampler", "low", "high"),
    [
        (UniformTimeSampler(eps=1e-3, independent_strata=True), 1e-3, 1.0),
        (ClippedUniformTimeSampler(0.3, 0.8), 0.3, 0.8),
    ],
)
def test_a_time_per_row_keeps_independent_strata_in_row_order(
    monkeypatch: pytest.MonkeyPatch, sampler: Any, low: float, high: float
) -> None:
    # With independent strata and without permute_strata (the objective's
    # default distribution, and ClippedUniformTimeSampler's default) the
    # times come in stratum order and a time per row is not permuted: row i
    # always takes stratum i, as in MDLMObjective. For a fixed batch whose
    # rows are ordered by their content the expected loss then depends on
    # that order.
    strata = _row_strata(monkeypatch, sampler, low, high)
    assert bool((strata == torch.arange(B)).all())


def test_a_time_per_row_with_a_shared_offset_rotates_the_strata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The shared offset (low_discrepancy without independent_strata) gives
    # row i the stratum (k + i) mod B for a k drawn at each call, so each
    # row's time is uniform over the range whatever its position.
    strata = _row_strata(monkeypatch, UniformTimeSampler(eps=1e-3), 1e-3, 1.0)
    shift = (strata - torch.arange(B)) % B
    assert bool((shift == shift[:, :1]).all())
    for row in range(B):
        assert set(strata[:, row].tolist()) == set(range(B)), row


def test_a_time_per_row_with_permuted_strata_moves_every_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampler = UniformTimeSampler(eps=1e-3, independent_strata=True, permute_strata=True)
    strata = _row_strata(monkeypatch, sampler, 1e-3, 1.0)
    for row in range(B):
        assert set(strata[:, row].tolist()) == set(range(B)), row
