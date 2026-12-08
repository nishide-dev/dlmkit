"""``permute_strata``: which row takes which stratum with ``independent_strata``.

Without it (the default) row ``i`` takes stratum ``i``; with it the strata are
assigned to the rows by a permutation drawn from the generator at each call
(after the ``B`` draws within the strata), so each row's time is uniform over
the whole range whatever its position, while every call still has one time
in each stratum. A batch of one draws no permutation.

Tolerances of the statistical checks: ``Z`` standard errors, with ``Z = 5``,
the standard error computed from the number of draws (and the exact or the
sample standard deviation of one draw, as stated in each test).
"""

import math
from pathlib import Path

import pytest
import torch

from dlmkit.objectives import BlockDiffusionObjective, MDLMObjective
from dlmkit.objectives.base import Objective
from dlmkit.registry import ComponentConfigError, from_config, to_config
from dlmkit.schedules.time_samplers import (
    ClippedUniformTimeSampler,
    TimeSampler,
    UniformTimeSampler,
    _independent_strata_times,
)

EPS = 1e-3
CPU = torch.device("cpu")
Z = 5.0


def _uniform(permute: bool = True) -> UniformTimeSampler:
    return UniformTimeSampler(eps=EPS, independent_strata=True, permute_strata=permute)


def _range(sampler: TimeSampler) -> tuple[float, float]:
    if isinstance(sampler, ClippedUniformTimeSampler):
        return sampler.low, sampler.high
    assert isinstance(sampler, UniformTimeSampler)
    return sampler.eps, 1.0


SAMPLERS = {
    "uniform": lambda permute: _uniform(permute),
    "clipped": lambda permute: ClippedUniformTimeSampler(
        0.2, 0.9, permute_strata=permute
    ),
}


# --- Construction and refusals --------------------------------------------------------


def test_the_default_is_the_batch_order() -> None:
    assert UniformTimeSampler().permute_strata is False
    assert UniformTimeSampler(independent_strata=True).permute_strata is False
    assert ClippedUniformTimeSampler(0.3, 0.8).permute_strata is False


@pytest.mark.parametrize("value", ["random", "true", 1, 0, None])
def test_a_value_other_than_a_bool_is_refused(value: object) -> None:
    with pytest.raises(TypeError, match="permute_strata must be a bool"):
        UniformTimeSampler(
            independent_strata=True,
            permute_strata=value,  # ty: ignore[invalid-argument-type]  # wrong on purpose
        )
    with pytest.raises(TypeError, match="permute_strata must be a bool"):
        ClippedUniformTimeSampler(
            0.3,
            0.8,
            permute_strata=value,  # ty: ignore[invalid-argument-type]  # wrong on purpose
        )


def test_permuting_needs_independent_strata() -> None:
    # The shared offset already gives each row a uniform time, and without
    # low_discrepancy there are no strata to assign.
    with pytest.raises(ValueError, match="permute_strata needs"):
        UniformTimeSampler(permute_strata=True)
    with pytest.raises(ValueError, match="permute_strata needs"):
        UniformTimeSampler(low_discrepancy=False, permute_strata=True)
    with pytest.raises(ValueError, match="permute_strata needs"):
        ClippedUniformTimeSampler(
            0.3, 0.8, independent_strata=False, permute_strata=True
        )
    with pytest.raises(ValueError, match="independent_strata needs"):
        ClippedUniformTimeSampler(
            0.3,
            0.8,
            low_discrepancy=False,
            independent_strata=True,
            permute_strata=True,
        )


def test_batch_order_is_accepted_with_every_mode() -> None:
    for low_discrepancy, independent in ((False, False), (True, False), (True, True)):
        UniformTimeSampler(
            low_discrepancy=low_discrepancy,
            independent_strata=independent,
            permute_strata=False,
        )
        ClippedUniformTimeSampler(
            0.3,
            0.8,
            low_discrepancy=low_discrepancy,
            independent_strata=independent,
            permute_strata=False,
        )


# --- The draws ------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [2, 8, 33])
def test_permuted_matches_the_formula_with_the_generators_draws(
    batch_size: int,
) -> None:
    generator = torch.Generator().manual_seed(1)
    t = _uniform().sample(batch_size, device=CPU, generator=generator)
    after = torch.rand(4, generator=generator)

    reference = torch.Generator().manual_seed(1)
    u = torch.rand(batch_size, generator=reference).double()
    order = torch.randperm(batch_size, generator=reference).double()
    expected = (EPS + (1 - EPS) * (order + u) / batch_size).float()
    assert t.dtype == torch.float32
    assert torch.equal(t, expected)
    assert torch.equal(after, torch.rand(4, generator=reference))


def test_clipped_permuted_matches_the_formula() -> None:
    generator = torch.Generator().manual_seed(2)
    t = ClippedUniformTimeSampler(0.2, 0.9, permute_strata=True).sample(
        8, device=CPU, generator=generator
    )
    reference = torch.Generator().manual_seed(2)
    u = torch.rand(8, generator=reference).double()
    order = torch.randperm(8, generator=reference).double()
    assert torch.equal(t, (0.2 + (0.9 - 0.2) * (order + u) / 8).float())
    assert torch.equal(generator.get_state(), reference.get_state())


@pytest.mark.parametrize("batch_size", [2, 8, 64])
def test_explicit_batch_is_the_default_bit_for_bit(batch_size: int) -> None:
    for make in (
        lambda: UniformTimeSampler(
            eps=EPS, independent_strata=True, permute_strata=False
        ),
        lambda: ClippedUniformTimeSampler(0.45, 0.95, permute_strata=False),
    ):
        default = make()
        first, second = (
            torch.Generator().manual_seed(3),
            torch.Generator().manual_seed(3),
        )
        implicit = (
            UniformTimeSampler(eps=EPS, independent_strata=True)
            if isinstance(default, UniformTimeSampler)
            else ClippedUniformTimeSampler(0.45, 0.95)
        )
        assert torch.equal(
            default.sample(batch_size, device=CPU, generator=first),
            implicit.sample(batch_size, device=CPU, generator=second),
        )
        assert torch.equal(first.get_state(), second.get_state())


def test_permuting_draws_one_more_permutation() -> None:
    # Different draws from the same seed: the times and the generator's state.
    first, second = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
    batch = _uniform(False).sample(8, device=CPU, generator=first)
    random = _uniform(True).sample(8, device=CPU, generator=second)
    assert not torch.equal(first.get_state(), second.get_state())
    # The draws within the strata are the same; only the assignment differs.
    position_batch = ((batch.double() - EPS) / (1 - EPS) * 8) % 1
    position_random = ((random.double() - EPS) / (1 - EPS) * 8) % 1
    assert torch.allclose(position_batch, position_random, atol=1e-5)


@pytest.mark.parametrize("name", list(SAMPLERS))
def test_a_batch_of_one_draws_no_permutation(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both settings give the same time and leave the generator in the same
    # state as one uniform draw, without calling torch.randperm at all.
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a batch of one must not draw a permutation")

    monkeypatch.setattr(torch, "randperm", refuse)
    times, states = [], []
    for permute in (False, True):
        generator = torch.Generator().manual_seed(5)
        times.append(SAMPLERS[name](permute).sample(1, device=CPU, generator=generator))
        states.append(generator.get_state())
    reference = torch.Generator().manual_seed(5)
    u = torch.rand(1, generator=reference).double()
    low, high = _range(SAMPLERS[name](False))
    assert torch.equal(times[0], times[1])
    assert torch.equal(times[0], (low + (high - low) * u).float())
    assert torch.equal(states[0], states[1])
    assert torch.equal(states[0], reference.get_state())


def test_reproducible_with_a_seeded_generator() -> None:
    sampler = _uniform()
    first = sampler.sample(16, device=CPU, generator=torch.Generator().manual_seed(6))
    second = sampler.sample(16, device=CPU, generator=torch.Generator().manual_seed(6))
    other = sampler.sample(16, device=CPU, generator=torch.Generator().manual_seed(7))
    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def test_the_global_generator_is_used_without_one() -> None:
    torch.manual_seed(8)
    first = _uniform().sample(16, device=CPU)
    torch.manual_seed(8)
    second = _uniform().sample(16, device=CPU)
    assert torch.equal(first, second)


def test_clipped_with_high_one_equals_uniform_when_permuted() -> None:
    first, second = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
    uniform = _uniform().sample(12, device=CPU, generator=first)
    clipped = ClippedUniformTimeSampler(EPS, 1.0, permute_strata=True).sample(
        12, device=CPU, generator=second
    )
    assert torch.equal(uniform, clipped)
    assert torch.equal(first.get_state(), second.get_state())


# --- The joint stratification is kept -------------------------------------------------


@pytest.mark.parametrize("batch_size", [2, 7, 64])
def test_each_call_has_one_time_in_each_stratum_before_rounding(
    batch_size: int,
) -> None:
    generator = torch.Generator().manual_seed(10)
    for _ in range(50):
        draws = torch.rand(batch_size, generator=generator)
        strata = torch.randperm(batch_size, generator=generator)
        t = _independent_strata_times(draws, EPS, strata)
        stratum = torch.floor((t - EPS) / (1 - EPS) * batch_size)
        assert torch.equal(stratum, strata.double())


@pytest.mark.parametrize("name", list(SAMPLERS))
def test_the_returned_times_cover_every_stratum(name: str) -> None:
    # Times near a boundary may round across it, so the strata are read from
    # the times with a small allowance; with this seed none does.
    sampler = SAMPLERS[name](True)
    low, high = _range(sampler)
    generator = torch.Generator().manual_seed(11)
    for _ in range(200):
        t = sampler.sample(16, device=CPU, generator=generator).double()
        stratum = torch.floor((t - low) / (high - low) * 16).clamp(0, 15)
        assert torch.equal(torch.sort(stratum).values, torch.arange(16.0))


# --- Each row's time ------------------------------------------------------------------


def _rows(
    sampler: TimeSampler, batch_size: int, num_calls: int, seed: int
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.stack(
        [
            sampler.sample(batch_size, device=CPU, generator=generator)
            for _ in range(num_calls)
        ]
    ).double()


@pytest.mark.parametrize("name", list(SAMPLERS))
def test_each_row_s_expected_time_is_the_full_range_mean_with_random(name: str) -> None:
    # Exact standard deviation of one time: (high - low) / sqrt(12).
    batch_size, num_calls = 8, 20_000
    sampler = SAMPLERS[name](True)
    low, high = _range(sampler)
    t = _rows(sampler, batch_size, num_calls, seed=12)
    tolerance = Z * (high - low) / math.sqrt(12) / math.sqrt(num_calls)
    mean = (low + high) / 2
    assert torch.allclose(
        t.mean(0), torch.full((batch_size,), mean, dtype=torch.float64), atol=tolerance
    )
    # Each row takes each stratum equally often.
    strata = torch.floor((t - low) / (high - low) * batch_size).clamp(0, batch_size - 1)
    p = 1 / batch_size
    for row in range(batch_size):
        counts = torch.bincount(strata[:, row].long(), minlength=batch_size)
        assert torch.allclose(
            counts.double() / num_calls,
            torch.full((batch_size,), p, dtype=torch.float64),
            atol=Z * math.sqrt(p * (1 - p) / num_calls),
        ), row


@pytest.mark.parametrize("name", list(SAMPLERS))
def test_each_row_s_expected_time_depends_on_its_row_with_batch(name: str) -> None:
    # Exact standard deviation of one time: the stratum's width / sqrt(12).
    batch_size, num_calls = 8, 20_000
    sampler = SAMPLERS[name](False)
    low, high = _range(sampler)
    t = _rows(sampler, batch_size, num_calls, seed=13)
    width = (high - low) / batch_size
    tolerance = Z * width / math.sqrt(12) / math.sqrt(num_calls)
    expected = low + width * (torch.arange(batch_size, dtype=torch.float64) + 0.5)
    assert torch.allclose(t.mean(0), expected, atol=tolerance)


# --- A stand-in loss of a fixed, ordered batch ----------------------------------------


def _stand_in_losses(
    sampler: TimeSampler, difficulty: torch.Tensor, num_calls: int, seed: int
) -> torch.Tensor:
    """Per call, the loss mean_i(theta a_i t_i) at theta = 1 of equal-length rows
    that differ only in difficulty ``a_i``, and its gradient in theta, computed
    by autograd (the two are equal)."""
    generator = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(num_calls):
        t = sampler.sample(difficulty.numel(), device=CPU, generator=generator)
        theta = torch.ones((), dtype=torch.float64, requires_grad=True)
        loss = (theta * difficulty * t.double()).mean()
        (gradient,) = torch.autograd.grad(loss, theta)
        assert torch.equal(gradient, loss.detach())
        losses.append(loss.detach())
    return torch.stack(losses)


@pytest.mark.parametrize("name", list(SAMPLERS))
@pytest.mark.parametrize("descending", [False, True])
def test_an_ordered_batch_is_biased_in_batch_order_and_not_when_permuted(
    name: str, descending: bool
) -> None:
    # Exact expectations: full range, mean(a) (low + high) / 2; the batch
    # order, mean_i(a_i (low + width (i + 1/2))). The tolerance is Z standard
    # errors from the sample standard deviation and the number of calls.
    batch_size, num_calls = 8, 5_000
    difficulty = torch.arange(1, batch_size + 1, dtype=torch.float64) / batch_size
    if descending:
        difficulty = difficulty.flip(0)
    low, high = _range(SAMPLERS[name](False))
    width = (high - low) / batch_size
    full = float(difficulty.mean()) * (low + high) / 2
    centres = low + width * (torch.arange(batch_size, dtype=torch.float64) + 0.5)
    ordered = float((difficulty * centres).mean())

    batch = _stand_in_losses(SAMPLERS[name](False), difficulty, num_calls, seed=14)
    random = _stand_in_losses(SAMPLERS[name](True), difficulty, num_calls, seed=14)
    batch_tolerance = Z * float(batch.std()) / math.sqrt(num_calls)
    random_tolerance = Z * float(random.std()) / math.sqrt(num_calls)
    assert abs(float(batch.mean()) - ordered) < batch_tolerance
    assert abs(ordered - full) > 10 * batch_tolerance
    assert abs(float(random.mean()) - full) < random_tolerance


# --- Serialization --------------------------------------------------------------------


def test_the_default_is_not_written() -> None:
    # Configurations written before the option existed stay the same, so the
    # hash of a saved model's configuration does not change.
    assert to_config(UniformTimeSampler(eps=EPS, independent_strata=True)) == {
        "type": "uniform",
        "eps": EPS,
        "low_discrepancy": True,
        "independent_strata": True,
    }
    assert to_config(ClippedUniformTimeSampler(0.3, 0.8, permute_strata=False)) == {
        "type": "clipped_uniform",
        "low": 0.3,
        "high": 0.8,
        "low_discrepancy": True,
        "independent_strata": True,
    }


@pytest.mark.parametrize("name", list(SAMPLERS))
def test_random_is_written_and_read_back(name: str) -> None:
    sampler = SAMPLERS[name](True)
    config = to_config(sampler)
    assert config["permute_strata"] is True
    rebuilt = TimeSampler.from_config(config)
    assert type(rebuilt) is type(sampler)
    assert isinstance(rebuilt, UniformTimeSampler | ClippedUniformTimeSampler)
    assert rebuilt.permute_strata is True
    assert to_config(rebuilt) == config
    first, second = torch.Generator().manual_seed(15), torch.Generator().manual_seed(15)
    assert torch.equal(
        sampler.sample(8, device=CPU, generator=first),
        rebuilt.sample(8, device=CPU, generator=second),
    )


def test_a_configuration_without_the_argument_reads_as_batch_order() -> None:
    old = {
        "type": "uniform",
        "eps": EPS,
        "low_discrepancy": True,
        "independent_strata": True,
    }
    sampler = TimeSampler.from_config(old)
    assert isinstance(sampler, UniformTimeSampler)
    assert sampler.permute_strata is False
    explicit = TimeSampler.from_config({**old, "permute_strata": False})
    assert isinstance(explicit, UniformTimeSampler)
    assert explicit.permute_strata is False
    assert to_config(explicit) == old


def test_an_invalid_value_in_a_configuration_is_refused() -> None:
    with pytest.raises(ComponentConfigError, match="permute_strata"):
        from_config({"type": "uniform", "permute_strata": True}, kind=TimeSampler)
    with pytest.raises(ComponentConfigError, match="permute_strata"):
        from_config(
            {"type": "uniform", "independent_strata": True, "permute_strata": "yes"},
            kind=TimeSampler,
        )


@pytest.mark.parametrize(
    "objective",
    [
        MDLMObjective(_uniform()),
        BlockDiffusionObjective(4, _uniform()),
        BlockDiffusionObjective(
            4, ClippedUniformTimeSampler(0.45, 0.95, permute_strata=True)
        ),
    ],
)
def test_a_nested_sampler_keeps_the_setting(objective: Objective) -> None:
    config = to_config(objective)
    nested = config["time_sampler"]
    assert isinstance(nested, dict) and nested["permute_strata"] is True
    rebuilt = Objective.from_config(config)
    assert isinstance(rebuilt, MDLMObjective | BlockDiffusionObjective)
    sampler = rebuilt.time_sampler
    assert isinstance(sampler, UniformTimeSampler | ClippedUniformTimeSampler)
    assert sampler.permute_strata is True


def test_a_saved_model_keeps_the_setting(tmp_path: Path) -> None:
    from dlmkit.models import DiffusionLanguageModel, mdlm_config

    config = mdlm_config(
        vocab_size=16,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        objective=MDLMObjective(_uniform()),
    )
    DiffusionLanguageModel(config).save_pretrained(tmp_path)
    reloaded = DiffusionLanguageModel.from_pretrained(tmp_path)
    objective = reloaded.objective
    assert isinstance(objective, MDLMObjective)
    sampler = objective.time_sampler
    assert isinstance(sampler, UniformTimeSampler)
    assert sampler.permute_strata is True


# --- Through the objectives -----------------------------------------------------------


def test_mdlm_with_permuted_strata_changes_only_multi_row_batches() -> None:
    from dlmkit.models import DiffusionLanguageModel, mdlm_config

    torch.manual_seed(0)
    model = DiffusionLanguageModel(
        mdlm_config(
            vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, dropout=0.0
        )
    )
    x = torch.randint(0, 15, (4, 8), generator=torch.Generator().manual_seed(1))

    def loss(permute: bool, rows: int) -> tuple[float, torch.Tensor]:
        model.swap(objective=MDLMObjective(_uniform(permute)))
        generator = torch.Generator().manual_seed(2)
        value = model(input_ids=x[:rows], generator=generator).loss.item()
        return value, generator.get_state()

    single_batch, single_random = loss(False, 1), loss(True, 1)
    assert single_batch[0] == single_random[0]
    assert torch.equal(single_batch[1], single_random[1])
    many_batch, many_random = loss(False, 4), loss(True, 4)
    assert many_batch[0] != many_random[0]
    assert not torch.equal(many_batch[1], many_random[1])


# --- Guards of the omitted default ---------------------------------------------------
# permute_strata=False is not written to configurations, so every configuration
# that lacks the argument (all those written before it existed, and every one
# written since with the default) is read with the current default. If the
# default ever changed, those configurations would silently change meaning:
# these tests must keep failing in that case.


def test_the_default_of_permute_strata_stays_false() -> None:
    import inspect

    for cls in (UniformTimeSampler, ClippedUniformTimeSampler):
        parameter = inspect.signature(cls).parameters["permute_strata"]
        assert parameter.default is False, cls.__name__
        assert cls._config_omitted_defaults == ("permute_strata",)


@pytest.mark.parametrize(
    ("old", "explicit"),
    [
        (
            {"type": "uniform", "eps": EPS, "independent_strata": True},
            UniformTimeSampler(eps=EPS, independent_strata=True, permute_strata=False),
        ),
        (
            {"type": "clipped_uniform", "low": 0.45, "high": 0.95},
            ClippedUniformTimeSampler(0.45, 0.95, permute_strata=False),
        ),
    ],
)
def test_an_old_configuration_draws_in_batch_order(
    old: dict[str, object], explicit: TimeSampler
) -> None:
    sampler = TimeSampler.from_config(old)
    low, high = _range(explicit)
    for batch_size in (2, 8):
        first = torch.Generator().manual_seed(16)
        second = torch.Generator().manual_seed(16)
        t = sampler.sample(batch_size, device=CPU, generator=first)
        assert torch.equal(t, explicit.sample(batch_size, device=CPU, generator=second))
        assert torch.equal(first.get_state(), second.get_state())
        # Batch order, from the recorded formula: row i in stratum i.
        reference = torch.Generator().manual_seed(16)
        u = torch.rand(batch_size, generator=reference).double()
        index = torch.arange(batch_size, dtype=torch.float64)
        expected = (low + (high - low) * (index + u) / batch_size).float()
        assert torch.equal(t, expected)
