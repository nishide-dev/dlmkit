"""The one-step protocol and the generic loop: each built-in sampler's step
form, driven by ``StepSampler``, gives bit for bit what the sampler gives
(several seeds, with and without a prompt, with another number of steps);
an object written from scratch with only the protocol's required members runs
in the loop."""

from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.functional.masked import ancestral_step, unmask_probability
from dlmkit.samplers import (
    MaskedAncestralSampler,
    StepOutput,
    StepSampler,
    StepScheduler,
)
from dlmkit.schedules import LinearTimeGrid
from tests.golden import golden
from tests.support.golden_models import golden_model
from tests.support.golden_samplers import SAMPLERS, recording_predict, run

# One case per family, and the samplers each accepts.
CASES = {
    "mdlm_transformer": [
        "masked_reveal",
        "mdlm_preset",
        "masked_float64",
        "confidence",
        "interpolating",
    ],
    "sedd_absorbing_ddit": ["analytic_to_zero", "sedd_preset", "analytic_float64"],
    "uniform_ddit_time": ["interpolating"],
    "sedd_uniform_ddit": ["analytic_to_zero", "sedd_preset"],
    "gaussian_velocity_ddit": [
        "ancestral",
        "ancestral_float64",
        "ode_euler",
        "ode_heun",
    ],
    "elf": ["elf_preset", "elf_deterministic"],
}
PAIRS = [(name, label) for name, labels in CASES.items() for label in labels]
ABSORBING = [
    pair for pair in PAIRS if pair[0] in ("mdlm_transformer", "sedd_absorbing_ddit")
]


def _same(first: Any, second: Any) -> None:
    assert torch.equal(first.output.tokens, second.output.tokens)
    assert first.output.nfe == second.output.nfe
    assert torch.equal(first.call_times, second.call_times)
    if first.output.final_state is None:
        assert second.output.final_state is None
    else:
        assert torch.equal(first.output.final_state, second.output.final_state)
    assert torch.equal(first.generator_next, second.generator_next)
    for a, b in zip(first.calls, second.calls, strict=True):
        assert torch.equal(a.x, b.x)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(("name", "label"), PAIRS)
def test_step_form_equals_the_sampler(
    golden_case, name: str, label: str, seed: int
) -> None:
    model = golden_model(golden_case(name))
    sampler = SAMPLERS[label]()
    loop = StepSampler(sampler.scheduler(model))
    _same(run(sampler.sample, model, seed=seed), run(loop.sample, model, seed=seed))


def _prompt() -> dict[str, Any]:
    ids = torch.tensor([[5, 0, 0, 7, 0, 9], [1, 2, 0, 0, 3, 0]])
    mask = torch.tensor([[1, 0, 0, 1, 0, 1], [1, 1, 0, 0, 1, 0]], dtype=torch.bool)
    return {"prompt_ids": ids, "prompt_mask": mask}


@pytest.mark.parametrize(
    "prompt",
    [{"prompt_ids": torch.tensor([[4, 8, 15], [16, 23, 42]])}, _prompt()],
    ids=["prefix", "mask"],
)
@pytest.mark.parametrize(("name", "label"), ABSORBING)
def test_step_form_equals_the_sampler_with_a_prompt(
    golden_case, name: str, label: str, prompt: dict[str, Any]
) -> None:
    model = golden_model(golden_case(name))
    sampler = SAMPLERS[label]()
    seq_len = 6 if "prompt_mask" in prompt else 10
    loop = StepSampler(sampler.scheduler(model))
    first = run(sampler.sample, model, seq_len=seq_len, **prompt)
    second = run(loop.sample, model, seq_len=seq_len, **prompt)
    _same(first, second)


@pytest.mark.parametrize(
    ("name", "label", "steps"),
    [
        ("mdlm_transformer", "masked_reveal", 3),
        ("mdlm_transformer", "confidence", 2),
        ("mdlm_transformer", "interpolating", 5),
        ("sedd_absorbing_ddit", "sedd_preset", 3),
        ("gaussian_velocity_ddit", "ode_heun", 6),
        ("gaussian_velocity_ddit", "ancestral", 3),
        ("elf", "elf_preset", 2),
    ],
)
def test_num_inference_steps_gives_the_sampler_with_that_many_steps(
    golden_case, name: str, label: str, steps: int
) -> None:
    model = golden_model(golden_case(name))
    config: dict[str, Any] = SAMPLERS[label]().to_config()
    if "time_grid" in config:
        config["time_grid"]["num_steps"] = steps
    else:
        config["num_steps"] = steps
    sampler = type(SAMPLERS[label]()).from_config(config)
    loop = StepSampler(SAMPLERS[label]().scheduler(model), num_inference_steps=steps)
    _same(run(sampler.sample, model), run(loop.sample, model))


class PlainMaskedScheduler:
    """MDLM's step written with the protocol's required members only (no
    hooks): log-linear ``alpha``, the model called at the grid's times."""

    def __init__(self, mask_token_id: int, num_steps: int, eps: float = 1e-3) -> None:
        self.mask_token_id = mask_token_id
        self.num_steps = num_steps
        self.eps = eps
        self.timesteps = torch.empty(0)

    def set_timesteps(
        self, num_inference_steps: int | None = None, device: Any = None
    ) -> None:
        steps = num_inference_steps or self.num_steps
        grid = torch.linspace(1.0, 1e-3, steps + 1, device=device)
        self._alpha = 1 - (1 - self.eps) * grid
        self.timesteps = grid[:-1]
        self._index = 0

    def step(
        self,
        model_output: Tensor,
        timestep: Tensor,
        sample: Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> StepOutput | tuple[Tensor]:
        i = self._index
        self._index += 1
        b = sample.shape[0]
        if i == len(self.timesteps) - 1:
            p = torch.ones(b)
        else:
            p = unmask_probability(self._alpha[i + 1], self._alpha[i]).expand(b)
        x = ancestral_step(
            model_output, sample, p, self.mask_token_id, generator=generator
        )
        return StepOutput(prev_sample=x) if return_dict else (x,)


def test_a_scheduler_written_from_scratch_runs_in_the_loop(golden_case) -> None:
    case = golden_case("mdlm_ddit")
    model = golden_model(case)
    scheduler: StepScheduler = PlainMaskedScheduler(mask_token_id=63, num_steps=8)
    result = run(StepSampler(scheduler).sample, model)
    # The same method as the built-in sampler, so the recorded sample.
    golden.assert_matches(
        result.output.tokens, case.tensor("sample/masked_reveal/tokens"), what="tokens"
    )
    assert result.output.nfe == 8


def test_step_returns_a_tuple_without_return_dict(golden_case) -> None:
    model = golden_model(golden_case("mdlm_ddit"))
    scheduler = MaskedAncestralSampler(LinearTimeGrid(2)).scheduler(model)
    scheduler.set_timesteps()
    sample = model.process.sample_prior((1, 4), device=torch.device("cpu"))
    output = torch.zeros(1, 4, 64).log_softmax(-1)
    result = scheduler.step(output, scheduler.timesteps[0], sample, return_dict=False)
    assert isinstance(result, tuple)
    assert len(result) == 1
    assert result[0].shape == (1, 4)


def test_a_scheduler_is_rejected_on_an_incompatible_model(golden_case) -> None:
    from dlmkit.exceptions import IncompatibleComponentsError

    model = golden_model(golden_case("gaussian_transformer"))
    with pytest.raises(IncompatibleComponentsError):
        MaskedAncestralSampler(LinearTimeGrid(2)).scheduler(model)


def test_the_loop_rejects_a_model_without_the_schedulers_prediction(
    golden_case,
) -> None:
    from dlmkit.exceptions import IncompatibleComponentsError

    model = golden_model(golden_case("sedd_absorbing_ddit"))  # provides log_score only
    scheduler = PlainMaskedScheduler(mask_token_id=63, num_steps=2)
    with pytest.raises(IncompatibleComponentsError, match="log_probs"):
        StepSampler(scheduler).sample(model, batch_size=1, seq_len=4)


@pytest.mark.parametrize(
    ("built_for", "used_with", "label"),
    [
        ("mdlm_ddit", "mdlm_transformer", "masked_reveal"),
        ("mdlm_ddit", "mdlm_transformer", "confidence"),
        ("sedd_absorbing_ddit", "sedd_absorbing_transformer", "sedd_preset"),
        ("gaussian_transformer", "gaussian_velocity_ddit", "ode_heun"),
        ("gaussian_transformer", "gaussian_velocity_ddit", "ancestral"),
    ],
)
def test_a_step_form_refuses_a_model_it_was_not_built_for(
    golden_case, built_for: str, used_with: str, label: str
) -> None:
    first = golden_model(golden_case(built_for))
    second = golden_model(golden_case(used_with))
    loop = StepSampler(SAMPLERS[label]().scheduler(first))
    with (
        recording_predict(second) as states,
        pytest.raises(ValueError, match="built for another model"),
    ):
        loop.sample(second, batch_size=1, seq_len=4)
    assert not states


class OverwritingScheduler(PlainMaskedScheduler):
    """Writes token 7 at position 0 after every step, prompt or not."""

    def step(self, model_output, timestep, sample, *, generator=None, return_dict=True):
        out = super().step(model_output, timestep, sample, generator=generator)
        assert isinstance(out, StepOutput) and out.prev_sample is not None
        x = out.prev_sample.clone()
        x[:, 0] = 7
        return StepOutput(prev_sample=x)


class DeclaredOverwritingScheduler(OverwritingScheduler):
    supports_prompt = True


def test_the_loop_keeps_the_prompt_against_a_scheduler_that_overwrites_it(
    golden_case,
) -> None:
    model = golden_model(golden_case("mdlm_ddit"))
    prompt = torch.tensor([[3, 4], [5, 6]])
    with recording_predict(model) as states:
        out = StepSampler(DeclaredOverwritingScheduler(63, 4)).sample(
            model, prompt_ids=prompt, seq_len=6, generator=torch.Generator()
        )
    assert torch.equal(out.tokens[:, :2], prompt)
    for state in states:
        assert torch.equal(state.x[:, :2], prompt)


def test_the_loop_refuses_a_prompt_for_a_scheduler_that_does_not_declare_it(
    golden_case,
) -> None:
    from dlmkit.exceptions import IncompatibleComponentsError

    model = golden_model(golden_case("mdlm_ddit"))
    with pytest.raises(IncompatibleComponentsError, match="does not take a prompt"):
        StepSampler(OverwritingScheduler(63, 4)).sample(
            model, prompt_ids=torch.tensor([[3]]), seq_len=6
        )


class Interrupted(Exception):
    pass


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("mdlm_transformer", "masked_reveal"),
        ("mdlm_transformer", "confidence"),
        ("sedd_absorbing_ddit", "analytic_float64"),
        ("gaussian_velocity_ddit", "ode_heun"),
        ("gaussian_velocity_ddit", "ancestral"),
        ("elf", "elf_preset"),
    ],
)
def test_set_timesteps_resets_the_state_after_an_interrupted_run(
    golden_case, name: str, label: str
) -> None:
    model = golden_model(golden_case(name))
    sampler = SAMPLERS[label]()
    loop = StepSampler(sampler.scheduler(model))
    original = model.predict
    calls = 0

    def failing(state):
        nonlocal calls
        calls += 1
        if calls == 2:  # in the middle of the run (for Heun, between its two calls)
            raise Interrupted
        return original(state)

    model.__dict__["predict"] = failing
    try:
        with pytest.raises(Interrupted):
            loop.sample(model, batch_size=2, seq_len=8, generator=torch.Generator())
    finally:
        del model.__dict__["predict"]
    _same(run(sampler.sample, model), run(loop.sample, model))
