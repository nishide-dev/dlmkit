"""The samplers' shared call, output, randomness, configuration and checks."""

import json
import tempfile
from typing import Any

import pytest
import torch
from transformers.utils import ModelOutput

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLanguageModel, mdlm_config, sedd_config
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import (
    AnalyticScoreSampler,
    Canvas,
    ConfidenceUnmaskingSampler,
    ELFSampler,
    GaussianAncestralSampler,
    GaussianODESampler,
    InterpolatingAncestralSampler,
    MaskedAncestralSampler,
    Sampler,
    SamplerOutput,
    SamplingModel,
    StepSampler,
    default_sampler,
)
from dlmkit.schedules import LinearTimeGrid
from tests.support.golden_models import golden_model
from tests.support.golden_samplers import SAMPLERS, recording_predict

# One compatible case per recorded sampler.
CASE_OF = {
    "masked_reveal": "mdlm_ddit",
    "mdlm_preset": "mdlm_ddit",
    "masked_float64": "mdlm_ddit",
    "confidence": "mdlm_ddit",
    "interpolating": "uniform_transformer",
    "analytic_to_zero": "sedd_absorbing_transformer",
    "sedd_preset": "sedd_uniform_ddit",
    "analytic_float64": "sedd_absorbing_ddit",
    "ancestral": "gaussian_transformer",
    "ancestral_float64": "gaussian_velocity_ddit",
    "ode_euler": "gaussian_transformer",
    "ode_heun": "gaussian_velocity_ddit",
    "elf_preset": "elf",
    "elf_deterministic": "elf",
}


def _sample(sample: Any, model: Any, seed: int | None) -> SamplerOutput:
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return sample(model, batch_size=2, seq_len=8, generator=generator)


def _equal(first: SamplerOutput, second: SamplerOutput) -> bool:
    same = torch.equal(first.tokens, second.tokens)
    if first.final_state is None or second.final_state is None:
        return same and first.final_state is second.final_state
    return same and torch.equal(first.final_state, second.final_state)


@pytest.mark.parametrize("form", ["loop", "steps"])
@pytest.mark.parametrize("label", list(CASE_OF))
def test_every_draw_comes_from_the_generator(
    golden_case, label: str, form: str
) -> None:
    model = golden_model(golden_case(CASE_OF[label]))
    sampler = SAMPLERS[label]()
    sample = (
        sampler.sample
        if form == "loop"
        else StepSampler(sampler.scheduler(model)).sample
    )
    torch.manual_seed(1)
    before = torch.random.get_rng_state()
    first = _sample(sample, model, seed=7)
    # The global generator was not used.
    assert torch.equal(torch.random.get_rng_state(), before)
    # Perturbing it changes nothing.
    torch.manual_seed(12345)
    torch.rand(1000)
    second = _sample(sample, model, seed=7)
    assert _equal(first, second)
    # Another seed changes the sample (the comparison can fail).
    assert not _equal(first, _sample(sample, model, seed=8))


@pytest.mark.parametrize("label", ["masked_reveal", "ode_euler", "elf_preset"])
def test_without_a_generator_the_default_generator_is_used(
    golden_case, label: str
) -> None:
    model = golden_model(golden_case(CASE_OF[label]))
    sampler = SAMPLERS[label]()
    torch.manual_seed(3)
    first = _sample(sampler.sample, model, seed=None)
    torch.manual_seed(3)
    second = _sample(sampler.sample, model, seed=None)
    torch.manual_seed(4)
    third = _sample(sampler.sample, model, seed=None)
    assert _equal(first, second)
    assert not _equal(first, third)


def test_a_generator_on_another_device_is_rejected_before_any_call(golden_case) -> None:
    model = golden_model(golden_case("mdlm_ddit"))
    with (
        recording_predict(model) as states,
        pytest.raises(ValueError, match="generator"),
    ):
        MaskedAncestralSampler(LinearTimeGrid(2)).sample(
            model, batch_size=1, seq_len=4, generator=torch.Generator(), device="meta"
        )
    with pytest.raises(TypeError, match="generator"):
        MaskedAncestralSampler(LinearTimeGrid(2)).sample(
            model,
            batch_size=1,
            seq_len=4,
            generator=5,  # ty: ignore[invalid-argument-type] - on purpose
        )
    assert not states


def test_the_output_is_a_model_output(golden_case) -> None:
    model = golden_model(golden_case("gaussian_transformer"))
    out = SAMPLERS["ancestral"]().sample(
        model, batch_size=2, seq_len=8, generator=torch.Generator().manual_seed(0)
    )
    assert isinstance(out, ModelOutput)
    assert out.tokens is not None and out.tokens.shape == (2, 8)
    assert out.tokens.dtype == torch.long
    assert out.final_state is not None and out.final_state.shape == (2, 8, 8)
    assert out["nfe"] == 8
    discrete = SAMPLERS["masked_reveal"]().sample(
        golden_model(golden_case("mdlm_ddit")), batch_size=1, seq_len=4
    )
    assert discrete.final_state is None
    assert discrete.to_tuple() == (discrete.tokens, discrete.nfe)


def test_the_device_defaults_to_the_models(golden_case) -> None:
    model = golden_model(golden_case("mdlm_ddit"))
    out = SAMPLERS["masked_reveal"]().sample(model, batch_size=1, seq_len=4)
    assert out.tokens is not None and out.tokens.device == model.device


def test_training_modes_are_restored_and_no_gradient_is_kept(golden_case) -> None:
    model = golden_model(golden_case("mdlm_ddit"))
    model.train()
    model.network.eval()
    modes = {name: module.training for name, module in model.named_modules()}
    with recording_predict(model) as states:
        out = SAMPLERS["masked_reveal"]().sample(model, batch_size=1, seq_len=4)
    assert {name: module.training for name, module in model.named_modules()} == modes
    assert out.tokens is not None and not out.tokens.requires_grad
    assert states  # the model was called, in eval mode, without gradients


@pytest.mark.parametrize(
    ("arguments", "error", "match"),
    [
        ({}, ValueError, "batch_size and seq_len"),
        ({"batch_size": 2}, ValueError, "batch_size and seq_len"),
        ({"batch_size": 0, "seq_len": 4}, ValueError, "batch_size"),
        ({"batch_size": 2, "seq_len": 0}, ValueError, "seq_len"),
        ({"batch_size": 2.0, "seq_len": 4}, TypeError, "batch_size"),
        ({"batch_size": True, "seq_len": 4}, TypeError, "batch_size"),
    ],
)
def test_the_call_checks_its_arguments(
    golden_case, arguments: dict[str, Any], error: type[Exception], match: str
) -> None:
    model = golden_model(golden_case("mdlm_ddit"))
    for sample in (
        SAMPLERS["masked_reveal"]().sample,
        StepSampler(SAMPLERS["masked_reveal"]().scheduler(model)).sample,
    ):
        with recording_predict(model) as states, pytest.raises(error, match=match):
            sample(model, **arguments)
        assert not states


@pytest.mark.parametrize("label", list(SAMPLERS))
def test_samplers_round_trip_through_their_configuration(label: str) -> None:
    sampler = SAMPLERS[label]()
    config = to_config(sampler)
    # A sampler's name is unique among the samplers (the objective "elf" is
    # another component), so it is read with its kind.
    rebuilt = from_config(config, kind=Sampler)
    assert type(rebuilt) is type(sampler)
    assert to_config(rebuilt) == config
    assert Sampler.from_config(config).to_config() == config


def test_the_confidence_rule_is_kept_in_the_configuration() -> None:
    sampler = ConfidenceUnmaskingSampler(3, confidence="margin")
    config = to_config(sampler)
    assert config == {
        "type": "confidence_unmasking",
        "num_steps": 3,
        "confidence": "margin",
    }
    rebuilt = from_config(config)
    assert isinstance(rebuilt, ConfidenceUnmaskingSampler)
    assert rebuilt.confidence == "margin"
    assert ConfidenceUnmaskingSampler(3).confidence == "max_probability"


@pytest.mark.parametrize("label", list(CASE_OF))
def test_the_rebuilt_sampler_samples_like_the_original(golden_case, label: str) -> None:
    model = golden_model(golden_case(CASE_OF[label]))
    sampler = SAMPLERS[label]()
    rebuilt = Sampler.from_config(json.loads(json.dumps(to_config(sampler))))
    assert _equal(_sample(sampler.sample, model, 0), _sample(rebuilt.sample, model, 0))


def test_a_sampling_dtype_is_kept_by_name() -> None:
    first = MaskedAncestralSampler(LinearTimeGrid(2), sampling_dtype=torch.float64)
    second = MaskedAncestralSampler(LinearTimeGrid(2), sampling_dtype="float64")
    assert first.sampling_dtype == second.sampling_dtype == "float64"
    assert to_config(first) == to_config(second)


@pytest.mark.parametrize(
    ("build", "error", "match"),
    [
        (
            lambda: MaskedAncestralSampler(
                LinearTimeGrid(2),
                final_step="last",  # ty: ignore[invalid-argument-type] - on purpose
            ),
            ValueError,
            "final_step",
        ),
        (
            lambda: MaskedAncestralSampler(
                LinearTimeGrid(2, t_end=0.0), final_step="argmax"
            ),
            ValueError,
            "above 0",
        ),
        (
            lambda: MaskedAncestralSampler(
                LinearTimeGrid(2), sampling_dtype=torch.float16
            ),
            ValueError,
            "sampling_dtype",
        ),
        (
            lambda: MaskedAncestralSampler(
                object()  # ty: ignore[invalid-argument-type] - on purpose
            ),
            TypeError,
            "TimeGrid",
        ),
        (lambda: ConfidenceUnmaskingSampler(0), ValueError, "num_steps"),
        (
            lambda: ConfidenceUnmaskingSampler(
                2,
                confidence="entropy",  # ty: ignore[invalid-argument-type] - on purpose
            ),
            ValueError,
            "confidence",
        ),
        (
            lambda: InterpolatingAncestralSampler(LinearTimeGrid(2, t_start=0.5)),
            ValueError,
            "start at t = 1",
        ),
        (
            lambda: AnalyticScoreSampler(
                LinearTimeGrid(2, t_end=0.0), final_step="denoise"
            ),
            ValueError,
            "above 0",
        ),
        (
            lambda: AnalyticScoreSampler(
                LinearTimeGrid(2),
                final_step="x",  # ty: ignore[invalid-argument-type] - on purpose
            ),
            ValueError,
            "final_step",
        ),
        (
            lambda: GaussianAncestralSampler(
                LinearTimeGrid(2),
                float64_posterior=1,  # ty: ignore[invalid-argument-type] - on purpose
            ),
            TypeError,
            "bool",
        ),
        (
            lambda: GaussianODESampler(LinearTimeGrid(2), method="rk4"),
            ValueError,
            "method",
        ),
        (lambda: ELFSampler(2, gamma=-1.0, guidance_scale=1.0), ValueError, "gamma"),
        (lambda: ELFSampler(2, gamma=0.0, guidance_scale=1e39), ValueError, "float32"),
    ],
)
def test_constructors_check_their_arguments(
    build: Any, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        build()


@pytest.mark.parametrize(
    ("label", "case"),
    [
        ("masked_reveal", "uniform_transformer"),
        ("confidence", "gaussian_transformer"),
        ("interpolating", "sedd_absorbing_ddit"),
        ("analytic_to_zero", "mdlm_ddit"),
        ("ancestral", "mdlm_ddit"),
        ("ode_euler", "elf"),
        ("elf_preset", "gaussian_transformer"),
    ],
)
def test_incompatible_models_are_rejected_before_any_call(
    golden_case, label: str, case: str
) -> None:
    model = golden_model(golden_case(case))
    with recording_predict(model) as states, pytest.raises(IncompatibleComponentsError):
        SAMPLERS[label]().sample(model, batch_size=1, seq_len=4)
    assert not states


def test_presets_name_their_default_sampler() -> None:
    mdlm = mdlm_config(vocab_size=8, hidden_size=8, num_layers=1, num_heads=1)
    assert mdlm.sampler == to_config(
        MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5), final_step="argmax")
    )
    for graph in ("absorbing", "uniform"):
        sedd = sedd_config(
            graph=graph, vocab_size=8, hidden_size=8, num_layers=1, num_heads=1
        )
        assert sedd.sampler == to_config(
            AnalyticScoreSampler(LinearTimeGrid(1024, t_end=1e-5), final_step="denoise")
        )
    other = ConfidenceUnmaskingSampler(4)
    assert mdlm_config(vocab_size=8, sampler=other).sampler == to_config(other)


def test_the_default_sampler_is_saved_with_the_model() -> None:
    config = mdlm_config(
        vocab_size=8, hidden_size=8, num_layers=1, num_heads=1, cond_dim=8, dropout=0.0
    )
    model = DiffusionLanguageModel(config)
    assert isinstance(default_sampler(model), MaskedAncestralSampler)
    model.config.sampler = to_config(ConfidenceUnmaskingSampler(3))
    with tempfile.TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        reloaded = DiffusionLanguageModel.from_pretrained(directory)
    sampler = default_sampler(reloaded)
    assert isinstance(sampler, ConfidenceUnmaskingSampler)
    assert sampler.num_steps == 3
    out = sampler.sample(reloaded, batch_size=1, seq_len=3)
    assert out.nfe == 3


def test_a_model_without_a_default_sampler() -> None:
    config = mdlm_config(vocab_size=8, hidden_size=8, num_layers=1, num_heads=1)
    config.sampler = None
    with pytest.raises(ValueError, match="names no sampler"):
        default_sampler(DiffusionLanguageModel(config))


class CountingSampler(Sampler):
    """A sampler written by a user: whole loop, no step form."""

    requires_prediction = ("log_probs",)

    def __init__(self, num_steps: int = 2) -> None:
        self.num_steps = num_steps

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        x = model.process.sample_prior(
            (canvas.batch_size, canvas.seq_len),
            device=canvas.device,
            generator=generator,
        )
        return SamplerOutput(tokens=x, nfe=0)


def test_a_user_sampler_gets_the_shared_call_and_has_no_step_form(golden_case) -> None:
    model = golden_model(golden_case("mdlm_ddit"))
    out = CountingSampler().sample(model, batch_size=2, seq_len=3)
    assert out.tokens is not None and out.tokens.shape == (2, 3)
    with pytest.raises(NotImplementedError, match="no step form"):
        CountingSampler().scheduler(model)
    with pytest.raises(IncompatibleComponentsError, match="does not take a prompt"):
        CountingSampler().sample(model, prompt_ids=torch.tensor([[1]]), seq_len=3)


@pytest.mark.parametrize(
    ("first", "second", "current", "same"),
    [
        ("cpu", "cpu", 0, True),
        ("cpu", torch.device("cpu"), 0, True),
        ("cuda:0", "cuda:0", 0, True),
        ("cuda:0", "cuda:1", 0, False),
        ("cuda", "cuda:1", 1, True),
        ("cuda", "cuda:1", 0, False),
        ("cuda:1", "cuda", 1, True),
        ("cuda", "cuda", 0, True),
        ("cuda:0", "cpu", 0, False),
        ("mps", "mps:0", 0, True),
        ("meta", "cpu", 0, False),
    ],
)
def test_devices_are_compared_with_their_index(
    monkeypatch: pytest.MonkeyPatch, first: Any, second: Any, current: int, same: bool
) -> None:
    from dlmkit.samplers import base

    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    assert base.same_device(torch.device(first), torch.device(second)) is same


@pytest.mark.parametrize("form", ["loop", "steps"])
def test_a_canvas_longer_than_the_model_takes_is_refused_first(
    golden_case, form: str
) -> None:
    model = golden_model(golden_case("elf"))  # max_position_embeddings 16
    sampler = SAMPLERS["elf_preset"]()
    sample = (
        sampler.sample
        if form == "loop"
        else StepSampler(sampler.scheduler(model)).sample
    )
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()
    with recording_predict(model) as states, pytest.raises(ValueError, match="16"):
        sample(model, batch_size=1, seq_len=17, generator=generator)
    assert not states
    assert torch.equal(generator.get_state(), state)
    assert sample(model, batch_size=1, seq_len=16).tokens.shape == (1, 16)
