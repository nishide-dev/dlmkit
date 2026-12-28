"""``NemotronSigmaSampler``: its arguments, its checks, the arithmetic's
helpers, the presets and the distilled checkpoints. Its agreement with
the publisher's generation is in
``tests/models/ports/test_nemotron_sigma_generation.py``."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import pytest
import torch

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import (
    BoundMethod,
    nemotron_sigma_distilled_sampler,
    nemotron_sigma_method,
    nemotron_sigma_sampler,
)
from dlmkit.models import NemotronLabsSigmaConfig, NemotronLabsSigmaModel
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    NemotronSigmaNetworkConfig,
)
from dlmkit.processes import GaussianDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import NemotronSigmaSampler, nemotron_sigma
from dlmkit.schedules import LinearGaussianSchedule
from tests.samplers.networks import swapped

VOCAB = 50


def _model(**fields: Any) -> BoundMethod:
    config = NemotronLabsSigmaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        **fields,
    )
    torch.manual_seed(0)
    return nemotron_sigma_method().bind(NemotronLabsSigmaModel(config)).eval()


def _sigma(model: BoundMethod) -> NemotronLabsSigmaModel:
    return cast(NemotronLabsSigmaModel, model.network)


def _prompt(length: int = 5) -> torch.Tensor:
    return torch.arange(1, length + 1)[None] % VOCAB


def _sample(
    sampler: NemotronSigmaSampler,
    model: Any,
    seed: int = 0,
    **options: Any,
):
    prompt = options.pop("prompt_ids", _prompt())
    options.setdefault("seq_len", prompt.shape[1] + sampler.max_new_tokens)
    return sampler.sample_bound(
        model,
        prompt_ids=prompt,
        generator=torch.Generator().manual_seed(seed),
        **options,
    )


def _small(**options: Any) -> NemotronSigmaSampler:
    """Two steps per block, blocks of 4, 6 new tokens (two blocks)."""
    return NemotronSigmaSampler(2, block_length=4, max_new_tokens=6, **options)


def test_the_defaults_are_the_publishers_generate_defaults() -> None:
    sampler = NemotronSigmaSampler()
    assert (sampler.steps, sampler.method, sampler.block_length) == (32, "ddpm", 64)
    assert (sampler.score_temp, sampler.guidance_scale) == (0.75, 1.0)
    assert sampler.sampling_gamma_bounds is None
    assert sampler.max_new_tokens == 128


def test_the_sampler_round_trips_through_its_configuration() -> None:
    sampler = NemotronSigmaSampler(
        4,
        method="fresh_x0",
        block_length=32,
        score_temp=1.0,
        guidance_scale=2.0,
        sampling_gamma_bounds=(-3, 6),
        max_new_tokens=10,
    )
    config = to_config(sampler)
    assert config == {
        "type": "nemotron_sigma",
        "steps": 4,
        "method": "fresh_x0",
        "block_length": 32,
        "score_temp": 1.0,
        "guidance_scale": 2.0,
        "sampling_gamma_bounds": [-3.0, 6.0],
        "max_new_tokens": 10,
    }
    assert (
        to_config(NemotronSigmaSampler.from_config(json.loads(json.dumps(config))))
        == config
    )


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"steps": -1}, ValueError),
        ({"steps": 2.0}, TypeError),
        ({"method": "edm"}, ValueError),
        ({"block_length": 0}, ValueError),
        ({"score_temp": 0.0}, ValueError),
        ({"score_temp": math.inf}, ValueError),
        ({"guidance_scale": math.nan}, ValueError),
        ({"guidance_scale": True}, TypeError),
        ({"sampling_gamma_bounds": (6.0, -3.0)}, ValueError),
        ({"sampling_gamma_bounds": (-3.0,)}, ValueError),
        ({"sampling_gamma_bounds": (-3.0, math.inf)}, ValueError),
        ({"sampling_gamma_bounds": "ab"}, TypeError),
        ({"max_new_tokens": 0}, ValueError),
    ],
)
def test_arguments_out_of_range_are_refused(
    options: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        NemotronSigmaSampler(**options)


def test_there_is_no_step_form() -> None:
    with pytest.raises(ValueError, match="no step form"):
        NemotronSigmaSampler().scheduler_bound(_model())


def test_a_run_has_the_documented_calls_and_output() -> None:
    model = _model()
    for guidance, per_step in ((1.0, 1), (2.0, 2)):
        sampler = _small(guidance_scale=guidance)
        output = _sample(sampler, model)
        # Two blocks: the prompt's write, 3 steps per block, one block write.
        assert output.nfe == 1 + 2 * 3 * per_step + 1
        assert output.tokens.shape == (1, 5 + 6)
        assert torch.equal(output.tokens[:, :5], _prompt())
        assert output.lengths is None and output.final_state is None


def test_the_same_seed_repeats_and_another_seed_differs() -> None:
    model = _model()
    sampler = _small()
    first = _sample(sampler, model, 1).tokens
    assert torch.equal(_sample(sampler, model, 1).tokens, first)
    assert not torch.equal(_sample(sampler, model, 2).tokens, first)


def test_the_global_generator_is_neither_used_nor_read() -> None:
    model = _model()
    sampler = _small(guidance_scale=2.0)
    state = torch.random.get_rng_state()
    first = _sample(sampler, model, 3).tokens
    assert torch.equal(torch.random.get_rng_state(), state)
    torch.manual_seed(1234)
    torch.randn(7)
    assert torch.equal(_sample(sampler, model, 3).tokens, first)


def test_one_row_with_a_prompt_and_the_matching_length_is_required() -> None:
    model = _model()
    sampler = _small()
    with pytest.raises(ValueError, match="one row"):
        _sample(sampler, model, prompt_ids=_prompt().expand(2, 5))
    with pytest.raises(ValueError, match="needs a prompt"):
        sampler.sample_bound(model, batch_size=1, seq_len=6)
    with pytest.raises(ValueError, match="give seq_len 11"):
        _sample(sampler, model, seq_len=12)
    with pytest.raises(ValueError, match="outside the vocabulary"):
        _sample(sampler, model, prompt_ids=torch.tensor([[1, VOCAB]]))
    with pytest.raises(ValueError, match="prefix"):
        mask = torch.tensor([[False, True] + [False] * 9])
        sampler.sample_bound(
            model,
            prompt_ids=torch.ones(1, 11, dtype=torch.long),
            prompt_mask=mask,
            generator=torch.Generator(),
        )


def test_an_empty_prompt_is_refused_before_any_call() -> None:
    model = _model()
    sampler = _small()
    with mock.patch.object(model, "predict", side_effect=AssertionError("called")):
        with pytest.raises(ValueError, match="at least one token"):
            _sample(sampler, model, prompt_ids=torch.zeros(1, 0, dtype=torch.long))
        with pytest.raises(ValueError, match="at least one token"):
            sampler.sample_bound(
                model,
                prompt_ids=torch.ones(1, 6, dtype=torch.long),
                prompt_mask=torch.zeros(1, 6, dtype=torch.bool),
                generator=torch.Generator(),
            )


def test_a_run_past_max_position_embeddings_is_taken() -> None:
    """The returned sequence and its blocks may pass
    ``max_position_embeddings``, as in the publisher's generation; only the
    original context bounds them."""
    model = _model(max_position_embeddings=8)
    output = _sample(_small(), model)
    assert output.tokens.shape == (1, 11)


def test_padding_is_refused() -> None:
    with pytest.raises(IncompatibleComponentsError):
        _sample(
            _small(),
            _model(),
            attention_mask=torch.tensor([[0, 1, 1, 1, 1]]),
        )


def test_blocks_past_the_original_context_are_refused_before_any_call() -> None:
    """The last block is denoised whole: its positions must stay in the
    network's original context, though the returned ones are within
    ``max_position_embeddings``."""
    model = _model(max_position_embeddings=16384)
    sampler = NemotronSigmaSampler(1, block_length=64, max_new_tokens=10)
    prompt = torch.ones(1, 16384 - 63, dtype=torch.long)
    with pytest.raises(ValueError, match="original context"):
        _sample(sampler, model, prompt_ids=prompt)


@pytest.mark.parametrize(
    ("ends", "message"),
    [
        ((1.0, -1.0), "clean end below"),
        ((-3.0, math.nan), "finite"),
        ((-1600.0, 6.0), "rounds to 0"),
    ],
)
def test_noise_level_ends_the_grid_cannot_take_are_refused(
    ends: tuple[float, float], message: str
) -> None:
    model = _model()
    with torch.no_grad():
        _sigma(model).gamma_bounds.endpoint_values.copy_(torch.tensor(ends))
    with pytest.raises(ValueError, match=message):
        _sample(_small(), model)


def test_the_given_bounds_replace_the_learned_ends() -> None:
    model = _model()
    with torch.no_grad():
        _sigma(model).gamma_bounds.endpoint_values.copy_(torch.tensor([1.0, -1.0]))
    sampler = _small(sampling_gamma_bounds=(-3.0, 6.0))
    assert _sample(sampler, model).nfe == 8


def test_another_network_or_process_is_refused() -> None:
    model = swapped(_model(), process=GaussianDiffusion(LinearGaussianSchedule()))
    with pytest.raises(IncompatibleComponentsError, match="CosineGaussianSchedule"):
        _sample(_small(), model)


class _OtherNetwork(torch.nn.Module):
    """A network that declares every capability the sampler uses, but is
    not the Sigma network."""

    capabilities = nemotron_sigma._REQUIRED_NETWORK


def test_a_network_other_than_sigmas_is_refused() -> None:
    model = _model()
    stand_in = SimpleNamespace(
        network=_OtherNetwork(),
        process=model.process,
        representation=None,
        parameterization=model.parameterization,
        objective=model.objective,
        predict=model.predict,
    )
    with pytest.raises(IncompatibleComponentsError) as refusal:
        NemotronSigmaSampler().check(stand_in)  # ty: ignore[invalid-argument-type] - a stand-in model
    assert str(refusal.value) == (
        "NemotronSigmaSampler is the generation of the Nemotron-Labs-Sigma network "
        "and reads its embedding table and noise-level ends; the model's network "
        "is _OtherNetwork"
    )


def test_a_subclass_of_sigmas_network_is_taken() -> None:
    class Derived(NemotronLabsSigmaModel):
        pass

    base = _model()
    network = Derived(cast(NemotronLabsSigmaConfig, _sigma(base).config))
    network.load_state_dict(base.network.state_dict())
    derived = nemotron_sigma_method().bind(network).eval()
    assert type(derived.network) is Derived
    ours, theirs = _sample(_small(), derived), _sample(_small(), base)
    assert torch.equal(ours.tokens, theirs.tokens) and ours.nfe == theirs.nfe


def test_the_noise_levels_are_linear_from_the_noisy_end_in_float64() -> None:
    levels = nemotron_sigma._noise_levels(
        torch.tensor(-3.0, dtype=torch.float64),
        torch.tensor(6.0, dtype=torch.float64),
        4,
    )
    assert levels.dtype == torch.float64
    assert levels.tolist() == [6.0, 3.75, 1.5, -0.75, -3.0]


def test_the_ancestral_step_is_the_gaussian_posterior_mean_and_spread() -> None:
    """With ``alpha^2 = sigmoid(-gamma)``, the step from ``t`` to ``s`` is
    the mean and the standard deviation of ``q(z_s | z_t, x)``."""
    now = nemotron_sigma._level(torch.tensor([2.0], dtype=torch.float64))
    then = nemotron_sigma._level(torch.tensor([-1.0], dtype=torch.float64))
    z = torch.tensor([0.3], dtype=torch.float64)
    x = torch.tensor([-0.2], dtype=torch.float64)
    a_t, a_s = now.alpha, then.alpha
    s_t2, s_s2 = 1 - now.signal, 1 - then.signal
    a_ts = a_t / a_s
    s_ts2 = s_t2 - a_ts**2 * s_s2
    mean = a_ts * s_s2 / s_t2 * z + a_s * s_ts2 / s_t2 * x
    spread = (s_ts2 * s_s2 / s_t2).sqrt()
    zero = nemotron_sigma._ancestral(
        z, x, now, then, torch.zeros(1, dtype=torch.float64)
    )
    one = nemotron_sigma._ancestral(z, x, now, then, torch.ones(1, dtype=torch.float64))
    torch.testing.assert_close(zero, mean)
    torch.testing.assert_close(one - zero, spread)


def test_the_score_temperature_rescales_the_noise_and_remakes_the_clean_state() -> None:
    now = nemotron_sigma._level(torch.tensor([0.5], dtype=torch.float64))
    z = torch.tensor([[0.4, -1.0]], dtype=torch.float64)
    estimate = torch.tensor([[0.1, 0.2]])
    clean, noise = nemotron_sigma._clean_and_noise(z, estimate, now, 1.0)
    torch.testing.assert_close(now.alpha * clean + now.sigma * noise, z)
    tempered_clean, tempered = nemotron_sigma._clean_and_noise(z, estimate, now, 0.5)
    torch.testing.assert_close(tempered, noise / 0.5)
    torch.testing.assert_close(now.alpha * tempered_clean + now.sigma * tempered, z)


# --- the presets and the distilled checkpoints ------------------------------------


def test_the_preset_names_this_sampler_with_the_publishers_defaults() -> None:
    sampler = nemotron_sigma_sampler()
    assert isinstance(sampler, NemotronSigmaSampler)
    assert to_config(sampler) == to_config(NemotronSigmaSampler())


def _published_config(**fields: Any) -> dict[str, Any]:
    from tests.models.ports import sigma_cases

    config = sigma_cases.published_config(sigma_cases.BASE)
    config.update(fields)
    return config


_DISTILLED = {
    "native_family": "phased_dmd",
    "native_nfe": 2,
    "include_ar_head": True,
    "phased_dmd_training_config": None,
    "sampling_gamma_bounds": [-3.0, 6.0],
}


def test_the_distilled_preset_is_the_generation_of_those_checkpoints() -> None:
    assert to_config(nemotron_sigma_distilled_sampler(4)) == to_config(
        NemotronSigmaSampler(4, method="fresh_x0", block_length=32, score_temp=1.0)
    )


def _read(directory: Path) -> BoundMethod:
    network = NemotronLabsSigmaModel.from_pretrained(directory)
    return nemotron_sigma_method().bind(network)


def _distilled_checkpoint(directory: Path) -> BoundMethod:
    from safetensors.torch import save_file

    from tests.models.ports import sigma_cases

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(_published_config(**_DISTILLED)))
    tensors = sigma_cases.published_checkpoint(torch.float32, sigma_cases.BASE)
    tensors[sigma_cases.AR_HEAD] = sigma_cases.ar_head(sigma_cases.BASE)
    save_file(tensors, directory / "model.safetensors", metadata={"format": "pt"})
    return _read(directory)


def test_from_pretrained_of_a_distilled_checkpoint_keeps_its_generation(
    tmp_path: Path,
) -> None:
    model = _distilled_checkpoint(tmp_path)
    network = _sigma(model).config
    assert (network.native_family, network.native_nfe) == ("phased_dmd", 2)
    assert network.sampling_gamma_bounds == [-3.0, 6.0]
    assert to_config(nemotron_sigma_distilled_sampler(network.native_nfe)) == to_config(
        NemotronSigmaSampler(2, method="fresh_x0", block_length=32, score_temp=1.0)
    )


def _refused(model: BoundMethod, sampler: NemotronSigmaSampler, match: str) -> None:
    """``sampler`` is refused on ``model`` before any call of the model."""
    with (
        mock.patch.object(model, "predict", side_effect=AssertionError("called")),
        pytest.raises(IncompatibleComponentsError, match=match),
    ):
        sampler.sample_bound(
            model,
            prompt_ids=_prompt(),
            seq_len=5 + sampler.max_new_tokens,
            generator=torch.Generator().manual_seed(0),
        )


def test_a_distilled_network_refuses_another_number_of_steps(tmp_path: Path) -> None:
    """As the publisher's generation, whatever sampler is given, and after
    the model is saved and read back."""
    model = _distilled_checkpoint(tmp_path / "published")
    _sigma(model).save_pretrained(tmp_path / "saved")
    again = _read(tmp_path / "saved")
    assert _sigma(again).config.native_nfe == 2
    for each in (model, again):
        for steps in (1, 3, 32):
            for method in nemotron_sigma.METHODS:
                _refused(each, NemotronSigmaSampler(steps, method=method), "exactly 2")
        # The native number of steps is taken with every method, as the
        # publisher's generation takes it.
        for method in nemotron_sigma.METHODS:
            sampler = NemotronSigmaSampler(
                2, method=method, block_length=4, max_new_tokens=4
            )
            output = sampler.sample_bound(
                each,
                prompt_ids=_prompt(),
                seq_len=9,
                generator=torch.Generator().manual_seed(0),
            )
            assert output.nfe == 1 + 3


def test_another_network_refuses_fresh_x0(tmp_path: Path) -> None:
    model = _model()
    _refused(model, _small(method="fresh_x0"), "fresh_x0")
    _sigma(model).save_pretrained(tmp_path)
    _refused(_read(tmp_path), _small(method="fresh_x0"), "fresh_x0")


def test_the_network_configuration_sets_the_ends_a_sampler_does_not_give() -> None:
    """The sampler's ends, else the configuration's, else the learned ones."""
    model = _model()
    # Set on the built network: the configuration takes the published ends only.
    _sigma(model).config.sampling_gamma_bounds = [-2.0, 5.0]
    sampler = _small()
    network = nemotron_sigma._network(model)
    ends = [end.item() for end in sampler._ends(network, torch.device("cpu"))]
    assert ends == [-2.0, 5.0]
    given = _small(sampling_gamma_bounds=(-1.0, 4.0))
    assert [end.item() for end in given._ends(network, torch.device("cpu"))] == [
        -1.0,
        4.0,
    ]
    learned = _model()
    assert [
        end.item()
        for end in sampler._ends(nemotron_sigma._network(learned), torch.device("cpu"))
    ] == [end.item() for end in _sigma(learned).gamma_endpoints()]


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"native_family": "other", "native_nfe": 2}, ValueError),
        ({"native_family": "phased_dmd"}, ValueError),
        ({"native_nfe": 2}, ValueError),
        ({"native_family": "phased_dmd", "native_nfe": 0}, ValueError),
        ({"native_family": "phased_dmd", "native_nfe": 2.0}, TypeError),
        ({"sampling_gamma_bounds": [6.0, -3.0]}, ValueError),
        ({"sampling_gamma_bounds": [-3.0, math.nan]}, ValueError),
        ({"sampling_gamma_bounds": [-3.0]}, ValueError),
        ({"sampling_gamma_bounds": "ab"}, TypeError),
    ],
)
def test_the_network_configuration_refuses_other_generation_settings(
    fields: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        NemotronSigmaNetworkConfig(**fields)
