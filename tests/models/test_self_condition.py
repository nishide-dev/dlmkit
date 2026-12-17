"""Self-conditioning: the per-position state field ``self_condition`` and the
network capability ``"self_condition"``.

``predict`` passes the field to a network that declares the capability, only
when the field is set; it refuses a state that carries it for any other
network, and the cache of a clean prefix refuses it.
"""

import dataclasses
from typing import Any, cast

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DDiTModel, DiffusionLanguageModel, ELFModel
from dlmkit.models.diffusion_language_model.modeling_diffusion_language_model import (
    check_assembly,
)
from dlmkit.models.presets import bd3lm_config, mdlm_config
from dlmkit.objectives import ELFObjective, ELFState
from dlmkit.protocols import NETWORK_CAPABILITIES, _effective_capabilities
from dlmkit.samplers import ELFSampler, ELFScheduler, StepSampler
from dlmkit.types import DiffusionState

V = 32
SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}
B, L, W = 2, 8, 5


class _SelfConditionedDDiT(DDiTModel):
    """A DDiT that takes a self-conditioning input and adds a fixed function of
    it to its output, recording what it received."""

    received: list[Tensor | None]

    @property
    def capabilities(self) -> tuple[str, ...]:
        base = cast(property, vars(DDiTModel)["capabilities"])
        return (*base.fget(self), "self_condition")  # ty: ignore[not-callable] - a property's getter, always set here

    def forward(self, *args: Any, self_condition: Tensor | None = None, **kwargs: Any):
        self.received.append(self_condition)
        output = super().forward(*args, **kwargs)
        if self_condition is not None:
            assert output.logits is not None
            # A different shift for each token, so that the distribution moves.
            shift = self_condition.sum(-1, keepdim=True) * torch.arange(V)
            output.logits = output.logits + shift
        return output


def _model(*, block: bool = False, declares: bool = True) -> DiffusionLanguageModel:
    if block:
        config = bd3lm_config(block_size=4, vocab_size=V, **SIZES)
    else:
        config = mdlm_config(vocab_size=V, dropout=0.0, cond_dim=16, **SIZES)
    model = DiffusionLanguageModel(config).eval()
    if declares:
        # The same weights and configuration, under the class that declares it.
        model.network.__class__ = _SelfConditionedDDiT
        _network(model).received = []
    return model


def _network(model: DiffusionLanguageModel) -> _SelfConditionedDDiT:
    return cast(_SelfConditionedDDiT, model.network)


def _tokens(seed: int = 0) -> Tensor:
    return torch.randint(
        0, V - 1, (B, L), generator=torch.Generator().manual_seed(seed)
    )


def _condition() -> Tensor:
    return torch.randn(B, L, W, generator=torch.Generator().manual_seed(1))


# --- the field -----------------------------------------------------------------


def test_the_field_is_optional_and_keyword_only() -> None:
    state = DiffusionState(_tokens(), torch.zeros(B))
    assert state.self_condition is None
    field = {f.name: f for f in dataclasses.fields(DiffusionState)}["self_condition"]
    assert field.kw_only


@pytest.mark.parametrize("trailing", [(), (W,), (3, 4)])
def test_a_field_with_the_batch_and_length_of_the_state_is_accepted(
    trailing: tuple[int, ...],
) -> None:
    condition = torch.zeros(B, L, *trailing)
    state = DiffusionState(_tokens(), torch.zeros(B), self_condition=condition)
    assert state.self_condition is condition


def test_a_continuous_state_counts_its_positions() -> None:
    x = torch.zeros(B, L, 3)
    DiffusionState(x, torch.zeros(B), self_condition=torch.zeros(B, L, 3))
    with pytest.raises(ValueError, match="self_condition"):
        DiffusionState(x, torch.zeros(B), self_condition=torch.zeros(B, 3, 3))


@pytest.mark.parametrize("shape", [(L,), (B,), (1, L, W), (B, L - 1, W), (B + 1, L)])
def test_a_field_of_another_batch_or_length_is_refused(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="self_condition"):
        DiffusionState(_tokens(), torch.zeros(B), self_condition=torch.zeros(shape))


def test_a_field_that_is_not_a_tensor_is_refused() -> None:
    with pytest.raises(TypeError, match="self_condition"):
        DiffusionState(_tokens(), torch.zeros(B), self_condition=[[0.0]])  # ty: ignore[invalid-argument-type] - the value the test refuses


def test_replace_checks_the_field_again() -> None:
    state = DiffusionState(_tokens(), torch.zeros(B))
    with pytest.raises(ValueError, match="self_condition"):
        dataclasses.replace(state, self_condition=torch.zeros(B, L + 1))


# --- the capability and predict ------------------------------------------------


def test_the_capability_is_a_known_name() -> None:
    assert "self_condition" in NETWORK_CAPABILITIES


def test_predict_passes_the_field_to_a_network_that_declares_it() -> None:
    model = _model()
    condition = _condition()
    masked = torch.full((B, L), V - 1)
    state = DiffusionState(masked, torch.full((B,), 0.5), self_condition=condition)
    with torch.no_grad():
        conditioned = model.predict(state).log_probs
        plain = model.predict(dataclasses.replace(state, self_condition=None)).log_probs
    received = _network(model).received
    assert received[0] is condition
    assert received[1] is None
    assert conditioned is not None and plain is not None
    assert not torch.equal(conditioned, plain)


def test_without_the_field_the_network_gets_the_call_it_had_before() -> None:
    declaring, plain = _model(), _model(declares=False)
    plain.load_state_dict(declaring.state_dict())
    state = DiffusionState(_tokens(), torch.full((B,), 0.5))
    with torch.no_grad():
        first = declaring.predict(state).log_probs
        second = plain.predict(state).log_probs
    assert first is not None and second is not None
    assert torch.equal(first, second)


def test_predict_refuses_the_field_for_a_network_that_does_not_declare_it() -> None:
    model = _model(declares=False)
    state = DiffusionState(
        _tokens(), torch.full((B,), 0.5), self_condition=_condition()
    )
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="self_condition"),
    ):
        model.predict(state)


def test_forward_with_timestep_takes_the_field() -> None:
    model = _model()
    condition = _condition()
    t = torch.full((B,), 0.5)
    x = _tokens()
    with torch.no_grad():
        out = model(input_ids=x, timestep=t, self_condition=condition)
        expected = model.predict(DiffusionState(x, t, self_condition=condition))
    assert out.log_probs is not None and expected.log_probs is not None
    assert torch.equal(out.log_probs, expected.log_probs)


def test_state_inputs_may_not_fill_the_field() -> None:
    model = _model(declares=False)
    model.network.state_inputs = {"self_condition": "total_noise"}  # ty: ignore[invalid-assignment] - the mapping the test refuses
    state = DiffusionState(_tokens(), torch.full((B,), 0.5), total_noise=torch.zeros(B))
    with pytest.raises(IncompatibleComponentsError, match="self_condition"):
        model.predict(state)
    with pytest.raises(IncompatibleComponentsError, match="self_condition"):
        check_assembly(
            network=model.network,
            representation=None,
            process=model.process,
            parameterization=model.parameterization,
            objective=model.objective,
            time_input="t",
        )


# --- the prefix cache ----------------------------------------------------------


def test_a_cached_prediction_refuses_the_field() -> None:
    model = _model(block=True)
    assert "prefix_cache" in _network(model).capabilities
    state = DiffusionState(
        _tokens(),
        torch.zeros(B, L),
        attention_structure=torch.ones(L, L, dtype=torch.bool).tril()[None, None],
        position_ids=torch.arange(L)[None],
        self_condition=_condition(),
    )
    cache = DynamicCache()
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="self_condition"),
    ):
        model.predict(state, cache=cache)
    assert len(cache.layers) == 0


# --- ELF -----------------------------------------------------------------------


def test_elf_declares_the_capability_and_reads_the_field_from_the_state() -> None:
    assert "self_condition" in ELFModel.capabilities
    assert "self_condition" not in ELFModel.state_inputs
    assert set(ELFModel.state_inputs) == {"guidance_scale", "decode"}


def test_elf_states_still_require_the_field() -> None:
    x = torch.zeros(B, L, W)
    with pytest.raises(TypeError, match="self_condition"):
        ELFState(  # ty: ignore[missing-argument] - the argument the test leaves out
            x=x,
            t=torch.zeros(B),
            decode=torch.zeros(B, dtype=torch.bool),
            guidance_scale=torch.ones(B),
        )


# --- ELF requires the capability ------------------------------------------------


class _ELFWithOwnForward(ELFModel):
    """An ELF network whose subclass overrides ``forward`` without declaring
    the capability again: capabilities are read on the class that defines
    ``forward``, so it declares none."""

    def forward(self, *args: Any, **kwargs: Any):
        return super().forward(*args, **kwargs)


def _elf_model(*, declares: bool = True) -> DiffusionLanguageModel:
    from tests.models.test_diffusion_language_model import _elf

    model = DiffusionLanguageModel(_elf()).eval()
    if not declares:
        model.network.__class__ = _ELFWithOwnForward
    return model


def test_the_elf_consumers_require_the_capability() -> None:
    assert ELFObjective.requires_network == ("self_condition",)
    assert ELFSampler.requires_network == ("self_condition",)
    assert ELFScheduler.requires_network == ("self_condition",)


def test_a_subclass_overriding_forward_does_not_inherit_the_capability() -> None:
    model = _elf_model(declares=False)
    assert _effective_capabilities(model.network, "forward")[0] == ()
    declaring = _elf_model().network
    assert _effective_capabilities(declaring, "forward")[0] == ("self_condition",)


def test_an_elf_network_without_the_capability_is_refused_at_assembly() -> None:
    model = _elf_model()
    with pytest.raises(IncompatibleComponentsError, match="self_condition"):
        check_assembly(
            network=_ELFWithOwnForward(cast(ELFModel, model.network).config),
            representation=model.representation,
            process=model.process,
            parameterization=model.parameterization,
            objective=model.objective,
            time_input=model.config.time_input,
        )


def _refused_before_any_draw(run: Any) -> None:
    generator = torch.Generator().manual_seed(3)
    before, global_before = generator.get_state(), torch.get_rng_state()
    with pytest.raises(IncompatibleComponentsError, match="self_condition"):
        run(generator)
    assert torch.equal(generator.get_state(), before)
    assert torch.equal(torch.get_rng_state(), global_before)


def test_the_elf_sampler_refuses_such_a_network_before_any_draw() -> None:
    model = _elf_model(declares=False)
    sampler = ELFSampler(2, gamma=1.0, guidance_scale=1.0)
    _refused_before_any_draw(
        lambda generator: sampler.sample(
            model, batch_size=2, seq_len=6, generator=generator
        )
    )


def test_the_elf_step_form_refuses_such_a_network_before_any_draw() -> None:
    sampler = ELFSampler(2, gamma=1.0, guidance_scale=1.0)
    # Building the step form checks the model.
    with pytest.raises(IncompatibleComponentsError, match="self_condition"):
        sampler.scheduler(_elf_model(declares=False))
    # A step form built before the network changed checks it again when a run
    # starts, through the generic loop or its own set_timesteps.
    model = _elf_model()
    scheduler = sampler.scheduler(model)
    model.network.__class__ = _ELFWithOwnForward
    _refused_before_any_draw(
        lambda generator: StepSampler(scheduler).sample(
            model, batch_size=2, seq_len=6, generator=generator
        )
    )
    _refused_before_any_draw(
        lambda generator: scheduler.set_timesteps(generator=generator)
    )


def test_the_elf_sampler_still_runs_with_the_declaring_network() -> None:
    model = _elf_model()
    with torch.no_grad():
        out = ELFSampler(2, gamma=1.0, guidance_scale=1.0).sample(
            model, batch_size=2, seq_len=6, generator=torch.Generator().manual_seed(0)
        )
    assert out.tokens.shape == (2, 6)
