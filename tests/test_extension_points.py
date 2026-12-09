"""What a method can add with the public API while the sets of names stay
closed (the fields of ``Prediction``, the capabilities, the guarantees), and
the limits the guide documents.

- A protocol of the user's own in ``requires`` is checked at assembly.
- A subclass of ``Prediction`` carries a further field to the objective and
  the samplers, packed by the network into ``logits``; ``has`` counts it.
  Its limits: the name cannot be declared in ``provides`` or
  ``requires_prediction``; the parameterization receives only the network's
  ``logits`` (not other fields of its output); ``forward(timestep=...)``
  returns only the base fields; and a swap to a parameterization that does
  not fill the field is accepted unless the objective's ``check`` refuses it.
- An override of ``check`` refuses a combination at assembly.
- An unknown name is refused, so a typo is caught.

The extra state input (``state_type`` and ``state_inputs``) is tested with
the training inputs in ``tests/models/test_training_inputs.py``.
"""

import copy
from dataclasses import dataclass
from typing import Protocol, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.masked import masked_nll, mdlm_weight, subs_log_probs
from dlmkit.models import (
    DiffusionLanguageModel,
    DiffusionNetwork,
    NetworkOutput,
    mdlm_config,
)
from dlmkit.objectives import (
    DenoisingModel,
    MDLMObjective,
    Objective,
    reject_target_mask,
)
from dlmkit.parameterizations import Parameterization, SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.registry import register
from dlmkit.schedules import LogLinearInterpolatingSchedule, UniformTimeSampler
from dlmkit.types import DiffusionState, LossOutput, Prediction

LETTERS, LENGTH = 8, 8  # the mask token is id 8


class PackedConfig(PreTrainedConfig):
    model_type = "test_extension_packed"

    def __init__(self, vocab_size: int = LETTERS + 1, hidden_size: int = 16, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        super().__init__(**kwargs)


@dataclass
class PackedOutput(NetworkOutput):
    planner_logits: Tensor | None = None


class PackedNet(DiffusionNetwork):
    """Vocabulary logits plus one packed planner channel in ``logits``; the
    planner channel also as a separate output field."""

    config_class = PackedConfig
    reads_time = False
    capabilities = ()

    def __init__(self, config: PackedConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.head = nn.Linear(config.hidden_size, config.vocab_size + 1)
        self.post_init()

    def forward(self, input_ids=None, timestep=None, attention_mask=None, **kwargs):
        out = self.head(torch.tanh(self.embed(input_ids)))
        return PackedOutput(logits=out, planner_logits=out[..., -1])


AutoConfig.register("test_extension_packed", PackedConfig, exist_ok=True)
AutoModel.register(PackedConfig, PackedNet, exist_ok=True)


@dataclass
class PlannerPrediction(Prediction):
    planner_logits: Tensor | None = None


raw_seen: list[object] = []


@register("test_extension_planner_subs")
class PlannerSUBS(Parameterization):
    provides = ("log_probs",)
    requires = (HasMaskingSchedule,)
    guarantees = ("zero_mask_probability",)

    def forward(self, raw, state, *, process):
        raw_seen.append(raw)
        mask = cast(HasMaskingSchedule, process).mask_token_id
        return PlannerPrediction(
            log_probs=subs_log_probs(raw[..., :-1], state.x, mask),
            planner_logits=raw[..., -1],
        )


@register("test_extension_planner_mdlm")
class PlannerMDLM(Objective):
    """MDLM's loss plus a loss on the planner channel (which positions are
    masked). An illustration."""

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)

    def __init__(self) -> None:
        super().__init__()
        self.time_sampler = UniformTimeSampler()

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        reject_target_mask(self, target_mask, "an illustration without context")
        process = cast(HasMaskingSchedule, model.process)
        t = self.time_sampler.sample(
            input_ids.shape[0], device=input_ids.device, generator=generator
        )
        state = model.process.corrupt(input_ids, t, generator=generator).state
        prediction = model.predict(state)
        assert prediction.log_probs is not None
        nll = masked_nll(
            prediction.log_probs, input_ids, state.x, process.mask_token_id, None
        )
        weight = mdlm_weight(process.schedule.alpha(t), process.schedule.alpha_prime(t))
        planner = prediction.planner_logits  # ty: ignore[missing-attribute] - absent from a base Prediction, which is the failure under test
        masked = (state.x == process.mask_token_id).float()
        bce = nn.functional.binary_cross_entropy_with_logits(planner, masked)
        return LossOutput(loss=(weight * nll).sum() / input_ids.numel() + bce)


@register("test_extension_checked_planner_mdlm")
class CheckedPlannerMDLM(PlannerMDLM):
    """The same, refusing at assembly a parameterization that does not
    return the planner field."""

    def check(self, *, process, representation, parameterization) -> None:
        super().check(
            process=process,
            representation=representation,
            parameterization=parameterization,
        )
        if not isinstance(parameterization, PlannerSUBS):
            raise IncompatibleComponentsError(
                f"{type(self).__name__} reads planner_logits, which only "
                f"PlannerSUBS returns; got {type(parameterization).__name__}"
            )


def _planner_model(objective: Objective | None = None) -> DiffusionLanguageModel:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(mdlm_config(network=PackedConfig()))
    return model.swap(
        parameterization=PlannerSUBS(), objective=objective or PlannerMDLM()
    )


def _ids() -> Tensor:
    start = torch.randint(
        0, LETTERS, (4, 1), generator=torch.Generator().manual_seed(0)
    )
    return (start + torch.arange(LENGTH)) % LETTERS


def test_a_prediction_subclass_carries_a_further_field() -> None:
    model = _planner_model().train()
    loss = model(input_ids=_ids(), generator=torch.Generator().manual_seed(1)).loss
    assert torch.isfinite(loss)
    state = DiffusionState(x=torch.full((2, LENGTH), LETTERS), t=torch.full((2,), 0.9))
    prediction = model.predict(state)
    assert isinstance(prediction, PlannerPrediction)
    assert prediction.has("planner_logits")
    assert prediction.planner_logits is not None
    assert prediction.planner_logits.shape == (2, LENGTH)


def test_the_parameterization_receives_only_the_logits() -> None:
    model = _planner_model().eval()
    raw_seen.clear()
    state = DiffusionState(x=torch.full((2, LENGTH), LETTERS), t=torch.full((2,), 0.9))
    model.predict(state)
    (raw,) = raw_seen
    # The packed tensor, not the network's output object with its own field.
    assert isinstance(raw, Tensor) and raw.shape == (2, LENGTH, LETTERS + 2)


def test_forward_with_timestep_returns_only_the_base_fields() -> None:
    model = _planner_model().eval()
    out = model(
        input_ids=torch.full((2, LENGTH), LETTERS), timestep=torch.full((2,), 0.9)
    )
    assert list(out.keys()) == ["log_probs"]
    assert "planner_logits" not in type(out).__dataclass_fields__


@pytest.mark.parametrize("declaration", ["provides", "requires_prediction"])
def test_the_further_field_cannot_be_declared(declaration: str) -> None:
    model = _planner_model()
    if declaration == "provides":
        part = PlannerSUBS()
        part.provides = ("log_probs", "planner_logits")
        swap = {"parameterization": part}
    else:
        objective = PlannerMDLM()
        objective.requires_prediction = ("log_probs", "planner_logits")
        swap = {"objective": objective}
    with pytest.raises(ValueError, match="not a field of Prediction"):
        model.swap(**swap)


def test_a_swap_to_a_parameterization_without_the_field_fails_only_in_training() -> (
    None
):
    model = _planner_model().train()
    model.swap(parameterization=SUBSParameterization())  # accepted at assembly
    with pytest.raises(AttributeError, match="planner_logits"):
        model(input_ids=_ids(), generator=torch.Generator().manual_seed(1))


def test_an_override_of_check_refuses_that_swap_at_assembly() -> None:
    model = _planner_model(CheckedPlannerMDLM())
    before = copy.deepcopy(model.config.parameterization)
    with pytest.raises(IncompatibleComponentsError, match="PlannerSUBS"):
        model.swap(parameterization=SUBSParameterization())
    assert model.config.parameterization == before


class HasInsertionRate(Protocol):
    """A protocol of the user's own: the process has an insertion rate."""

    def insertion_rate(self, t: Tensor) -> Tensor: ...


@register("test_extension_needs_insertion")
class NeedsInsertion(MDLMObjective):
    requires = (HasMaskingSchedule, HasInsertionRate)


@register("test_extension_insertion_masked")
class InsertionMasked(MaskedDiffusion):
    def insertion_rate(self, t: Tensor) -> Tensor:
        return torch.ones_like(t)


def test_a_user_protocol_in_requires_is_checked_at_assembly() -> None:
    torch.manual_seed(0)
    config = mdlm_config(
        vocab_size=LETTERS + 1, hidden_size=16, num_layers=1, num_heads=2
    )
    model = DiffusionLanguageModel(config)
    with pytest.raises(IncompatibleComponentsError) as caught:
        model.swap(objective=NeedsInsertion())
    assert "HasInsertionRate" in str(caught.value)
    assert "insertion_rate" in str(caught.value)
    model.swap(
        process=InsertionMasked(LogLinearInterpolatingSchedule(), LETTERS),
        objective=NeedsInsertion(),
    )
    assert isinstance(model.objective, NeedsInsertion)


def test_an_unknown_name_is_caught() -> None:
    model = _planner_model()
    objective = PlannerMDLM()
    objective.requires_prediction = ("log_prob",)  # a typo of log_probs
    with pytest.raises(ValueError, match="log_prob, which is not a field"):
        model.swap(objective=objective)
