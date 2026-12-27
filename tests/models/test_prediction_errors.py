"""The argument errors of a bound method's prediction and training loss: each
keeps its type and its whole message, and of two that compete the same one is
raised."""

import dataclasses
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.methods import BoundMethod, bd3lm_method, mdlm_method, sedd_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.objectives import MDLMObjective
from dlmkit.types import DiffusionState, LossOutput, Prediction

V = 32
MASK = V - 1
B, L = 2, 8


def _network(cls: type[DDiTModel] = DDiTModel, **options: Any) -> DDiTModel:
    return cls(
        DDiTConfig(
            vocab_size=V,
            hidden_size=32,
            num_layers=2,
            num_heads=2,
            cond_dim=16,
            dropout=0.0,
            **options,
        )
    )


def _mdlm(objective: MDLMObjective | None = None) -> BoundMethod:
    method = mdlm_method(mask_token_id=MASK, objective=objective)
    return method.bind(_network(time_conditioning=False)).eval()


def _block_model() -> BoundMethod:
    method = bd3lm_method(mask_token_id=MASK, block_size=4, time_range=None)
    return method.bind(_network(time_conditioning=False)).double().eval()


def _tokens(seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, MASK, (B, L), generator=generator)


def _causal_state() -> DiffusionState:
    return DiffusionState(
        x=_tokens(),
        t=torch.zeros(B, L, dtype=torch.float64),
        attention_structure=block_causal_structure(L, 4),
        position_ids=torch.arange(L)[None],
    )


def _predict(state: Callable[[], Any], **options: Any) -> Callable[[], object]:
    def call() -> object:
        return _block_model().predict(state(), **options)

    return call


def _forward(model: Callable[[], BoundMethod], **inputs: Any) -> Callable[[], object]:
    def call() -> object:
        return model()(**inputs)

    return call


def _uncached_missing_field() -> object:
    model = _block_model()
    model.parameterization.register_forward_hook(lambda *_: Prediction())
    return model.predict(_causal_state())


class _TimeFieldsDDiT(DDiTModel):
    """DDiT declaring the target time and the log-SNR, so that a state with
    them passes the capability check and reaches the total-noise check."""

    @property
    def capabilities(self) -> tuple[str, ...]:
        base = cast(property, vars(DDiTModel)["capabilities"])
        return (*base.fget(self), "target_time", "log_snr")  # ty: ignore[not-callable] - a property's getter, always set here


def _total_noise_state(**fields: Any) -> Callable[[], object]:
    def call() -> object:
        method = sedd_method(mask_token_id=MASK, time_range=None)
        model = method.bind(_network(_TimeFieldsDDiT, time_conditioning=True))
        return model.predict(DiffusionState(x=_tokens(), **fields))

    return call


class _NoTargetMaskObjective(MDLMObjective):
    """MDLM's objective with a forward that takes no target mask."""

    def forward(  # ty: ignore[incompatible-method-override] - the narrower signature is what the test refuses
        self,
        model: Any,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> LossOutput:
        return super().forward(model, input_ids, attention_mask, generator=generator)


def _no_target_mask_model() -> BoundMethod:
    return _mdlm(_NoTargetMaskObjective())


def _context_labels() -> Tensor:
    labels = _tokens().clone()
    labels[:, :2] = -100
    return labels


ERRORS: dict[str, tuple[Callable[[], object], type[Exception], str]] = {
    "not_a_state": (
        _predict(lambda: object()),
        TypeError,
        "DDiTModel reads DiffusionState, got object",
    ),
    "time_not_a_tensor": (
        _predict(lambda: dataclasses.replace(_causal_state(), t=0.5)),
        TypeError,
        (
            "t must be a torch.Tensor: a single time (one element, of any rank), "
            "one time per row ([B], or [B] followed by singleton dimensions) or one"
            " time per position ([B, L]); a Python number t can be passed as "
            "torch.tensor(t). Got float"
        ),
    ),
    "undeclared_layout": (
        lambda: _mdlm().predict(
            DiffusionState(
                x=_tokens(),
                t=torch.full((B,), 0.5),
                self_condition=torch.zeros(B, L, V),
            )
        ),
        IncompatibleComponentsError,
        (
            "the state needs a network with self_condition, but DDiTModel declares "
            "attention_structure, position_ids, positionwise_time, prefix_cache in "
            "its capabilities."
        ),
    ),
    "target_time_with_total_noise": (
        _total_noise_state(t=torch.full((B,), 0.5), target_time=torch.full((B,), 0.25)),
        IncompatibleComponentsError,
        (
            "the state has a target_time, but the model gives its network the total"
            ' noise as the time input (time_input = "total_noise"), and no '
            "conversion of a target time to the total noise is defined; use "
            'time_input = "t" or a state without target_time'
        ),
    ),
    "log_snr_with_total_noise": (
        _total_noise_state(t=torch.full((B,), 0.5), log_snr=torch.zeros(B)),
        IncompatibleComponentsError,
        (
            "the state has log_snr, whose meaning depends on whether a position's "
            "time is 0 or positive, but the model gives its network the total noise"
            ' rounded to float32 as the time input (time_input = "total_noise"), '
            "which need not keep a small positive time apart from 0; use time_input"
            ' = "t" or a state without them'
        ),
    ),
    "total_noise_not_finite": (
        _total_noise_state(t=torch.tensor([0.5, float("nan")])),
        ValueError,
        "the total noise is not finite at t[1] = nan",
    ),
    "commit_until_without_cache": (
        _predict(_causal_state, commit_until=2),
        ValueError,
        "commit_until needs a cache",
    ),
    "cache_not_a_dynamic_cache": (
        _predict(_causal_state, cache=object()),
        TypeError,
        (
            "cache must be a transformers DynamicCache (built without a "
            "configuration), got object"
        ),
    ),
    "cache_without_position_ids": (
        _predict(
            lambda: dataclasses.replace(_causal_state(), position_ids=None),
            cache=DynamicCache(),
        ),
        ValueError,
        (
            "a cached prediction needs the state's position_ids: the network's "
            "default positions count from the start of its input, which is no "
            "longer position 0"
        ),
    ),
    "commit_until_out_of_range": (
        _predict(_causal_state, cache=DynamicCache(), commit_until=L + 1),
        ValueError,
        (
            "commit_until must be between the cache's length 0 and the state's "
            "length 8, got 9"
        ),
    ),
    "commit_inside_a_block": (
        _predict(_causal_state, cache=DynamicCache(), commit_until=2),
        ValueError,
        (
            "row 0 of the attention structure sees column 2, but commit_until ends "
            "before position 2: positions written to the cache must not see later "
            "positions, whose keys and values would change. With a block-causal "
            "structure, the boundary is the start of a block"
        ),
    ),
    "cache_without_structure": (
        _predict(
            lambda: dataclasses.replace(_causal_state(), attention_structure=None),
            cache=DynamicCache(),
            commit_until=4,
        ),
        ValueError,
        (
            "row 0 of the attention structure sees column 4, but commit_until ends "
            "before position 4: positions written to the cache must not see later "
            "positions, whose keys and values would change. With a block-causal "
            "structure, the boundary is the start of a block"
        ),
    ),
    "uncached_missing_provided_field": (
        _uncached_missing_field,
        IncompatibleComponentsError,
        (
            "SUBSParameterization declares log_probs in `provides` but returned a "
            "prediction without it"
        ),
    ),
    "latents_in_training": (
        _forward(_mdlm, latents=torch.zeros(B, L, 4)),
        TypeError,
        (
            "latents belong to a prediction: the bound method's forward computes "
            "the training loss; predict with predict(state)"
        ),
    ),
    "unknown_training_keyword": (
        _forward(_mdlm, input_ids=_tokens(), class_label=torch.zeros(B)),
        TypeError,
        (
            "MDLMObjective.forward does not take 'class_label': in training, a "
            "keyword that the model's forward does not name goes to the objective, "
            "and MDLMObjective.forward takes none"
        ),
    ),
    "no_clean_sequences": (
        _forward(_mdlm),
        ValueError,
        "give the clean sequences as input_ids or labels",
    ),
    "labels_of_another_shape": (
        _forward(_mdlm, input_ids=_tokens(), labels=_tokens()[:, :4]),
        ValueError,
        "labels [2, 4] and input_ids [2, 8] must have the same shape",
    ),
    "context_without_input_ids": (
        _forward(_mdlm, labels=_context_labels()),
        ValueError,
        (
            "labels of -100 at valid positions mark context, whose tokens are read "
            "from input_ids; give input_ids"
        ),
    ),
    "context_for_an_objective_without_target_mask": (
        _forward(_no_target_mask_model, input_ids=_tokens(), labels=_context_labels()),
        ValueError,
        (
            "_NoTargetMaskObjective does not take a target_mask, so it cannot train"
            " on a batch with context positions (labels of -100 at valid positions)"
        ),
    ),
}


@pytest.mark.parametrize("name", list(ERRORS))
def test_an_argument_error_keeps_its_type_and_message(name: str) -> None:
    call, error, message = ERRORS[name]
    with torch.no_grad(), pytest.raises(error) as raised:
        call()
    assert type(raised.value) is error
    assert str(raised.value) == message


COMPETING: dict[str, tuple[Callable[[], object], type[Exception], str]] = {
    "not_a_state_over_commit_until_without_cache": (
        _predict(lambda: object(), commit_until=2),
        TypeError,
        "DDiTModel reads DiffusionState, got object",
    ),
    "undeclared_layout_over_commit_until_without_cache": (
        lambda: _mdlm().predict(
            DiffusionState(
                x=_tokens(),
                t=torch.full((B,), 0.5),
                self_condition=torch.zeros(B, L, V),
            ),
            commit_until=2,
        ),
        IncompatibleComponentsError,
        ERRORS["undeclared_layout"][2],
    ),
    "target_time_with_total_noise_over_a_time_that_is_not_finite": (
        _total_noise_state(
            t=torch.tensor([0.5, float("nan")]), target_time=torch.full((B,), 0.25)
        ),
        IncompatibleComponentsError,
        ERRORS["target_time_with_total_noise"][2],
    ),
    "missing_position_ids_over_commit_until_out_of_range": (
        _predict(
            lambda: dataclasses.replace(_causal_state(), position_ids=None),
            cache=DynamicCache(),
            commit_until=L + 1,
        ),
        ValueError,
        ERRORS["cache_without_position_ids"][2],
    ),
    "unknown_training_keyword_over_labels_of_another_shape": (
        _forward(
            _mdlm,
            input_ids=_tokens(),
            labels=_tokens()[:, :4],
            class_label=torch.zeros(B),
        ),
        TypeError,
        ERRORS["unknown_training_keyword"][2],
    ),
}


@pytest.mark.parametrize("name", list(COMPETING))
def test_of_two_argument_errors_the_same_one_wins(name: str) -> None:
    call, error, message = COMPETING[name]
    with torch.no_grad(), pytest.raises(error) as raised:
        call()
    assert type(raised.value) is error
    assert str(raised.value) == message
