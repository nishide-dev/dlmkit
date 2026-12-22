"""The contracts of the composed model's prediction and loss that hold while
their code lives in functions outside the class.

The class's methods call those functions; these tests pin what a caller and
a subclass see: the loss goes through ``predict`` (so a subclass that
overrides it is used, as before), a failed cached call cuts the cache back to
its length at the start, and every argument error keeps its type and its
whole message.
"""

import dataclasses
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.models import (
    DDiTModel,
    DiffusionLanguageModel,
    bd3lm_config,
    mdlm_config,
    sedd_config,
)
from dlmkit.objectives import MDLMObjective
from dlmkit.types import DiffusionState, LossOutput, Prediction

V = 32
MASK = V - 1
SIZES: dict[str, Any] = {
    "hidden_size": 32,
    "num_layers": 2,
    "num_heads": 2,
    "cond_dim": 16,
    "dropout": 0.0,
}
B, L = 2, 8


def _randomize(model: DiffusionLanguageModel, seed: int = 0) -> None:
    # DDiT zeroes its gates and its output layer; nonzero weights make the
    # loss and the cache depend on every layer.
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
                * 0.2
            )


def _mdlm(cls: type[DiffusionLanguageModel] = DiffusionLanguageModel) -> Any:
    model = cls(mdlm_config(vocab_size=V, mask_token_id=MASK, **SIZES))
    _randomize(model)
    return model.eval()


def _block_model() -> DiffusionLanguageModel:
    model = DiffusionLanguageModel(bd3lm_config(block_size=4, vocab_size=V, **SIZES))
    _randomize(model)
    return model.to(torch.float64).eval()


def _tokens(seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, MASK, (B, L), generator=generator)


def _loss(model: DiffusionLanguageModel, **inputs: Any) -> Tensor:
    generator = torch.Generator().manual_seed(1)
    return model(input_ids=_tokens(), generator=generator, **inputs).loss


# --- a subclass that overrides predict ---------------------------------------------


class _ShiftedPredict(DiffusionLanguageModel):
    """Shifts every log-probability by ``shift`` and records the states."""

    shift = 0.0

    def predict(
        self,
        state: DiffusionState,
        *,
        cache: DynamicCache | None = None,
        commit_until: int | None = None,
    ) -> Prediction:
        self.__dict__.setdefault("states", []).append(state)
        prediction = super().predict(state, cache=cache, commit_until=commit_until)
        assert prediction.log_probs is not None
        return dataclasses.replace(
            prediction, log_probs=prediction.log_probs + self.shift
        )


def test_the_loss_goes_through_a_subclass_s_predict() -> None:
    base = _mdlm()
    model = _mdlm(_ShiftedPredict)
    model.load_state_dict(base.state_dict())
    # Unshifted, the subclass computes the base model's loss bit for bit.
    assert torch.equal(_loss(model), _loss(base))
    assert len(model.states) == 1
    model.shift = -1.0
    shifted = _loss(model)
    assert len(model.states) == 2
    assert not torch.equal(shifted, _loss(base))


def test_a_prediction_through_forward_goes_through_a_subclass_s_predict() -> None:
    model = _mdlm(_ShiftedPredict)
    model.shift = 2.0
    x = _tokens()
    t = torch.full((B,), 0.5)
    with torch.no_grad():
        output = model(input_ids=x, timestep=t)
        expected = DiffusionLanguageModel.predict(model, DiffusionState(x=x, t=t))
    assert len(model.states) == 1
    assert torch.equal(model.states[0].x, x)
    assert expected.log_probs is not None
    assert torch.equal(output.log_probs, expected.log_probs + 2.0)


# --- a failed cached call cuts the cache back -------------------------------------


class _Boom(Exception):
    pass


def _raise(*_: Any) -> None:
    raise _Boom


def _fail_in_network(model: DiffusionLanguageModel) -> Any:
    return model.network.register_forward_hook(_raise)


def _fail_in_parameterization(model: DiffusionLanguageModel) -> Any:
    return model.parameterization.register_forward_pre_hook(_raise)


def _drop_provided_field(model: DiffusionLanguageModel) -> Any:
    return model.parameterization.register_forward_hook(lambda *_: Prediction())


def _interrupt(model: DiffusionLanguageModel) -> Any:
    def hook(*_: Any) -> None:
        raise KeyboardInterrupt

    return model.network.register_forward_hook(hook)


FAILURES: dict[
    str, tuple[Callable[[DiffusionLanguageModel], Any], type[BaseException]]
] = {
    "network": (_fail_in_network, _Boom),
    "parameterization": (_fail_in_parameterization, _Boom),
    "missing_provided_field": (_drop_provided_field, IncompatibleComponentsError),
    "interrupt": (_interrupt, KeyboardInterrupt),
}


def _causal_state() -> DiffusionState:
    return DiffusionState(
        x=_tokens(),
        t=torch.zeros(B, L, dtype=torch.float64),
        attention_structure=block_causal_structure(L, 4),
        position_ids=torch.arange(L)[None],
    )


def _layers(cache: DynamicCache) -> list[DynamicLayer]:
    return [cast(DynamicLayer, layer) for layer in cache.layers]


def _contents(cache: DynamicCache) -> list[tuple[Tensor, Tensor]]:
    return [
        (cast(Tensor, layer.keys).clone(), cast(Tensor, layer.values).clone())
        for layer in _layers(cache)
    ]


@pytest.mark.parametrize("name", list(FAILURES))
def test_a_failed_cached_call_cuts_the_cache_back_to_its_length(name: str) -> None:
    model = _block_model()
    install, error = FAILURES[name]
    state = _causal_state()
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(state, cache=cache, commit_until=4)
        before = _contents(cache)
        handle = install(model)
        with pytest.raises(error):
            model.predict(state, cache=cache, commit_until=L)
        handle.remove()
    assert [layer.get_seq_length() for layer in _layers(cache)] == [4, 4]
    for (keys, values), (keys_before, values_before) in zip(
        _contents(cache), before, strict=True
    ):
        assert torch.equal(keys, keys_before)
        assert torch.equal(values, values_before)


# --- argument errors keep their type and message ---------------------------------


def _predict(state: Callable[[], Any], **options: Any) -> Callable[[], object]:
    def call() -> object:
        return _block_model().predict(state(), **options)

    return call


def _forward(
    model: Callable[[], DiffusionLanguageModel], **inputs: Any
) -> Callable[[], object]:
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
        model = DiffusionLanguageModel(sedd_config(vocab_size=V, **SIZES))
        model.network.__class__ = _TimeFieldsDDiT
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


def _no_target_mask_model() -> DiffusionLanguageModel:
    model = _mdlm()
    # Set past swap, which would refuse an unregistered class.
    model._modules["objective"] = _NoTargetMaskObjective()
    return model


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
    "input_ids_and_latents": (
        _forward(_mdlm, input_ids=_tokens(), latents=torch.zeros(B, L, 4)),
        ValueError,
        "give input_ids or latents, not both",
    ),
    "labels_with_timestep": (
        _forward(_mdlm, input_ids=_tokens(), labels=_tokens(), timestep=torch.ones(B)),
        ValueError,
        (
            "labels belong to training; a prediction (with timestep) does not take "
            "them: pass input_ids or latents, timestep, an optional attention_mask "
            "and the state fields the network reads, without labels and generator "
            "(a collated training batch holds labels)"
        ),
    ),
    "latents_in_training": (
        _forward(_mdlm, latents=torch.zeros(B, L, 4)),
        TypeError,
        "latents is an input of a prediction (with timestep)",
    ),
    "prediction_without_input_ids": (
        _forward(_mdlm, timestep=torch.ones(B)),
        ValueError,
        "DDiTModel reads input_ids; give it",
    ),
    "unknown_training_keyword": (
        _forward(_mdlm, input_ids=_tokens(), class_label=torch.zeros(B)),
        TypeError,
        (
            "MDLMObjective.forward does not take 'class_label': in training, a "
            "keyword that the model's forward does not name goes to the objective, "
            "and MDLMObjective.forward takes none (with timestep, a prediction "
            "reads such keywords as fields of the state the network reads)"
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


# --- errors that compete: the same one wins -------------------------------------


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
    "input_ids_and_latents_over_labels_with_timestep": (
        _forward(
            _mdlm,
            input_ids=_tokens(),
            latents=torch.zeros(B, L, 4),
            labels=_tokens(),
            timestep=torch.ones(B),
        ),
        ValueError,
        ERRORS["input_ids_and_latents"][2],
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


# --- a cut back that is itself interrupted --------------------------------------


def test_an_interrupted_cut_back_is_noted_and_the_call_s_error_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _block_model()
    state = _causal_state()
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(state, cache=cache, commit_until=4)
    handle = _fail_in_network(model)

    def interrupted(self: DynamicLayer, tokens_to_remove: int) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(DynamicLayer, "crop", interrupted)
    with torch.no_grad(), pytest.raises(_Boom) as raised:
        model.predict(state, cache=cache, commit_until=L)
    handle.remove()
    assert raised.value.__notes__ == [
        "the cache could not be cut back to its length before the call; discard it"
    ]


# --- the cached call dispatches through the model's method -----------------------


class _CachedOverride(DiffusionLanguageModel):
    """Counts the cached calls that reach its ``_predict_cached``."""

    def _predict_cached(
        self,
        state: DiffusionState,
        time: Tensor,
        kind: str,
        times: dict[str, tuple[str, Tensor]],
        cache: DynamicCache,
        commit_until: int | None,
    ) -> Prediction:
        self.__dict__["cached_calls"] = self.__dict__.get("cached_calls", 0) + 1
        return super()._predict_cached(state, time, kind, times, cache, commit_until)


def test_a_cached_call_goes_through_a_subclass_s_predict_cached() -> None:
    model = _CachedOverride(bd3lm_config(block_size=4, vocab_size=V, **SIZES))
    _randomize(model)
    model.to(torch.float64).eval()
    reference = _block_model()
    reference.load_state_dict(model.state_dict())
    state = _causal_state()
    cache, reference_cache = DynamicCache(), DynamicCache()
    with torch.no_grad():
        got = model.predict(state, cache=cache, commit_until=4)
        expected = reference.predict(state, cache=reference_cache, commit_until=4)
        model.predict(state)
    assert model.cached_calls == 1
    assert torch.equal(cast(Tensor, got.log_probs), cast(Tensor, expected.log_probs))


# --- the components are read where they are used ---------------------------------


def _swap_after_the_network(model: DiffusionLanguageModel) -> list[Tensor]:
    """Swap in the softmax parameterization from a hook on the network's
    output, once; return the list that receives the raw output."""
    raw: list[Tensor] = []

    def hook(_: Any, __: Any, output: Any) -> None:
        raw.append(output.logits)
        handle.remove()
        model.swap(parameterization={"type": "softmax"})

    handle = model.network.register_forward_hook(hook)
    return raw


@pytest.mark.parametrize("cached", [False, True])
def test_a_parameterization_swapped_during_the_network_call_is_used(
    cached: bool,
) -> None:
    model = _block_model() if cached else _mdlm()
    state = (
        _causal_state() if cached else DiffusionState(_tokens(), torch.full((B,), 0.5))
    )
    raw = _swap_after_the_network(model)
    with torch.no_grad():
        if cached:
            prediction = model.predict(state, cache=DynamicCache(), commit_until=4)
        else:
            prediction = model.predict(state)
    assert type(model.parameterization).__name__ == "SoftmaxParameterization"
    part = state if not cached else DiffusionState(x=state.x, t=state.t)
    expected = model.parameterization(raw[0], part, process=model.process)
    assert prediction.logits is not None
    assert torch.equal(cast(Tensor, prediction.log_probs), expected.log_probs)


class _Counting(DiffusionLanguageModel):
    """Records, while ``counting`` is set, every read of the network, the
    components and the configuration, and every cached call."""

    def _read(self, name: str) -> Any:
        if self.__dict__.get("counting"):
            self.__dict__["reads"].append(name)

    @property
    def network(self) -> Any:  # ty: ignore[incompatible-property-override] - a counting view of the child module
        self._read("network")
        return self._modules["network"]

    @property
    def parameterization(self) -> Any:  # ty: ignore[incompatible-property-override] - a counting view of the child module
        self._read("parameterization")
        return self._modules["parameterization"]

    @property
    def process(self) -> Any:  # ty: ignore[incompatible-property-override] - a counting view of the child module
        self._read("process")
        return self._modules["process"]

    @property
    def objective(self) -> Any:  # ty: ignore[incompatible-property-override] - a counting view of the child module
        self._read("objective")
        return self._modules["objective"]

    @property
    def config(self) -> Any:
        self._read("config")
        return self.__dict__["_counted_config"]

    @config.setter
    def config(self, value: Any) -> None:
        self.__dict__["_counted_config"] = value

    def _predict_cached(
        self,
        state: DiffusionState,
        time: Tensor,
        kind: str,
        times: dict[str, tuple[str, Tensor]],
        cache: DynamicCache,
        commit_until: int | None,
    ) -> Prediction:
        self._read("_predict_cached")
        return super()._predict_cached(state, time, kind, times, cache, commit_until)

    def reads_during(self, call: Callable[[], object]) -> list[str]:
        self.__dict__["reads"] = []
        self.__dict__["counting"] = True
        try:
            with torch.no_grad():
                call()
        finally:
            self.__dict__["counting"] = False
        return self.__dict__["reads"]


def _counting(config: Any) -> _Counting:
    model = _Counting(config)
    _randomize(model)
    return model.eval()


# The reads of the code before the prediction and the loss moved into
# functions, in order.
READS: dict[str, tuple[Callable[[], Any], Callable[[Any], object], list[str]]] = {
    "uncached": (
        lambda: _counting(mdlm_config(vocab_size=V, mask_token_id=MASK, **SIZES)),
        lambda model: model.predict(DiffusionState(_tokens(), torch.full((B,), 0.5))),
        ["network", "config", "parameterization", "process", "parameterization"],
    ),
    "total_noise": (
        lambda: _counting(sedd_config(vocab_size=V, **SIZES)),
        lambda model: model.predict(DiffusionState(_tokens(), torch.full((B,), 0.5))),
        [
            "network",
            "config",
            "process",
            "parameterization",
            "process",
            "parameterization",
        ],
    ),
    "cached": (
        lambda: _counting(bd3lm_config(block_size=4, vocab_size=V, **SIZES)),
        lambda model: model.predict(
            dataclasses.replace(_causal_state(), t=torch.zeros(B, L)),
            cache=DynamicCache(),
            commit_until=4,
        ),
        [
            "network",
            "parameterization",
            "config",
            "_predict_cached",
            "network",
            "network",
            "parameterization",
            "process",
            "parameterization",
        ],
    ),
    "forward_prediction": (
        lambda: _counting(mdlm_config(vocab_size=V, mask_token_id=MASK, **SIZES)),
        lambda model: model(input_ids=_tokens(), timestep=torch.full((B,), 0.5)),
        [
            "network",
            "network",
            "config",
            "parameterization",
            "process",
            "parameterization",
            "config",
        ],
    ),
    "loss": (
        lambda: _counting(mdlm_config(vocab_size=V, mask_token_id=MASK, **SIZES)),
        lambda model: _loss(model),
        [
            "objective",
            "objective",
            "objective",
            "process",
            "process",
            "network",
            "config",
            "parameterization",
            "process",
            "parameterization",
            "config",
        ],
    ),
}


@pytest.mark.parametrize("name", list(READS))
def test_the_model_reads_its_parts_where_it_uses_them(name: str) -> None:
    build, call, expected = READS[name]
    model = build()
    assert model.reads_during(lambda: call(model)) == expected


class _UnreadableComponents(DiffusionLanguageModel):
    """A model whose parameterization and process cannot be read."""

    @property
    def parameterization(self) -> Any:  # ty: ignore[incompatible-property-override] - a property that fails on read
        raise RuntimeError("parameterization read")

    @property
    def process(self) -> Any:  # ty: ignore[incompatible-property-override] - a property that fails on read
        raise RuntimeError("process read")


@pytest.mark.parametrize(
    "state, options, error",
    [
        (lambda: object(), {}, TypeError),
        (
            lambda: dataclasses.replace(
                _causal_state(), self_condition=torch.zeros(B, L, V)
            ),
            {},
            IncompatibleComponentsError,
        ),
        (_causal_state, {"commit_until": 2}, ValueError),
    ],
)
def test_an_invalid_argument_is_refused_before_the_components_are_read(
    state: Callable[[], Any], options: dict[str, Any], error: type[Exception]
) -> None:
    model = _UnreadableComponents(bd3lm_config(block_size=4, vocab_size=V, **SIZES))
    with torch.no_grad(), pytest.raises(error):
        model.predict(state(), **options)


# --- the module-level names of the model's module -------------------------------


MODULE_NAMES = (
    "IGNORE_INDEX",
    "DiffusionLanguageModelOutput",
    "_total_noise",
    "_LAYOUT_FIELDS",
    "_RESERVED_NETWORK_ARGUMENTS",
    "_check_state_inputs",
    "_check_layout_capabilities",
    "_network_time",
    "_structured_mask",
    "_check_cache_components",
    "_allowed",
    "_check_boundary",
    "check_assembly",
    "DiffusionLanguageModel",
    "_KEYWORD_KINDS",
    "_objective_inputs",
    "_check_objective_inputs",
    "_targets",
)


@pytest.mark.parametrize("name", MODULE_NAMES)
def test_the_model_s_module_still_has_its_module_level_names(name: str) -> None:
    from dlmkit.models.diffusion_language_model import (
        modeling_diffusion_language_model as module,
    )

    assert hasattr(module, name)
