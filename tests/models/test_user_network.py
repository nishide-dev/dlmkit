"""A network written by a user, with the public API only, taken through the
promises the library makes to its author: bound to a preset method, called by
``predict``, trained, saved and read back, and initialised by the documented
rule, both when it is built and when ``from_pretrained`` finds weights missing
from a checkpoint.

The network is defined here rather than taken from the guide's example, so
that these promises are kept whatever the guide shows. It is written the way
a researcher trying a new idea would write it: torch layers, one layer with
its own initialisation rule, a parameter registered on the network itself,
and a small transformers model nested inside. A second, smaller network
shows which ways of writing a reset rule keep loaded weights, and a subclass
writes the rules for the parameters that no ``reset_parameters`` writes in
transformers' convention, by overriding ``_init_weights``.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn.init import constant_ as imported_constant_
from transformers import (
    AutoConfig,
    AutoModel,
    PreTrainedConfig,
    PreTrainedModel,
)
from transformers import initialization as init

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import total_noise
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    bd3lm_method,
    mdlm_method,
    sedd_method,
)
from dlmkit.models import (
    DiffusionModelOutput,
    DiffusionPreTrainedModel,
)
from dlmkit.processes import MaskedDiffusion
from dlmkit.types import DiffusionState

VOCAB = 11
HIDDEN = 16
GATE = 0.25
"""The value the network's gate is built with (no ``reset_parameters``)."""
INNER_WEIGHT = 2.0
"""The value the nested model's own ``_init_weights`` gives its weight."""


class ContextEncoderConfig(PreTrainedConfig):
    model_type = "user_network_contract_encoder"

    def __init__(self, hidden_size: int = HIDDEN, **kwargs: Any) -> None:
        self.hidden_size = hidden_size
        super().__init__(**kwargs)


class ContextEncoder(PreTrainedModel):
    """A transformers model nested inside the network, with an
    initialisation rule of its own (as a pretrained encoder has)."""

    config_class = ContextEncoderConfig

    def __init__(self, config: ContextEncoderConfig) -> None:
        super().__init__(config)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            init.constant_(module.weight, INNER_WEIGHT)
            if module.bias is not None:
                init.zeros_(module.bias)

    def forward(self, h: Tensor) -> Tensor:
        return self.proj(h)


class ZeroHead(nn.Linear):
    """An output layer that starts at zero: its rule is its
    ``reset_parameters``."""

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class Scale(nn.Module):
    """A module that sets its value in ``__init__`` and has no
    ``reset_parameters``."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((width,), GATE))


class TimeMixerConfig(PreTrainedConfig):
    model_type = "user_network_contract"
    sub_configs = {"encoder": ContextEncoderConfig}  # noqa: RUF012 - read by transformers as given

    def __init__(
        self,
        vocab_size: int = VOCAB,
        hidden_size: int = HIDDEN,
        encoder: ContextEncoderConfig | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        if encoder is None:
            encoder = ContextEncoderConfig(hidden_size=hidden_size)
        elif isinstance(encoder, dict):
            encoder = ContextEncoderConfig(**encoder)
        self.encoder = encoder
        super().__init__(**kwargs)


class TimeMixer(DiffusionPreTrainedModel):
    """Each position sees its token, the time and the mean over the valid
    positions."""

    config_class = TimeMixerConfig
    capabilities = ()

    def __init__(self, config: TimeMixerConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.time = nn.Linear(1, config.hidden_size)
        self.mix = nn.Linear(config.hidden_size, config.hidden_size)
        self.encoder = ContextEncoder(config.encoder)
        self.scale = Scale(config.hidden_size)
        self.gate = nn.Parameter(torch.full((config.hidden_size,), GATE))
        self.head = ZeroHead(config.hidden_size, config.vocab_size)
        self.post_init()

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        **kwargs: Any,
    ) -> DiffusionModelOutput:
        assert input_ids is not None and timestep is not None
        h = self.embed(input_ids) + self.time(timestep.to(torch.float32)[:, None, None])
        valid = torch.ones_like(input_ids) if attention_mask is None else attention_mask
        weights = valid.to(h.dtype).unsqueeze(-1)
        pooled = (h * weights).sum(1, keepdim=True) / weights.sum(1, keepdim=True)
        h = h + self.gate * self.scale.weight * self.encoder(self.mix(pooled))
        return DiffusionModelOutput(logits=self.head(torch.tanh(h)))


AutoConfig.register(TimeMixerConfig.model_type, TimeMixerConfig, exist_ok=True)
AutoModel.register(TimeMixerConfig, TimeMixer, exist_ok=True)


def _randomized(network: TimeMixer) -> TimeMixer:
    """``network`` with every weight drawn at random, so that a loaded weight
    is told apart from a reinitialised one."""
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator))
    return network


def _network() -> TimeMixer:
    return TimeMixer(TimeMixerConfig())


def _mdlm() -> DiffusionMethod:
    return mdlm_method(mask_token_id=VOCAB - 1)


def _sedd() -> DiffusionMethod:
    return sedd_method(mask_token_id=VOCAB - 1, time_range=None)


def _batch() -> Tensor:
    return torch.randint(
        0, VOCAB - 1, (3, 6), generator=torch.Generator().manual_seed(1)
    )


def _loss(model: BoundMethod) -> Tensor:
    out = model(input_ids=_batch(), generator=torch.Generator().manual_seed(2))
    assert out.loss is not None
    return out.loss


def _saved(network: TimeMixer, directory: Path, *missing: str) -> Path:
    """Save ``network`` to ``directory`` and remove the weights ``missing`` from
    the file."""
    network.save_pretrained(directory)
    path = directory / "model.safetensors"
    state = load_file(path)
    for key in missing:
        del state[key]
    save_file(state, path, metadata={"format": "pt"})
    return directory


@pytest.mark.parametrize("preset", [_mdlm, _sedd])
def test_a_preset_takes_the_user_network(
    preset: Callable[[], DiffusionMethod],
) -> None:
    network = _network()
    model = preset().bind(network)
    assert model.network is network
    assert model.config is network.config


def test_an_incompatible_user_network_is_refused_when_it_is_bound() -> None:
    # The vocabulary is compared with the process's; a missing capability is
    # refused rather than ignored (block diffusion needs structured masks).
    with pytest.raises(IncompatibleComponentsError, match="vocab_size"):
        mdlm_method(mask_token_id=VOCAB).bind(_network())
    block = bd3lm_method(mask_token_id=VOCAB - 1, block_size=4, time_range=None)
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        block.bind(_network())


@pytest.mark.parametrize(
    ("preset", "time_input"), [(_mdlm, "t"), (_sedd, "total_noise")]
)
def test_predict_calls_the_network_with_the_state(
    preset: Callable[[], DiffusionMethod],
    time_input: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network = _randomized(_network())
    model = preset().bind(network)
    calls: list[dict[str, Any]] = []
    forward = network.forward

    def recording(*args: Any, **kwargs: Any) -> DiffusionModelOutput:
        calls.append(kwargs)
        out = forward(*args, **kwargs)
        calls[-1]["logits"] = out.logits
        return out

    monkeypatch.setattr(network, "forward", recording)
    x = _batch()
    t = torch.tensor([0.2, 0.5, 0.9])
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[0, -2:] = False
    state = DiffusionState(x=x, t=t, attention_mask=mask)
    with torch.no_grad():
        prediction = model.predict(state)

    (call,) = calls
    assert call["input_ids"] is x
    assert torch.equal(call["attention_mask"], mask)
    if time_input == "t":
        assert torch.equal(call["timestep"], t)
    else:
        assert isinstance(model.process, MaskedDiffusion)
        schedule = model.process.schedule
        expected = total_noise(schedule.one_minus_alpha(t.double())).float()
        assert torch.equal(call["timestep"], expected)
    # The prediction is the parameterization applied to the network's output.
    with torch.no_grad():
        direct = model.parameterization(call["logits"], state, process=model.process)
    for name in model.parameterization.provides:
        assert torch.equal(getattr(prediction, name), getattr(direct, name)), name


def test_training_reaches_every_weight_of_the_network() -> None:
    network = _randomized(_network())
    loss = _loss(_mdlm().bind(network))
    assert bool(loss.isfinite())
    loss.backward()
    for name, parameter in network.named_parameters():
        assert parameter.grad is not None and bool(parameter.grad.any()), name


def test_saving_and_reading_back_gives_the_same_network(tmp_path: Path) -> None:
    network = _randomized(_network())
    network.save_pretrained(tmp_path)
    reloaded = AutoModel.from_pretrained(tmp_path)
    assert type(reloaded) is TimeMixer
    assert reloaded.config.model_type == "user_network_contract"
    assert reloaded.config.encoder.hidden_size == HIDDEN
    expected = network.state_dict()
    for name, value in reloaded.state_dict().items():
        assert torch.equal(value, expected[name]), name
    assert sorted(reloaded.state_dict()) == sorted(expected)
    assert torch.equal(_loss(_mdlm().bind(reloaded)), _loss(_mdlm().bind(network)))


def test_a_fresh_network_follows_the_initialisation_rule() -> None:
    with torch.random.fork_rng():
        torch.manual_seed(0)
        network = _network()
    # A module's own `reset_parameters` gives the rule.
    assert not network.head.weight.any() and not network.head.bias.any()
    # transformers' default would draw linear layers from N(0, 0.02^2); a torch
    # layer keeps torch's rule, uniform on [-b, b] with b = 1 / sqrt(fan_in).
    # For n such draws the mean of w^2 is b^2 / 3 with variance
    # (b^4 / 5 - b^4 / 9) / n; ten standard deviations bound a failure by
    # Chebyshev at 1% (and the mean under N(0, 0.02^2), 4e-4, lies far below).
    weight = network.mix.weight.detach()
    bound = 1 / HIDDEN**0.5
    assert float(weight.abs().max()) <= bound
    tolerance = 10 * (bound**4 * (1 / 5 - 1 / 9) / weight.numel()) ** 0.5
    assert abs(float(weight.pow(2).mean()) - bound**2 / 3) <= tolerance
    # A nested transformers model gets its own initialisation.
    assert bool((network.encoder.proj.weight == INNER_WEIGHT).all())
    assert not network.encoder.proj.bias.any()
    # At construction, a parameter that no rule writes (on a module without
    # `reset_parameters`, or registered on the network itself) keeps the value
    # its module was built with.
    assert bool((network.scale.weight == GATE).all())
    assert bool((network.gate == GATE).all())


def test_weights_missing_at_loading_follow_the_rule_and_loaded_ones_are_kept(
    tmp_path: Path,
) -> None:
    network = _randomized(_network())
    missing = (
        "head.weight",
        "head.bias",
        "mix.weight",
        "encoder.proj.weight",
    )
    reloaded = TimeMixer.from_pretrained(_saved(network, tmp_path, *missing))
    assert isinstance(reloaded, TimeMixer)
    assert not reloaded.head.weight.any() and not reloaded.head.bias.any()
    bound = 1 / HIDDEN**0.5
    assert float(reloaded.mix.weight.detach().abs().max()) <= bound
    assert bool((reloaded.encoder.proj.weight == INNER_WEIGHT).all())
    expected = network.state_dict()
    for name, value in reloaded.state_dict().items():
        if name not in missing:
            assert torch.equal(value, expected[name]), name


def _determinism() -> tuple[bool, bool, bool]:
    """torch's global settings that ``_filled_uninitialised_memory`` changes:
    deterministic algorithms, their warn-only mode, and the filling of
    uninitialised memory."""
    fill = torch.utils.deterministic.fill_uninitialized_memory  # ty: ignore[missing-attribute] - a property set on the module's class at import
    return (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        bool(fill),
    )


@contextmanager
def _filled_uninitialised_memory() -> Generator[None]:
    """Make torch fill uninitialised memory with NaN (for floating point)
    while the block runs, and restore the global settings afterwards, also
    when the block raises."""
    deterministic, warn_only, fill = _determinism()
    try:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True  # ty: ignore[missing-attribute] - a property set on the module's class at import
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.utils.deterministic.fill_uninitialized_memory = fill  # ty: ignore[missing-attribute] - a property set on the module's class at import


@pytest.mark.parametrize("key", ["gate", "scale.weight"])
def test_a_missing_parameter_without_a_rule_is_not_initialised_at_loading(
    tmp_path: Path, key: str
) -> None:
    # The limit when no rule writes a parameter: from_pretrained builds the
    # network on the meta device, so a parameter the checkpoint lacks has no
    # constructed value, and the inherited `_init_weights` writes only through
    # a module's `reset_parameters`. A parameter registered on the network
    # itself or on a module without one, with no `_init_weights` override
    # writing it, is therefore left as allocated. With uninitialised memory
    # filled with NaN the outcome is deterministic: all NaN, never the
    # constructed value.
    network = _randomized(_network())
    directory = _saved(network, tmp_path, key)
    before = _determinism()
    with _filled_uninitialised_memory():
        reloaded = TimeMixer.from_pretrained(directory)
    assert _determinism() == before
    assert bool(reloaded.get_parameter(key).isnan().all())
    expected = network.state_dict()
    for name, value in reloaded.state_dict().items():
        if name != key:
            assert torch.equal(value, expected[name]), name


RULE_VALUE = 0.5
"""The value the overriding ``_init_weights`` writes, other than ``GATE``."""


class ConventionalTimeMixerConfig(TimeMixerConfig):
    model_type = "user_network_contract_convention"

    # transformers 5.26 turns a configuration subclass without an `__init__`
    # of its own into a dataclass whose generated `__init__` replaces the
    # parent's, so the subclass defines one that calls the parent's.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class ConventionalTimeMixer(TimeMixer):
    """``TimeMixer`` with rules for its parameters that no ``reset_parameters``
    writes, in transformers' convention: ``_init_weights`` overridden, the
    inherited rule called first, each rule keyed on the module that registers
    the parameters, written with ``transformers.initialization``."""

    config_class = ConventionalTimeMixerConfig

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, ConventionalTimeMixer):
            init.constant_(module.gate, RULE_VALUE)
        elif isinstance(module, Scale):
            init.constant_(module.weight, RULE_VALUE)


AutoConfig.register(
    ConventionalTimeMixerConfig.model_type, ConventionalTimeMixerConfig, exist_ok=True
)
AutoModel.register(ConventionalTimeMixerConfig, ConventionalTimeMixer, exist_ok=True)


def test_a_network_following_the_transformers_convention_initialises_its_own_parameters(
    tmp_path: Path,
) -> None:
    missing = ("gate", "scale.weight")
    fresh = ConventionalTimeMixer(ConventionalTimeMixerConfig())
    for key in missing:
        assert bool((fresh.get_parameter(key) == RULE_VALUE).all()), key
    # The inherited rule still reaches the layers' `reset_parameters`.
    assert not fresh.get_parameter("head.weight").any()
    network = _randomized(fresh)
    directory = _saved(network, tmp_path, *missing)
    with _filled_uninitialised_memory():
        reloaded = ConventionalTimeMixer.from_pretrained(directory)
    for key in missing:
        assert bool((reloaded.get_parameter(key) == RULE_VALUE).all()), key
    expected = network.state_dict()
    for name, value in reloaded.state_dict().items():
        if name not in missing:
            assert torch.equal(value, expected[name]), name


class ResetRulesConfig(PreTrainedConfig):
    model_type = "user_network_contract_reset_rules"

    def __init__(
        self, vocab_size: int = VOCAB, hidden_size: int = HIDDEN, **kwargs: Any
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        super().__init__(**kwargs)


RULE_VALUE = 42.0
"""The value both reset rules below write into every weight."""


class InitFunctionReset(nn.Linear):
    """A rule that calls ``nn.init.constant_`` on each parameter itself."""

    def reset_parameters(self) -> None:
        nn.init.constant_(self.weight, RULE_VALUE)
        if self.bias is not None:
            nn.init.constant_(self.bias, RULE_VALUE)


class ImportedAliasReset(nn.Linear):
    """The same rule through a name imported from ``torch.nn.init`` into this
    module, which transformers does not replace while it initialises."""

    def reset_parameters(self) -> None:
        imported_constant_(self.weight, RULE_VALUE)
        if self.bias is not None:
            imported_constant_(self.bias, RULE_VALUE)


class DirectWriteReset(nn.Linear):
    """The same rule written as direct in-place writes."""

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.weight.fill_(RULE_VALUE)
            if self.bias is not None:
                self.bias.fill_(RULE_VALUE)


class ResetRules(DiffusionPreTrainedModel):
    """Layers that differ only in how their reset rule writes."""

    config_class = ResetRulesConfig
    capabilities = ()

    def __init__(self, config: ResetRulesConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        width = config.hidden_size
        self.embed = nn.Embedding(config.vocab_size, width)
        self.guarded = InitFunctionReset(width, width)
        self.alias = ImportedAliasReset(width, width)
        self.direct = DirectWriteReset(width, width)
        self.complete = DirectWriteReset(width, width)
        self.post_init()

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        **kwargs: Any,
    ) -> DiffusionModelOutput:
        assert input_ids is not None
        h = self.embed(input_ids)
        h = self.complete(self.direct(self.alias(self.guarded(h))))
        return DiffusionModelOutput(logits=h)


AutoConfig.register(ResetRulesConfig.model_type, ResetRulesConfig, exist_ok=True)
AutoModel.register(ResetRulesConfig, ResetRules, exist_ok=True)


def test_how_a_reset_rule_writes_decides_whether_a_loaded_weight_is_kept(
    tmp_path: Path,
) -> None:
    # The bias of `guarded`, `alias` and `direct` is missing and their weights
    # are in the checkpoint; `complete` has both. While it initialises,
    # transformers replaces `torch.nn.init.constant_` (as an attribute of that
    # module) with a version that skips loaded tensors; the alias imported into
    # this module and a direct in-place write are not replaced.
    network = ResetRules(ResetRulesConfig())
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator))
    assert not any(bool((p == RULE_VALUE).any()) for p in network.parameters())
    network.save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    state = load_file(path)
    for name in ("guarded", "alias", "direct"):
        del state[f"{name}.bias"]
    save_file(state, path, metadata={"format": "pt"})
    reloaded = ResetRules.from_pretrained(tmp_path)
    assert isinstance(reloaded, ResetRules)
    # The missing biases get the rule however it is written.
    for layer in (reloaded.guarded, reloaded.alias, reloaded.direct):
        assert bool((layer.bias == RULE_VALUE).all())
    # `nn.init.constant_` keeps the loaded weight; the imported alias and the
    # direct write overwrite it.
    assert torch.equal(reloaded.guarded.weight, network.guarded.weight)
    assert bool((reloaded.alias.weight == RULE_VALUE).all())
    assert bool((reloaded.direct.weight == RULE_VALUE).all())
    # A layer whose weights were all read is not reset, so even a direct write
    # leaves it as loaded.
    assert torch.equal(reloaded.complete.weight, network.complete.weight)
    assert torch.equal(reloaded.complete.bias, network.complete.bias)
    assert torch.equal(reloaded.embed.weight, network.embed.weight)


class Child(nn.Module):
    """A module with a weight and no reset rule of its own."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))


class Parent(nn.Module):
    """A module whose reset rule also writes its child's weight."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.child = Child(width)
        self.own = nn.Parameter(torch.zeros(width))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.constant_(self.own, RULE_VALUE)
        nn.init.constant_(self.child.weight, RULE_VALUE)


class ParentRule(DiffusionPreTrainedModel):
    """A network around one ``Parent``."""

    config_class = ResetRulesConfig
    capabilities = ()

    def __init__(self, config: ResetRulesConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.parent = Parent(config.hidden_size)
        self.post_init()

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        **kwargs: Any,
    ) -> DiffusionModelOutput:
        assert input_ids is not None
        h = self.embed(input_ids) * self.parent.own * self.parent.child.weight
        return DiffusionModelOutput(logits=h)


@pytest.mark.parametrize("parent_missing", [True, False])
def test_a_parent_rule_writes_a_missing_child_weight_only_when_it_is_called(
    tmp_path: Path, parent_missing: bool
) -> None:
    # In this loading arrangement, the parent is not already marked as
    # initialised. transformers (5.26, for a network defined outside its
    # package) skips it when all its direct parameters and buffers are marked
    # as initialised. The child's weight is missing in both cases; the parent's
    # own parameter only in the first.
    # Its rule is then called and writes the child's weight; otherwise it is
    # not called, and the child's weight is left as allocated (NaN here).
    network = ParentRule(ResetRulesConfig())
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator))
    network.save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    state = load_file(path)
    del state["parent.child.weight"]
    if parent_missing:
        del state["parent.own"]
    save_file(state, path, metadata={"format": "pt"})
    with _filled_uninitialised_memory():
        reloaded = ParentRule.from_pretrained(tmp_path)
    assert isinstance(reloaded, ParentRule)
    child, own = reloaded.parent.child.weight, reloaded.parent.own
    if parent_missing:
        assert bool((child == RULE_VALUE).all()) and bool((own == RULE_VALUE).all())
    else:
        assert bool(child.isnan().all())
        assert torch.equal(own, network.parent.own)
    assert torch.equal(reloaded.embed.weight, network.embed.weight)


class Container(nn.Module):
    """A module with no parameter of its own whose reset rule writes its
    child's weight."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.child = Child(width)

    def reset_parameters(self) -> None:
        nn.init.constant_(self.child.weight, RULE_VALUE)


class ContainerRule(DiffusionPreTrainedModel):
    """A network around one ``Container``."""

    config_class = ResetRulesConfig
    capabilities = ()

    def __init__(self, config: ResetRulesConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.container = Container(config.hidden_size)
        self.post_init()

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        **kwargs: Any,
    ) -> DiffusionModelOutput:
        assert input_ids is not None
        return DiffusionModelOutput(
            logits=self.container.child.weight.expand(*input_ids.shape, -1)
        )


def test_the_rule_of_a_module_without_parameters_of_its_own_is_not_called() -> None:
    # transformers (5.26, for a network defined outside its package) skips a
    # module whose own parameters and buffers are all marked as initialised, which is
    # vacuously true of a module that has none, also at construction.
    network = ContainerRule(ResetRulesConfig())
    assert not network.container.child.weight.any()


class BufferHolder(nn.Module):
    """A module whose only tensor of its own is a non-persistent buffer,
    which its reset rule writes."""

    table: Tensor

    def __init__(self, width: int) -> None:
        super().__init__()
        self.register_buffer("table", torch.zeros(width), persistent=False)

    def reset_parameters(self) -> None:
        nn.init.constant_(self.table, RULE_VALUE)


class BufferRule(DiffusionPreTrainedModel):
    """A network around one ``BufferHolder``."""

    config_class = ResetRulesConfig
    capabilities = ()

    def __init__(self, config: ResetRulesConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.holder = BufferHolder(config.hidden_size)
        self.post_init()

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        **kwargs: Any,
    ) -> DiffusionModelOutput:
        assert input_ids is not None
        return DiffusionModelOutput(logits=self.embed(input_ids) * self.holder.table)


def test_a_module_with_only_a_non_persistent_buffer_has_its_rule_called(
    tmp_path: Path,
) -> None:
    # In this arrangement the module and its non-persistent buffer are not
    # marked as initialised. The rule runs at construction and when loading
    # a checkpoint containing every persistent weight.
    network = BufferRule(ResetRulesConfig())
    assert bool((network.holder.table == RULE_VALUE).all())
    network.save_pretrained(tmp_path)
    assert "holder.table" not in load_file(tmp_path / "model.safetensors")
    with _filled_uninitialised_memory():
        reloaded = BufferRule.from_pretrained(tmp_path)
    assert isinstance(reloaded, BufferRule)
    assert bool((reloaded.holder.table == RULE_VALUE).all())
    assert torch.equal(reloaded.embed.weight, network.embed.weight)
