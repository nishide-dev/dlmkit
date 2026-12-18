"""The composed model: one configuration, saving and loading, swapping a
component, the two modes of ``forward``, randomness, bf16, and the
workarounds for the transformers internals the composed model relies on."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open
from torch import Tensor
from transformers import AutoModel
from transformers.models.t5.configuration_t5 import T5Config
from transformers.models.t5.modeling_t5 import T5EncoderModel

from dlmkit import registry
from dlmkit.data import DiffusionLanguageModelCollator
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DDiTConfig,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    ELFRepresentation,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    elf_config,
    mdlm_config,
    sedd_config,
)
from dlmkit.objectives import (
    ELFState,
    GaussianX0Objective,
    MDLMObjective,
    Objective,
    ScoreEntropyObjective,
)
from dlmkit.parameterizations import SUBSParameterization, X0Parameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.registry import ComponentConfigError, register
from dlmkit.schedules import CosineGaussianSchedule, UniformTimeSampler
from dlmkit.types import DiffusionState

SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}
TINY_T5 = T5Config(
    vocab_size=64,
    d_model=16,
    d_kv=4,
    d_ff=32,
    num_layers=2,
    num_heads=4,
    dropout_rate=0.0,
)


def _gaussian() -> DiffusionLanguageModelConfig:
    return DiffusionLanguageModelConfig(
        network=TransformerConfig(embedding_dim=8, **SIZES),
        representation=EmbeddingRepresentationConfig(vocab_size=64, embedding_dim=8),
        process=GaussianDiffusion(CosineGaussianSchedule()),
        parameterization=X0Parameterization(),
        objective=GaussianX0Objective(),
    )


def _plug_in() -> DiffusionLanguageModelConfig:
    # UDLM's and Duo's reading of a uniform model's output.
    config = sedd_config(
        graph="uniform", vocab_size=64, dropout=0.0, cond_dim=16, **SIZES
    )
    config.parameterization = {"type": "plug_in"}
    return config


def _elf(source: str | None = None) -> DiffusionLanguageModelConfig:
    return elf_config(
        encoder=TINY_T5,
        encoder_source=source,
        allow_random_encoder=source is None,
        vocab_size=60,
        max_position_embeddings=16,
        bottleneck_dim=4,
        **SIZES,
    )


CONFIGS: dict[str, Callable[[], DiffusionLanguageModelConfig]] = {
    "mdlm": lambda: mdlm_config(vocab_size=64, dropout=0.0, cond_dim=16, **SIZES),
    "sedd": lambda: sedd_config(vocab_size=64, dropout=0.0, cond_dim=16, **SIZES),
    "sedd_uniform": lambda: sedd_config(
        graph="uniform", vocab_size=64, dropout=0.0, cond_dim=16, **SIZES
    ),
    "gaussian": _gaussian,
    "elf": _elf,
    "plug_in": _plug_in,
}


def _randomized(model: DiffusionLanguageModel) -> DiffusionLanguageModel:
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))
    return model


def _batch() -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(4)
    ids = torch.randint(0, 60, (3, 12), generator=generator)
    mask = torch.ones(3, 12, dtype=torch.bool)
    mask[1, 9:] = False
    return ids, mask


def _loss(model: DiffusionLanguageModel) -> Tensor:
    ids, mask = _batch()
    out = model(
        input_ids=ids,
        attention_mask=mask,
        generator=torch.Generator().manual_seed(5),
    )
    assert out.loss is not None
    return out.loss


@pytest.fixture
def t5_source(tmp_path: Path) -> str:
    """A tiny random T5 encoder saved in a local directory, as the source of a
    referenced encoder."""
    torch.manual_seed(0)
    encoder = T5EncoderModel(TINY_T5)
    directory = tmp_path / "t5"
    encoder.save_pretrained(directory)
    return str(directory)


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_save_and_reload_are_bitwise(name: str, tmp_path: Path) -> None:
    model = _randomized(DiffusionLanguageModel(CONFIGS[name]()))
    model.save_pretrained(tmp_path)
    reloaded = AutoModel.from_pretrained(tmp_path)
    assert type(reloaded) is DiffusionLanguageModel
    assert reloaded.config.to_diff_dict() == model.config.to_diff_dict()
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    model.train()
    reloaded.train()
    assert torch.equal(_loss(reloaded), _loss(model))


def test_saved_config_names_the_class_and_the_model_type(tmp_path: Path) -> None:
    DiffusionLanguageModel(CONFIGS["mdlm"]()).save_pretrained(tmp_path)
    data = json.loads((tmp_path / "config.json").read_text())
    assert data["model_type"] == "dlmkit_diffusion_language_model"
    assert data["architectures"] == ["DiffusionLanguageModel"]


def test_config_nests_the_network_and_names_the_components() -> None:
    model = DiffusionLanguageModel(CONFIGS["sedd"]())
    data = model.config.to_dict()
    assert data["network"]["model_type"] == "dlmkit_ddit"
    assert data["process"] == {
        "type": "masked",
        "mask_token_id": 63,
        "schedule": {"type": "log_linear", "eps": 0.001},
    }
    assert data["parameterization"] == {"type": "log_score", "scale_by_noise": True}
    assert data["time_input"] == "total_noise"
    # One configuration object for the nested network and the composed model.
    assert model.config.network is model.network.config
    rebuilt = DiffusionLanguageModelConfig.from_dict(data)
    assert isinstance(rebuilt.network, DDiTConfig)
    assert rebuilt.to_diff_dict() == model.config.to_diff_dict()


@pytest.mark.parametrize("field", ["network", "representation"])
def test_an_unregistered_model_type_points_to_both_ways_of_loading_it(
    field: str,
) -> None:
    data = CONFIGS["mdlm"]().to_dict()
    data[field] = {"model_type": "no_such_network", "hidden_size": 8}
    with pytest.raises(ValueError) as raised:
        DiffusionLanguageModelConfig.from_dict(data)
    assert str(raised.value) == (
        f"the {field} configuration has model_type 'no_such_network', for which "
        "no configuration class is registered with transformers' AutoConfig; "
        "import the module that registers it first, or share the model together "
        "with that module (see 'Share a model that holds your components' in "
        "the guide 'Try a new method from training')"
    )


def test_swap_replaces_one_component_and_the_config_follows(tmp_path: Path) -> None:
    model = _randomized(DiffusionLanguageModel(CONFIGS["mdlm"]())).train()
    objective = MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))
    assert model.swap(objective=objective) is model
    assert model.objective is objective
    assert model.config.objective == objective.to_config()
    swapped_loss = _loss(model)
    model.save_pretrained(tmp_path)
    reloaded = DiffusionLanguageModel.from_pretrained(tmp_path).train()
    assert reloaded.config.objective == objective.to_config()
    assert isinstance(reloaded.objective, MDLMObjective)
    assert torch.equal(_loss(reloaded), swapped_loss)


def test_swap_takes_a_configuration() -> None:
    model = DiffusionLanguageModel(CONFIGS["mdlm"]())
    process = {
        "type": "masked",
        "mask_token_id": 63,
        "schedule": {"type": "log_linear", "eps": 1e-4},
    }
    model.swap(process=process)
    assert model.config.process == process
    assert model.process.to_config()["schedule"] == {"type": "log_linear", "eps": 1e-4}


def test_incompatible_swap_raises_and_changes_nothing() -> None:
    model = DiffusionLanguageModel(CONFIGS["mdlm"]())
    before = model.config.to_dict()
    objective = model.objective
    with pytest.raises(IncompatibleComponentsError, match="log_score"):
        model.swap(objective=ScoreEntropyObjective(score_from="log_score"))
    with pytest.raises(IncompatibleComponentsError, match="mask_token_id"):
        model.swap(
            process={
                "type": "masked",
                "mask_token_id": 64,
                "schedule": {"type": "log_linear"},
            }
        )
    assert model.config.to_dict() == before
    assert model.objective is objective


def test_swap_refuses_what_it_cannot_record() -> None:
    model = DiffusionLanguageModel(CONFIGS["mdlm"]())
    before = model.config.to_dict()

    class Unregistered(MDLMObjective):
        pass

    with pytest.raises(ComponentConfigError):
        model.swap(objective=Unregistered())
    with pytest.raises(TypeError, match="swap"):
        model.swap(network=DDiTConfig())
    with pytest.raises(TypeError, match="Objective"):
        model.swap(objective=SUBSParameterization())
    assert model.config.to_dict() == before


def test_components_are_assigned_through_swap() -> None:
    model = DiffusionLanguageModel(CONFIGS["mdlm"]())
    with pytest.raises(AttributeError, match="swap"):
        model.objective = MDLMObjective()


@register("test_models_weighted_mdlm")
class WeightedMDLM(MDLMObjective):
    """A user's objective, registered under its own name."""


def test_a_registered_user_component_round_trips(tmp_path: Path) -> None:
    model = DiffusionLanguageModel(CONFIGS["mdlm"]())
    model.swap(objective=WeightedMDLM())
    assert model.config.objective is not None
    assert model.config.objective["type"] == "test_models_weighted_mdlm"
    model.save_pretrained(tmp_path)
    assert (
        type(DiffusionLanguageModel.from_pretrained(tmp_path).objective) is WeightedMDLM
    )


_REDEFINABLE_OBJECTIVE = """
from dlmkit.objectives import MDLMObjective
from dlmkit.registry import register


@register("test_models_redefined_mdlm")
class RedefinedMDLM(MDLMObjective):
    pass
"""


def _define_objective() -> type[MDLMObjective]:
    """Define the registered objective again, as re-running a notebook cell
    does: the same module and qualified name, a new class."""
    namespace: dict[str, object] = {"__name__": "__main__"}
    exec(_REDEFINABLE_OBJECTIVE, namespace)
    cls = namespace["RedefinedMDLM"]
    assert isinstance(cls, type) and issubclass(cls, MDLMObjective)
    return cls


@pytest.fixture
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Registrations made by a test are undone after it."""
    monkeypatch.setattr(
        registry,
        "_BY_KIND",
        {kind: dict(names) for kind, names in registry._BY_KIND.items()},
    )
    monkeypatch.setattr(registry, "_BY_CLASS", dict(registry._BY_CLASS))


ACTIONABLE = (
    r"build the component again from the current class and pass it to model\.swap"
)


@pytest.mark.usefixtures("isolated_registry")
def test_a_model_holding_a_redefined_class_is_not_saved_until_swapped(
    tmp_path: Path,
) -> None:
    old_class = _define_objective()
    model = DiffusionLanguageModel(CONFIGS["mdlm"]())
    model.swap(objective=old_class())
    old = model.objective
    before = model.config.to_dict()
    new_class = _define_objective()

    # The configuration the model holds would build the new class, which may
    # take other arguments or compute another loss: saving is refused.
    with pytest.raises(ComponentConfigError, match=ACTIONABLE):
        model.save_pretrained(tmp_path / "refused")
    assert not (tmp_path / "refused").exists()
    # So is swapping in another component of the old class.
    with pytest.raises(ComponentConfigError, match=ACTIONABLE):
        model.swap(objective=old_class())
    assert model.objective is old
    assert model.config.to_dict() == before

    # A component of the new class is swapped in, saved and read back as it.
    model.swap(objective=new_class())
    model.save_pretrained(tmp_path / "saved")
    reloaded = DiffusionLanguageModel.from_pretrained(tmp_path / "saved")
    assert type(reloaded.objective) is new_class


@pytest.mark.usefixtures("isolated_registry")
def test_a_factory_called_twice_replaces_the_registration(tmp_path: Path) -> None:
    # Each call defines a class with the same module and qualified name
    # (``make.<locals>.Made``), so the second registration replaces the first,
    # and a model that holds an instance of the first is not saved.
    def make() -> type[MDLMObjective]:
        @register("test_models_made_mdlm")
        class Made(MDLMObjective):
            pass

        return Made

    first = make()
    model = DiffusionLanguageModel(CONFIGS["mdlm"]())
    model.swap(objective=first())
    second = make()

    assert registry.registered()[Objective]["test_models_made_mdlm"] is second
    with pytest.raises(ComponentConfigError, match=ACTIONABLE):
        model.save_pretrained(tmp_path)
    assert not tmp_path.joinpath("config.json").exists()


@pytest.mark.usefixtures("isolated_registry")
def test_a_nested_component_of_a_redefined_class_is_not_saved(tmp_path: Path) -> None:
    # An objective built before the redefinition holds the old class's time
    # sampler; writing the objective reaches it.
    source = """
from dlmkit.registry import register
from dlmkit.schedules import UniformTimeSampler


@register("test_models_redefined_time")
class RedefinedTime(UniformTimeSampler):
    pass
"""
    namespace: dict[str, object] = {"__name__": "__main__"}
    exec(source, namespace)
    old_time = namespace["RedefinedTime"]
    assert isinstance(old_time, type) and issubclass(old_time, UniformTimeSampler)
    model = DiffusionLanguageModel(CONFIGS["mdlm"]())
    model.swap(objective=MDLMObjective(old_time()))
    exec(source, {"__name__": "__main__"})

    with pytest.raises(ComponentConfigError, match=ACTIONABLE):
        model.save_pretrained(tmp_path)
    assert not tmp_path.joinpath("config.json").exists()


_CONSTRUCTED: list[float] = []


@register("test_models_counting_mdlm")
class CountingMDLM(MDLMObjective):
    """Counts its constructions, each of which draws a random number."""

    def __init__(self) -> None:
        super().__init__()
        _CONSTRUCTED.append(float(torch.rand(())))


def test_saving_builds_no_component_and_draws_no_random_number(
    tmp_path: Path,
) -> None:
    model = DiffusionLanguageModel(CONFIGS["mdlm"]())
    model.swap(objective=CountingMDLM())
    constructed = len(_CONSTRUCTED)
    state = torch.get_rng_state()

    model.save_pretrained(tmp_path)

    assert len(_CONSTRUCTED) == constructed
    assert torch.equal(torch.get_rng_state(), state)


def test_a_configuration_written_without_defaults_is_saved(tmp_path: Path) -> None:
    # A configuration may omit arguments that have defaults (a hand-written
    # config.json, or one saved before a default argument was added); it is
    # saved as recorded.
    config = CONFIGS["mdlm"]()
    config.process = {
        "type": "masked",
        "mask_token_id": 63,
        "schedule": {"type": "log_linear"},
    }
    config.objective = {"type": "mdlm"}
    model = DiffusionLanguageModel(config)
    model.save_pretrained(tmp_path)
    reloaded = DiffusionLanguageModel.from_pretrained(tmp_path)
    assert reloaded.config.process == config.process


def test_construction_checks_the_network_against_the_components() -> None:
    config = mdlm_config(
        network=DDiTConfig(vocab_size=32, cond_dim=16, **SIZES), mask_token_id=40
    )
    with pytest.raises(IncompatibleComponentsError, match="mask_token_id"):
        DiffusionLanguageModel(config)
    gaussian = _gaussian()
    gaussian.representation = EmbeddingRepresentationConfig(64, 6)
    with pytest.raises(IncompatibleComponentsError, match="embedding_dim"):
        DiffusionLanguageModel(gaussian)
    elf = _elf()
    elf.objective = GaussianX0Objective().to_config()
    with pytest.raises(IncompatibleComponentsError):
        DiffusionLanguageModel(elf)
    total_noise = CONFIGS["mdlm"]()
    total_noise.time_input = "total_noise"
    total_noise.process = {
        "type": "masked",
        "mask_token_id": 63,
        "schedule": {"type": "log_linear", "eps": 0.0},
    }
    with pytest.raises(IncompatibleComponentsError, match="total noise"):
        DiffusionLanguageModel(total_noise)


def test_forward_refuses_ambiguous_inputs() -> None:
    model = _randomized(DiffusionLanguageModel(CONFIGS["mdlm"]())).train()
    ids, _ = _batch()
    t = torch.full((3,), 0.5)
    with pytest.raises(ValueError, match="clean sequences"):
        model()
    with pytest.raises(TypeError, match="prediction"):
        model(input_ids=ids, decode=torch.zeros(3, dtype=torch.bool))
    with pytest.raises(ValueError, match="not both"):
        model(input_ids=ids, latents=torch.zeros(3, 12, 8))
    with pytest.raises(ValueError, match="not both"):
        model(input_ids=ids, latents=torch.zeros(3, 12, 8), timestep=t)
    with pytest.raises(ValueError, match="labels belong to training"):
        model(input_ids=ids, labels=ids, timestep=t)
    with pytest.raises(ValueError, match="generator belong to training"):
        model(input_ids=ids, timestep=t, generator=torch.Generator())


def test_a_collated_batch_in_a_prediction_call_names_the_inputs_to_pass() -> None:
    model = _randomized(DiffusionLanguageModel(CONFIGS["mdlm"]())).eval()
    batch = DiffusionLanguageModelCollator(pad_token_id=0)(
        [{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}]
    )
    with pytest.raises(ValueError, match="labels belong to training") as caught:
        model(**batch, timestep=torch.tensor([0.5, 0.5]))
    message = str(caught.value)
    for part in (
        "input_ids or latents",
        "timestep,",
        "an optional attention_mask",
        "the state fields the network reads",
        "without labels and generator",
    ):
        assert part in message, part


def test_forward_without_a_generator_draws_from_the_default_one() -> None:
    model = _randomized(DiffusionLanguageModel(CONFIGS["mdlm"]())).train()
    ids, mask = _batch()
    torch.manual_seed(7)
    first = model(input_ids=ids, attention_mask=mask).loss
    torch.manual_seed(7)
    second = model(input_ids=ids, attention_mask=mask).loss
    assert torch.equal(first, second)


@pytest.mark.parametrize("name", ["mdlm", "sedd", "plug_in", "gaussian", "elf"])
def test_forward_with_timestep_is_the_prediction(name: str) -> None:
    model = _randomized(DiffusionLanguageModel(CONFIGS[name]())).eval()
    t = torch.tensor([0.2, 0.5, 0.9])
    generator = torch.Generator().manual_seed(0)
    if name in ("mdlm", "sedd", "plug_in"):
        x = torch.randint(0, 64, (3, 12), generator=generator)
        state = DiffusionState(x=x, t=t)
        out = model(input_ids=x, timestep=t)
    else:
        width = 8 if name == "gaussian" else 16
        x = torch.randn(3, 12, width, generator=generator)
        if name == "gaussian":
            state = DiffusionState(x=x, t=t)
            out = model(latents=x, timestep=t)
        else:
            extra = {
                "decode": torch.tensor([False, True, False]),
                "self_condition": torch.zeros_like(x),
                "guidance_scale": torch.ones(3),
            }
            state = ELFState(x=x, t=t, **extra)
            out = model(latents=x, timestep=t, **extra)
    with torch.no_grad():
        prediction = model.predict(state)
    for field in ("log_probs", "x0", "log_score", "logits"):
        expected = getattr(prediction, field)
        actual = getattr(out, field)
        assert (actual is None) == (expected is None), field
        if expected is not None:
            assert torch.equal(actual, expected), field


@pytest.mark.parametrize(
    ("parameterization", "has_logits"), [("softmax", True), ("subs", False)]
)
def test_the_prediction_has_logits_when_the_parameterization_gives_them(
    parameterization: str, has_logits: bool
) -> None:
    model = _randomized(DiffusionLanguageModel(CONFIGS["mdlm"]())).eval()
    model.swap(parameterization={"type": parameterization})
    x = torch.randint(0, 63, (3, 12), generator=torch.Generator().manual_seed(0))
    t = torch.tensor([0.2, 0.5, 0.9])
    with torch.no_grad():
        out = model(input_ids=x, timestep=t)
        raw = model.network(input_ids=x, timestep=t).logits
    if has_logits:
        # The network's raw output, as transformers' models give ``logits``.
        assert out.logits is not None
        assert torch.equal(out.logits, raw)
        assert out["logits"] is out.logits
    else:
        assert out.logits is None
        assert "logits" not in out


def test_return_dict_false_gives_the_fields_as_a_tuple() -> None:
    # As transformers' models: the output's fields that are not None, in order.
    model = _randomized(DiffusionLanguageModel(CONFIGS["mdlm"]()))
    model.swap(parameterization={"type": "softmax"})
    ids, mask = _batch()
    t = torch.tensor([0.2, 0.5, 0.9])
    model.eval()
    with torch.no_grad():
        out = model(input_ids=ids, timestep=t)
        plain = model(input_ids=ids, timestep=t, return_dict=False)
        assert model(input_ids=ids, timestep=t, return_dict=True).keys() == out.keys()
    assert isinstance(plain, tuple) and len(plain) == 2
    assert torch.equal(plain[0], out.log_probs)
    assert torch.equal(plain[1], out.logits)
    model.train()
    out = model(
        input_ids=ids, attention_mask=mask, generator=torch.Generator().manual_seed(0)
    )
    plain = model(
        input_ids=ids,
        attention_mask=mask,
        generator=torch.Generator().manual_seed(0),
        return_dict=False,
    )
    assert isinstance(plain, tuple) and len(plain) == 2
    assert torch.equal(plain[0], out.loss)
    assert plain[1].keys() == out.metrics.keys()


def test_the_configured_return_dict_is_the_default() -> None:
    model = _randomized(DiffusionLanguageModel(CONFIGS["mdlm"]())).eval()
    ids, _ = _batch()
    t = torch.tensor([0.2, 0.5, 0.9])
    model.config.return_dict = False
    with torch.no_grad():
        assert isinstance(model(input_ids=ids, timestep=t), tuple)
        out = model(input_ids=ids, timestep=t, return_dict=True)
    assert out.log_probs is not None


def test_predict_refuses_a_state_the_network_cannot_read() -> None:
    model = DiffusionLanguageModel(_elf())
    with pytest.raises(TypeError, match="ELFState"):
        model.predict(DiffusionState(x=torch.zeros(1, 4, 16), t=torch.ones(1)))


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_training_step_with_bf16_parameters(name: str) -> None:
    model = (
        _randomized(DiffusionLanguageModel(CONFIGS[name]())).to(torch.bfloat16).train()
    )
    loss = _loss(model)
    assert loss.dtype == torch.float32
    assert bool(loss.isfinite())
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None and g.dtype == torch.bfloat16 for g in grads)
    assert all(bool(g.isfinite().all()) for g in grads if g is not None)


def test_from_pretrained_in_bf16_builds_every_part_in_bf16(tmp_path: Path) -> None:
    DiffusionLanguageModel(CONFIGS["sedd"]()).save_pretrained(tmp_path)
    model = DiffusionLanguageModel.from_pretrained(tmp_path, dtype=torch.bfloat16)
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    assert bool(_loss(model).isfinite())


# --- the transformers internals the composed model relies on ------------------


def test_construction_on_the_meta_device_builds_the_components_on_the_cpu() -> None:
    # from_pretrained runs __init__ under torch.device("meta"); the check of
    # SEDD's total noise reads a number from the schedule, which a meta tensor
    # cannot give.
    with torch.device("meta"):
        model = DiffusionLanguageModel(CONFIGS["sedd"]())
    assert next(model.network.parameters()).device.type == "meta"
    assert model.process.to_config() == model.config.process


def test_input_embeddings_are_the_networks() -> None:
    # Quantizers (torchao, for instance) call get_input_embeddings on the
    # model they convert.
    model = DiffusionLanguageModel(CONFIGS["mdlm"]())
    assert model.get_input_embeddings() is model.network.embedding


def test_properties_of_the_parts_reach_the_composed_model(t5_source: str) -> None:
    # post_init collects these from the direct children only, so the network
    # and the representation are direct children.
    model = DiffusionLanguageModel(_elf(t5_source))
    no_split, ignored = model._no_split_modules, model._keys_to_ignore_on_save
    assert isinstance(no_split, set) and isinstance(ignored, set)
    assert {"ELFBlock", "T5Block"} <= no_split
    assert "representation.encoder.shared.weight" in ignored
    assert {name for name, _ in model.named_children()} >= {"network", "representation"}


def test_a_referenced_encoder_is_read_on_loading_and_not_saved(
    t5_source: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model = _randomized(DiffusionLanguageModel(_elf(t5_source)))
    model.load_referenced_weights()
    source = T5EncoderModel.from_pretrained(t5_source).state_dict()
    model.save_pretrained(tmp_path / "model")
    with safe_open(tmp_path / "model" / "model.safetensors", "pt") as file:
        names = list(file.keys())
    assert names and not any(".encoder." in name for name in names)
    caplog.clear()
    reloaded = DiffusionLanguageModel.from_pretrained(tmp_path / "model")
    # The encoder's tied embedding is absent from the file by design;
    # transformers would otherwise log it as a corrupted checkpoint.
    assert "corrupted" not in caplog.text
    representation = reloaded.representation
    assert isinstance(representation, ELFRepresentation)
    for name, value in representation.encoder.state_dict().items():
        assert torch.equal(value, source[name]), name
    assert (
        representation.encoder.shared.weight
        is representation.encoder.encoder.embed_tokens.weight
    )
    assert not any(p.requires_grad for p in representation.encoder.parameters())
    model.train()
    reloaded.train()
    assert torch.equal(_loss(reloaded), _loss(model))


def test_the_encoder_stays_frozen_after_loading(tmp_path: Path) -> None:
    # Loading sets requires_grad on every parameter it reads; the composed
    # model freezes the encoder again.
    model = DiffusionLanguageModel(_elf())
    assert isinstance(model.representation, ELFRepresentation)
    assert not any(p.requires_grad for p in model.representation.encoder.parameters())
    model.save_pretrained(tmp_path)
    reloaded = DiffusionLanguageModel.from_pretrained(tmp_path)
    representation = reloaded.representation
    assert isinstance(representation, ELFRepresentation)
    assert not any(p.requires_grad for p in representation.encoder.parameters())
    assert representation.unembedding.weight.requires_grad
    reloaded.train()
    assert not representation.encoder.training


def test_a_representation_alone_reads_its_referenced_encoder(
    t5_source: str, tmp_path: Path
) -> None:
    config = _elf(t5_source).representation
    assert config is not None
    representation = AutoModel.from_config(config)
    assert isinstance(representation, ELFRepresentation)
    representation.save_pretrained(tmp_path)
    reloaded = AutoModel.from_pretrained(tmp_path)
    assert isinstance(reloaded, ELFRepresentation)
    source = T5EncoderModel.from_pretrained(t5_source).state_dict()
    for name, value in reloaded.encoder.state_dict().items():
        assert torch.equal(value, source[name]), name
    assert not any(p.requires_grad for p in reloaded.encoder.parameters())
