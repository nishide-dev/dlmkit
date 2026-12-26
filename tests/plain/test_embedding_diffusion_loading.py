"""Saving and loading the plain model that holds an embedding table and a
network over continuous states, and the weights of the composed model.

The models are the baseline's Gaussian embedding diffusion
(``cases.gaussian``: DLMKit's Transformer predicting the clean state, and a
time-conditioned DDiT predicting the velocity) with seeded random weights, on
the CPU. "The same" is bit for bit. No published weights exist for this
family.
"""

import copy
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers import AutoModel, PreTrainedModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from dlmkit._methods.presets import gaussian_embedding_method
from dlmkit.models import DiffusionLanguageModel, EmbeddingRepresentation
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.embedding._plain_configuration import EmbeddingDiffusionConfig
from dlmkit.models.embedding._plain_modeling import EmbeddingDiffusionModel
from dlmkit.types import DiffusionState
from tests.plain.baseline import cases
from tests.support.bits import assert_same_bits
from tests.support.copies import on_copies

pytestmark = pytest.mark.filterwarnings("error")

PREDICTIONS = ("x0", "velocity")
KINDS = {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"}


def plain_config(composed: DiffusionLanguageModel) -> EmbeddingDiffusionConfig:
    return EmbeddingDiffusionConfig(
        network=copy.deepcopy(composed.config.network),
        representation=copy.deepcopy(composed.config.representation),
    )


def plain_of(composed: DiffusionLanguageModel) -> EmbeddingDiffusionModel:
    model = EmbeddingDiffusionModel(plain_config(composed))
    model.load_state_dict(composed.state_dict(), strict=True)
    return model.eval()


def _without_issues(info: dict[str, Any]) -> None:
    # The composed model's loading adds where a publisher's checkpoint came
    # from: none here.
    assert info.pop("checkpoint_origin", None) is None
    assert set(info) == KINDS
    assert {kind: len(found) for kind, found in info.items()} == dict.fromkeys(KINDS, 0)


def load(entry: Any, directory: Path, **options: Any) -> PreTrainedModel:
    """``entry.from_pretrained`` with 0 missing, 0 unexpected and 0
    mismatched keys."""
    model, info = entry.from_pretrained(directory, output_loading_info=True, **options)
    _without_issues(info)
    return model


def assert_same_tensors(actual: dict[str, Tensor], expected: dict[str, Tensor]) -> None:
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        assert_same_bits(actual[name], value, name)


def assert_same_predictions(model: Any, reference: Any, prediction: str) -> None:
    """The predictions of the method bound to the plain model and of the
    reference (another plain model bound to the method, or a composed
    model), on whole and padded states, in eval mode."""
    bound = gaussian_embedding_method(prediction=prediction).bind(model.eval())
    other: Any = reference.eval()
    if not isinstance(reference, DiffusionLanguageModel):
        other = gaussian_embedding_method(prediction=prediction).bind(other)
    states = cases.continuous_states(2, 10, cases.EMBEDDING_WIDTH, seed=60)
    for name in ("whole", "padded"):
        state: DiffusionState = states[name]
        with torch.no_grad():
            predictions = on_copies(state, bound.predict, other.predict)
        actual, expected = (each.x0 for each in predictions)
        assert expected is not None and bool(expected.std() > 0)
        assert actual is not None
        assert_same_bits(actual, expected, name)


# --- the save check -----------------------------------------------------------------


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_model_is_saved_under_the_composed_names_and_read_back(
    tmp_path: Path, prediction: str
) -> None:
    composed = cases.gaussian(34, prediction)
    model = plain_of(composed)
    model.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "model.safetensors")
    # The names and values of the model, which are the composed model's.
    assert_same_tensors(saved, model.state_dict())
    assert_same_tensors(saved, composed.state_dict())
    assert "representation.embedding.weight" in saved
    assert all(name.startswith("network.") for name in saved if "embedding" not in name)
    again = load(EmbeddingDiffusionModel, tmp_path)
    assert type(again) is EmbeddingDiffusionModel
    assert_same_tensors(again.state_dict(), model.state_dict())
    assert again.config.to_dict() == {
        **model.config.to_dict(),
        "_name_or_path": str(tmp_path),
    }
    assert_same_predictions(again, model, prediction)
    assert_same_predictions(again, composed, prediction)


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_a_composed_models_weights_load_by_their_names(
    tmp_path: Path, prediction: str
) -> None:
    """The composed model's save, read with the plain configuration of the
    same network and table: nothing missing, unexpected or mismatched, no
    renaming; and the other way round."""
    composed = cases.gaussian(34, prediction).eval()
    composed.save_pretrained(tmp_path / "composed")
    model = load(
        EmbeddingDiffusionModel, tmp_path / "composed", config=plain_config(composed)
    )
    assert_same_tensors(model.state_dict(), composed.state_dict())
    assert_same_predictions(model, composed, prediction)
    model.save_pretrained(tmp_path / "plain")
    back = load(
        DiffusionLanguageModel,
        tmp_path / "plain",
        config=copy.deepcopy(composed.config),
    )
    assert_same_tensors(back.state_dict(), composed.state_dict())


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_a_new_model_draws_the_composed_models_weights(prediction: str) -> None:
    """Built from the same seed, the plain model's weights are the composed
    model's: the two build the network, then the table, the same way."""
    composed = cases.gaussian(34, prediction)
    torch.manual_seed(7)
    model = EmbeddingDiffusionModel(plain_config(composed))
    torch.manual_seed(7)
    fresh = DiffusionLanguageModel(copy.deepcopy(composed.config))
    assert_same_tensors(model.state_dict(), fresh.state_dict())


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_a_dtype_at_loading_reaches_both_children(
    tmp_path: Path, prediction: str
) -> None:
    model = plain_of(cases.gaussian(34, prediction))
    model.save_pretrained(tmp_path)
    again = cast(
        EmbeddingDiffusionModel,
        load(EmbeddingDiffusionModel, tmp_path, dtype=torch.bfloat16),
    )
    assert {p.dtype for p in again.parameters()} == {torch.bfloat16}
    for name, value in model.state_dict().items():
        assert_same_bits(again.state_dict()[name], value.to(torch.bfloat16), name)


# --- what the model declares ------------------------------------------------------


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_model_declares_its_networks_declarations_and_the_table(
    prediction: str,
) -> None:
    model = plain_of(cases.gaussian(34, prediction))
    network = model.network
    assert isinstance(model, OwnNamesOnSave)
    assert model.token_representation is model.representation
    assert isinstance(model.representation, EmbeddingRepresentation)
    assert list(dict(model.named_children())) == ["network", "representation"]
    for declared in ("capabilities", "reads_tokens", "reads_time", "embedding_dim"):
        assert getattr(model, declared) == getattr(network, declared), declared
    # A network that returns states has no vocabulary to compare.
    assert not hasattr(model, "vocab_size") and not hasattr(network, "vocab_size")
    assert model.get_input_embeddings() is network.in_proj
    assert model.get_output_embeddings() is None
    assert not model.can_generate() and not hasattr(model, "generate")
    for refused, reason in (
        (lambda: model.resize_token_embeddings(4), "resize its vocabulary"),
        (lambda: model.set_input_embeddings(network.in_proj), "resize its vocabulary"),
        (
            lambda: model.set_output_embeddings(network.out_proj),
            "replace its output layer",
        ),
    ):
        with pytest.raises(
            NotImplementedError, match=f"^EmbeddingDiffusionModel does not {reason}: "
        ):
            refused()


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_call_is_the_networks(prediction: str) -> None:
    model = plain_of(cases.gaussian(34, prediction))
    state = cases.continuous_states(2, 10, cases.EMBEDDING_WIDTH, seed=61)["padded"]
    call = {
        "latents": state.x,
        "timestep": state.t,
        "attention_mask": state.attention_mask,
    }
    with torch.no_grad():
        actual, expected = on_copies(
            call,
            lambda own: model(**own).logits,
            lambda own: model.network(**own).logits,
        )
    assert_same_bits(actual, expected, "the call")
    with pytest.raises(ValueError, match="reads continuous states"):
        model(input_ids=torch.zeros(2, 4, dtype=torch.long), timestep=state.t)


# --- the registration -----------------------------------------------------------


def test_the_registry_holds_the_pair_and_registers_only_when_called(
    tmp_path: Path, plain_auto: Any
) -> None:
    assert PLAIN_MODELS.count((EmbeddingDiffusionConfig, EmbeddingDiffusionModel)) == 1
    assert "dlmkit_embedding_diffusion" not in CONFIG_MAPPING
    model = plain_of(cases.gaussian(34, "x0"))
    model.save_pretrained(tmp_path)
    # The class reads its save without the registration.
    load(EmbeddingDiffusionModel, tmp_path)
    plain_auto(register_plain_models)
    register_plain_models()
    assert CONFIG_MAPPING["dlmkit_embedding_diffusion"] is EmbeddingDiffusionConfig
    assert AutoModel._model_mapping[EmbeddingDiffusionConfig] is EmbeddingDiffusionModel
    again = load(AutoModel, tmp_path)
    assert type(again) is EmbeddingDiffusionModel
    assert_same_tensors(again.state_dict(), model.state_dict())
