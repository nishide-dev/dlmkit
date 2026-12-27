"""Saving and loading the plain model that holds an embedding table and a
network over continuous states.

The models are the baseline's Gaussian embedding diffusion
(``weighted.gaussian``: DLMKit's Transformer predicting the clean state, and a
time-conditioned DDiT predicting the velocity) with seeded random weights, on
the CPU. "The same" is bit for bit. The reference of what the model adds to
its two children is the same method over the children held apart
(``tests/support/embedding_reference.py``). No published weights exist for
this family.
"""

import copy
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers import AutoModel, PreTrainedModel

from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import gaussian_embedding_method
from dlmkit.models import EmbeddingRepresentation
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.embedding._plain_modeling import EmbeddingDiffusionModel
from dlmkit.types import DiffusionState
from tests.plain.baseline import inputs, weighted
from tests.support.bits import assert_same_bits
from tests.support.copies import on_copies
from tests.support.embedding_reference import Parts, over_parts

pytestmark = pytest.mark.filterwarnings("error")

PREDICTIONS = ("x0", "velocity")
KINDS = {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"}


def model_of(prediction: str) -> EmbeddingDiffusionModel:
    model = weighted.gaussian(34, prediction).network
    assert isinstance(model, EmbeddingDiffusionModel)
    return model.eval()


def _without_issues(info: dict[str, Any]) -> None:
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


def assert_same_predictions(model: Any, reference: BoundMethod, prediction: str):
    """The predictions of the method bound to the model and of the reference,
    on whole and padded states, in eval mode."""
    bound = gaussian_embedding_method(prediction=prediction).bind(model.eval())
    other = reference.eval()
    states = inputs.continuous_states(2, 10, inputs.EMBEDDING_WIDTH, seed=60)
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
def test_the_model_is_saved_under_its_childrens_names_and_read_back(
    tmp_path: Path, prediction: str
) -> None:
    model = model_of(prediction)
    model.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "model.safetensors")
    # The names and values of the two children, each under its prefix.
    parts = {f"network.{n}": v for n, v in model.network.state_dict().items()}
    table = model.representation.embedding.weight
    parts["representation.embedding.weight"] = table.detach()
    assert_same_tensors(saved, parts)
    assert_same_tensors(saved, model.state_dict())
    again = load(EmbeddingDiffusionModel, tmp_path)
    assert type(again) is EmbeddingDiffusionModel
    assert_same_tensors(again.state_dict(), model.state_dict())
    assert again.config.to_dict() == {
        **model.config.to_dict(),
        "_name_or_path": str(tmp_path),
    }
    bound = gaussian_embedding_method(prediction=prediction).bind(model)
    assert_same_predictions(again, bound, prediction)
    assert_same_predictions(again, over_parts(bound), prediction)


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_a_new_model_draws_its_childrens_weights(prediction: str) -> None:
    """Built from the same seed, the model's weights are those of its network
    and then its table, built one after the other."""
    config = model_of(prediction).config
    torch.manual_seed(7)
    model = EmbeddingDiffusionModel(copy.deepcopy(config))
    torch.manual_seed(7)
    parts = Parts(config)
    assert_same_tensors(
        dict(model.named_parameters()),
        {n: p for n, p in parts.named_parameters()},
    )


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_a_dtype_at_loading_reaches_both_children(
    tmp_path: Path, prediction: str
) -> None:
    model = model_of(prediction)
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
    model = model_of(prediction)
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
    model = model_of(prediction)
    state = inputs.continuous_states(2, 10, inputs.EMBEDDING_WIDTH, seed=61)["padded"]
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


def test_a_save_is_read_by_its_class_and_by_auto_model(tmp_path: Path) -> None:
    model = model_of("x0")
    model.save_pretrained(tmp_path)
    load(EmbeddingDiffusionModel, tmp_path)
    again = load(AutoModel, tmp_path)
    assert type(again) is EmbeddingDiffusionModel
    assert_same_tensors(again.state_dict(), model.state_dict())
