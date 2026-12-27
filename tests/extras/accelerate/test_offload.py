"""``from_pretrained(device_map="auto")`` with parts offloaded to the CPU and
to the disk gives the same outputs as the model loaded whole; the scorer and
the diffusers bridge take their inputs on the device that the hooks run on."""

import copy
import dataclasses
from pathlib import Path
from typing import Any, TypeVar

import pytest
import torch
from accelerate import cpu_offload
from torch import nn

from dlmkit.evaluation import GPT2_LARGE, Scorer, score_texts
from dlmkit.integrations.diffusers import PipelineModel
from dlmkit.methods import BoundMethod, mdlm_method
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.types import DiffusionState
from tests.evaluation.test_scorer import EOS_ID, build_model, build_tokenizer

M = TypeVar("M", bound=nn.Module)


def _saved(path: Path) -> Path:
    torch.manual_seed(0)
    model = MDLM(
        MDLMConfig(
            vocab_size=64, hidden_dim=64, n_blocks=4, n_heads=4, cond_dim=16,
            dropout=0.0,
        )
    )  # fmt: skip
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(path)
    return path


def _bound(model: nn.Module) -> BoundMethod:
    return mdlm_method(mask_token_id=63).bind(model)


def _outputs(model: BoundMethod) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.randint(0, 60, (2, 12), generator=torch.Generator().manual_seed(2))
    state = DiffusionState(x=ids, t=torch.tensor([0.3, 0.8]))
    with torch.no_grad():
        loss = model(input_ids=ids, generator=torch.Generator().manual_seed(3)).loss
        log_probs = model.predict(state).log_probs
    assert loss is not None and log_probs is not None
    return loss, log_probs


@pytest.mark.parametrize("place", ["cpu", "cpu and disk"])
def test_a_device_map_keeps_the_outputs(place: str, tmp_path: Path) -> None:
    path = _saved(tmp_path / "model")
    whole = MDLM.from_pretrained(path)
    options: dict[str, Any] = {"device_map": "cpu"}
    if place == "cpu and disk":
        options = {
            "device_map": "auto",
            "max_memory": {"cpu": 600_000},
            "offload_folder": str(tmp_path / "offload"),
        }
    mapped = MDLM.from_pretrained(path, **options)
    if place == "cpu":
        assert {p.device.type for p in mapped.parameters()} == {"cpu"}
    else:
        placements = set(mapped.hf_device_map.values())
        assert "disk" in placements and placements - {"disk"}
    for actual, expected in zip(
        _outputs(_bound(mapped)), _outputs(_bound(whole)), strict=True
    ):
        assert torch.equal(actual, expected)


# --- the first parameter offloaded --------------------------------------------------


def _in_cpu_memory(model: M) -> M:
    """Every weight kept in the CPU's memory and loaded for each call: the
    first parameter, whose device transformers gives as the model's, is a
    placeholder on the meta device."""
    model = copy.deepcopy(model)
    cpu_offload(model, execution_device=torch.device("cpu"))
    assert next(model.parameters()).device.type == "meta"
    return model


def test_the_scorer_and_the_pipeline_model_take_inputs_on_the_execution_device(
    tmp_path: Path,
) -> None:
    whole = MDLM.from_pretrained(_saved(tmp_path / "model"))
    pipeline = PipelineModel(_bound(_in_cpu_memory(whole)))
    assert pipeline.device == torch.device("cpu")
    ids = torch.randint(0, 60, (2, 8), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        actual = pipeline(ids).logits
        expected = PipelineModel(_bound(whole))(ids).logits
    assert actual is not None and expected is not None
    assert torch.equal(actual, expected)

    tokenizer = build_tokenizer()
    loaded = Scorer(GPT2_LARGE, build_model(), tokenizer, EOS_ID)
    offloaded = dataclasses.replace(loaded, model=_in_cpu_memory(loaded.model))
    texts = ["hello", "a"]
    assert torch.equal(
        score_texts(offloaded, texts, eos_targets="exclude", max_length=16).nll_sum,
        score_texts(loaded, texts, eos_targets="exclude", max_length=16).nll_sum,
    )
