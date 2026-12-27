"""The helpers under ``tests/support`` that build the models of the tests: the
bound models of the golden cases give the recorded values, under the goldens'
own rule (bit for bit with the torch release that recorded them); what they
write is read back as it was; what they check refuses what breaks the rule; and
none of them reaches the composed model.

The outputs of the baseline's models are compared with the records in
``tests/plain/test_weighted_baseline.py``."""

import copy
import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from dlmkit.models.diffusion_gemma._plain_modeling import DiffusionGemmaWrapper
from dlmkit.objectives import ELFState
from dlmkit.registry import to_config
from dlmkit.samplers import NemotronDiffusionSampler
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.models.ports import test_flung as flung_port
from tests.plain.baseline import inputs
from tests.plain.ddit_layouts import files
from tests.plain.test_weighted_baseline import _composed, _reached
from tests.support import (
    bound_families,
    elf_checkpoint,
    golden_methods,
    nemotron_reference,
    published_checkpoints,
    published_layouts,
    small_diffusion_gemma,
    state_fields,
    states,
    target_time,
)
from tests.support.bits import same_values

pytestmark = pytest.mark.filterwarnings("error")


def _predict(model: Any) -> Callable[[DiffusionState], Any]:
    def call(state: DiffusionState) -> Any:
        torch.manual_seed(7)  # the dropout of a model in training mode
        with torch.no_grad():
            return model.predict(state)

    return call


def _loss(model: Any) -> Callable[[dict[str, Tensor]], Any]:
    def call(batch: dict[str, Tensor]) -> Any:
        torch.manual_seed(8)
        generator = torch.Generator().manual_seed(9)
        output = model(**batch, generator=generator)
        return output.loss.detach(), output.metrics, generator.get_state()

    return call


def _tokens(high: int, rows: int = 4, length: int = 8) -> Tensor:
    generator = torch.Generator().manual_seed(6)
    return torch.randint(3, high, (rows, length), generator=generator)


# --- the families ------------------------------------------------------------------

WITH_DROPOUT = [
    "transformer",
    "mdlm",
    "bd3lm",
    "sedd",
    "sedd_uniform",
    "sedd_noeos",
    "udlm",
    "duo",
    "gaussian",
    "gaussian_velocity",
    "embedding_flow",
    "d3pm",
    "d3pm_uniform",
]


def _family_batch(name: str) -> dict[str, Tensor]:
    return inputs.collator()(bound_families.FAMILIES[name].examples()[:4])


@pytest.mark.parametrize("name", WITH_DROPOUT)
def test_the_dropout_of_a_family_acts(name: str) -> None:
    """In training mode the loss is another number than without it, and in
    evaluation mode the same."""
    batch = _family_batch(name)
    without = bound_families.bound(name, 3)
    mine = bound_families.bound(name, 3, dropout=0.25)
    assert mine.training and without.training
    assert _loss(without)(batch)[0] != _loss(mine)(batch)[0]
    assert same_values(_loss(without.eval())(batch), _loss(mine.eval())(batch))


@pytest.mark.parametrize(
    "name", sorted(set(bound_families.FAMILIES) - set(WITH_DROPOUT))
)
def test_the_other_families_ignore_the_dropout(name: str) -> None:
    mine = bound_families.bound(name, 3, dropout=0.25)
    config: Any = mine.network.config
    without: Any = bound_families.bound(name, 3).network.config
    assert same_values(config.to_dict(), without.to_dict())


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("bd3lm_trainer", "bd3lm"),
        ("udlm", "udlm"),
        ("sedd_uniform_ddp", "sedd_uniform"),
        ("diffusion_gemma", "diffusion_gemma"),
        ("flung", "flung"),
        ("sigma", "sigma"),
    ],
)
def test_a_test_gets_its_familys_inputs(
    name: str, family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = inputs.examples, inputs.training_tasks, inputs.ancestral_sampler
    assert bound_families.family_of(name) == family
    assert bound_families.family_of("seddless") is None
    bound_families.give_its_inputs(family, monkeypatch.setattr)
    given = bound_families.FAMILIES[family]
    assert inputs.examples is given.examples
    assert inputs.training_tasks is given.tasks
    assert inputs.ancestral_sampler is given.sampler
    batch = inputs.batches()[0]
    expected = inputs.collator()(given.examples()[:4])
    assert same_values(dict(batch), dict(expected))
    monkeypatch.undo()
    after = inputs.examples, inputs.training_tasks, inputs.ancestral_sampler
    assert after == before


# --- the golden cases --------------------------------------------------------------


def _golden_state(case: golden.GoldenCase, key: str) -> DiffusionState:
    fields = case.with_prefix(f"predict/{key}/state")
    return (ELFState if case.name == "elf" else DiffusionState)(**fields)


@pytest.mark.parametrize("name", golden.tiny_case_names())
def test_the_golden_methods_give_the_recorded_values(golden_case, name: str) -> None:
    """Every tiny case, the predictions and the losses of the case's own
    objective, against the recorded values."""
    case = golden_case(name)
    bound = golden_methods.golden_method(case)
    assert not bound.training
    states_of = {key: _golden_state(case, key) for key in ("a", "b", "c")}
    for key, state in states_of.items():
        prediction = _predict(bound)(copy.deepcopy(state))
        recorded = case.with_prefix(f"predict/{key}/prediction")
        assert recorded
        for field in ("log_probs", "x0", "log_score"):
            value = getattr(prediction, field)
            assert (value is None) == (field not in recorded)
            if value is not None:
                golden.assert_matches(value, recorded[field], what=f"{key} {field}")
    for key in ("plain", "padded"):
        batch = case.with_prefix(f"batch/{key}")
        bound.train()
        torch.manual_seed(0)
        generator = torch.Generator().manual_seed(3)
        output = bound(**copy.deepcopy(batch), generator=generator)
        prefix = f"loss/model/{key}"
        golden.assert_matches(output.loss, case.tensor(f"{prefix}/loss"), what=prefix)
        assert output.metrics is not None
        for metric, value in output.metrics.items():
            golden.assert_matches(
                value, case.tensor(f"{prefix}/metrics/{metric}"), what=metric
            )
        bound.eval()


def test_every_golden_case_has_a_method() -> None:
    assert set(golden_methods.CASES) == set(golden.tiny_case_names())


def test_a_recorded_state_dict_with_another_tensor_is_refused(golden_case) -> None:
    case = golden_case("mdlm_ddit")
    model = golden_methods.golden_method(case).network
    recorded = dict(case.state_dict)
    name = next(iter(recorded))
    with pytest.raises(ValueError, match="names that differ"):
        golden_methods.load_recorded(model, recorded | {"more": recorded[name]})
    del recorded[name]
    with pytest.raises(ValueError, match="names that differ"):
        golden_methods.load_recorded(model, recorded)


# --- the models of single helpers --------------------------------------------------


def test_the_recorded_calls_of_the_nemotron_model() -> None:
    """Under the sampler of its own generation, which writes the cache with a
    causal attention and denoises a block with another."""
    bound = nemotron_reference.bound()
    kinds, handle = nemotron_reference.record_calls(
        nemotron_reference.network_of(bound)
    )
    NemotronDiffusionSampler(4, use_cache=True).sample(
        bound,
        prompt_ids=_tokens(nemotron_reference.MASK, rows=1, length=5),
        seq_len=13,
        generator=torch.Generator().manual_seed(1),
    )
    handle.remove()
    assert set(kinds) == {"causal", "block"}


def test_the_small_elf_checkpoint(tmp_path: Path) -> None:
    source = elf_checkpoint.save_encoder(tmp_path)
    tensors = elf_checkpoint.random_tensors(3)
    mine = elf_checkpoint.model(tensors, tmp_path)
    elf_checkpoint.assert_same_predictions(
        mine, elf_checkpoint.model(tensors, tmp_path)
    )
    elf_checkpoint.assert_same_encoder(mine, source)
    other = elf_checkpoint.model(elf_checkpoint.random_tensors(4), tmp_path)
    with pytest.raises(AssertionError, match="call 0"):
        elf_checkpoint.assert_same_predictions(mine, other)


# --- the published layouts ---------------------------------------------------------

LAYOUTS = {
    "llada": "llada-8b-instruct",
    "dream": "dream-v0-instruct-7b",
    "nemotron": "nemotron-labs-diffusion-8b-instruct",
}


@pytest.mark.parametrize("family", list(LAYOUTS))
def test_the_published_layouts(tmp_path: Path, family: str) -> None:
    tensors, model = published_layouts.write_published(tmp_path, family)
    # The files name another dtype than that of the weights.
    again = published_checkpoints.read(LAYOUTS[family], tmp_path, dtype=torch.float32)
    assert type(again) is type(model)
    assert same_values(again.state_dict(), model.state_dict())
    assert same_values(dict(again.state_dict()), tensors)


def test_a_model_of_the_ddit_family_is_read_as_its_row_says(tmp_path: Path) -> None:
    files.write(tmp_path, "bd3lm")
    name = "bd3lm-owt-block-size4"
    model = published_checkpoints.read(name, tmp_path)
    # The row has the mask token of the full vocabulary.
    method = published_checkpoints.method_of(name, model)
    process = to_config(method.process)
    assert process.pop("mask_token_id") == 50257
    assert process == {
        "type": "masked",
        "schedule": {"type": "log_linear", "eps": 0.0},
    }


def test_diffusion_gemma_is_read_as_its_row_says(tmp_path: Path) -> None:
    upstream = small_diffusion_gemma.upstream(torch.float32)
    upstream.save_pretrained(tmp_path)
    model = published_checkpoints.read("diffusiongemma-26b-a4b-it", tmp_path)
    assert isinstance(model, DiffusionGemmaWrapper)
    assert same_values(model.upstream.state_dict(), upstream.state_dict())


# --- the checks of the state's fields ----------------------------------------------


def _read_the_target_everywhere(network: nn.Module, args: Any, kwargs: Any) -> Any:
    """A fault: every position sees the target times at clean positions, where
    the field has no meaning."""
    assert not args
    target = kwargs.get("target_time")
    if target is None:
        return args, kwargs
    estimate = kwargs["self_condition"] + target.sum()
    return args, kwargs | {"self_condition": estimate}


@pytest.mark.parametrize("broken", [False, True], ids=["as_it_is", "broken"])
def test_the_checks_of_the_state(broken: bool) -> None:
    """A network that follows the rule passes, and one that does not is
    refused."""
    bound = bound_families.bound("flung").eval()
    given = flung_port._mixed_state()
    shape = (*given.t.shape, states.FLUNG_WIDTH)
    generator = torch.Generator().manual_seed(3)
    given = dataclasses.replace(
        given,
        x=torch.randn(shape, generator=generator),
        self_condition=torch.randn(shape, generator=generator),
    )
    if broken:
        bound.network.register_forward_pre_hook(
            _read_the_target_everywhere, with_kwargs=True
        )

    def by_the_target_time() -> None:
        target_time.check_target_time_rule(
            bound, copy.deepcopy(given), prefix=6, target_forms=("per position",)
        )

    def by_the_field() -> None:
        state_fields.check_field_rule(
            bound,
            copy.deepcopy(given),
            "target_time",
            prefix=6,
            meaningful=state_fields.POSITIVE,
            replacements=state_fields.time_replacements,
            taken_forms=("per position",),
        )

    for check in (by_the_target_time, by_the_field):
        if broken:
            with pytest.raises(AssertionError, match=r"^target_time set to"):
                check()
        else:
            check()


# --- what the helpers import -------------------------------------------------------

HELPERS = [
    "bound_families",
    "bound_methods",
    "class_conditional",
    "comparisons",
    "ddit_reference",
    "elf_checkpoint",
    "embedding_reference",
    "evaluated_training",
    "golden_methods",
    "golden_samplers",
    "nemotron_reference",
    "precision",
    "published_checkpoints",
    "published_layouts",
    "small_diffusion_gemma",
    "state_fields",
    "states",
    "stored_frequencies",
    "stored_time_range",
    "target_time",
    "udlm_duo_checkpoint",
    "weighted_methods",
]


@pytest.mark.parametrize("name", HELPERS)
def test_the_helpers_reach_nothing_of_the_composed_model(name: str) -> None:
    assert _composed(_reached(f"tests.support.{name}")) == []
