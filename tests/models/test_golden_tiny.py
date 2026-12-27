"""The networks and the models bound to their methods reproduce the earlier
implementation's golden outputs (tests/golden/tiny): for every case, with the
recorded weights loaded, the backbone's inputs and output, the network's
output, the prediction, the representation's maps, and every loss and metric
under the recorded generators. Each comparison is ``golden.assert_matches``
(bitwise with the recorded torch and one thread)."""

import json
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import EmbeddingRepresentation
from dlmkit.models._prediction import _total_noise
from dlmkit.models.elf.modeling_elf import ELF, ELFTokenRepresentation
from dlmkit.models.embedding.modeling_embedding_diffusion import EmbeddingDiffusionModel
from dlmkit.objectives import (
    D3PMObjective,
    ELFObjective,
    ELFState,
    GaussianX0Objective,
    MDLMObjective,
    ScoreEntropyObjective,
)
from dlmkit.schedules import (
    LogitNormalTimeSampler,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.support.golden_methods import CASES, golden_method

# The other objectives each case was tried with (generate_v0_5_0.py,
# objective_candidates).
OBJECTIVES: dict[str, Callable[[], Any]] = {
    "mdlm": MDLMObjective,
    "mdlm_strata": lambda: MDLMObjective(
        UniformTimeSampler(eps=1e-3, independent_strata=True)
    ),
    "score_entropy": ScoreEntropyObjective,
    "score_entropy_log_score": lambda: ScoreEntropyObjective(score_from="log_score"),
    "score_entropy_independent": lambda: ScoreEntropyObjective(
        UniformTimeSampler(eps=1e-3, low_discrepancy=False), score_from="log_score"
    ),
    "d3pm": lambda: D3PMObjective(16),
    "x0": GaussianX0Objective,
    "velocity": lambda: GaussianX0Objective(weighting="velocity"),
    "logit_normal": lambda: GaussianX0Objective(0.5, LogitNormalTimeSampler()),
    "padding_masked": ELFObjective,
}

NAMES = golden.tiny_case_names()


def test_every_case_has_a_construction() -> None:
    assert set(CASES) == set(NAMES)


def _state(case: GoldenCase, key: str) -> DiffusionState:
    fields = case.with_prefix(f"predict/{key}/state")
    common = {
        "x": fields["x"],
        "t": fields["t"],
        "attention_mask": fields.get("attention_mask"),
    }
    if case.meta["family"] == "elf":
        return ELFState(
            **common,
            decode=fields["decode"],
            self_condition=fields["self_condition"],
            guidance_scale=fields["guidance_scale"],
        )
    return DiffusionState(**common)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("key", ["a", "b", "c"])
def test_network_and_prediction_match(golden_case, name: str, key: str) -> None:
    case = golden_case(name)
    model = golden_method(case)
    seen: dict[str, Any] = {}

    def keep(name: str) -> Callable[..., None]:
        def hook(module: Any, args: tuple, kwargs: dict, output: Any) -> None:
            seen[name] = (args, kwargs, output)

        return hook

    network = model.network
    handles = [network.register_forward_hook(keep("network"), with_kwargs=True)]
    if isinstance(network, ELF):
        # ELF's backbone is a method of the model, not a module of its own.
        run_backbone = network._run_backbone

        def backbone(*args: Any) -> Tensor:
            output = run_backbone(*args)
            seen["backbone"] = (args, {}, output)
            return output

        network.__dict__["_run_backbone"] = backbone
    else:
        holds_table = isinstance(network, EmbeddingDiffusionModel)
        handles.append(
            network.get_submodule(
                "network.backbone" if holds_table else "backbone"
            ).register_forward_hook(keep("backbone"), with_kwargs=True)
        )
    state = _state(case, key)
    torch.manual_seed(0)
    with torch.no_grad():
        prediction = model.predict(state)
    for handle in handles:
        handle.remove()
    prefix = f"predict/{key}"

    args, kwargs, output = seen["backbone"]
    assert not kwargs
    recorded = case.with_prefix(f"{prefix}/backbone/input")
    assert len(args) >= len(recorded)
    for i, value in enumerate(args):
        if str(i) in recorded:
            golden.assert_matches(value, recorded[str(i)], what=f"backbone input {i}")
        else:
            assert value is None, f"backbone input {i}"
    golden.assert_matches(output, case.tensor(f"{prefix}/backbone/output"))

    _, kwargs, output = seen["network"]
    time = case.tensors.get(f"{prefix}/denoiser/input/total_noise")
    if time is None:
        time = case.tensor(f"{prefix}/denoiser/input/t")
    golden.assert_matches(kwargs["timestep"], time, what="network time input")
    golden.assert_matches(
        output.logits, case.tensor(f"{prefix}/denoiser/output"), what="network output"
    )

    fields = case.with_prefix(f"{prefix}/prediction")
    for field in ("log_probs", "x0", "log_score"):
        value = getattr(prediction, field)
        if field in fields:
            golden.assert_matches(value, fields[field], what=f"prediction {field}")
        else:
            assert value is None, field


@pytest.mark.parametrize(
    "name",
    [
        name
        for name in NAMES
        if json.loads((golden.TINY / name / "case.json").read_text())["representation"]
    ],
)
def test_representation_matches(golden_case, name: str) -> None:
    case = golden_case(name)
    representation = golden_method(case).representation
    assert isinstance(representation, EmbeddingRepresentation | ELFTokenRepresentation)
    ids = case.tensor("representation/input_ids")
    y = case.tensor("representation/y")
    with torch.no_grad():
        if isinstance(representation, ELFTokenRepresentation):
            mask = case.tensor("representation/attention_mask")
            actual = {
                "encode": representation.encode(ids),
                "encode_masked": representation.encode(ids, mask),
                "unembed_logits": representation.unembed_logits(y),
                "unembed": representation.unembed(y),
            }
        else:
            actual = {
                "encode": representation.encode(ids),
                "decode_logits": representation.decode_logits(y),
                "decode": representation.decode(y),
            }
    for what, value in actual.items():
        golden.assert_matches(value, case.tensor(f"representation/{what}"), what=what)


def _batch(case: GoldenCase, key: str) -> tuple[Tensor, Tensor | None]:
    batch = case.with_prefix(f"batch/{key}")
    return batch["input_ids"], batch.get("attention_mask")


def _collated_labels(input_ids: Tensor, attention_mask: Tensor | None) -> Tensor:
    """The labels a collator gives plain sequences: the tokens, ``-100`` at
    padding."""
    if attention_mask is None:
        return input_ids.clone()
    return torch.where(
        attention_mask.bool(), input_ids, torch.full_like(input_ids, -100)
    )


@pytest.mark.parametrize("labelled", [False, True], ids=["no_labels", "labels"])
@pytest.mark.parametrize("name", NAMES)
def test_losses_match(golden_case, name: str, labelled: bool) -> None:
    # Labels equal to the tokens (-100 at padding) give the same numbers as
    # no labels: every valid position stays a target.
    case = golden_case(name)
    for label, entry in case.meta["losses"].items():
        model = golden_method(case)
        if label != "model":
            objective = OBJECTIVES[label]()
            if "incompatible" in entry:
                # Some objectives are refused by the other components, some by
                # the model.
                with pytest.raises(IncompatibleComponentsError):
                    model.method.swap(objective=objective).bind(model.model)
                continue
            model = model.method.swap(objective=objective).bind(model.model)
        assert type(model.objective).__name__ == entry["class"]
        model.train()
        for key in ("plain", "padded"):
            input_ids, attention_mask = _batch(case, key)
            torch.manual_seed(0)
            generator = torch.Generator().manual_seed(3)
            labels = _collated_labels(input_ids, attention_mask) if labelled else None
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                generator=generator,
            )
            prefix = f"loss/{label}/{key}"
            golden.assert_matches(out.loss, case.tensor(f"{prefix}/loss"), what=prefix)
            assert out.metrics is not None
            assert sorted(out.metrics) == entry[key]["metric_names"]
            for metric, value in out.metrics.items():
                golden.assert_matches(
                    value, case.tensor(f"{prefix}/metrics/{metric}"), what=metric
                )
            following = torch.cat(
                [
                    torch.rand(4, generator=generator),
                    torch.randn(4, generator=generator),
                ]
            )
            golden.assert_matches(following, case.tensor(f"{prefix}/generator_next"))


def test_total_noise_is_the_network_time_of_sedd(golden_case) -> None:
    case = golden_case("sedd_absorbing_ddit")
    model = golden_method(case)
    t = case.tensor("predict/b/state/t")
    golden.assert_matches(
        _total_noise(model.process, t)[1],
        case.tensor("predict/b/denoiser/input/total_noise"),
    )
