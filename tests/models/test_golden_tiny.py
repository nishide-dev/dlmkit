"""The networks and the composed model reproduce the earlier implementation's
golden outputs (tests/golden/tiny): for every case, with the recorded weights
loaded, the backbone's inputs and output, the network's output, the
prediction, the representation's maps, and every loss and metric under the
recorded generators. Each comparison is ``golden.assert_matches`` (bitwise
with the recorded torch and one thread)."""

import json
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DDiTConfig,
    DiffusionLMConfig,
    DiffusionLMModel,
    ELFRepresentation,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    convert_legacy_state_dict,
    elf_config,
    mdlm_config,
    sedd_config,
)
from dlmkit.models.diffusion_lm.modeling_diffusion_lm import _total_noise
from dlmkit.objectives import (
    D3PMObjective,
    ELFObjective,
    GaussianX0Objective,
    MDLMObjective,
    ScoreEntropyObjective,
)
from dlmkit.parameterizations import (
    SoftmaxParameterization,
    VelocityPrediction,
    X0Prediction,
)
from dlmkit.processes import GaussianDiffusion, UniformDiffusion
from dlmkit.schedules import (
    CosineGaussianSchedule,
    LinearGaussianSchedule,
    LogitNormalTimeSampler,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState, ELFState
from tests.golden import golden
from tests.golden.golden import GoldenCase

VOCAB = 64
SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}
TINY_T5 = {
    "model_type": "t5",
    "vocab_size": VOCAB,
    "d_model": 16,
    "d_kv": 4,
    "d_ff": 32,
    "num_layers": 2,
    "num_heads": 4,
    "dropout_rate": 0.0,
}


def _ddit(time_conditioning: bool, **ends: Any) -> DDiTConfig:
    return DDiTConfig(
        **ends, **SIZES, cond_dim=16, dropout=0.0, time_conditioning=time_conditioning
    )


def _transformer(**ends: Any) -> TransformerConfig:
    return TransformerConfig(**ends, **SIZES)


def _uniform(network: Any) -> DiffusionLMConfig:
    return DiffusionLMConfig(
        network=network,
        process=UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), VOCAB),
        parameterization=SoftmaxParameterization(),
        objective=ScoreEntropyObjective(),
    )


def _gaussian(network: Any, schedule: Any, parameterization: Any, objective: Any):
    return DiffusionLMConfig(
        network=network,
        representation=EmbeddingRepresentationConfig(VOCAB, 8),
        process=GaussianDiffusion(schedule),
        parameterization=parameterization,
        objective=objective,
    )


# How the earlier implementation built each case (case.json, "build"), in the
# new API.
CASES: dict[str, Callable[[], DiffusionLMConfig]] = {
    "mdlm_ddit": lambda: mdlm_config(vocab_size=VOCAB, **SIZES, dropout=0.0),
    "mdlm_ddit_time": lambda: mdlm_config(network=_ddit(True, vocab_size=VOCAB)),
    "mdlm_transformer": lambda: mdlm_config(network=_transformer(vocab_size=VOCAB)),
    "absorbing_d3pm_transformer": lambda: mdlm_config(
        network=_transformer(vocab_size=VOCAB),
        schedule=LogLinearInterpolatingSchedule(eps=0.0),
        objective=D3PMObjective(16),
    ),
    "sedd_absorbing_ddit": lambda: sedd_config(vocab_size=VOCAB, **SIZES, dropout=0.0),
    "sedd_absorbing_transformer": lambda: sedd_config(
        network=_transformer(vocab_size=VOCAB)
    ),
    "uniform_transformer": lambda: _uniform(_transformer(vocab_size=VOCAB)),
    "uniform_ddit_time": lambda: _uniform(_ddit(True, vocab_size=VOCAB)),
    "sedd_uniform_ddit": lambda: sedd_config(
        graph="uniform",
        network=_ddit(True, vocab_size=VOCAB),
        objective=ScoreEntropyObjective(score_from="log_score"),
    ),
    "gaussian_transformer": lambda: _gaussian(
        _transformer(embedding_dim=8),
        CosineGaussianSchedule(),
        X0Prediction(),
        GaussianX0Objective(),
    ),
    "gaussian_velocity_ddit": lambda: _gaussian(
        _ddit(True, embedding_dim=8),
        LinearGaussianSchedule(),
        VelocityPrediction(),
        GaussianX0Objective(weighting="velocity"),
    ),
    "elf": lambda: elf_config(
        encoder=TINY_T5,
        vocab_size=60,
        max_position_embeddings=16,
        bottleneck_dim=8,
        **SIZES,
    ),
}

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


def _model(case: GoldenCase) -> DiffusionLMModel:
    torch.manual_seed(0)
    model = DiffusionLMModel(CASES[case.name]())
    model.load_state_dict(convert_legacy_state_dict(case.state_dict), strict=True)
    return model.eval()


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
    model = _model(case)
    seen: dict[str, Any] = {}

    def keep(name: str) -> Callable[..., None]:
        def hook(module: Any, args: tuple, kwargs: dict, output: Any) -> None:
            seen[name] = (args, kwargs, output)

        return hook

    handles = [
        model.network.get_submodule("backbone").register_forward_hook(
            keep("backbone"), with_kwargs=True
        ),
        model.network.register_forward_hook(keep("network"), with_kwargs=True),
    ]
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
    golden.assert_matches(kwargs["timesteps"], time, what="network time input")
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
    representation = _model(case).representation
    assert isinstance(representation, EmbeddingRepresentation | ELFRepresentation)
    ids = case.tensor("representation/input_ids")
    y = case.tensor("representation/y")
    with torch.no_grad():
        if isinstance(representation, ELFRepresentation):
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


@pytest.mark.parametrize("name", NAMES)
def test_losses_match(golden_case, name: str) -> None:
    case = golden_case(name)
    for label, entry in case.meta["losses"].items():
        model = _model(case)
        if label != "model":
            before = model.config.to_dict()
            if "incompatible" in entry:
                with pytest.raises(IncompatibleComponentsError):
                    model.swap(objective=OBJECTIVES[label]())
                assert model.config.to_dict() == before
                continue
            model.swap(objective=OBJECTIVES[label]())
        assert type(model.objective).__name__ == entry["class"]
        model.train()
        for key in ("plain", "padded"):
            input_ids, attention_mask = _batch(case, key)
            torch.manual_seed(0)
            generator = torch.Generator().manual_seed(3)
            out = model(
                input_ids=input_ids, attention_mask=attention_mask, generator=generator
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
    model = _model(case)
    t = case.tensor("predict/b/state/t")
    golden.assert_matches(
        _total_noise(model.process, t)[1],
        case.tensor("predict/b/denoiser/input/total_noise"),
    )
