"""The models of the golden outputs, built in the new API: the tiny cases
(tests/golden/tiny) and the published weights (tests/golden/published).

Shared by the tests of the networks and of the samplers.
"""

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.models import (
    DDiTConfig,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    elf_config,
    mdlm_config,
    sedd_config,
)
from dlmkit.models.conversion import _convert_composed_checkpoint
from dlmkit.objectives import D3PMObjective, GaussianX0Objective, ScoreEntropyObjective
from dlmkit.parameterizations import (
    SoftmaxParameterization,
    VelocityParameterization,
    X0Parameterization,
)
from dlmkit.processes import GaussianDiffusion, UniformDiffusion
from dlmkit.schedules import (
    CosineGaussianSchedule,
    LinearGaussianSchedule,
    LogLinearInterpolatingSchedule,
)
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


def _uniform(network: Any) -> DiffusionLanguageModelConfig:
    return DiffusionLanguageModelConfig(
        network=network,
        process=UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), VOCAB),
        parameterization=SoftmaxParameterization(),
        objective=ScoreEntropyObjective(),
    )


def _gaussian(network: Any, schedule: Any, parameterization: Any, objective: Any):
    return DiffusionLanguageModelConfig(
        network=network,
        representation=EmbeddingRepresentationConfig(VOCAB, 8),
        process=GaussianDiffusion(schedule),
        parameterization=parameterization,
        objective=objective,
    )


# The prefixes of the recorded state dicts and the names of the composed model
# they map to: the networks' own names are the same in both.
_RECORDED_PREFIXES = {"denoiser.": "network.", "representation.": "representation."}


def convert_recorded_state_dict(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """A recorded state dict (tests/golden) under the names of
    :class:`~dlmkit.models.DiffusionLanguageModel`.

    The recorded names put the network under ``denoiser.`` and the
    representation under ``representation.``; only that prefix changes:
    ``denoiser.`` becomes ``network.``, and ``representation.`` stays. The
    values are the same tensor objects.

    Raises:
        ValueError: If a name has neither prefix.
    """
    converted: dict[str, Tensor] = {}
    for name, tensor in state_dict.items():
        for old, new in _RECORDED_PREFIXES.items():
            if name.startswith(old):
                converted[new + name.removeprefix(old)] = tensor
                break
        else:
            raise ValueError(f"{name!r} is not a name of a recorded state dict")
    return converted


# How the earlier implementation built each case (case.json, "build"), in the
# new API.
CASES: dict[str, Callable[[], DiffusionLanguageModelConfig]] = {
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
        X0Parameterization(),
        GaussianX0Objective(),
    ),
    "gaussian_velocity_ddit": lambda: _gaussian(
        _ddit(True, embedding_dim=8),
        LinearGaussianSchedule(),
        VelocityParameterization(),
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


def golden_model(case: GoldenCase) -> DiffusionLanguageModel:
    """The model of a tiny case, with its recorded weights, in eval mode."""
    torch.manual_seed(0)
    model = DiffusionLanguageModel(CASES[case.name]())
    model.load_state_dict(convert_recorded_state_dict(case.state_dict), strict=True)
    return model.eval()


# The published weights, in the layout the goldens' generator read them:
# ``pretrained/`` in the Hugging Face cache layout, and the ELF files beside it.
WEIGHTS_VARIABLE = "DLMKIT_PUBLISHED_WEIGHTS"


def _snapshot(repository: str, revision: str) -> str:
    owner, name = repository.split("/")
    return f"pretrained/models--{owner}--{name}/snapshots/{revision}"


# Where the goldens' generator read each model's files, relative to the
# weights directory.
WEIGHTS = {
    "mdlm-owt": _snapshot(
        "kuleshov-group/mdlm-owt", "d0958fa851335ece6c15260ce0025f030673c0fb"
    ),
    "sedd-small": _snapshot(
        "louaaron/sedd-small", "bf0d9f70a1617e52b452d181f6734cd7ecffc20b"
    ),
    "sedd-noeos-owt": _snapshot(
        "kuleshov-group/sedd-noeos-owt", "96e01180f8b5eb37515bc052911f0c05dd7e54f4"
    ),
    "elf-b": "elf_weights_check/ELF-B-owt-torch-146f841/checkpoint_95085",
}
ELF_ENCODER = "elf_data_encoder_check/t5-small-df1b051"


def _weights(name: str) -> Path:
    directory = os.environ.get(WEIGHTS_VARIABLE, "")
    if not directory:
        pytest.skip(f"{WEIGHTS_VARIABLE} is not set (the published weights)")
    path = Path(directory).expanduser() / WEIGHTS[name]
    if not path.exists():
        # Configured but incomplete: a failure, not a run without comparisons.
        pytest.fail(f"{WEIGHTS[name]} is not in {WEIGHTS_VARIABLE} ({directory})")
    return path


def published_model(name: str) -> DiffusionLanguageModel:
    """The published model ``name``, read from ``DLMKIT_PUBLISHED_WEIGHTS``
    (the test is skipped without it)."""
    path = _weights(name)
    if name != "elf-b":
        return _convert_composed_checkpoint(name, path)
    encoder = path.parents[2] / ELF_ENCODER
    return _convert_composed_checkpoint(
        name, path, encoder=encoder, local_files_only=True
    )
