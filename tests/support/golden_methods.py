"""The models of the golden outputs bound to their methods: the tiny cases
(tests/golden/tiny) and the published weights (tests/golden/published).

The networks of the tiny cases are DLMKit's own (``DDiTModel`` and
``TransformerModel``, whose rotary frequencies are the expression that the
goldens were computed with), which read every recorded weight under its own
name; the published classes of the DDiT family refuse some of the cases (MDLM
the one conditioned on the time) or compute the other expression (SEDD).
Gaussian diffusion and ELF have a model that holds the representation too.
"""

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.methods import (
    elf_method,
    gaussian_embedding_method,
    mdlm_method,
    sedd_method,
    sedd_uniform_method,
)
from dlmkit.methods.method import BoundMethod, DiffusionMethod
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    TransformerModel,
)
from dlmkit.models.elf.configuration_elf import ELFConfig
from dlmkit.models.elf.modeling_elf import ELF
from dlmkit.models.embedding.configuration_embedding_diffusion import (
    EmbeddingDiffusionConfig,
)
from dlmkit.models.embedding.modeling_embedding_diffusion import EmbeddingDiffusionModel
from dlmkit.objectives import D3PMObjective, ScoreEntropyObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.schedules import LogLinearInterpolatingSchedule
from tests.golden.golden import GoldenCase
from tests.support import elf_checkpoint, published_checkpoints
from tests.support.ddit_layouts import sedd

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


def _embedded(network: DDiTConfig | TransformerConfig) -> EmbeddingDiffusionModel:
    return EmbeddingDiffusionModel(
        EmbeddingDiffusionConfig(
            network=network, representation=EmbeddingRepresentationConfig(VOCAB, 8)
        )
    )


def _uniform() -> DiffusionMethod:
    return DiffusionMethod(
        UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), VOCAB),
        SoftmaxParameterization(),
        ScoreEntropyObjective(),
    )


def _elf() -> ELF:
    return ELF(
        ELFConfig(
            encoder=TINY_T5,
            vocab_size=60,
            max_position_embeddings=16,
            bottleneck_dim=8,
            **SIZES,
        )
    )


def _published_ddit(time_conditioning: bool) -> DDiTModel:
    """With the width of the published conditioning, which these two cases
    keep."""
    return DDiTModel(
        DDiTConfig(
            vocab_size=VOCAB,
            **SIZES,
            cond_dim=128,
            dropout=0.0,
            time_conditioning=time_conditioning,
        )
    )


def _time_ddit() -> DDiTModel:
    return DDiTModel(_ddit(True, vocab_size=VOCAB))


def _token_transformer() -> TransformerModel:
    return TransformerModel(_transformer(vocab_size=VOCAB))


MASK = VOCAB - 1

# How the earlier implementation built each case (case.json, "build"): the
# model, and the method bound to it.
CASES: dict[str, tuple[Callable[[], Any], Callable[[], DiffusionMethod]]] = {
    "mdlm_ddit": (
        lambda: _published_ddit(False),
        lambda: mdlm_method(mask_token_id=MASK),
    ),
    "mdlm_ddit_time": (_time_ddit, lambda: mdlm_method(mask_token_id=MASK)),
    "mdlm_transformer": (_token_transformer, lambda: mdlm_method(mask_token_id=MASK)),
    "absorbing_d3pm_transformer": (
        _token_transformer,
        lambda: mdlm_method(
            mask_token_id=MASK,
            schedule=LogLinearInterpolatingSchedule(eps=0.0),
            objective=D3PMObjective(16),
        ),
    ),
    "sedd_absorbing_ddit": (
        lambda: _published_ddit(True),
        lambda: sedd_method(mask_token_id=MASK, time_range=None),
    ),
    "sedd_absorbing_transformer": (
        _token_transformer,
        lambda: sedd_method(mask_token_id=MASK, time_range=None),
    ),
    "uniform_transformer": (_token_transformer, _uniform),
    "uniform_ddit_time": (_time_ddit, _uniform),
    "sedd_uniform_ddit": (
        _time_ddit,
        lambda: sedd_uniform_method(vocab_size=VOCAB).swap(
            objective=ScoreEntropyObjective(score_from="log_score")
        ),
    ),
    "gaussian_transformer": (
        lambda: _embedded(_transformer(embedding_dim=8)),
        lambda: gaussian_embedding_method(prediction="x0"),
    ),
    "gaussian_velocity_ddit": (
        lambda: _embedded(_ddit(True, embedding_dim=8)),
        lambda: gaussian_embedding_method(prediction="velocity"),
    ),
    "elf": (_elf, elf_method),
}


def recorded_name(model: torch.nn.Module, name: str) -> str:
    """The recorded name (tests/golden) of the tensor ``name`` of ``model``:
    the network is under ``denoiser.`` and the representation under
    ``representation.``."""
    if isinstance(model, ELF):
        name = elf_checkpoint.recorded_name(name)
    elif not isinstance(model, EmbeddingDiffusionModel):
        name = f"network.{name}"
    if name.startswith("network."):
        return f"denoiser.{name.removeprefix('network.')}"
    return name


def load_recorded(model: torch.nn.Module, recorded: Mapping[str, Tensor]) -> None:
    """Load a recorded state dict, of which every tensor must be one of
    ``model``'s and the other way round."""
    names = {name: recorded_name(model, name) for name in model.state_dict()}
    if sorted(names.values()) != sorted(recorded):
        raise ValueError(
            f"names that differ: {sorted(set(names.values()) ^ set(recorded))}"
        )
    model.load_state_dict({name: recorded[old] for name, old in names.items()})


def golden_method(case: GoldenCase) -> BoundMethod:
    """The model of a tiny case, with its recorded weights, in eval mode, bound
    to its method."""
    build, method = CASES[case.name]
    torch.manual_seed(0)
    model = build()
    load_recorded(model, case.state_dict)
    return method().bind(model).eval()


def _with_the_recorded_expression(name: str, model: Any) -> Any:
    """The published SEDD classes compute the publisher's expression of the
    rotary frequencies; the outputs were recorded with the other one, which
    only the test classes compute."""
    classes: dict[str, tuple[Any, Any]] = {
        "sedd-small": (sedd.NegativePowerSEDDConfig, sedd.NegativePowerSEDD),
        "sedd-noeos-owt": (sedd.NegativePowerBD3LMConfig, sedd.NegativePowerBD3LM),
    }
    if name not in classes:
        return model
    config_class, model_class = classes[name]
    other = model_class(config_class(**model.config.to_diff_dict()))
    other.load_state_dict(model.state_dict(), strict=True)
    return other


def published_method(name: str) -> BoundMethod:
    """The published model ``name``, read from ``DLMKIT_PUBLISHED_WEIGHTS``
    (the test is skipped without it) in float32, with the rotary frequencies
    that the outputs were recorded with, bound to the method of its row of the
    table of checkpoints, in eval mode."""
    path, options = _weights(name), {}
    if name == "elf-b":
        encoder = path.parents[2] / ELF_ENCODER
        path, options = path.parent, {"encoder": encoder, "local_files_only": True}
    elif name != "sedd-small":  # whose conversion is float32 and has no options
        options = {"dtype": torch.float32}
    model = published_checkpoints.read(name, path, **options)
    model = _with_the_recorded_expression(name, model)
    return published_checkpoints.method_of(name, model).bind(model).eval()
