"""Write the golden outputs of the earlier implementation, DLMKit v0.5.0.

This script is not run by the test suite, and it does not run in this
repository's environment: it imports the earlier implementation
(``dlmkit.core``), which this repository does not contain. It needs:

- the earlier implementation at tag ``v0.5.0`` (commit
  ``b0ce3d40467efb9072f5d659728fcbd3796cb69a``), exported with ``git archive``
  into a directory of its own;
- that export's own environment, built from its lock file with
  ``uv sync --all-packages --locked`` (recorded: Python 3.11.17, torch
  2.15.0+cu132, transformers 5.24.1, safetensors 0.8.0, numpy 2.4.6).

Run it with that environment's interpreter, from the root of this
repository::

    uv run --project <export> --no-sync python tests/golden/generate_v0_5_0.py \\
        tiny --output tests/golden/tiny
    uv run --project <export> --no-sync python tests/golden/generate_v0_5_0.py \\
        published --output <directory outside the repository> \\
        --manifest tests/golden/published/manifest.json \\
        --weights <the earlier checkout's data directory>

``tiny`` builds small models with seeded random weights (no download) and
writes everything into ``--output``; the files are small enough for git.
``published`` reads published weights that are already on disk (it never
downloads), writes the large tensors into ``--output`` and a manifest of them
to ``--manifest``; a model whose files are missing is skipped and listed in
the manifest with the reason.

Everything runs on the CPU in float32, with deterministic algorithms and one
thread by default (``--threads``): the sums inside matrix products may be
split differently with more threads, which changes the last bits.

``tests/golden/README.md`` describes the data and what a match means.
"""

import argparse
import copy
import dataclasses
import hashlib
import importlib.metadata
import json
import platform
import sys
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import Tensor, nn

from dlmkit.core import (
    AnalyticScoreSampler,
    Batch,
    ConfidenceUnmaskingSampler,
    D3PMObjective,
    DDiTBackbone,
    DiffusionLM,
    DiffusionState,
    ELFObjective,
    ELFSampler,
    ELFState,
    EmbeddingDenoiser,
    EmbeddingRepresentation,
    GaussianAncestralSampler,
    GaussianDiffusion,
    GaussianODESampler,
    GaussianX0Objective,
    IncompatibleComponentsError,
    InterpolatingAncestralSampler,
    LinearGaussianSchedule,
    LinearTimeGrid,
    LogitNormalTimeSampler,
    LogLinearInterpolatingSchedule,
    LogScoreParameterization,
    MaskedAncestralSampler,
    MDLMObjective,
    ScoreEntropyObjective,
    TokenDenoiser,
    TransformerBackbone,
    UniformDiffusion,
    UniformTimeSampler,
    VelocityPrediction,
    create_elf,
    create_gaussian_diffusion_lm,
    create_mdlm,
    create_sedd,
    create_uniform_diffusion_lm,
    elf_sampler,
    mdlm_sampler,
    sedd_sampler,
)

LEGACY_TAG = "v0.5.0"
LEGACY_COMMIT = "b0ce3d40467efb9072f5d659728fcbd3796cb69a"
FORMAT_VERSION = 1

# Sizes of the tiny family.
VOCAB = 64
HIDDEN = 32
LAYERS = 2
HEADS = 2
COND_DIM = 16
EMBEDDING_DIM = 8
BATCH = 3
LENGTH = 16
SAMPLE_BATCH = 2
SAMPLE_LENGTH = 16

# Seeds. Each case adds a number derived from its name to the first two.
WEIGHT_SEED = 1_000
INPUT_SEED = 2_000
LOSS_SEED = 3
SAMPLE_SEED = 5
# The global random state, seeded before every call (no built-in component of
# the tiny family draws from it: dropout is 0 everywhere).
GLOBAL_SEED = 0

# The tiny T5 encoder that stands in for T5-small in the ELF case, as in the
# earlier implementation's own tests; dropout off.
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
ELF_VOCAB = 60


# --- recording ---------------------------------------------------------------


def hexf(value: float) -> str:
    """A float written exactly (``float.hex``)."""
    return float(value).hex()


def tensor_sha256(tensor: Tensor) -> str:
    """SHA-256 of a tensor's values: the bytes of its contiguous CPU copy in
    its own dtype (little-endian)."""
    data = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def generator_record(generator: torch.Generator) -> tuple[str, Tensor]:
    """The SHA-256 of the generator's state, and its next four uniform and four
    normal draws (which consume it; call last)."""
    state = generator.get_state()
    digest = hashlib.sha256(state.numpy().tobytes()).hexdigest()
    following = torch.cat(
        [torch.rand(4, generator=generator), torch.randn(4, generator=generator)]
    )
    return digest, following


class Record:
    """The tensors and metadata of one golden case."""

    def __init__(self) -> None:
        self.tensors: dict[str, Tensor] = {}

    def put(self, key: str, tensor: Tensor) -> None:
        if key in self.tensors:
            raise KeyError(f"{key} recorded twice")
        self.tensors[key] = tensor.detach().to("cpu").contiguous().clone()

    def put_optional(self, key: str, value: object, meta: dict[str, Any]) -> None:
        """Record a tensor, or note in ``meta`` that the value was ``None``."""
        if value is None:
            meta.setdefault("none", []).append(key)
        elif isinstance(value, Tensor):
            self.put(key, value)
        else:
            meta.setdefault("values", {})[key] = repr(value)


def save_tensors(path: Path, tensors: dict[str, Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({key: tensors[key] for key in sorted(tensors)}, str(path))


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=1, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def environment() -> dict[str, Any]:
    def version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "legacy_tag": LEGACY_TAG,
        "legacy_commit": LEGACY_COMMIT,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "safetensors": version("safetensors"),
        "numpy": version("numpy"),
        "dlmkit_core": version("dlmkit-core"),
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "device": "cpu",
        "dtype": "float32",
    }


def setup(threads: int) -> None:
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


# --- capturing what the model computes --------------------------------------


@contextmanager
def captured(modules: dict[str, nn.Module]) -> Iterator[dict[str, Any]]:
    """Record the positional and keyword inputs and the output of each module's
    calls (the last call wins)."""
    seen: dict[str, Any] = {}
    handles = []
    for name, module in modules.items():

        def hook(
            module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            output: Any,
            name: str = name,
        ) -> None:
            seen[name] = (args, kwargs, output)

        handles.append(module.register_forward_hook(hook, with_kwargs=True))
    try:
        yield seen
    finally:
        for handle in handles:
            handle.remove()


def record_state(record: Record, prefix: str, state: object, meta: dict) -> None:
    """Every field of a state dataclass."""
    assert dataclasses.is_dataclass(state)
    meta[f"{prefix}/class"] = type(state).__name__
    for field in dataclasses.fields(state):
        record.put_optional(f"{prefix}/{field.name}", getattr(state, field.name), meta)


def record_predict(
    model: DiffusionLM, state: DiffusionState, record: Record, prefix: str
) -> dict[str, Any]:
    """Predict for ``state`` in eval mode and record the inputs, the backbone's
    and the denoiser's raw inputs and outputs, and the prediction."""
    meta: dict[str, Any] = {}
    record_state(record, f"{prefix}/state", state, meta)
    denoiser = model.denoiser
    backbone = denoiser.backbone
    model.eval()
    torch.manual_seed(GLOBAL_SEED)
    modules = {"backbone": backbone, "denoiser": denoiser}
    with captured(modules) as seen, torch.no_grad():
        prediction = model.predict(state)
    args, kwargs, output = seen["backbone"]
    assert not kwargs
    for i, value in enumerate(args):
        record.put_optional(f"{prefix}/backbone/input/{i}", value, meta)
    record.put(f"{prefix}/backbone/output", output)
    (given,), kwargs, output = seen["denoiser"]
    assert not kwargs
    record_state(record, f"{prefix}/denoiser/input", given, meta)
    record.put(f"{prefix}/denoiser/output", output)
    for field in dataclasses.fields(prediction):
        record.put_optional(
            f"{prefix}/prediction/{field.name}", getattr(prediction, field.name), meta
        )
    for key, value in record.tensors.items():
        if key.startswith(prefix) and value.is_floating_point():
            if key.endswith("/log_probs") or key.endswith("/log_score"):
                assert not bool(value.isnan().any()), key
            else:
                assert bool(value.isfinite().all()), key
    return meta


def record_loss(
    model: DiffusionLM,
    batch: Batch,
    record: Record,
    prefix: str,
) -> dict[str, Any]:
    """The loss and metrics with a seeded generator, in train mode."""
    model.train()
    torch.manual_seed(GLOBAL_SEED)
    generator = torch.Generator().manual_seed(LOSS_SEED)
    out = model.compute_loss(batch, generator=generator)
    record.put(f"{prefix}/loss", out.loss)
    for name, value in out.metrics.items():
        record.put(f"{prefix}/metrics/{name}", value)
    digest, following = generator_record(generator)
    record.put(f"{prefix}/generator_next", following)
    assert bool(out.loss.isfinite())
    return {
        "loss": hexf(out.loss.item()),
        "loss_decimal": out.loss.item(),
        "metrics": {
            name: hexf(value.item())
            for name, value in out.metrics.items()
            if value.numel() == 1
        },
        "metric_names": sorted(out.metrics),
        "generator_state_sha256": digest,
        "mode": "train",
    }


@contextmanager
def instance_wrapper(
    obj: object, name: str, calls: list[Any], take: Callable[..., Any]
) -> Iterator[None]:
    """Wrap ``obj.name`` (a method) on the instance, recording ``take(*args)``."""
    original = getattr(obj, name)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        calls.append(take(*args, **kwargs))
        return original(*args, **kwargs)

    obj.__dict__[name] = wrapper
    try:
        yield
    finally:
        del obj.__dict__[name]


def record_sample(
    model: DiffusionLM,
    sampler: Any,
    record: Record,
    prefix: str,
    *,
    batch_size: int = SAMPLE_BATCH,
    seq_len: int = SAMPLE_LENGTH,
) -> dict[str, Any]:
    """Sample with a seeded generator and record the tokens, the NFE, the
    times of every model call, the continuous state that is rounded to tokens
    (for continuous methods) and the generator afterwards."""
    times: list[Tensor] = []
    rounded: list[Tensor] = []
    representation = model.representation
    rounding = None
    if representation is not None:
        for name in ("decode", "unembed"):
            if hasattr(representation, name):
                rounding = name
                break
    generator = torch.Generator().manual_seed(SAMPLE_SEED)
    torch.manual_seed(GLOBAL_SEED)
    try:
        with instance_wrapper(
            model, "predict", times, lambda state: state.t.detach().clone()
        ):
            if rounding is None:
                out = sampler.sample_bound(
                    model,
                    batch_size=batch_size,
                    seq_len=seq_len,
                    device="cpu",
                    generator=generator,
                )
            else:
                with instance_wrapper(
                    representation, rounding, rounded, lambda x: x.detach().clone()
                ):
                    out = sampler.sample_bound(
                        model,
                        batch_size=batch_size,
                        seq_len=seq_len,
                        device="cpu",
                        generator=generator,
                    )
    except IncompatibleComponentsError as error:
        return {"incompatible": str(error)}
    except ValueError as error:
        if times:
            raise
        return {"rejected": str(error)}
    record.put(f"{prefix}/tokens", out.tokens)
    record.put(f"{prefix}/call_times", torch.stack(times))
    meta: dict[str, Any] = {
        "nfe": out.nfe,
        "model_calls": len(times),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "seed": SAMPLE_SEED,
        "tokens_sha256": tensor_sha256(out.tokens),
    }
    if rounding is not None:
        assert len(rounded) == 1, (prefix, len(rounded))
        record.put(f"{prefix}/final_state", rounded[0])
        meta["final_state_from"] = f"representation.{rounding}"
    digest, following = generator_record(generator)
    record.put(f"{prefix}/generator_next", following)
    meta["generator_state_sha256"] = digest
    return meta


# --- the tiny family -----------------------------------------------------------


def randomize(model: nn.Module, seed: int) -> None:
    """Overwrite every parameter with ``0.2 * N(0, 1)`` from a seeded generator,
    in the order of ``named_parameters``: zero-initialised layers (adaLN-Zero,
    the zero logit heads) would otherwise make the outputs trivial."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, parameter in model.named_parameters():
            parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))


def case_seed(name: str) -> int:
    return zlib.crc32(name.encode()) % 100_000


@dataclasses.dataclass
class Case:
    name: str
    family: str  # absorbing, uniform, gaussian, elf
    backbone: str  # transformer, ddit, ddit-time, elf
    description: str
    build: Callable[[], DiffusionLM]
    arguments: dict[str, Any]


def _ddit(time_conditioning: bool) -> DDiTBackbone:
    return DDiTBackbone(
        HIDDEN, LAYERS, HEADS, cond_dim=COND_DIM, time_conditioning=time_conditioning
    )


def _transformer() -> TransformerBackbone:
    return TransformerBackbone(HIDDEN, LAYERS, HEADS)


TINY_DDIT = {
    "hidden_size": HIDDEN,
    "num_layers": LAYERS,
    "num_heads": HEADS,
    "dropout": 0.0,
}


def tiny_cases() -> list[Case]:
    ddit = f"DDiTBackbone({HIDDEN}, {LAYERS}, {HEADS}, cond_dim={COND_DIM}, "
    transformer = f"TransformerBackbone({HIDDEN}, {LAYERS}, {HEADS})"
    return [
        Case(
            "mdlm_ddit",
            "absorbing",
            "ddit",
            "The MDLM preset at tiny size: DDiT without time conditioning "
            "(cond_dim 128, the preset's), SUBS, the MDLM objective.",
            lambda: create_mdlm(vocab_size=VOCAB, **TINY_DDIT),
            {"factory": "create_mdlm", "kwargs": {"vocab_size": VOCAB, **TINY_DDIT}},
        ),
        Case(
            "mdlm_ddit_time",
            "absorbing",
            "ddit-time",
            "MDLM with a time-conditioned DDiT.",
            lambda: create_mdlm(backbone=_ddit(True), vocab_size=VOCAB),
            {
                "factory": "create_mdlm",
                "kwargs": {
                    "backbone": ddit + "time_conditioning=True)",
                    "vocab_size": VOCAB,
                },
            },
        ),
        Case(
            "mdlm_transformer",
            "absorbing",
            "transformer",
            "MDLM with the Transformer backbone.",
            lambda: create_mdlm(backbone=_transformer(), vocab_size=VOCAB),
            {
                "factory": "create_mdlm",
                "kwargs": {"backbone": transformer, "vocab_size": VOCAB},
            },
        ),
        Case(
            "absorbing_d3pm_transformer",
            "absorbing",
            "transformer",
            "Absorbing diffusion with LogLinear eps 0, SUBS and the D3PM "
            "objective on 16 steps (the D3PM objective needs eps 0).",
            lambda: create_mdlm(
                backbone=_transformer(),
                vocab_size=VOCAB,
                schedule=LogLinearInterpolatingSchedule(eps=0.0),
                objective=D3PMObjective(16),
            ),
            {
                "factory": "create_mdlm",
                "kwargs": {
                    "backbone": transformer,
                    "vocab_size": VOCAB,
                    "schedule": "LogLinearInterpolatingSchedule(eps=0.0)",
                    "objective": "D3PMObjective(16)",
                },
            },
        ),
        Case(
            "sedd_absorbing_ddit",
            "absorbing",
            "ddit-time",
            "The SEDD preset at tiny size: time-conditioned DDiT (cond_dim 128) "
            "on the total noise, the log-score scaled by the noise, score "
            "entropy on the log-score.",
            lambda: create_sedd(vocab_size=VOCAB, **TINY_DDIT),
            {"factory": "create_sedd", "kwargs": {"vocab_size": VOCAB, **TINY_DDIT}},
        ),
        Case(
            "sedd_absorbing_transformer",
            "absorbing",
            "transformer",
            "The SEDD preset with the Transformer backbone (conditioned on the "
            "total noise).",
            lambda: create_sedd(backbone=_transformer(), vocab_size=VOCAB),
            {
                "factory": "create_sedd",
                "kwargs": {"backbone": transformer, "vocab_size": VOCAB},
            },
        ),
        Case(
            "uniform_transformer",
            "uniform",
            "transformer",
            "Uniform diffusion (LogLinear eps 0), softmax over clean tokens, "
            "score entropy on the probabilities.",
            lambda: create_uniform_diffusion_lm(_transformer(), VOCAB),
            {
                "factory": "create_uniform_diffusion_lm",
                "kwargs": {"backbone": transformer, "vocab_size": VOCAB},
            },
        ),
        Case(
            "uniform_ddit_time",
            "uniform",
            "ddit-time",
            "Uniform diffusion with a time-conditioned DDiT.",
            lambda: create_uniform_diffusion_lm(_ddit(True), VOCAB),
            {
                "factory": "create_uniform_diffusion_lm",
                "kwargs": {
                    "backbone": ddit + "time_conditioning=True)",
                    "vocab_size": VOCAB,
                },
            },
        ),
        Case(
            "sedd_uniform_ddit",
            "uniform",
            "ddit-time",
            "SEDD on uniform diffusion: LogLinear eps 1e-3, a DDiT conditioned "
            "on the total noise, the log-score output directly, score entropy "
            "on the log-score.",
            lambda: DiffusionLM(
                process=UniformDiffusion(
                    LogLinearInterpolatingSchedule(eps=1e-3), VOCAB
                ),
                denoiser=TokenDenoiser(
                    _ddit(True), VOCAB, condition_on_total_noise=True
                ),
                parameterization=LogScoreParameterization(),
                objective=ScoreEntropyObjective(score_from="log_score"),
            ),
            {
                "factory": "DiffusionLM",
                "kwargs": {
                    "process": "UniformDiffusion(LogLinearInterpolatingSchedule("
                    f"eps=1e-3), {VOCAB})",
                    "denoiser": f"TokenDenoiser({ddit}time_conditioning=True), "
                    f"{VOCAB}, condition_on_total_noise=True)",
                    "parameterization": "LogScoreParameterization()",
                    "objective": "ScoreEntropyObjective(score_from='log_score')",
                },
            },
        ),
        Case(
            "gaussian_transformer",
            "gaussian",
            "transformer",
            "Gaussian embedding diffusion (Diffusion-LM): normalised learnable "
            "embeddings, cosine schedule, x0 prediction, squared error plus "
            "rounding.",
            lambda: create_gaussian_diffusion_lm(_transformer(), VOCAB, EMBEDDING_DIM),
            {
                "factory": "create_gaussian_diffusion_lm",
                "kwargs": {
                    "backbone": transformer,
                    "vocab_size": VOCAB,
                    "embedding_dim": EMBEDDING_DIM,
                },
            },
        ),
        Case(
            "gaussian_velocity_ddit",
            "gaussian",
            "ddit-time",
            "Gaussian embedding diffusion as flow matching: linear schedule, "
            "velocity prediction, the objective weighted for the velocity, a "
            "time-conditioned DDiT.",
            lambda: DiffusionLM(
                process=GaussianDiffusion(LinearGaussianSchedule()),
                denoiser=EmbeddingDenoiser(_ddit(True), EMBEDDING_DIM),
                parameterization=VelocityPrediction(),
                objective=GaussianX0Objective(weighting="velocity"),
                representation=EmbeddingRepresentation(VOCAB, EMBEDDING_DIM),
            ),
            {
                "factory": "DiffusionLM",
                "kwargs": {
                    "process": "GaussianDiffusion(LinearGaussianSchedule())",
                    "denoiser": f"EmbeddingDenoiser({ddit}time_conditioning=True), "
                    f"{EMBEDDING_DIM})",
                    "parameterization": "VelocityPrediction()",
                    "objective": "GaussianX0Objective(weighting='velocity')",
                    "representation": f"EmbeddingRepresentation({VOCAB}, "
                    f"{EMBEDDING_DIM})",
                },
            },
        ),
        Case(
            "elf",
            "elf",
            "elf",
            "The ELF preset at tiny size, with a tiny random T5 encoder in place "
            "of T5-small.",
            lambda: create_elf(
                encoder_config=TINY_T5,
                vocab_size=ELF_VOCAB,
                hidden_size=HIDDEN,
                num_layers=LAYERS,
                num_heads=HEADS,
                max_length=LENGTH,
                bottleneck_dim=EMBEDDING_DIM,
            ),
            {
                "factory": "create_elf",
                "kwargs": {
                    "encoder_config": TINY_T5,
                    "vocab_size": ELF_VOCAB,
                    "hidden_size": HIDDEN,
                    "num_layers": LAYERS,
                    "num_heads": HEADS,
                    "max_length": LENGTH,
                    "bottleneck_dim": EMBEDDING_DIM,
                },
            },
        ),
    ]


def objective_candidates(family: str) -> list[tuple[str, str, Callable[[], Any]]]:
    """(label, description, factory) of the objectives tried on a case; the
    case's own objective is recorded as ``model``."""
    if family in ("absorbing", "uniform"):
        return [
            ("mdlm", "MDLMObjective()", MDLMObjective),
            (
                "mdlm_strata",
                "MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))",
                lambda: MDLMObjective(
                    UniformTimeSampler(eps=1e-3, independent_strata=True)
                ),
            ),
            ("score_entropy", "ScoreEntropyObjective()", ScoreEntropyObjective),
            (
                "score_entropy_log_score",
                "ScoreEntropyObjective(score_from='log_score')",
                lambda: ScoreEntropyObjective(score_from="log_score"),
            ),
            (
                "score_entropy_independent",
                "ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, "
                "low_discrepancy=False), score_from='log_score')",
                lambda: ScoreEntropyObjective(
                    UniformTimeSampler(eps=1e-3, low_discrepancy=False),
                    score_from="log_score",
                ),
            ),
            ("d3pm", "D3PMObjective(num_steps=16)", lambda: D3PMObjective(16)),
        ]
    if family == "gaussian":
        return [
            ("x0", "GaussianX0Objective()", GaussianX0Objective),
            (
                "velocity",
                "GaussianX0Objective(weighting='velocity')",
                lambda: GaussianX0Objective(weighting="velocity"),
            ),
            (
                "logit_normal",
                "GaussianX0Objective(0.5, LogitNormalTimeSampler())",
                lambda: GaussianX0Objective(0.5, LogitNormalTimeSampler()),
            ),
        ]
    return [
        (
            "padding_masked",
            "ELFObjective() (the class defaults: the denoiser gets the padding mask)",
            ELFObjective,
        ),
    ]


def sampler_candidates(family: str) -> list[tuple[str, str, Callable[[], Any]]]:
    """(label, description, factory) of the samplers tried on a case."""
    if family in ("absorbing", "uniform"):
        return [
            (
                "masked_reveal",
                "MaskedAncestralSampler(LinearTimeGrid(8))",
                lambda: MaskedAncestralSampler(LinearTimeGrid(8)),
            ),
            (
                "mdlm_preset",
                "mdlm_sampler(num_steps=8)",
                lambda: mdlm_sampler(num_steps=8),
            ),
            (
                "masked_float64",
                "MaskedAncestralSampler(LinearTimeGrid(8), sampling_dtype=float64, "
                "fixed_first_token=3)",
                lambda: MaskedAncestralSampler(
                    LinearTimeGrid(8), sampling_dtype=torch.float64, fixed_first_token=3
                ),
            ),
            (
                "confidence",
                "ConfidenceUnmaskingSampler(5)",
                lambda: ConfidenceUnmaskingSampler(5),
            ),
            (
                "interpolating",
                "InterpolatingAncestralSampler(LinearTimeGrid(8, t_end=0.0))",
                lambda: InterpolatingAncestralSampler(LinearTimeGrid(8, t_end=0.0)),
            ),
            (
                "analytic_to_zero",
                "AnalyticScoreSampler(LinearTimeGrid(8, t_end=0.0))",
                lambda: AnalyticScoreSampler(LinearTimeGrid(8, t_end=0.0)),
            ),
            (
                "sedd_preset",
                "sedd_sampler(num_steps=8)",
                lambda: sedd_sampler(num_steps=8),
            ),
            (
                "analytic_float64",
                "AnalyticScoreSampler(LinearTimeGrid(8, t_end=1e-5), "
                "sampling_dtype=float64, final_step='denoise')",
                lambda: AnalyticScoreSampler(
                    LinearTimeGrid(8, t_end=1e-5),
                    sampling_dtype=torch.float64,
                    final_step="denoise",
                ),
            ),
        ]
    if family == "gaussian":
        return [
            (
                "ancestral",
                "GaussianAncestralSampler(LinearTimeGrid(8))",
                lambda: GaussianAncestralSampler(LinearTimeGrid(8)),
            ),
            (
                "ancestral_float64",
                "GaussianAncestralSampler(LinearTimeGrid(8), float64_posterior=True)",
                lambda: GaussianAncestralSampler(
                    LinearTimeGrid(8), float64_posterior=True
                ),
            ),
            (
                "ode_euler",
                "GaussianODESampler(LinearTimeGrid(8, t_end=0.0), method='euler')",
                lambda: GaussianODESampler(LinearTimeGrid(8, t_end=0.0)),
            ),
            (
                "ode_heun",
                "GaussianODESampler(LinearTimeGrid(4, t_end=0.0), method='heun')",
                lambda: GaussianODESampler(LinearTimeGrid(4, t_end=0.0), method="heun"),
            ),
        ]
    return [
        (
            "elf_preset",
            "elf_sampler(num_steps=4) (gamma 1.5, guidance scale 3.0)",
            lambda: elf_sampler(num_steps=4),
        ),
        (
            "elf_deterministic",
            "ELFSampler(3, gamma=0.0, guidance_scale=1.0)",
            lambda: ELFSampler(3, gamma=0.0, guidance_scale=1.0),
        ),
    ]


def padding_mask(batch: int, length: int) -> Tensor:
    """Row 1 has its last quarter padded; the others are complete."""
    mask = torch.ones(batch, length, dtype=torch.bool)
    mask[1, length - length // 4 :] = False
    return mask


def absorbing_tokens(generator: torch.Generator, vocab: int, mask_id: int) -> Tensor:
    """Clean tokens below ``mask_id`` with the mask at fixed positions: row 0
    at every fourth position from 1, row 1 everywhere, row 2 at even ones."""
    x = torch.randint(0, mask_id, (BATCH, LENGTH), generator=generator)
    positions = torch.arange(LENGTH)
    x[0, positions % 4 == 1] = mask_id
    x[1] = mask_id
    x[2, positions % 2 == 0] = mask_id
    del vocab
    return x


def predict_states(
    case: Case, model: DiffusionLM, generator: torch.Generator
) -> dict[str, DiffusionState]:
    """Three fixed states: ``a`` without a padding mask, ``b`` with one, and
    ``c``, which is ``a`` at other times (the same rows permuted in time), so
    that a model that ignores or misuses the time cannot match both ``a`` and
    ``c``. ``c`` draws nothing from ``generator``."""
    times = {
        "a": torch.tensor([0.05, 0.5, 0.95]),
        "b": torch.tensor([1.0, 0.3, 1e-3]),
    }
    states: dict[str, DiffusionState] = {}
    for key, t in times.items():
        mask = None if key == "a" else padding_mask(BATCH, LENGTH)
        if case.family == "absorbing":
            mask_id = VOCAB - 1
            states[key] = DiffusionState(
                x=absorbing_tokens(generator, VOCAB, mask_id), t=t, attention_mask=mask
            )
        elif case.family == "uniform":
            x = torch.randint(0, VOCAB, (BATCH, LENGTH), generator=generator)
            states[key] = DiffusionState(x=x, t=t, attention_mask=mask)
        elif case.family == "gaussian":
            x = torch.randn(BATCH, LENGTH, EMBEDDING_DIM, generator=generator)
            states[key] = DiffusionState(x=x, t=t, attention_mask=mask)
        else:
            dim = model.denoiser.embedding_dim
            x = 2.0 * torch.randn(BATCH, LENGTH, dim, generator=generator)
            condition = torch.randn(BATCH, LENGTH, dim, generator=generator)
            condition[0] = 0.0
            decode = torch.tensor(
                [False, False, True] if key == "a" else [True, False, False]
            )
            guidance = torch.tensor([1.0, 3.0, 0.0] if key == "a" else [5.0, 0.5, 2.0])
            states[key] = ELFState(
                x=x,
                t=t,
                attention_mask=mask,
                decode=decode,
                self_condition=condition,
                guidance_scale=guidance,
            )
    states["c"] = dataclasses.replace(states["a"], t=torch.tensor([0.95, 0.05, 0.5]))
    return states


def loss_batches(case: Case, generator: torch.Generator) -> dict[str, Batch]:
    high = {"absorbing": VOCAB - 1, "uniform": VOCAB, "gaussian": VOCAB}.get(
        case.family, ELF_VOCAB
    )
    return {
        "plain": Batch(torch.randint(0, high, (BATCH, LENGTH), generator=generator)),
        "padded": Batch(
            torch.randint(0, high, (BATCH, LENGTH), generator=generator),
            attention_mask=padding_mask(BATCH, LENGTH),
        ),
    }


def record_representation(
    case: Case, model: DiffusionLM, record: Record, generator: torch.Generator
) -> dict[str, Any]:
    representation = model.representation
    if representation is None:
        return {}
    meta: dict[str, Any] = {"class": type(representation).__name__}
    high = ELF_VOCAB if case.family == "elf" else VOCAB
    ids = torch.randint(0, high, (BATCH, LENGTH), generator=generator)
    mask = padding_mask(BATCH, LENGTH)
    dim = model.denoiser.embedding_dim
    y = torch.randn(BATCH, LENGTH, dim, generator=generator)
    record.put("representation/input_ids", ids)
    record.put("representation/attention_mask", mask)
    record.put("representation/y", y)
    model.eval()
    with torch.no_grad():
        if case.family == "elf":
            record.put("representation/encode", representation.encode(ids))
            record.put("representation/encode_masked", representation.encode(ids, mask))
            record.put(
                "representation/unembed_logits", representation.unembed_logits(y)
            )
            record.put("representation/unembed", representation.unembed(y))
        else:
            record.put("representation/encode", representation.encode(ids))
            record.put("representation/decode_logits", representation.decode_logits(y))
            record.put("representation/decode", representation.decode(y))
    return meta


def parameter_list(model: nn.Module) -> list[list[Any]]:
    return [
        [name, list(value.shape), str(value.dtype).removeprefix("torch.")]
        for name, value in model.state_dict().items()
    ]


def generate_case(case: Case, output: Path) -> dict[str, str]:
    """Write one case's files; return their paths relative to ``output``."""
    seed = case_seed(case.name)
    torch.manual_seed(GLOBAL_SEED)
    model = case.build()
    randomize(model, WEIGHT_SEED + seed)
    model.eval()
    record = Record()
    meta: dict[str, Any] = {
        "name": case.name,
        "family": case.family,
        "backbone": case.backbone,
        "description": case.description,
        "build": case.arguments,
        "components": {
            name: type(getattr(model, name)).__name__
            for name in (
                "process",
                "denoiser",
                "parameterization",
                "objective",
                "representation",
            )
        },
        "backbone_class": type(model.denoiser.backbone).__name__,
        "repr": repr(model),
        "state_dict": parameter_list(model),
        "weights": "every parameter overwritten with 0.2 * N(0, 1) from "
        f"torch.Generator().manual_seed({WEIGHT_SEED + seed}), in the order of "
        "named_parameters, after the model was built under "
        f"torch.manual_seed({GLOBAL_SEED})",
        "seeds": {
            "weights": WEIGHT_SEED + seed,
            "inputs": INPUT_SEED + seed,
            "loss": LOSS_SEED,
            "sample": SAMPLE_SEED,
            "global": GLOBAL_SEED,
        },
    }
    inputs = torch.Generator().manual_seed(INPUT_SEED + seed)
    meta["predict"] = {}
    for key, state in predict_states(case, model, inputs).items():
        meta["predict"][key] = record_predict(model, state, record, f"predict/{key}")
    meta["representation"] = record_representation(case, model, record, inputs)

    batches = loss_batches(case, inputs)
    for key, batch in batches.items():
        record.put(f"batch/{key}/input_ids", batch.input_ids)
        if batch.attention_mask is not None:
            record.put(f"batch/{key}/attention_mask", batch.attention_mask)
    meta["losses"] = {}
    candidates = [("model", "the case's own objective", None)]
    candidates += objective_candidates(case.family)
    for label, description, factory in candidates:
        variant = copy.deepcopy(model)
        entry: dict[str, Any] = {"objective": description}
        if factory is not None:
            try:
                variant.objective = factory()
            except IncompatibleComponentsError as error:
                entry["incompatible"] = str(error)
                meta["losses"][label] = entry
                continue
        entry["class"] = type(variant.objective).__name__
        for key, batch in batches.items():
            entry[key] = record_loss(variant, batch, record, f"loss/{label}/{key}")
        meta["losses"][label] = entry

    meta["samples"] = {}
    for label, description, factory in sampler_candidates(case.family):
        entry = {"sampler": description}
        entry.update(record_sample(model, factory(), record, f"sample/{label}"))
        meta["samples"][label] = entry

    directory = output / case.name
    state_dict = {
        key: value.detach().clone().contiguous()
        for key, value in model.state_dict().items()
    }
    save_tensors(directory / "state_dict.safetensors", state_dict)
    save_tensors(directory / "tensors.safetensors", record.tensors)
    meta["tensors"] = {
        key: {
            "shape": list(value.shape),
            "dtype": str(value.dtype).removeprefix("torch."),
            "sha256": tensor_sha256(value),
        }
        for key, value in sorted(record.tensors.items())
    }
    write_json(directory / "case.json", meta)
    return {
        name: f"{case.name}/{name}"
        for name in ("case.json", "state_dict.safetensors", "tensors.safetensors")
    }


def run_tiny(output: Path, only: list[str] | None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    names = []
    for case in tiny_cases():
        if only and case.name not in only:
            continue
        print(f"tiny: {case.name}", flush=True)
        for path in generate_case(case, output).values():
            files[path] = file_sha256(output / path)
        names.append(case.name)
    manifest = {
        "format": FORMAT_VERSION,
        "family": "tiny",
        "environment": environment(),
        "cases": names,
        "files": dict(sorted(files.items())),
    }
    write_json(output / "manifest.json", manifest)


# --- the published family ------------------------------------------------------

PUBLISHED_BATCH = 3
PUBLISHED_LENGTH = 32
PUBLISHED_TIMES = (0.3, 0.8)
PUBLISHED_INPUT_SEED = 4_000
PUBLISHED_SAMPLE_STEPS = 4
PUBLISHED_SAMPLE_BATCH = 2
GPT2_VOCAB = 50257
# Coordinates (row, position) whose values are written into the manifest: masked
# positions of the token models, and one unmasked position (2, 3).
SUMMARY_POSITIONS = ((0, 2), (0, 8), (1, 0), (1, 31), (2, 3), (2, 4))
SUMMARY_TOKENS = (0, 13, 198, 50256)


@dataclasses.dataclass
class Published:
    name: str
    repository: str
    revision: str
    files: dict[str, str]  # role -> path relative to the weights directory
    load: Callable[[Path, dict[str, Path]], DiffusionLM]
    sampler: Callable[[], Any]
    sampler_description: str
    note: str


def _import_recipe(legacy: Path, directory: str) -> None:
    for path in (legacy / "recipes" / directory, legacy / "recipes" / "common" / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _load_mdlm(legacy: Path, paths: dict[str, Path]) -> DiffusionLM:
    _import_recipe(legacy, "mdlm_owt")
    from mdlm_owt_recipe import load_mdlm_owt

    return load_mdlm_owt(paths["weights"], paths["config"])


def _load_sedd_small(legacy: Path, paths: dict[str, Path]) -> DiffusionLM:
    _import_recipe(legacy, "sedd_owt")
    from sedd_small_recipe import load_sedd_small

    return load_sedd_small(paths["weights"], paths["config"])


def _load_sedd_noeos(legacy: Path, paths: dict[str, Path]) -> DiffusionLM:
    _import_recipe(legacy, "sedd_owt")
    from sedd_owt_recipe import load_sedd_noeos_owt

    return load_sedd_noeos_owt(paths["weights"], paths["config"])


ELF_SHA256 = "52c21bfb7f920e785e0e780645c411c94e4541af4cee8f85b6f555f826d4c283"


def _load_elf(legacy: Path, paths: dict[str, Path]) -> DiffusionLM:
    del legacy
    from dlmkit.core.hf import load_elf_weights

    model = create_elf(encoder_weights=paths["encoder"])
    load_elf_weights(
        model.denoiser, model.representation, paths["weights"], sha256=ELF_SHA256
    )
    return model


def published_models() -> list[Published]:
    mdlm = "kuleshov-group/mdlm-owt"
    mdlm_revision = "d0958fa851335ece6c15260ce0025f030673c0fb"
    sedd = "louaaron/sedd-small"
    sedd_revision = "bf0d9f70a1617e52b452d181f6734cd7ecffc20b"
    noeos = "kuleshov-group/sedd-noeos-owt"
    noeos_revision = "96e01180f8b5eb37515bc052911f0c05dd7e54f4"

    def snapshot(repository: str, revision: str, name: str) -> str:
        owner, model = repository.split("/")
        return f"pretrained/models--{owner}--{model}/snapshots/{revision}/{name}"

    return [
        Published(
            "mdlm-owt",
            mdlm,
            mdlm_revision,
            {
                "weights": snapshot(mdlm, mdlm_revision, "model.safetensors"),
                "config": snapshot(mdlm, mdlm_revision, "config.json"),
            },
            lambda legacy, paths: _load_mdlm(legacy, paths),
            lambda: mdlm_sampler(num_steps=PUBLISHED_SAMPLE_STEPS),
            f"mdlm_sampler(num_steps={PUBLISHED_SAMPLE_STEPS})",
            "loaded with the earlier recipe's load_mdlm_owt",
        ),
        Published(
            "sedd-small",
            sedd,
            sedd_revision,
            {
                "weights": snapshot(sedd, sedd_revision, "pytorch_model.bin"),
                "config": snapshot(sedd, sedd_revision, "config.json"),
            },
            lambda legacy, paths: _load_sedd_small(legacy, paths),
            lambda: sedd_sampler(num_steps=PUBLISHED_SAMPLE_STEPS),
            f"sedd_sampler(num_steps={PUBLISHED_SAMPLE_STEPS})",
            "loaded with the earlier recipe's load_sedd_small (restricted "
            "torch.load after the acceptance stages)",
        ),
        Published(
            "sedd-noeos-owt",
            noeos,
            noeos_revision,
            {
                "weights": snapshot(noeos, noeos_revision, "model.safetensors"),
                "config": snapshot(noeos, noeos_revision, "config.json"),
            },
            lambda legacy, paths: _load_sedd_noeos(legacy, paths),
            lambda: sedd_sampler("noeos", num_steps=PUBLISHED_SAMPLE_STEPS),
            f"sedd_sampler('noeos', num_steps={PUBLISHED_SAMPLE_STEPS})",
            "loaded with the earlier recipe's load_sedd_noeos_owt",
        ),
        Published(
            "elf-b",
            "embedded-language-flows/ELF-B-owt-torch",
            "146f84133c1389bfd4ef47f14ec7a955da22faa7",
            {
                "weights": "elf_weights_check/ELF-B-owt-torch-146f841/checkpoint_95085",
                "encoder": "elf_data_encoder_check/t5-small-df1b051/model.safetensors",
            },
            lambda legacy, paths: _load_elf(legacy, paths),
            lambda: elf_sampler(num_steps=PUBLISHED_SAMPLE_STEPS),
            f"elf_sampler(num_steps={PUBLISHED_SAMPLE_STEPS}) (gamma 1.5, "
            "guidance scale 3.0)",
            "create_elf() with the T5-small encoder (google-t5/t5-small at "
            "revision df1b051c49625cf57a3d0d8d3863ed4d13564fe4) read by "
            "load_t5_encoder_weights, and the ELF-B checkpoint (entry "
            "ema_params1) read by load_elf_weights",
        ),
    ]


def published_states(
    published: Published, model: DiffusionLM
) -> dict[str, DiffusionState]:
    generator = torch.Generator().manual_seed(PUBLISHED_INPUT_SEED)
    states: dict[str, DiffusionState] = {}
    if published.name == "elf-b":
        dim = model.denoiser.embedding_dim
        x = 2.0 * torch.randn(
            PUBLISHED_BATCH, PUBLISHED_LENGTH, dim, generator=generator
        )
        for i, t in enumerate(PUBLISHED_TIMES):
            states[f"t{i}"] = ELFState(
                x=x,
                t=torch.full((PUBLISHED_BATCH,), t),
                decode=torch.tensor([False, False, True]),
                self_condition=torch.zeros_like(x),
                guidance_scale=torch.full((PUBLISHED_BATCH,), 3.0),
            )
        return states
    mask_id = GPT2_VOCAB
    x = torch.randint(
        0, GPT2_VOCAB, (PUBLISHED_BATCH, PUBLISHED_LENGTH), generator=generator
    )
    positions = torch.arange(PUBLISHED_LENGTH)
    x[0, positions % 6 == 2] = mask_id
    x[1] = mask_id
    x[2, positions % 2 == 0] = mask_id
    for i, t in enumerate(PUBLISHED_TIMES):
        states[f"t{i}"] = DiffusionState(x=x, t=torch.full((PUBLISHED_BATCH,), t))
    return states


def summary(prediction: Tensor) -> dict[str, Any]:
    """Argmax ids over the last dimension and a few values at fixed places."""
    values = {
        f"{row},{position},{token}": hexf(prediction[row, position, token].item())
        for row, position in SUMMARY_POSITIONS
        for token in SUMMARY_TOKENS
        if token < prediction.shape[-1]
    }
    return {"argmax": prediction.argmax(dim=-1).tolist(), "values": values}


def run_published(
    output: Path,
    manifest_path: Path,
    weights: Path,
    legacy: Path,
    only: list[str] | None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    entries: dict[str, Any] = {}
    for published in published_models():
        if only and published.name not in only:
            continue
        paths = {role: weights / relative for role, relative in published.files.items()}
        missing = [role for role, path in paths.items() if not path.is_file()]
        entry: dict[str, Any] = {
            "repository": published.repository,
            "revision": published.revision,
            "note": published.note,
        }
        if missing:
            entry["skipped"] = "weights not on disk: " + ", ".join(
                published.files[role] for role in missing
            )
            entries[published.name] = entry
            print(f"published: {published.name} skipped", flush=True)
            continue
        print(f"published: {published.name}", flush=True)
        entry["source_files"] = {
            role: {
                "file": Path(published.files[role]).name,
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            for role, path in paths.items()
        }
        model = published.load(legacy, paths)
        model.eval()
        record = Record()
        entry["predict"] = {}
        for key, state in published_states(published, model).items():
            meta = record_predict(model, state, record, f"predict/{key}")
            predicted = record.tensors.get(f"predict/{key}/prediction/log_probs")
            if predicted is None:
                predicted = record.tensors.get(f"predict/{key}/prediction/log_score")
            if predicted is None:
                with torch.no_grad():
                    x0 = record.tensors[f"predict/{key}/prediction/x0"]
                    predicted = model.representation.unembed_logits(x0)
                record.put(f"predict/{key}/unembed_logits", predicted)
            meta["t"] = hexf(state.t[0].item())
            meta["summary"] = summary(predicted)
            entry["predict"][key] = meta
        if published.name == "elf-b":
            generator = torch.Generator().manual_seed(PUBLISHED_INPUT_SEED + 1)
            ids = torch.randint(
                0, 32100, (PUBLISHED_BATCH, PUBLISHED_LENGTH), generator=generator
            )
            mask = padding_mask(PUBLISHED_BATCH, PUBLISHED_LENGTH)
            record.put("representation/input_ids", ids)
            record.put("representation/attention_mask", mask)
            with torch.no_grad():
                record.put(
                    "representation/encode_masked",
                    model.representation.encode(ids, mask),
                )
        entry["sample"] = {"sampler": published.sampler_description}
        entry["sample"].update(
            record_sample(
                model,
                published.sampler(),
                record,
                "sample",
                batch_size=PUBLISHED_SAMPLE_BATCH,
                seq_len=PUBLISHED_LENGTH,
            )
        )
        entry["sample"]["tokens"] = record.tensors["sample/tokens"].tolist()
        inputs = record.tensors.get("predict/t0/state/x")
        if inputs is not None and inputs.dtype == torch.long:
            entry["input_ids"] = inputs.tolist()
        file = output / f"{published.name}.safetensors"
        save_tensors(file, record.tensors)
        entry["file"] = {
            "name": file.name,
            "bytes": file.stat().st_size,
            "sha256": file_sha256(file),
        }
        entry["tensors"] = {
            key: {
                "shape": list(value.shape),
                "dtype": str(value.dtype).removeprefix("torch."),
                "sha256": tensor_sha256(value),
            }
            for key, value in sorted(record.tensors.items())
        }
        entries[published.name] = entry
        del model
    manifest = {
        "format": FORMAT_VERSION,
        "family": "published",
        "environment": environment(),
        "inputs": {
            "batch": PUBLISHED_BATCH,
            "length": PUBLISHED_LENGTH,
            "times": [hexf(t) for t in PUBLISHED_TIMES],
            "seed": PUBLISHED_INPUT_SEED,
            "masks": "token models: row 0 masked where position % 6 == 2, row 1 "
            "entirely, row 2 at even positions; ELF: latent 2 * N(0, 1), rows 0-1 "
            "denoising and row 2 decoding, no self-condition, guidance scale 3",
        },
        "models": entries,
    }
    write_json(manifest_path, manifest)


# --- entry point ---------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=1)
    sub = parser.add_subparsers(dest="family", required=True)
    tiny = sub.add_parser("tiny", help="seeded tiny models (no download)")
    tiny.add_argument("--output", type=Path, required=True)
    tiny.add_argument("--only", nargs="*")
    published = sub.add_parser("published", help="published weights on disk")
    published.add_argument("--output", type=Path, required=True)
    published.add_argument("--manifest", type=Path, required=True)
    published.add_argument(
        "--weights", type=Path, required=True, help="the directory of the weights"
    )
    published.add_argument(
        "--legacy",
        type=Path,
        default=None,
        help="the export of the earlier implementation (default: found from "
        "the imported dlmkit.core)",
    )
    published.add_argument("--only", nargs="*")
    args = parser.parse_args()
    setup(args.threads)
    if args.family == "tiny":
        run_tiny(args.output, args.only)
    else:
        import dlmkit.core

        legacy = args.legacy or Path(dlmkit.core.__file__).resolve().parents[5]
        run_published(args.output, args.manifest, args.weights, legacy, args.only)


if __name__ == "__main__":
    main()
