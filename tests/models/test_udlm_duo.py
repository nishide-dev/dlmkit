"""The UDLM and Duo presets, and the conversion of their published
checkpoints (``udlm-lm1b``, ``duo``, ``duo-distilled``).

The presets are checked value by value, assembled at full size on the meta
device against the tensor layout of the published files (names and shapes
as their safetensors headers list them at the pinned revisions), refused in
the combinations they do not take, saved and read back, and run on the CPU
at a tiny size: a sampling run with the default sampler and the two
likelihood bounds. The conversion is checked on synthetic checkpoints in the
publishers' key layout, one per difference from ``mdlm-owt``'s (the
vocabulary, the time-conditioning tensors) and for the rotary buffer.

The test marked ``published_files`` reads the published files, which are
not distributed: ``DLMKIT_PUBLISHED_FILES`` names the directory that holds
them in the Hugging Face cache layout (``pretrained/models--<owner>--<name>/
snapshots/<revision>``); without it the test is skipped, and with it a
missing file fails. Select it with ``DLMKIT_PUBLISHED_FILES=<directory> uv
run pytest -m published_files``. It checks each file's size and SHA-256,
converts it and runs one forward call on the CPU; it compares no output with
anything.
"""

import dataclasses
import hashlib
import math
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

import dlmkit.models.conversion as conversion
from dlmkit.evaluation import discrete_time_nelbo, score_entropy_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    duo_config,
    udlm_config,
)
from dlmkit.models.conversion import _convert_composed_checkpoint
from dlmkit.models.ddit.modeling_ddit import DDiTBackbone
from dlmkit.processes import MaskedDiffusion, UniformDiffusion
from dlmkit.protocols import HasMaskingSchedule, satisfies
from dlmkit.registry import to_config
from dlmkit.samplers import (
    InterpolatingAncestralSampler,
    MaskedAncestralSampler,
    default_sampler,
)
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState
from tests.golden.golden import FILES_ENVIRONMENT_VARIABLE as FILES_VARIABLE
from tests.golden.golden import FILES_MARKER
from tests.support.golden_models import WEIGHTS_VARIABLE

PRESETS: dict[str, Callable[..., DiffusionLanguageModelConfig]] = {
    "udlm": udlm_config,
    "duo": duo_config,
}
VOCAB = {"udlm": 30522, "duo": 50258}
TINY: dict[str, Any] = {
    "hidden_size": 16,
    "num_layers": 1,
    "num_heads": 2,
    "cond_dim": 8,
}

# The published files at their pinned revisions, as the Hub lists them
# (repository, revision, size in bytes, SHA-256 of model.safetensors), and the
# preset each is read with.
CHECKPOINTS = {
    "udlm-lm1b": (
        "kuleshov-group/udlm-lm1b",
        "00dfee2a0578719ea93739884173d4393906a8fd",
        557_185_800,
        "066245589f1e513300f3b0a6dcb253fdefbf6db3058c6b1e52918dec177dc189",
        "udlm",
    ),
    "duo": (
        "s-sahoo/duo",
        "ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd",
        678_522_728,
        "c9e98629579f5dc7c7fcf15cd10c66f585fd6cfa31a9ce4ac09255bc84ec9ad3",
        "duo",
    ),
    "duo-distilled": (
        "s-sahoo/duo-distilled",
        "08ee71faabfc0e2eaaa6cb1833ed3a486931ef2b",
        678_522_728,
        "c4b66c48780483f7079e47b1a56e6245a12d83057533455f447e822ef20fe93f",
        "duo",
    ),
}

# The special tokens of each tokenizer: bert-base-uncased's [PAD], [UNK],
# [CLS], [SEP] and [MASK]; GPT-2's <|endoftext|> and the [PAD] Duo adds.
SPECIAL_TOKENS = {"udlm": (0, 100, 101, 102, 103), "duo": (50256, 50257)}


def _published_layout(vocab_size: int) -> dict[str, tuple[int, ...]]:
    """The tensors of the published files (all float32), by name: those of
    ``duo`` and ``duo-distilled`` with ``vocab_size`` 50258, of
    ``udlm-lm1b`` with 30522 (the safetensors headers at the pinned
    revisions differ only in these three shapes)."""
    hidden, cond = 768, 128
    layout: dict[str, tuple[int, ...]] = {
        "backbone.vocab_embed.embedding": (vocab_size, hidden),
        "backbone.rotary_emb.inv_freq": (32,),
        "backbone.sigma_map.mlp.0.weight": (cond, 256),
        "backbone.sigma_map.mlp.0.bias": (cond,),
        "backbone.sigma_map.mlp.2.weight": (cond, cond),
        "backbone.sigma_map.mlp.2.bias": (cond,),
        "backbone.output_layer.adaLN_modulation.weight": (2 * hidden, cond),
        "backbone.output_layer.adaLN_modulation.bias": (2 * hidden,),
        "backbone.output_layer.linear.weight": (vocab_size, hidden),
        "backbone.output_layer.linear.bias": (vocab_size,),
        "backbone.output_layer.norm_final.weight": (hidden,),
    }
    for i in range(12):
        block = f"backbone.blocks.{i}."
        layout |= {
            block + "adaLN_modulation.weight": (6 * hidden, cond),
            block + "adaLN_modulation.bias": (6 * hidden,),
            block + "attn_qkv.weight": (3 * hidden, hidden),
            block + "attn_out.weight": (hidden, hidden),
            block + "mlp.0.weight": (4 * hidden, hidden),
            block + "mlp.0.bias": (4 * hidden,),
            block + "mlp.2.weight": (hidden, 4 * hidden),
            block + "mlp.2.bias": (hidden,),
            block + "norm1.weight": (hidden,),
            block + "norm2.weight": (hidden,),
        }
    return layout


def _published_name(name: str) -> str:
    """The publishers' name of a parameter of the composed model."""
    if name == "network.embedding.weight":
        return "backbone.vocab_embed.embedding"
    if name.startswith("network.head."):
        return "backbone.output_layer.linear." + name.removeprefix("network.head.")
    assert name.startswith("network.backbone."), name
    return "backbone." + name.removeprefix("network.backbone.")


def _rotary(head_dim: int) -> Tensor:
    exponents = torch.arange(0, head_dim, 2).float() / head_dim
    return 1.0 / (10_000.0**exponents)


# --- The presets ------------------------------------------------------------------


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_the_preset_fixes_the_method(preset: str) -> None:
    config = PRESETS[preset]()
    network = config.network
    assert isinstance(network, DDiTConfig)
    assert network.vocab_size == VOCAB[preset]
    assert (network.hidden_size, network.num_layers, network.num_heads) == (
        768,
        12,
        12,
    )
    assert (network.cond_dim, network.dropout) == (128, 0.1)
    assert network.time_conditioning is True
    assert network.rotary_frequencies == "reciprocal"
    assert config.time_input == "total_noise"
    assert config.process == {
        "type": "uniform",
        "vocab_size": VOCAB[preset],
        "schedule": {"type": "log_linear", "eps": 0.001},
    }
    assert config.parameterization == {"type": "plug_in"}
    assert config.objective == {
        "type": "score_entropy",
        "score_from": "log_score",
        "time_sampler": {
            "type": "uniform",
            "eps": 0.001,
            "low_discrepancy": True,
            "independent_strata": False,
        },
    }
    expected = {
        "udlm": InterpolatingAncestralSampler(
            LinearTimeGrid(128, t_end=1e-5), final_step="stop"
        ),
        "duo": InterpolatingAncestralSampler(
            LinearTimeGrid(1024, t_end=1e-5),
            sampling_dtype="float64",
            final_step="denoise",
        ),
    }[preset]
    assert config.sampler == to_config(expected)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_the_preset_has_the_published_tensors(preset: str) -> None:
    with torch.device("meta"):
        model = DiffusionLanguageModel(PRESETS[preset]())
    shapes = {
        _published_name(name): tuple(tensor.shape)
        for name, tensor in model.state_dict().items()
    }
    published = _published_layout(VOCAB[preset])
    # Every tensor but the rotary buffer, which the network computes.
    del published["backbone.rotary_emb.inv_freq"]
    assert shapes == published


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_the_preset_takes_one_replaced_part(preset: str) -> None:
    build = PRESETS[preset]
    resized = build(hidden_size=64, num_heads=4).network
    assert isinstance(resized, DDiTConfig)
    assert resized.hidden_size == 64
    network = DDiTConfig(vocab_size=13, time_conditioning=True)
    schedule = LogLinearInterpolatingSchedule(eps=0.01)
    for config, vocab_size, eps in (
        (build(vocab_size=11), 11, 0.001),
        (build(network=network), 13, 0.001),
        (build(schedule=schedule), VOCAB[preset], 0.01),
    ):
        process = config.process
        assert isinstance(process, dict)
        assert process["vocab_size"] == vocab_size
        assert process["schedule"] == {"type": "log_linear", "eps": eps}
    with pytest.raises(ValueError, match="either network or its options"):
        build(network=network, hidden_size=64)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_the_preset_refuses_what_it_does_not_take(preset: str) -> None:
    model = DiffusionLanguageModel(PRESETS[preset](vocab_size=9, **TINY))
    # The plug-in reading is derived for uniform diffusion only.
    with pytest.raises(IncompatibleComponentsError, match="uniform"):
        model.swap(process=MaskedDiffusion(LogLinearInterpolatingSchedule(), 8))
    with pytest.raises(IncompatibleComponentsError, match="HasMaskingSchedule"):
        MaskedAncestralSampler(LinearTimeGrid(4)).sample(model, batch_size=1, seq_len=3)
    # The discrete-time bound is derived for the chain that ends at t = 0;
    # the presets' default samplers end otherwise.
    with pytest.raises(IncompatibleComponentsError, match="to_zero"):
        discrete_time_nelbo(
            model,
            torch.zeros(1, 3, dtype=torch.long),
            sampler=default_sampler(model),
            num_replicates=1,
            generator=torch.Generator().manual_seed(0),
        )


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_the_preset_saves_and_reads_back(preset: str, tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(PRESETS[preset](vocab_size=17, **TINY))
    model.save_pretrained(tmp_path)
    again = DiffusionLanguageModel.from_pretrained(tmp_path)
    saved, read_back = model.config.to_dict(), again.config.to_dict()
    read_back.pop("_name_or_path")
    saved.pop("_name_or_path")
    assert read_back == saved
    assert to_config(default_sampler(again)) == to_config(default_sampler(model))
    state, read = model.state_dict(), again.state_dict()
    assert set(state) == set(read)
    assert all(torch.equal(state[key], read[key]) for key in state)
    x = torch.randint(0, 17, (2, 5), generator=torch.Generator().manual_seed(1))
    t = torch.full((2,), 0.5)
    model.eval()
    again.eval()
    with torch.no_grad():
        first = model.predict(DiffusionState(x=x, t=t)).log_probs
        second = again.predict(DiffusionState(x=x, t=t)).log_probs
    assert first is not None and second is not None
    assert torch.equal(first, second)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_special_tokens_are_ordinary_states(preset: str) -> None:
    size = VOCAB[preset]
    config = PRESETS[preset]()
    assert isinstance(config.process, dict)
    assert "mask_token_id" not in config.process
    torch.manual_seed(0)
    model = DiffusionLanguageModel(PRESETS[preset](**TINY)).eval()
    process = model.process
    assert isinstance(process, UniformDiffusion)
    assert not satisfies(process, HasMaskingSchedule)
    # The prior gives every token, the special ones included, the same mass.
    log_pi = process.prior_log_probs(
        size, dtype=torch.float64, device=torch.device("cpu")
    )
    assert torch.equal(log_pi, torch.full_like(log_pi, log_pi[0].item()))
    # The prediction treats a position holding a special token as one holding
    # any other token: the held token gets the same probability (the
    # untrained network's output is nearly flat, so the plug-in reading's
    # weight on the held token dominates), and it is not carried over as a
    # mask's unmasked token would be.
    special = list(SPECIAL_TOKENS[preset])
    ordinary = [1, 2]
    x = torch.tensor([special + ordinary])
    with torch.no_grad():
        log_probs = model.predict(
            DiffusionState(x=x, t=torch.full((1,), 0.5))
        ).log_probs
    assert log_probs is not None
    assert bool(torch.isfinite(log_probs).all())
    held = log_probs[0, torch.arange(x.shape[1]), x[0]]
    assert torch.allclose(held, held[-1].expand_as(held), atol=1e-3)
    assert bool((held < -0.1).all())


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_a_tiny_model_samples_with_the_default_sampler(preset: str) -> None:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(PRESETS[preset](vocab_size=23, **TINY))
    sampler = default_sampler(model)
    assert isinstance(sampler, InterpolatingAncestralSampler)
    out = sampler.sample(
        model, batch_size=2, seq_len=4, generator=torch.Generator().manual_seed(3)
    )
    assert out.tokens.shape == (2, 4)
    assert bool(((out.tokens >= 0) & (out.tokens < 23)).all())
    steps = {"udlm": 128, "duo": 1025}[preset]
    assert out.nfe == steps


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_special_tokens_are_scored_by_both_bounds(preset: str) -> None:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(PRESETS[preset](**TINY))
    x0 = torch.tensor([[*list(SPECIAL_TOKENS[preset]), 1, 2]])
    discrete = discrete_time_nelbo(
        model,
        x0,
        sampler=InterpolatingAncestralSampler(LinearTimeGrid(4, t_end=0.0)),
        num_replicates=1,
        generator=torch.Generator().manual_seed(0),
    )
    continuous = score_entropy_nelbo(
        model,
        x0,
        num_time_samples=4,
        num_replicates=1,
        generator=torch.Generator().manual_seed(0),
    )
    for value in (discrete.value, continuous.value):
        assert math.isfinite(value)
        assert value > 0.0


# --- The conversion ---------------------------------------------------------------


def _tiny_published(
    model: DiffusionLanguageModel, head_dim: int, *, rotary: Tensor | None = None
) -> dict[str, Tensor]:
    """A checkpoint in the publishers' key layout holding ``model``'s
    parameters (each a distinct tensor), with the rotary buffer."""
    tensors = {
        _published_name(name): tensor.clone().contiguous()
        for name, tensor in model.state_dict().items()
    }
    tensors["backbone.rotary_emb.inv_freq"] = (
        _rotary(head_dim) if rotary is None else rotary
    )
    return tensors


@pytest.fixture
def tiny_checkpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the three names with their presets at a tiny size."""
    for name, (*_, preset) in CHECKPOINTS.items():
        spec = conversion._CHECKPOINTS[name]
        tiny = dataclasses.replace(
            spec,
            config=lambda preset=preset: PRESETS[preset](
                vocab_size=VOCAB[preset], **TINY
            ),
        )
        monkeypatch.setitem(conversion._CHECKPOINTS, name, tiny)


def _source(
    preset: str, seed: int = 0
) -> tuple[DiffusionLanguageModel, dict[str, Tensor]]:
    torch.manual_seed(seed)
    model = DiffusionLanguageModel(PRESETS[preset](vocab_size=VOCAB[preset], **TINY))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_()
    return model, _tiny_published(model, TINY["hidden_size"] // TINY["num_heads"])


@pytest.mark.parametrize("name", sorted(CHECKPOINTS))
def test_a_checkpoint_in_the_published_layout_is_converted(
    name: str, tmp_path: Path, tiny_checkpoints: None
) -> None:
    preset = CHECKPOINTS[name][4]
    model, source = _source(preset)
    assert "backbone.sigma_map.mlp.0.weight" in source  # time conditioning
    save_file(source, str(tmp_path / "model.safetensors"))
    converted = _convert_composed_checkpoint(name, tmp_path)
    assert not converted.training
    assert converted.config.to_dict() == model.config.to_dict()
    expected, read = model.state_dict(), converted.state_dict()
    assert set(read) == set(expected)
    assert all(torch.equal(read[key], expected[key]) for key in expected)


@pytest.mark.parametrize(
    ("name", "other"),
    [("udlm-lm1b", "duo"), ("duo", "udlm"), ("duo-distilled", "udlm")],
)
def test_a_checkpoint_of_the_other_vocabulary_is_refused(
    name: str, other: str, tmp_path: Path, tiny_checkpoints: None
) -> None:
    _, source = _source(other)
    save_file(source, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="has shape"):
        _convert_composed_checkpoint(name, tmp_path)


@pytest.mark.parametrize("name", sorted(CHECKPOINTS))
def test_a_checkpoint_without_time_conditioning_is_refused(
    name: str, tmp_path: Path, tiny_checkpoints: None
) -> None:
    # The layout of mdlm-owt: no sigma_map, the network does not read time.
    _, source = _source(CHECKPOINTS[name][4])
    source = {k: v for k, v in source.items() if ".sigma_map." not in k}
    save_file(source, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="sigma_map"):
        _convert_composed_checkpoint(name, tmp_path)


@pytest.mark.parametrize("name", sorted(CHECKPOINTS))
def test_a_checkpoint_without_the_rotary_buffer_is_refused(
    name: str, tmp_path: Path, tiny_checkpoints: None
) -> None:
    _, source = _source(CHECKPOINTS[name][4])
    del source["backbone.rotary_emb.inv_freq"]
    save_file(source, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match=r"rotary_emb\.inv_freq"):
        _convert_composed_checkpoint(name, tmp_path)


@pytest.mark.parametrize("name", sorted(CHECKPOINTS))
def test_the_rotary_buffer_is_checked_and_dropped(
    name: str, tmp_path: Path, tiny_checkpoints: None
) -> None:
    preset = CHECKPOINTS[name][4]
    head_dim = TINY["hidden_size"] // TINY["num_heads"]
    model, _ = _source(preset)
    bad = _tiny_published(model, head_dim, rotary=1.01 * _rotary(head_dim))
    save_file(bad, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="deviates"):
        _convert_composed_checkpoint(name, tmp_path)
    # The publishers' float32 expression is the network's own.
    network = model.network
    assert isinstance(network, DDiTModel)
    backbone = network.backbone
    assert isinstance(backbone, DDiTBackbone)
    assert torch.equal(backbone._inv_freq(torch.device("cpu")), _rotary(head_dim))


def test_the_composed_conversion_names_the_new_checkpoints(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match=r"udlm-lm1b, duo, duo-distilled"):
        _convert_composed_checkpoint("udlm", tmp_path)
    for name in CHECKPOINTS:
        with pytest.raises(TypeError, match="takes no options"):
            _convert_composed_checkpoint(name, tmp_path, local_files_only=True)


# --- The published files (not distributed) --------------------------------------


def _published_file(name: str) -> Path:
    """``model.safetensors`` of ``name`` at its pinned revision, read from
    ``DLMKIT_PUBLISHED_FILES`` in the Hugging Face cache layout (a missing
    file fails: the test runs only when the variable is set)."""
    directory = Path(os.environ[FILES_VARIABLE]).expanduser()
    repository, revision, *_ = CHECKPOINTS[name]
    owner, repo = repository.split("/")
    snapshot = f"pretrained/models--{owner}--{repo}/snapshots/{revision}"
    path = directory / snapshot / "model.safetensors"
    if not path.is_file():
        pytest.fail(f"{snapshot}/model.safetensors is not in {FILES_VARIABLE}")
    return path


@pytest.mark.published_files
@pytest.mark.parametrize("name", sorted(CHECKPOINTS))
def test_the_published_file_converts_and_runs_on_the_cpu(name: str) -> None:
    _, _, size, sha256, preset = CHECKPOINTS[name]
    path = _published_file(name)
    assert path.stat().st_size == size
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 24), b""):
            digest.update(chunk)
    assert digest.hexdigest() == sha256
    model = _convert_composed_checkpoint(name, path)
    x = torch.randint(
        0, VOCAB[preset], (1, 16), generator=torch.Generator().manual_seed(0)
    )
    with torch.no_grad():
        prediction = model.predict(DiffusionState(x=x, t=torch.full((1,), 0.5)))
    log_probs = prediction.log_probs
    assert log_probs is not None and log_probs.shape == (1, 16, VOCAB[preset])
    assert bool(torch.isfinite(log_probs).all())
    assert torch.allclose(log_probs.exp().sum(-1), torch.ones(1, 16), atol=1e-5)


def test_the_distilled_example_runs_with_the_greedy_tail() -> None:
    # The publisher's example for duo-distilled: 8 steps and the greedy tail.
    torch.manual_seed(0)
    sampler = InterpolatingAncestralSampler(
        LinearTimeGrid(8, t_end=1e-5), sampling_dtype="float64", final_step="greedy"
    )
    model = DiffusionLanguageModel(duo_config(vocab_size=23, sampler=sampler, **TINY))
    out = default_sampler(model).sample(
        model, batch_size=2, seq_len=4, generator=torch.Generator().manual_seed(3)
    )
    assert out.tokens.shape == (2, 4)
    assert out.nfe == 9


# --- How the published-file test is selected -----------------------------------

ROOT = Path(__file__).resolve().parents[2]


def _run_published_file_test(
    tmp_path: Path, environment: dict[str, str], *options: str
) -> subprocess.CompletedProcess[str]:
    """Run the published-file test in a new pytest process, without the
    parent's ``PYTEST_*`` variables and with the weight variables of the
    published tests replaced by ``environment``."""
    variables = {
        key: value
        for key, value in os.environ.items()
        # The parent's PYTEST_* (PYTEST_ADDOPTS, xdist's worker variables)
        # would change what the child selects.
        if not key.startswith("PYTEST_")
        and key not in {FILES_VARIABLE, WEIGHTS_VARIABLE}
    } | environment
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-n", "0"]
    command += ["--basetemp", str(tmp_path / "base"), "-ra", *options]
    command += [str(Path(__file__)), "-k", "the_published_file_converts"]
    return subprocess.run(
        command, cwd=ROOT, env=variables, capture_output=True, text=True, check=False
    )


def test_the_published_file_test_is_skipped_without_its_variable(
    tmp_path: Path,
) -> None:
    # A directory set for the published-weight goldens holds none of these
    # files; it does not select this test.
    empty = tmp_path / "weights"
    empty.mkdir()
    result = _run_published_file_test(tmp_path, {WEIGHTS_VARIABLE: str(empty)})
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "3 skipped" in result.stdout, output
    assert FILES_VARIABLE in result.stdout, output


def test_the_published_file_test_fails_without_the_files(tmp_path: Path) -> None:
    empty = tmp_path / "files"
    empty.mkdir()
    result = _run_published_file_test(
        tmp_path, {FILES_VARIABLE: str(empty)}, "-m", FILES_MARKER
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "3 failed" in result.stdout, output
