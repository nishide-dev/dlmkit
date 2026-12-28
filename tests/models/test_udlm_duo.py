"""The UDLM and Duo presets, and their published checkpoints (``udlm-lm1b``,
``duo``, ``duo-distilled``).

The presets are checked value by value, refused in the combinations they do
not take, and run on the CPU at a tiny size: a sampling run with the preset's
sampler and the two likelihood bounds. The names and shapes of the tensors of
full-size networks are those of the published files, as their safetensors
headers list them at the pinned revisions. Reading and saving a checkpoint in
the published layout is tested in ``tests/models/test_udlm_duo_loading.py``.

The test marked ``published_files`` reads the published files, which are
not distributed: ``DLMKIT_PUBLISHED_FILES`` names the directory that holds
them in the Hugging Face cache layout (``pretrained/models--<owner>--<name>/
snapshots/<revision>``); without it the test is skipped, and with it a
missing file fails. Select it with ``DLMKIT_PUBLISHED_FILES=<directory> uv
run pytest -m published_files``. It checks each file's size and SHA-256,
reads it, refuses it if a tensor is missing or unexpected, and runs one forward
call on the CPU; it compares no output with anything.
"""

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
from torch import Tensor

from dlmkit.evaluation import discrete_time_nelbo, score_entropy_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    duo_distilled_sampler,
    duo_method,
    duo_sampler,
    udlm_method,
    udlm_sampler,
)
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.models.ddit.modeling_ddit import DDiTBackbone
from dlmkit.models.ddit.modeling_udlm_duo import DUO, UDLM, DUOConfig, UDLMConfig
from dlmkit.processes import MaskedDiffusion, UniformDiffusion
from dlmkit.protocols import HasMaskingSchedule, satisfies
from dlmkit.registry import to_config
from dlmkit.samplers import (
    InterpolatingAncestralSampler,
    MaskedAncestralSampler,
)
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState
from tests.golden.golden import FILES_ENVIRONMENT_VARIABLE as FILES_VARIABLE
from tests.golden.golden import FILES_MARKER
from tests.models.ports.complete_loading import read_complete
from tests.support.golden_methods import WEIGHTS_VARIABLE

METHODS: dict[str, Callable[..., DiffusionMethod]] = {
    "udlm": udlm_method,
    "duo": duo_method,
}
SAMPLERS: dict[str, Callable[[], InterpolatingAncestralSampler]] = {
    "udlm": udlm_sampler,
    "duo": duo_sampler,
}
NETWORKS: dict[str, tuple[type[Any], type[Any]]] = {
    "udlm": (UDLMConfig, UDLM),
    "duo": (DUOConfig, DUO),
}
VOCAB = {"udlm": 30522, "duo": 50258}
TINY: dict[str, Any] = {"hidden_dim": 16, "n_blocks": 1, "n_heads": 2, "cond_dim": 8}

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


def _bound(preset: str, vocab_size: int | None = None) -> BoundMethod:
    """The preset bound to a tiny network, by default with the published
    vocabulary."""
    config_class, model_class = NETWORKS[preset]
    size = VOCAB[preset] if vocab_size is None else vocab_size
    network = model_class(config_class(vocab_size=size, **TINY))
    return METHODS[preset](vocab_size=size).bind(network)


def _rotary(head_dim: int) -> Tensor:
    exponents = torch.arange(0, head_dim, 2).float() / head_dim
    return 1.0 / (10_000.0**exponents)


# --- The presets ------------------------------------------------------------------


@pytest.mark.parametrize("preset", sorted(METHODS))
def test_the_preset_fixes_the_method(preset: str) -> None:
    network = NETWORKS[preset][0]()
    assert network.vocab_size == VOCAB[preset]
    assert (network.hidden_size, network.num_hidden_layers) == (768, 12)
    assert network.num_attention_heads == 12
    assert (network.cond_dim, network.dropout) == (128, 0.1)
    assert network.time_conditioning is True
    assert network.rotary_frequencies == "reciprocal"
    method = METHODS[preset](vocab_size=VOCAB[preset])
    assert method.time_input == "total_noise"
    assert to_config(method.process) == {
        "type": "uniform",
        "vocab_size": VOCAB[preset],
        "schedule": {"type": "log_linear", "eps": 0.001},
    }
    assert to_config(method.parameterization) == {"type": "plug_in"}
    assert to_config(method.objective) == {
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
    assert to_config(SAMPLERS[preset]()) == to_config(expected)


@pytest.mark.parametrize("preset", sorted(METHODS))
def test_the_network_has_the_published_tensors(preset: str) -> None:
    config_class, model_class = NETWORKS[preset]
    with torch.device("meta"):
        network = model_class(config_class())
    shapes = {name: tuple(v.shape) for name, v in network.state_dict().items()}
    assert shapes == _published_layout(VOCAB[preset])


@pytest.mark.parametrize("preset", sorted(METHODS))
def test_the_preset_refuses_what_it_does_not_take(preset: str) -> None:
    model = _bound(preset, 9)
    # The plug-in reading is derived for uniform diffusion only.
    with pytest.raises(IncompatibleComponentsError, match="uniform"):
        model.method.swap(process=MaskedDiffusion(LogLinearInterpolatingSchedule(), 8))
    with pytest.raises(IncompatibleComponentsError, match="HasMaskingSchedule"):
        MaskedAncestralSampler(LinearTimeGrid(4)).sample_bound(
            model, batch_size=1, seq_len=3
        )
    # The discrete-time bound is derived for the chain that ends at t = 0;
    # the presets' default samplers end otherwise.
    with pytest.raises(IncompatibleComponentsError, match="to_zero"):
        discrete_time_nelbo(
            model.model,
            torch.zeros(1, 3, dtype=torch.long),
            method=model.method,
            sampler=SAMPLERS[preset](),
            num_replicates=1,
            generator=torch.Generator().manual_seed(0),
        )


@pytest.mark.parametrize("preset", sorted(METHODS))
def test_special_tokens_are_ordinary_states(preset: str) -> None:
    size = VOCAB[preset]
    torch.manual_seed(0)
    model = _bound(preset).eval()
    process = model.process
    assert "mask_token_id" not in to_config(process)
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


@pytest.mark.parametrize("preset", sorted(METHODS))
def test_a_tiny_model_samples_with_the_presets_sampler(preset: str) -> None:
    torch.manual_seed(0)
    model = _bound(preset, 23)
    sampler = SAMPLERS[preset]()
    assert isinstance(sampler, InterpolatingAncestralSampler)
    out = sampler.sample_bound(
        model, batch_size=2, seq_len=4, generator=torch.Generator().manual_seed(3)
    )
    assert out.tokens.shape == (2, 4)
    assert bool(((out.tokens >= 0) & (out.tokens < 23)).all())
    steps = {"udlm": 128, "duo": 1025}[preset]
    assert out.nfe == steps


@pytest.mark.parametrize("preset", sorted(METHODS))
def test_special_tokens_are_scored_by_both_bounds(preset: str) -> None:
    torch.manual_seed(0)
    model = _bound(preset)
    x0 = torch.tensor([[*list(SPECIAL_TOKENS[preset]), 1, 2]])
    discrete = discrete_time_nelbo(
        model.model,
        x0,
        method=model.method,
        sampler=InterpolatingAncestralSampler(LinearTimeGrid(4, t_end=0.0)),
        num_replicates=1,
        generator=torch.Generator().manual_seed(0),
    )
    continuous = score_entropy_nelbo(
        model.model,
        x0,
        method=model.method,
        num_time_samples=4,
        num_replicates=1,
        generator=torch.Generator().manual_seed(0),
    )
    for value in (discrete.value, continuous.value):
        assert math.isfinite(value)
        assert value > 0.0


@pytest.mark.parametrize("name", sorted(CHECKPOINTS))
def test_the_networks_frequencies_are_the_stored_ones(name: str) -> None:
    # The publishers' float32 expression is DDiTModel's too, with the option.
    config = NETWORKS[CHECKPOINTS[name][4]][0](**TINY)
    head_dim = config.hidden_size // config.num_attention_heads
    network = DDiTModel(
        DDiTConfig(
            vocab_size=9,
            hidden_size=config.hidden_size,
            num_layers=1,
            num_heads=config.num_attention_heads,
            rotary_frequencies=config.rotary_frequencies,
        )
    )
    backbone = network.backbone
    assert isinstance(backbone, DDiTBackbone)
    assert torch.equal(backbone._inv_freq(torch.device("cpu")), _rotary(head_dim))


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
    network = read_complete(name, path.parent)
    assert type(network) is NETWORKS[preset][1]
    model = METHODS[preset](vocab_size=VOCAB[preset]).bind(network)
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
    sampler = duo_distilled_sampler()
    expected = InterpolatingAncestralSampler(
        LinearTimeGrid(8, t_end=1e-5), sampling_dtype="float64", final_step="greedy"
    )
    assert to_config(sampler) == to_config(expected)
    model = _bound("duo", 23)
    out = sampler.sample_bound(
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
