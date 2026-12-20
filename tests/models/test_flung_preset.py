"""The FLUNG preset: its values, the parts it takes and refuses, assembly at
full size on the meta device, a short training run, generation with its
default sampler, and saving and reading back, at a tiny size on the CPU."""

import math
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch

from dlmkit.functional.gaussian import decodability_boundary
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionLanguageModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    flung_config,
)
from dlmkit.objectives import GaussianCrossEntropyObjective
from dlmkit.registry import to_config
from dlmkit.samplers import FLUNGSampler, default_sampler
from dlmkit.schedules import (
    LinearTimeGrid,
    LogitNormalMixtureTimeSampler,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState

# 2 ln(17) = 5.67 < 8, so the boundary, and the default time mean, exist.
VOCAB, DIM = 17, 8
TINY: dict[str, Any] = {
    "vocab_size": VOCAB,
    "embedding_dim": DIM,
    "hidden_size": 16,
    "num_layers": 1,
    "num_heads": 2,
    "cond_dim": 8,
    "dropout": 0.0,
}


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def test_the_preset_fixes_the_method() -> None:
    config = flung_config()
    network = config.network
    assert isinstance(network, DDiTConfig)
    assert (network.vocab_size, network.embedding_dim, network.output) == (
        151936,
        768,
        "logits",
    )
    assert network.self_condition is True and network.time_conditioning is True
    assert (network.hidden_size, network.num_layers, network.num_heads) == (
        768,
        12,
        12,
    )
    assert (network.cond_dim, network.dropout) == (128, 0.1)
    representation = config.representation
    assert isinstance(representation, EmbeddingRepresentationConfig)
    assert (representation.vocab_size, representation.embedding_dim) == (151936, 768)
    assert representation.row_norm == 1.2
    assert config.process == {
        "type": "gaussian",
        "schedule": {"type": "linear_gaussian", "noise_scale": 1.0},
    }
    assert config.parameterization == {"type": "softmax"}
    mean = _logit(decodability_boundary(1.2, 151936, 768))
    assert mean == pytest.approx(-1.4196, abs=1e-4)
    assert config.objective == {
        "type": "gaussian_cross_entropy",
        "self_condition_probability": 0.5,
        "time_sampler": {
            "type": "logit_normal_mixture",
            "mean": mean,
            "std": 0.4,
            "noisy_tail_weight": 0.05,
            "noisy_tail_start": 0.55,
            "clean_tail_weight": 0.05,
            "clean_tail_end": 0.2,
            "eps": 0.001,
            "low_discrepancy": True,
        },
    }
    assert config.sampler == to_config(FLUNGSampler(LinearTimeGrid(128, t_end=0.01)))
    assert config.sampler == {
        "type": "flung",
        "time_grid": {
            "type": "linear_time_grid",
            "num_steps": 128,
            "t_start": 1.0,
            "t_end": 0.01,
        },
        "gamma": 5.0,
        "temperature": 1.0,
        "top_p": 1.0,
    }


def test_the_preset_assembles_at_full_size() -> None:
    with torch.device("meta"):
        model = DiffusionLanguageModel(flung_config())
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
    assert representation.embedding.weight.shape == (151936, 768)
    network = model.network
    assert isinstance(network, DDiTModel)
    assert "self_condition" in network.capabilities


def test_the_preset_takes_its_keywords() -> None:
    config = flung_config(time_mean=0.25, row_norm=2.0, **TINY)
    assert config.objective == to_config(
        GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(0.25))
    )
    representation = config.representation
    assert isinstance(representation, EmbeddingRepresentationConfig)
    assert representation.row_norm == 2.0
    # The default mean follows c, V and D.
    mean = _logit(decodability_boundary(2.0, VOCAB, DIM))
    assert flung_config(row_norm=2.0, **TINY).objective == to_config(
        GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(mean))
    )
    # A given objective is used as it is; time_mean does not configure it.
    given = GaussianCrossEntropyObjective(0.0, UniformTimeSampler())
    assert flung_config(objective=given, time_mean=0.25, **TINY).objective == (
        to_config(given)
    )
    sampler = FLUNGSampler(LinearTimeGrid(4), temperature=0.3, top_p=0.9)
    assert flung_config(sampler=sampler, **TINY).sampler == to_config(sampler)
    network = DDiTConfig(
        vocab_size=VOCAB, embedding_dim=DIM, output="logits", self_condition=True
    )
    assert flung_config(
        network=network, vocab_size=VOCAB, embedding_dim=DIM
    ).network is (network)


def test_the_sizes_follow_a_given_network() -> None:
    network = DDiTConfig(
        vocab_size=VOCAB,
        embedding_dim=DIM,
        output="logits",
        self_condition=True,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
    )
    config = flung_config(network=network)
    representation = config.representation
    assert isinstance(representation, EmbeddingRepresentationConfig)
    assert (representation.vocab_size, representation.embedding_dim) == (VOCAB, DIM)
    mean = _logit(decodability_boundary(1.2, VOCAB, DIM))
    assert config.objective == to_config(
        GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(mean))
    )
    # The model assembles without restating the sizes.
    DiffusionLanguageModel(config)
    # A given size still wins over the network's.
    given = flung_config(network=network, vocab_size=VOCAB + 1).representation
    assert isinstance(given, EmbeddingRepresentationConfig)
    assert given.vocab_size == VOCAB + 1


def test_the_preset_refuses_what_it_does_not_take() -> None:
    network = DDiTConfig(vocab_size=VOCAB, embedding_dim=DIM, output="logits")
    with pytest.raises(ValueError, match="either network or its options"):
        flung_config(network=network, hidden_size=16)
    # 2 ln(17) >= 4: no boundary, so the default mean is undefined.
    with pytest.raises(ValueError, match="embedding_dim"):
        flung_config(vocab_size=VOCAB, embedding_dim=4)
    # It is defined once the mean is given.
    flung_config(vocab_size=VOCAB, embedding_dim=4, time_mean=0.0)


def _model(seed: int = 0) -> DiffusionLanguageModel:
    torch.manual_seed(seed)
    return DiffusionLanguageModel(flung_config(**TINY))


def test_a_short_training_run_lowers_the_loss_without_warnings() -> None:
    model = _model()
    model.train()
    ids = torch.randint(0, VOCAB, (4, 6), generator=torch.Generator().manual_seed(1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for step in range(30):
            out = model(input_ids=ids, generator=torch.Generator().manual_seed(step))
            assert out.loss is not None
            assert bool(torch.isfinite(out.loss.detach()))
            optimizer.zero_grad()
            out.loss.backward()
            optimizer.step()
            losses.append(float(out.loss.detach()))
    # Each step draws its own times and noise, so single losses vary; the
    # mean of the last five is well below that of the first five (at most
    # 0.34 times it over 20 model and batch seeds, at 1 and 24 threads).
    assert sum(losses[-5:]) / 5 < 0.8 * sum(losses[:5]) / 5


def test_a_tiny_model_generates_with_the_default_sampler() -> None:
    model = _model().eval()
    sampler = default_sampler(model)
    assert isinstance(sampler, FLUNGSampler)
    out = model.generate(
        batch_size=2, seq_len=4, generator=torch.Generator().manual_seed(3)
    )
    assert out.tokens.shape == (2, 4)
    assert bool(((out.tokens >= 0) & (out.tokens < VOCAB)).all())
    assert out.nfe == 128


def test_generation_repeats_with_the_same_generator() -> None:
    model = _model().eval()
    short = FLUNGSampler(LinearTimeGrid(4, t_end=0.01))
    first, second = (
        model.generate(
            sampler=short,
            batch_size=2,
            seq_len=4,
            generator=torch.Generator().manual_seed(3),
        )
        for _ in range(2)
    )
    assert first.nfe == 4
    assert torch.equal(first.tokens, second.tokens)


def test_the_preset_saves_and_reads_back(tmp_path: Path) -> None:
    model = _model()
    model.save_pretrained(tmp_path)
    again = DiffusionLanguageModel.from_pretrained(tmp_path)
    saved, read_back = model.config.to_dict(), again.config.to_dict()
    saved.pop("_name_or_path")
    read_back.pop("_name_or_path")
    assert read_back == saved
    assert to_config(default_sampler(again)) == to_config(default_sampler(model))
    state, read = model.state_dict(), again.state_dict()
    assert set(state) == set(read)
    assert all(torch.equal(state[key], read[key]) for key in state)
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(2, 5, DIM, generator=generator)
    condition = torch.randn(2, 5, DIM, generator=generator)
    state_in = DiffusionState(x=x, t=torch.full((2,), 0.5), self_condition=condition)
    model.eval()
    again.eval()
    with torch.no_grad():
        first = model.predict(state_in).log_probs
        second = again.predict(state_in).log_probs
    assert first is not None and second is not None
    assert torch.equal(first, second)
