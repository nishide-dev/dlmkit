"""The method ``flung_method`` and the sampler ``flung_sampler``: their values, the
keywords the method takes and refuses, assembly at full size on the meta device, a
short training run, generation, and saving and reading back, at a tiny size on the
CPU, with ``EmbeddingDiffusionModel``."""

import json
import math
import warnings
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from dlmkit.functional.gaussian import decodability_boundary
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    flung_method,
    flung_sampler,
)
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
)
from dlmkit.models.embedding.configuration_embedding_diffusion import (
    EmbeddingDiffusionConfig,
)
from dlmkit.models.embedding.modeling_embedding_diffusion import EmbeddingDiffusionModel
from dlmkit.objectives import GaussianCrossEntropyObjective
from dlmkit.registry import to_config
from dlmkit.samplers import FLUNGSampler, Sampler
from dlmkit.schedules import (
    LinearTimeGrid,
    LogitNormalMixtureTimeSampler,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState

# 2 ln(17) = 5.67 < 8, so the boundary, and the default time mean, exist.
VOCAB, DIM = 17, 8
SIZES: dict[str, Any] = {"vocab_size": VOCAB, "embedding_dim": DIM, "row_norm": 1.2}


def _network(**options: Any) -> EmbeddingDiffusionModel:
    sizes: dict[str, Any] = {
        "hidden_size": 16,
        "num_layers": 1,
        "num_heads": 2,
        "cond_dim": 8,
        "dropout": 0.0,
        **SIZES,
        **options,
    }
    return _embedding_network(**sizes)


def _embedding_network(row_norm: float, **sizes: Any) -> EmbeddingDiffusionModel:
    network = DDiTConfig(
        output="logits", self_condition=True, time_conditioning=True, **sizes
    )
    table = EmbeddingRepresentationConfig(
        sizes["vocab_size"], sizes["embedding_dim"], row_norm=row_norm
    )
    return EmbeddingDiffusionModel(
        EmbeddingDiffusionConfig(network=network, representation=table)
    )


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def test_the_preset_fixes_the_method() -> None:
    method = flung_method(vocab_size=151936, embedding_dim=768, row_norm=1.2)
    assert to_config(method.process) == {
        "type": "gaussian",
        "schedule": {"type": "linear_gaussian", "noise_scale": 1.0},
    }
    assert to_config(method.parameterization) == {"type": "softmax"}
    mean = _logit(decodability_boundary(1.2, 151936, 768))
    assert mean == pytest.approx(-1.4196, abs=1e-4)
    assert to_config(method.objective) == {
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
    assert to_config(flung_sampler()) == {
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
        network = _embedding_network(vocab_size=151936, embedding_dim=768, row_norm=1.2)
    # The other sizes are the DDiT's defaults.
    config = network.config.network
    assert isinstance(config, DDiTConfig)
    assert (config.vocab_size, config.embedding_dim, config.output) == (
        151936,
        768,
        "logits",
    )
    assert config.self_condition is True and config.time_conditioning is True
    assert (config.hidden_size, config.num_layers, config.num_heads) == (768, 12, 12)
    assert (config.cond_dim, config.dropout) == (128, 0.1)
    table = network.config.representation
    assert isinstance(table, EmbeddingRepresentationConfig)
    assert (table.vocab_size, table.embedding_dim) == (151936, 768)
    assert table.row_norm == 1.2
    method = flung_method(vocab_size=151936, embedding_dim=768, row_norm=1.2)
    model = method.bind(network)
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
    assert representation.embedding.weight.shape == (151936, 768)
    assert isinstance(network.network, DDiTModel)
    assert network.network.reads_time
    assert "self_condition" in network.capabilities


def _objective(method: DiffusionMethod) -> dict[str, Any]:
    return to_config(method.objective)


def test_the_preset_takes_its_keywords() -> None:
    sizes: dict[str, Any] = {**SIZES, "row_norm": 2.0}
    given_mean = flung_method(**sizes, time_mean=0.25)
    assert _objective(given_mean) == to_config(
        GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(0.25))
    )
    # The default mean follows c, V and D.
    mean = _logit(decodability_boundary(2.0, VOCAB, DIM))
    assert _objective(flung_method(**sizes)) == to_config(
        GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(mean))
    )
    # A given objective is used as it is; time_mean does not configure it.
    given = GaussianCrossEntropyObjective(0.0, UniformTimeSampler())
    assert _objective(flung_method(**SIZES, objective=given, time_mean=0.25)) == (
        to_config(given)
    )


def test_the_preset_refuses_what_it_does_not_take() -> None:
    # 2 ln(17) >= 4: no boundary, so the default mean is undefined.
    with pytest.raises(ValueError, match="embedding_dim"):
        flung_method(vocab_size=VOCAB, embedding_dim=4, row_norm=1.2)
    # It is defined once the mean is given.
    flung_method(vocab_size=VOCAB, embedding_dim=4, row_norm=1.2, time_mean=0.0)


def _model(seed: int = 0) -> BoundMethod:
    torch.manual_seed(seed)
    return flung_method(**SIZES).bind(_network())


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


def test_a_tiny_model_generates_with_the_presets_sampler() -> None:
    model = _model().eval()
    out = flung_sampler().sample_bound(
        model, batch_size=2, seq_len=4, generator=torch.Generator().manual_seed(3)
    )
    assert out.tokens.shape == (2, 4)
    assert bool(((out.tokens >= 0) & (out.tokens < VOCAB)).all())
    assert out.nfe == 128


def test_generation_repeats_with_the_same_generator() -> None:
    model = _model().eval()
    short = FLUNGSampler(LinearTimeGrid(4, t_end=0.01))
    first, second = (
        short.sample_bound(
            model,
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
    network = cast(EmbeddingDiffusionModel, model.network)
    network.save_pretrained(tmp_path)
    loaded = EmbeddingDiffusionModel.from_pretrained(tmp_path)
    again = flung_method(**SIZES).bind(loaded)
    saved, read_back = network.config.to_dict(), loaded.config.to_dict()
    saved.pop("_name_or_path")
    read_back.pop("_name_or_path")
    assert read_back == saved
    # The sampler is not in the model's files; its own configuration, written
    # as JSON, gives the same one back.
    stored = json.loads(json.dumps(to_config(flung_sampler())))
    sampler = Sampler.from_config(stored)
    assert isinstance(sampler, FLUNGSampler)
    assert to_config(sampler) == to_config(flung_sampler())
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
