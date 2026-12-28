"""``flung_method`` with the training objective of ``flung_objective``, and
``FLUNGSampler``: their values, the keywords the two functions take and refuse,
assembly at full size on the meta device, a
short training run, generation, and saving and reading back, at a tiny size on the
CPU, with ``EmbeddingDiffusionModel``."""

import itertools
import json
import math
import warnings
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.gaussian import decodability_boundary
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    flung_method,
    flung_objective,
)
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    FlungConfig,
    FlungModel,
)
from dlmkit.models.embedding.configuration_embedding_diffusion import (
    EmbeddingDiffusionConfig,
)
from dlmkit.models.embedding.modeling_embedding_diffusion import EmbeddingDiffusionModel
from dlmkit.objectives import GaussianCrossEntropyObjective
from dlmkit.registry import to_config
from dlmkit.samplers import FLUNGBlockSampler, FLUNGSampler, Sampler
from dlmkit.schedules import (
    LinearTimeGrid,
    LogitNormalMixtureTimeSampler,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState
from tests.methods.test_flung_method import REFUSAL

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


def _method(**table: Any) -> DiffusionMethod:
    return flung_method(objective=flung_objective(**table))


def _sampler() -> FLUNGSampler:
    """The sampler of the whole sequence with the settings that the documentation
    shows for this method."""
    return FLUNGSampler(LinearTimeGrid(128, t_end=0.01))


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def test_the_preset_fixes_the_method() -> None:
    method = _method(vocab_size=151936, embedding_dim=768, row_norm=1.2)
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
    assert to_config(_sampler()) == {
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
    method = _method(vocab_size=151936, embedding_dim=768, row_norm=1.2)
    model = method.bind(network)
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
    assert representation.embedding.weight.shape == (151936, 768)
    assert isinstance(network.network, DDiTModel)
    assert network.network.reads_time
    assert "self_condition" in network.capabilities


def test_the_objective_takes_the_mean_or_the_tables_values() -> None:
    given_mean = flung_objective(time_mean=0.25)
    assert to_config(given_mean) == to_config(
        GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(0.25))
    )
    # The default mean follows c, V and D.
    mean = _logit(decodability_boundary(2.0, VOCAB, DIM))
    sizes: dict[str, Any] = {**SIZES, "row_norm": 2.0}
    assert to_config(flung_objective(**sizes)) == to_config(
        GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(mean))
    )
    # 2 ln(17) >= 4: no boundary, so the default mean is undefined.
    with pytest.raises(ValueError, match="embedding_dim"):
        flung_objective(vocab_size=VOCAB, embedding_dim=4, row_norm=1.2)


@pytest.mark.parametrize(
    "given",
    [names for count in range(3) for names in itertools.combinations(SIZES, count)],
    ids=lambda names: "-".join(names) or "nothing",
)
def test_the_objective_names_the_values_it_lacks(given: tuple[str, ...]) -> None:
    missing = ", ".join(name for name in SIZES if name not in given)
    with pytest.raises(ValueError) as refused:
        flung_objective(**{name: SIZES[name] for name in given})
    assert str(refused.value) == (
        "flung_objective needs time_mean, or all of vocab_size, embedding_dim and "
        f"row_norm to compute it; missing: {missing}"
    )


@pytest.mark.parametrize(
    "given",
    [names for count in range(1, 4) for names in itertools.combinations(SIZES, count)],
    ids="-".join,
)
def test_the_objective_refuses_values_that_a_mean_leaves_unused(
    given: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError) as refused:
        flung_objective(time_mean=0.0, **{name: SIZES[name] for name in given})
    assert str(refused.value) == (
        "flung_objective uses time_mean as it is, so it does not take the table's "
        f"values with it; given: {', '.join(given)}"
    )


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (0.0, ValueError, "row_norm must be positive and finite, got 0.0"),
        (-1.0, ValueError, "row_norm must be positive and finite, got -1.0"),
        (math.inf, ValueError, "row_norm must be positive and finite, got inf"),
        (math.nan, ValueError, "row_norm must be positive and finite, got nan"),
        ("1.2", TypeError, "row_norm must be a real number, got '1.2'"),
        (True, TypeError, "row_norm must be a real number, got True"),
    ],
)
def test_a_refused_row_norm_is_named_as_the_argument(
    value: Any, error: type[Exception], message: str
) -> None:
    with pytest.raises(error) as refused:
        flung_objective(vocab_size=VOCAB, embedding_dim=DIM, row_norm=value)
    assert type(refused.value) is error
    assert str(refused.value) == message


def test_the_method_takes_an_objective_alone() -> None:
    # A given objective is used as it is.
    given = GaussianCrossEntropyObjective(0.0, UniformTimeSampler())
    assert flung_method(objective=given).objective is given
    # The table's values are the objective's arguments.
    method: Any = flung_method
    for name, value in {**SIZES, "time_mean": 0.0}.items():
        with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
            method(**{name: value})
    with pytest.raises(TypeError, match="positional argument"):
        method(given)


def test_without_an_objective_the_loss_is_refused_for_a_network_that_can_train() -> (
    None
):
    """The method without an objective cannot train the network; the method with
    the training objective can."""
    network = _network()
    batch = {"input_ids": torch.zeros(1, 3, dtype=torch.long)}
    with pytest.raises(ValueError) as refused:
        flung_method().loss(network, batch)
    assert str(refused.value) == REFUSAL
    generator = torch.Generator().manual_seed(0)
    loss = _method(**SIZES).loss(network, batch, generator=generator).loss
    assert loss is not None and bool(loss.isfinite())


def test_the_models_and_the_samplers_are_not_mixed_up() -> None:
    """``FlungModel`` generates block by block and ``EmbeddingDiffusionModel`` a
    whole sequence at once; the other pairing is refused."""
    published = FlungModel(FlungConfig(vocab_size=16, d_model=16, depth=1, n_heads=2))
    with pytest.raises(IncompatibleComponentsError, match="GaussianCrossEntropy"):
        _method(**SIZES).bind(published)
    with pytest.raises(IncompatibleComponentsError, match="FLUNGSampler"):
        _sampler().sample(published, method=flung_method(), batch_size=1, seq_len=2)
    with pytest.raises(IncompatibleComponentsError, match="FLUNGBlockSampler"):
        FLUNGBlockSampler(max_new_tokens=2, eos_token_id=0, pad_token_id=0).sample(
            _network(), method=flung_method(), batch_size=1, seq_len=2
        )


def _model(seed: int = 0) -> BoundMethod:
    torch.manual_seed(seed)
    return _method(**SIZES).bind(_network())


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


def test_a_tiny_model_generates_a_whole_sequence_at_once() -> None:
    model = _model().eval()
    out = _sampler().sample_bound(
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
    again = _method(**SIZES).bind(loaded)
    saved, read_back = network.config.to_dict(), loaded.config.to_dict()
    saved.pop("_name_or_path")
    read_back.pop("_name_or_path")
    assert read_back == saved
    # The sampler is not in the model's files; its own configuration, written
    # as JSON, gives the same one back.
    stored = json.loads(json.dumps(to_config(_sampler())))
    sampler = Sampler.from_config(stored)
    assert isinstance(sampler, FLUNGSampler)
    assert to_config(sampler) == to_config(_sampler())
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
