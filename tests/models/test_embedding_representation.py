"""The embedding representation with a fixed row norm.

``row_norm`` sets the norm ``c`` of every embedding (FLUNG's eq. 9 with a free
constant in place of ``sqrt(D)``). The rows are normalised when read, so every
row whose learned norm exceeds the normalisation's epsilon (every row of the
``N(0, 1)`` initialisation, and of the steps here) has the norm: after an
optimiser step, after saving and loading, and in the table that decoding
reads.
"""

import json
import math

import pytest
import torch

from dlmkit.methods import DiffusionMethod
from dlmkit.models import (
    EmbeddingDiffusionConfig,
    EmbeddingDiffusionModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    TransformerConfig,
)
from dlmkit.objectives import GaussianX0Objective
from dlmkit.parameterizations import X0Parameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.schedules import LinearGaussianSchedule

VOCAB, DIM = 40, 8


def _representation(row_norm: float | None = None) -> EmbeddingRepresentation:
    config = EmbeddingRepresentationConfig(
        vocab_size=VOCAB, embedding_dim=DIM, row_norm=row_norm
    )
    # The initialisation draws from the global generator.
    torch.manual_seed(0)
    return EmbeddingRepresentation(config)


def _row_norms(representation: EmbeddingRepresentation) -> torch.Tensor:
    ids = torch.arange(VOCAB)[None]
    with torch.no_grad():
        return representation.encode(ids)[0].norm(dim=-1)


@pytest.mark.parametrize("row_norm", [1.2, 0.5, 30.0])
def test_every_embedding_has_the_row_norm(row_norm: float) -> None:
    representation = _representation(row_norm=row_norm)
    norms = _row_norms(representation)
    assert torch.allclose(norms, torch.full((VOCAB,), row_norm), rtol=1e-6)
    with torch.no_grad():
        table = representation._table(torch.device("cpu"))
    assert torch.allclose(table.norm(dim=-1), norms, rtol=1e-6)


def test_without_a_row_norm_the_norm_is_sqrt_d() -> None:
    norms = _row_norms(_representation())
    assert torch.allclose(norms, torch.full((VOCAB,), math.sqrt(DIM)), rtol=1e-6)


def test_the_row_norm_scales_the_normalised_rows() -> None:
    # The same learned table read at two norms differs by the ratio alone.
    standard = _representation()
    scaled = _representation(row_norm=1.2)
    scaled.load_state_dict(standard.state_dict())
    ids = torch.tensor([[0, 5, 39]])
    with torch.no_grad():
        expected = standard.encode(ids) * (1.2 / math.sqrt(DIM))
        actual = scaled.encode(ids)
    # Both sides are a unit row times a norm, rounded in float32 a few times
    # (the normalisation, the product with the norm, the ratio). An absolute
    # bound of a few units of rounding of the row's norm 1.2: a relative one
    # would fail on components close to zero.
    bound = 8 * torch.finfo(torch.float32).eps * 1.2
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=bound)


def test_the_norm_holds_after_an_optimiser_step() -> None:
    representation = _representation(row_norm=1.2)
    before = representation.embedding.weight.detach().clone()
    optimiser = torch.optim.SGD(representation.parameters(), lr=10.0)
    target = torch.randn(1, 6, DIM, generator=torch.Generator().manual_seed(0))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    loss = (representation.encode(ids) - target).square().sum()
    loss.backward()
    optimiser.step()
    assert not torch.equal(representation.embedding.weight, before)
    assert torch.allclose(
        _row_norms(representation), torch.full((VOCAB,), 1.2), rtol=1e-6
    )


def test_the_row_norm_survives_saving_and_loading(tmp_path) -> None:
    representation = _representation(row_norm=1.2)
    with torch.no_grad():
        representation.embedding.weight.mul_(7.0)
    representation.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["row_norm"] == 1.2
    loaded = EmbeddingRepresentation.from_pretrained(tmp_path)
    assert loaded.config.row_norm == 1.2
    assert torch.equal(loaded.embedding.weight, representation.embedding.weight)
    assert torch.allclose(_row_norms(loaded), torch.full((VOCAB,), 1.2), rtol=1e-6)


def test_a_configuration_saved_without_the_field_reads_sqrt_d(tmp_path) -> None:
    representation = _representation()
    representation.save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    saved = json.loads(path.read_text())
    del saved["row_norm"]
    path.write_text(json.dumps(saved))
    loaded = EmbeddingRepresentation.from_pretrained(tmp_path)
    assert loaded.config.row_norm is None
    assert torch.allclose(
        _row_norms(loaded), torch.full((VOCAB,), math.sqrt(DIM)), rtol=1e-6
    )


def test_decoding_is_the_nearest_vertex_by_inner_product() -> None:
    # With rows of one norm, the nearest embedding is the one with the largest
    # inner product (FLUNG's nearest-vertex decoding, Appendix B).
    representation = _representation(row_norm=1.2)
    x = torch.randn(3, 9, DIM, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        table = representation._table(torch.device("cpu"))
        assert torch.equal(representation.decode(x), (x @ table.T).argmax(dim=-1))


def test_a_model_saves_and_reads_back_the_row_norm(tmp_path) -> None:
    config = EmbeddingDiffusionConfig(
        network=TransformerConfig(
            embedding_dim=DIM,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
        ),
        representation=EmbeddingRepresentationConfig(
            vocab_size=VOCAB, embedding_dim=DIM, row_norm=1.2
        ),
    )
    method = DiffusionMethod(
        process=GaussianDiffusion(LinearGaussianSchedule()),
        parameterization=X0Parameterization(),
        objective=GaussianX0Objective(),
    )
    network = EmbeddingDiffusionModel(config)
    model = method.bind(network)
    batch = torch.randint(0, VOCAB, (2, 5), generator=torch.Generator().manual_seed(0))
    loss = model(input_ids=batch, generator=torch.Generator().manual_seed(1)).loss
    network.save_pretrained(tmp_path)
    loaded = EmbeddingDiffusionModel.from_pretrained(tmp_path)
    assert loaded.config.representation is not None
    assert loaded.config.representation.row_norm == 1.2
    again = method.bind(loaded)(
        input_ids=batch, generator=torch.Generator().manual_seed(1)
    ).loss
    assert torch.equal(loss, again)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"row_norm": 0.0}, ValueError),
        ({"row_norm": -1.2}, ValueError),
        ({"row_norm": math.inf}, ValueError),
        ({"row_norm": math.nan}, ValueError),
        ({"row_norm": True}, TypeError),
        ({"row_norm": "1.2"}, TypeError),
        # Without normalisation there is no norm to set.
        ({"row_norm": 1.2, "normalize": False}, ValueError),
    ],
)
def test_the_configuration_refuses_an_invalid_row_norm(
    options: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        EmbeddingRepresentationConfig(vocab_size=VOCAB, embedding_dim=DIM, **options)  # ty: ignore[invalid-argument-type] - the test passes invalid values on purpose


def test_an_integer_row_norm_is_read_as_a_float() -> None:
    config = EmbeddingRepresentationConfig(
        vocab_size=VOCAB, embedding_dim=DIM, row_norm=2
    )
    assert config.row_norm == 2.0
    assert isinstance(config.row_norm, float)
