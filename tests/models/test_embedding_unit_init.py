"""The embedding representation started from rows of norm 1.

``unit_norm_init`` divides each ``N(0, 1)`` row of the initial table by its
norm, so the stored rows start uniformly on the unit sphere. With
``normalize`` the embeddings in use do not change; weights read back are kept
as saved.
"""

import json
from pathlib import Path

import pytest
import torch

from dlmkit.models import (
    DDiTConfig,
    EmbeddingDiffusionConfig,
    EmbeddingDiffusionModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
)

VOCAB, DIM = 40, 8
# A norm, or a ratio of a row to its norm, computed in float32 over DIM
# terms: a few units of float32's epsilon per term.
TOL = 4 * DIM * torch.finfo(torch.float32).eps


def _representation(unit_norm_init: bool, **options: object) -> EmbeddingRepresentation:
    config = EmbeddingRepresentationConfig(
        vocab_size=VOCAB,
        embedding_dim=DIM,
        unit_norm_init=unit_norm_init,
        **options,  # ty: ignore[invalid-argument-type] - the tests pass valid options
    )
    # The initialisation draws from the global generator.
    torch.manual_seed(0)
    return EmbeddingRepresentation(config)


def _ones() -> torch.Tensor:
    return torch.ones(VOCAB)


def test_the_stored_rows_start_at_norm_one() -> None:
    weight = _representation(True).embedding.weight.detach()
    assert torch.allclose(weight.norm(dim=-1), _ones(), rtol=0, atol=TOL)


def test_by_default_the_rows_start_as_drawn() -> None:
    weight = _representation(False).embedding.weight.detach()
    # N(0, 1) rows in 8 dimensions: norms spread around sqrt(8), none near 1
    # for this seed.
    assert (weight.norm(dim=-1) - 1).abs().min() > 0.1


def test_the_option_keeps_the_drawn_directions() -> None:
    drawn = _representation(False).embedding.weight.detach()
    unit = _representation(True).embedding.weight.detach()
    expected = drawn / drawn.norm(dim=-1, keepdim=True)
    assert torch.allclose(unit, expected, rtol=0, atol=TOL)


@pytest.mark.parametrize("row_norm", [None, 1.2])
def test_with_normalize_the_embeddings_in_use_do_not_change(
    row_norm: float | None,
) -> None:
    ids = torch.arange(VOCAB)[None]
    drawn_representation = _representation(False, row_norm=row_norm)
    unit_representation = _representation(True, row_norm=row_norm)
    # The stored tables differ: rows of norm about sqrt(D) against norm 1.
    drawn_norms = drawn_representation.embedding.weight.detach().norm(dim=-1)
    unit_norms = unit_representation.embedding.weight.detach().norm(dim=-1)
    assert torch.allclose(unit_norms, _ones(), rtol=0, atol=TOL)
    assert (drawn_norms - 1).abs().min() > 0.1
    with torch.no_grad():
        drawn = drawn_representation.encode(ids)
        unit = unit_representation.encode(ids)
    scale = drawn.norm(dim=-1).max().item()
    assert torch.allclose(unit, drawn, rtol=0, atol=TOL * scale)


def test_without_normalize_the_embeddings_start_at_norm_one() -> None:
    representation = _representation(True, normalize=False)
    with torch.no_grad():
        norms = representation.encode(torch.arange(VOCAB)[None])[0].norm(dim=-1)
    assert torch.allclose(norms, _ones(), rtol=0, atol=TOL)


def test_a_model_that_holds_the_table_starts_it_the_same() -> None:
    torch.manual_seed(0)
    model = EmbeddingDiffusionModel(
        EmbeddingDiffusionConfig(
            network=DDiTConfig(
                embedding_dim=DIM,
                hidden_size=16,
                num_layers=1,
                num_heads=2,
                cond_dim=8,
                time_conditioning=True,
            ),
            representation=EmbeddingRepresentationConfig(
                vocab_size=17, embedding_dim=DIM, unit_norm_init=True
            ),
        )
    )
    representation = model.token_representation
    assert isinstance(representation, EmbeddingRepresentation)
    assert representation.config.unit_norm_init is True
    norms = representation.embedding.weight.detach().norm(dim=-1)
    assert torch.allclose(norms, torch.ones(17), rtol=0, atol=TOL)
    default = EmbeddingRepresentationConfig(vocab_size=17, embedding_dim=DIM)
    assert default.unit_norm_init is False


def test_weights_read_back_are_kept_as_saved(tmp_path: Path) -> None:
    representation = _representation(True)
    with torch.no_grad():
        representation.embedding.weight.mul_(3.0)
    saved = representation.embedding.weight.detach().clone()
    representation.save_pretrained(tmp_path)
    again = EmbeddingRepresentation.from_pretrained(tmp_path)
    assert again.config.unit_norm_init is True
    assert torch.equal(again.embedding.weight, saved)


def test_a_configuration_saved_without_the_field_reads_false(
    tmp_path: Path,
) -> None:
    EmbeddingRepresentationConfig(vocab_size=VOCAB, embedding_dim=DIM).save_pretrained(
        tmp_path
    )
    path = tmp_path / "config.json"
    data = json.loads(path.read_text())
    del data["unit_norm_init"]
    path.write_text(json.dumps(data))
    assert EmbeddingRepresentationConfig.from_pretrained(tmp_path).unit_norm_init is (
        False
    )


def test_the_configuration_refuses_a_non_bool() -> None:
    with pytest.raises(TypeError, match="unit_norm_init must be a bool"):
        EmbeddingRepresentationConfig(
            vocab_size=VOCAB,
            embedding_dim=DIM,
            unit_norm_init=1,  # ty: ignore[invalid-argument-type] - the wrong type on purpose
        )
