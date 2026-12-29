"""The arguments of MAUVE, checked before mauve-text is imported, and the
error when the extra ``mauve`` is missing; none of these needs the extra."""

import math
import sys

import pytest
import torch

from dlmkit.evaluation import mauve_over_seeds, mauve_score


def _features(points: int = 20, width: int = 4) -> torch.Tensor:
    return torch.randn(points, width, generator=torch.Generator().manual_seed(0))


@pytest.fixture
def without_mauve(monkeypatch: pytest.MonkeyPatch) -> None:
    # None in sys.modules makes the import fail as if mauve-text were not
    # installed, whether it is or not.
    monkeypatch.setitem(sys.modules, "mauve", None)


@pytest.mark.usefixtures("without_mauve")
def test_a_missing_extra_names_it() -> None:
    with pytest.raises(ImportError, match=r"pip install 'dlmkit-torch\[mauve\]'"):
        mauve_score(_features(), _features())


@pytest.mark.usefixtures("without_mauve")
def test_a_missing_extra_names_it_over_seeds() -> None:
    with pytest.raises(ImportError, match=r"pip install 'dlmkit-torch\[mauve\]'"):
        mauve_over_seeds(_features(), _features(), seeds=[0, 1])


BAD_FEATURES = [
    (torch.zeros(5), _features(), "2-D"),
    (_features(), _features(width=5), "width"),
    (_features(points=0), _features(), "no point"),
    (_features(), torch.zeros(5, 4, dtype=torch.int64), "float32 or float64"),
    (_features().bfloat16(), _features(), "float32 or float64"),
    (
        _features().index_put_(
            (torch.tensor(1), torch.tensor(2)), torch.tensor(math.nan)
        ),
        _features(),
        "finite",
    ),
]


@pytest.mark.usefixtures("without_mauve")
@pytest.mark.parametrize(("reference", "samples", "message"), BAD_FEATURES)
def test_features_are_checked_first(
    reference: torch.Tensor, samples: torch.Tensor, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        mauve_score(reference, samples)


@pytest.mark.usefixtures("without_mauve")
@pytest.mark.parametrize("seed", [True, 1.0, "1"])
def test_the_seed_is_an_integer(seed: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        mauve_score(_features(), _features(), seed=seed)  # ty: ignore[invalid-argument-type]  # wrong types on purpose


@pytest.mark.usefixtures("without_mauve")
@pytest.mark.parametrize("seeds", [[], [0], [1, 1], [0, True], 3])
def test_over_seeds_needs_two_distinct_integer_seeds(seeds: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        mauve_over_seeds(_features(), _features(), seeds=seeds)  # ty: ignore[invalid-argument-type]  # wrong values on purpose
