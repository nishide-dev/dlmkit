"""MAUVE through mauve-text, on features that DLMKit passes to it.

The features are small random matrices (and, once, the tiny scorer's text
features), so that each call takes a fraction of a second on the CPU. faiss
prints a line to standard error when it has fewer than 39 points per
cluster, which the package's default number of clusters (a tenth of the
points) always gives; it is not a Python warning.
"""

import importlib.metadata
import statistics

import mauve
import pytest
import torch

from dlmkit.evaluation import (
    MauveScore,
    MauveSeeds,
    mauve_over_seeds,
    mauve_score,
    text_features,
)
from tests.evaluation.test_tasks import _tiny_scorer

POINTS = 100
WIDTH = 16


def _features(seed: int, shift: float = 0.0, points: int = POINTS) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(points, WIDTH, generator=generator) + shift


def test_equals_a_direct_call_with_the_packages_defaults() -> None:
    reference, samples = _features(0), _features(1, shift=0.3)

    result = mauve_score(reference, samples)

    direct = mauve.compute_mauve(
        p_features=reference.numpy(), q_features=samples.numpy()
    )
    assert isinstance(result, MauveScore)
    assert result.mauve == direct.mauve
    assert result.mauve_star == direct.mauve_star
    assert result.num_buckets == direct.num_buckets == POINTS // 10
    assert 0.0 < result.mauve < 1.0


def test_equals_a_direct_call_with_every_parameter_given() -> None:
    reference, samples = _features(2), _features(3, shift=0.3, points=80)
    parameters = {
        "seed": 7,
        "num_buckets": 5,
        "pca_max_data": 120,
        "kmeans_explained_var": 0.8,
        "kmeans_num_redo": 2,
        "kmeans_max_iter": 50,
        "divergence_curve_discretization_size": 11,
        "mauve_scaling_factor": 2.0,
    }

    result = mauve_score(reference, samples, **parameters)

    direct = mauve.compute_mauve(
        p_features=reference.numpy(), q_features=samples.numpy(), **parameters
    )
    assert result.mauve == direct.mauve
    assert result.mauve_star == direct.mauve_star
    assert dict(result.parameters) == {**parameters, "verbose": False}
    assert (result.reference_points, result.sample_points) == (100, 80)


def test_the_default_parameters_are_recorded() -> None:
    result = mauve_score(_features(0), _features(1))

    assert dict(result.parameters) == {
        "seed": 25,
        "num_buckets": "auto",
        "pca_max_data": -1,
        "kmeans_explained_var": 0.9,
        "kmeans_num_redo": 5,
        "kmeans_max_iter": 500,
        "divergence_curve_discretization_size": 25,
        "mauve_scaling_factor": 5.0,
        "verbose": False,
    }


@pytest.mark.parametrize(
    ("points", "buckets"),
    # mauve-text 0.4.0 resolves "auto" to max(2, round(min(N, M) / 10)) with
    # Python's round, which rounds halves to even: 45 points give 4, 35 give 4.
    [((45, 60), 4), ((60, 45), 4), ((35, 40), 4), ((25, 30), 2), ((14, 14), 2)],
)
def test_auto_buckets(points: tuple[int, int], buckets: int) -> None:
    reference = _features(0, points=points[0])
    samples = _features(1, points=points[1])

    result = mauve_score(reference, samples)

    assert result.num_buckets == buckets
    direct = mauve.compute_mauve(
        p_features=reference.numpy(), q_features=samples.numpy()
    )
    assert direct.num_buckets == buckets


def test_one_point_per_set_gives_the_disjoint_value() -> None:
    # Two distinct points in two clusters: each set's histogram sits in its
    # own cluster, so the value is the floor of separated sets. (Two equal
    # points would not be separated; this pins the tested case only.)
    result = mauve_score(_features(0, points=1), _features(1, points=1))

    assert result.num_buckets == 2
    assert 0.0035 < result.mauve < 0.0045


def test_more_clusters_than_points_is_the_packages_error() -> None:
    with pytest.raises(RuntimeError):
        mauve_score(_features(0, points=3), _features(1, points=3), num_buckets=10)


def test_features_that_require_grad_are_accepted() -> None:
    reference = _features(0).requires_grad_()
    samples = _features(1, shift=0.3)

    result = mauve_score(reference, samples)

    assert result.mauve == mauve_score(reference.detach(), samples).mauve


def test_the_versions_are_recorded() -> None:
    result = mauve_score(_features(0), _features(1))

    assert dict(result.versions) == {
        name: importlib.metadata.version(name)
        for name in ("mauve-text", "faiss-cpu", "scikit-learn", "numpy")
    }


def test_a_fixed_seed_repeats_and_another_seed_moves_the_value() -> None:
    reference, samples = _features(0), _features(1, shift=0.3)

    first = mauve_score(reference, samples, seed=3)
    second = mauve_score(reference, samples, seed=3)
    others = {mauve_score(reference, samples, seed=s).mauve for s in range(4, 8)}

    assert first == second
    assert others - {first.mauve}


def test_identical_sets_give_one() -> None:
    features = _features(0)

    result = mauve_score(features, features.clone())

    assert result.mauve == pytest.approx(1.0, abs=1e-12)
    assert result.mauve_star == pytest.approx(1.0, abs=1e-12)


def test_separated_sets_give_a_value_near_the_floor() -> None:
    # Disjoint histograms give the area under ((1 - l) ** 5, l ** 5) on the
    # package's grid of 25 mixture weights, about 0.004.
    result = mauve_score(_features(0), _features(1, shift=20.0))

    assert 0.0035 < result.mauve < 0.0045


def test_the_feature_dtype_is_passed_unchanged() -> None:
    reference, samples = _features(0).double(), _features(1, shift=0.3).double()

    result = mauve_score(reference, samples)

    direct = mauve.compute_mauve(
        p_features=reference.numpy(), q_features=samples.numpy()
    )
    assert result.mauve == direct.mauve


def test_over_seeds_summarises_one_score_per_seed() -> None:
    reference, samples = _features(0), _features(1, shift=0.3)
    seeds = [0, 1, 2]

    result = mauve_over_seeds(reference, samples, seeds=seeds, kmeans_num_redo=2)

    assert isinstance(result, MauveSeeds)
    assert result.seeds == (0, 1, 2)
    single = [mauve_score(reference, samples, seed=s, kmeans_num_redo=2) for s in seeds]
    assert [s.mauve for s in result.scores] == [s.mauve for s in single]
    assert [s.parameters["seed"] for s in result.scores] == seeds
    values = [s.mauve for s in single]
    stars = [s.mauve_star for s in single]
    assert result.mean == statistics.fmean(values)
    assert result.std == statistics.stdev(values)
    assert result.mauve_star_mean == statistics.fmean(stars)
    assert result.mauve_star_std == statistics.stdev(stars)


def test_identical_sets_can_fall_below_one_without_smoothing() -> None:
    # Four tight clusters holding 1/4, 3/8, 1/8 and 1/4 of each set: the two
    # histograms are equal, but rounding puts some points of the divergence
    # curve just above 1 and others just below, and the area of the sorted
    # points can come out well below 1 (0.75 with mauve-text 0.4.0 on this
    # machine). The smoothed value is 1 here.
    centres = 10.0 * torch.eye(4, 8)
    features = centres.repeat_interleave(torch.tensor([10, 15, 5, 10]), dim=0)
    generator = torch.Generator().manual_seed(0)
    features = features + 0.01 * torch.randn(features.shape, generator=generator)

    result = mauve_score(features, features.clone(), num_buckets=4)

    direct = mauve.compute_mauve(
        p_features=features.numpy(), q_features=features.numpy(), num_buckets=4
    )
    assert result.mauve == direct.mauve
    assert result.mauve < 0.99
    assert result.mauve_star == pytest.approx(1.0, abs=1e-12)


class _WithoutCacheArgument(torch.nn.Module):
    """The base model, called without ``past_key_values``: mauve-text passes
    ``past_key_values=None``, which transformers deprecates for GPT-2 with a
    warning; leaving out a ``None`` cache changes nothing in the result."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, past_key_values: object = None, **inputs: object) -> object:
        assert past_key_values is None
        return self.model(**inputs)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_text_features_select_what_the_packages_featuriser_selects(
    batch_size: int,
) -> None:
    # mauve-text's own featuriser (an internal function of the package, the
    # one its text path calls after loading a model by name) run on the tiny
    # scorer's base model and the scorer's ids: the same hidden state at the
    # same position. This does not cover the package's tokenisation, its
    # removal of empty strings or its loading of GPT-2 Large. The function
    # is internal to the package, so a new release of it may need this test
    # updated.
    from mauve.utils import featurize_tokens_from_model

    scorer = _tiny_scorer()
    texts = ["abc", "hello world", "a", "xyzxyzxyz", "ab" + "<|endoftext|>" + "c"]
    tokens = [
        torch.tensor([scorer.tokenizer.encode(t, add_special_tokens=False).ids])
        for t in texts
    ]
    with torch.no_grad():
        package = featurize_tokens_from_model(
            _WithoutCacheArgument(scorer.model.transformer), tokens, batch_size
        )

    ours = text_features(scorer, texts, max_length=16, batch_size=batch_size)

    assert torch.equal(ours.features, package)


def test_text_features_of_the_tiny_scorer() -> None:
    scorer = _tiny_scorer()
    reference_texts = [f"ab{chr(97 + i % 8)}{chr(97 + i // 8)}" for i in range(40)]
    sample_texts = [f"hg{chr(97 + i % 5)}{chr(98 + i // 5)}" for i in range(40)]
    reference = text_features(scorer, reference_texts, max_length=16, batch_size=8)
    samples = text_features(scorer, sample_texts, max_length=16, batch_size=8)

    result = mauve_score(reference.features, samples.features, num_buckets=4)

    direct = mauve.compute_mauve(
        p_features=reference.features.numpy(),
        q_features=samples.features.numpy(),
        num_buckets=4,
    )
    assert result.mauve == direct.mauve
    assert (result.reference_points, result.sample_points) == (40, 40)
