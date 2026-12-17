"""MAUVE between reference features and sample features, computed by
mauve-text (the extra ``mauve``).

DLMKit checks the features and the arguments, calls
``mauve.compute_mauve(p_features=..., q_features=...)`` with every parameter
given explicitly, and records what was passed and the versions of the
libraries that computed it. It never lets mauve-text compute features
itself: the features come from the caller, for example from
:func:`dlmkit.evaluation.text_features` with the pinned scorer.
"""

import importlib.metadata
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from dlmkit._optional import import_optional

VERSIONED = ("mauve-text", "faiss-cpu", "scikit-learn", "numpy")
"""The distributions whose versions a result records: mauve-text and the
libraries that its computation from features runs on (faiss for the
k-means, scikit-learn for the PCA and the area, numpy)."""


@dataclass(frozen=True)
class MauveScore:
    """What :func:`mauve_score` returns.

    Attributes:
        mauve: mauve-text's ``mauve``: the area under the divergence curve of
            the two cluster histograms.
        mauve_star: mauve-text's ``mauve_star``: the same from histograms
            smoothed by adding 1/2 to every count (Krichevsky-Trofimov).
        num_buckets: The number of k-means clusters used (``"auto"``
            resolved).
        reference_points: The number of reference features (mauve-text's P).
        sample_points: The number of sample features (mauve-text's Q).
        parameters: Every argument passed to ``mauve.compute_mauve`` besides
            the features, by its name there (``verbose`` included, always
            false).
        versions: The installed versions of mauve-text, faiss-cpu,
            scikit-learn and numpy, by distribution name.
    """

    mauve: float
    mauve_star: float
    num_buckets: int
    reference_points: int
    sample_points: int
    parameters: Mapping[str, bool | int | float | str]
    versions: Mapping[str, str]


@dataclass(frozen=True)
class MauveSeeds:
    """What :func:`mauve_over_seeds` returns.

    Attributes:
        seeds: The seeds, in the order given.
        scores: One :class:`MauveScore` per seed, in the same order.
        mean: The mean of ``mauve`` over the seeds.
        std: The sample standard deviation of ``mauve`` over the seeds
            (divided by the number of seeds minus one).
        mauve_star_mean: The mean of ``mauve_star``.
        mauve_star_std: The sample standard deviation of ``mauve_star``.
    """

    seeds: tuple[int, ...]
    scores: tuple[MauveScore, ...]
    mean: float
    std: float
    mauve_star_mean: float
    mauve_star_std: float


def _check_features(name: str, features: Tensor) -> None:
    if not isinstance(features, Tensor):
        raise TypeError(f"{name} must be a tensor, got {type(features).__name__}")
    if features.dim() != 2:
        raise ValueError(
            f"{name} must be 2-D [points, width], got shape {tuple(features.shape)}"
        )
    if features.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"{name} must be float32 or float64, got {features.dtype}")
    if features.shape[0] == 0:
        raise ValueError(f"{name} has no point")
    if not bool(torch.isfinite(features).all()):
        raise ValueError(f"{name} has a value that is not finite")


def _check_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"the seed must be an integer, got {seed!r}")


def _check(reference: Tensor, samples: Tensor) -> None:
    _check_features("reference", reference)
    _check_features("samples", samples)
    if reference.shape[1] != samples.shape[1]:
        raise ValueError(
            f"reference and samples differ in width: {reference.shape[1]} and "
            f"{samples.shape[1]}"
        )


def _compute(
    reference: Tensor, samples: Tensor, parameters: dict[str, bool | int | float | str]
) -> MauveScore:
    mauve = import_optional("mauve")
    out = mauve.compute_mauve(
        p_features=reference.detach().to("cpu").numpy(),
        q_features=samples.detach().to("cpu").numpy(),
        **parameters,
    )
    return MauveScore(
        mauve=float(out.mauve),
        mauve_star=float(out.mauve_star),
        num_buckets=int(out.num_buckets),
        reference_points=int(reference.shape[0]),
        sample_points=int(samples.shape[0]),
        parameters=dict(parameters),
        versions={name: importlib.metadata.version(name) for name in VERSIONED},
    )


def mauve_score(
    reference: Tensor,
    samples: Tensor,
    *,
    seed: int = 25,
    num_buckets: int | Literal["auto"] = "auto",
    pca_max_data: int = -1,
    kmeans_explained_var: float = 0.9,
    kmeans_num_redo: int = 5,
    kmeans_max_iter: int = 500,
    divergence_curve_discretization_size: int = 25,
    mauve_scaling_factor: float = 5.0,
) -> MauveScore:
    """MAUVE (Pillutla et al., NeurIPS 2021, arXiv:2102.01454) between
    reference features and sample features, computed by mauve-text.

    Needs mauve-text, which the extra ``mauve`` installs. The features are passed to
    ``mauve.compute_mauve`` as they are (moved to the CPU, as numpy arrays of
    their own dtype): ``reference`` as ``p_features`` and ``samples`` as
    ``q_features``, the order of the ReMDM paper's code. Every keyword
    below is passed with the same name, and its default is mauve-text
    0.4.0's; ``verbose=False`` is passed too. mauve-text then quantises the
    two sets together (row normalisation, PCA, k-means with faiss) and
    computes the area under the divergence curve from the two histograms.
    The value depends on ``seed`` (through the PCA and the k-means) and on
    the number of points. mauve-text 0.4.0 resolves ``num_buckets="auto"``
    to ``max(2, round(min(N, M) / 10))`` with Python's ``round`` (halves to
    even: 45 points give 4 clusters); the resolved number is returned.

    Args:
        reference: ``[N, D]`` float32 or float64 features of the reference
            texts.
        samples: ``[M, D]`` float32 or float64 features of the samples.
        seed: mauve-text's ``seed``.
        num_buckets: The number of k-means clusters, or ``"auto"``.
        pca_max_data: The number of points to fit the PCA on (-1: all).
        kmeans_explained_var: The share of variance the PCA keeps.
        kmeans_num_redo: The number of k-means runs (the best is kept).
        kmeans_max_iter: The iterations of each k-means run.
        divergence_curve_discretization_size: The number of mixture weights
            on the divergence curve.
        mauve_scaling_factor: The constant ``c`` of ``exp(-c KL)``.

    Returns:
        The value, the smoothed value, the number of clusters, the numbers of
        points, the parameters passed and the library versions.

    Raises:
        TypeError: If a feature set is not a tensor.
        ValueError: If a feature set is not 2-D, not float32 or float64, empty or
            not finite, the two differ in width, or ``seed`` is not an
            integer; checked before mauve-text is imported. mauve-text's own
            errors propagate (an invalid ``num_buckets``, or faiss's
            ``RuntimeError`` when there are fewer points than clusters).
        ImportError: If mauve-text cannot be imported because it is not
            installed, naming the extra.
    """
    _check(reference, samples)
    _check_seed(seed)
    parameters: dict[str, bool | int | float | str] = {
        "seed": seed,
        "num_buckets": num_buckets,
        "pca_max_data": pca_max_data,
        "kmeans_explained_var": kmeans_explained_var,
        "kmeans_num_redo": kmeans_num_redo,
        "kmeans_max_iter": kmeans_max_iter,
        "divergence_curve_discretization_size": divergence_curve_discretization_size,
        "mauve_scaling_factor": mauve_scaling_factor,
        "verbose": False,
    }
    return _compute(reference, samples, parameters)


def mauve_over_seeds(
    reference: Tensor,
    samples: Tensor,
    *,
    seeds: Sequence[int],
    num_buckets: int | Literal["auto"] = "auto",
    pca_max_data: int = -1,
    kmeans_explained_var: float = 0.9,
    kmeans_num_redo: int = 5,
    kmeans_max_iter: int = 500,
    divergence_curve_discretization_size: int = 25,
    mauve_scaling_factor: float = 5.0,
) -> MauveSeeds:
    """:func:`mauve_score` of the same features once per seed, with the mean
    and the sample standard deviation over the seeds.

    The seed moves the PCA and the k-means, so a single value carries a
    spread that this makes visible; the other sources of variation (which
    reference texts, which samples, how many) are not covered. The other
    keywords are those of :func:`mauve_score`, the same for every seed.

    Raises:
        ValueError: If ``seeds`` is not a sequence of at least two distinct
            integers, or as :func:`mauve_score`; checked before mauve-text is
            imported.
        ImportError: If mauve-text cannot be imported because it is not
            installed, naming the extra.
    """
    _check(reference, samples)
    if isinstance(seeds, str | bytes) or not isinstance(seeds, Sequence):
        raise ValueError(f"seeds must be a sequence of integers, got {seeds!r}")
    for seed in seeds:
        _check_seed(seed)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must hold at least two distinct seeds, got {seeds!r}")
    scores = tuple(
        mauve_score(
            reference,
            samples,
            seed=seed,
            num_buckets=num_buckets,
            pca_max_data=pca_max_data,
            kmeans_explained_var=kmeans_explained_var,
            kmeans_num_redo=kmeans_num_redo,
            kmeans_max_iter=kmeans_max_iter,
            divergence_curve_discretization_size=divergence_curve_discretization_size,
            mauve_scaling_factor=mauve_scaling_factor,
        )
        for seed in seeds
    )
    values = [score.mauve for score in scores]
    stars = [score.mauve_star for score in scores]
    return MauveSeeds(
        seeds=tuple(seeds),
        scores=scores,
        mean=statistics.fmean(values),
        std=statistics.stdev(values),
        mauve_star_mean=statistics.fmean(stars),
        mauve_star_std=statistics.stdev(stars),
    )
