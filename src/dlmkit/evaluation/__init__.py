"""Evaluation of diffusion language models: tasks, a runner, metrics,
likelihood bounds and the rules for comparing a metric with a published value.

- Tasks: :class:`Task` of two kinds, :class:`GenerationTask` (a
  :class:`GenerationRequest` per example, a sampler generates, the task
  scores the tokens) and :class:`ModelScoringTask` (the task scores its
  examples with the model), registered by name (:func:`register_task`,
  :func:`make_task`, :func:`task_class`, :func:`registered_tasks`); built
  in: :class:`SudokuInfilling` (``"sudoku_infilling"``),
  :class:`Sudoku4x4Prompted` (``"sudoku_4x4_prompted"``),
  :class:`CountdownPrompted` (``"countdown_prompted"``),
  :class:`HumanEvalInfilling` (``"humaneval_infilling"``),
  :class:`UnconditionalGeneration` (``"unconditional_generation"``),
  :class:`MaskedLikelihoodBound` (``"masked_likelihood_bound"``),
  :class:`DiscreteTimeLikelihoodBound`
  (``"discrete_time_likelihood_bound"``),
  :class:`ScoreEntropyLikelihoodBound`
  (``"score_entropy_likelihood_bound"``) and
  :class:`HeldOutBatchOneLoss` (``"held_out_batch_one_loss"``), with
  their scoring functions (:func:`extract_sudoku_answer`,
  :func:`score_sudoku_answer`, :func:`extract_countdown_expression`,
  :func:`check_countdown_answer`, :func:`normalise_lines`).
- :func:`evaluate` runs a task with a model, its method, a generator and, for
  a generation task, a sampler, and returns an :class:`EvaluationResult` with
  the metrics and the conditions; :func:`sweep_samplers` runs a generation
  task over several sampler settings with the same examples and seed
  (:class:`SamplerSweep`). :func:`evaluate_bound` is :func:`evaluate` for
  extensions: it takes a model already bound to its method, or one made by
  hand.
- The pinned scorer: :data:`GPT2_LARGE`, :class:`ScorerPin`,
  :func:`load_scorer` (:class:`Scorer`), :func:`score_texts`
  (:class:`ScoredTexts`), :func:`text_features` (:class:`TextFeatures`).
- Metrics: :func:`generative_perplexity` (:class:`GenerativePerplexity`),
  :func:`perplexity_from_nll`,
  :func:`unigram_entropy`, :func:`sequence_unigram_entropy`,
  :func:`frequent_word_share` (with :func:`text_words`,
  :func:`token_words`, :func:`reference_word_counts`), and the likelihood
  bounds :func:`masked_diffusion_nelbo` (:class:`LikelihoodBound`,
  :func:`check_masked_bound`), :func:`discrete_time_nelbo`
  (:class:`DiscreteTimeBound`, :func:`check_discrete_time_bound`) and
  :func:`score_entropy_nelbo` (:class:`ScoreEntropyBound`,
  :func:`check_score_entropy_bound`).
- MAUVE through mauve-text (the extra ``mauve``): :func:`mauve_score`
  (:class:`MauveScore`) and :func:`mauve_over_seeds` (:class:`MauveSeeds`).
- Comparison: :func:`seed_cluster_interval` and :func:`equivalence_verdict`.

Each name is imported when it is first used, so ``import dlmkit.evaluation``
imports neither torch nor transformers nor any optional library.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # The redundant aliases mark the names as re-exported.
    from dlmkit.evaluation._comparison import (
        EquivalenceVerdict as EquivalenceVerdict,
    )
    from dlmkit.evaluation._comparison import (
        SeedClusterInterval as SeedClusterInterval,
    )
    from dlmkit.evaluation._comparison import (
        equivalence_verdict as equivalence_verdict,
    )
    from dlmkit.evaluation._comparison import (
        seed_cluster_interval as seed_cluster_interval,
    )
    from dlmkit.evaluation._runner import EvaluationResult as EvaluationResult
    from dlmkit.evaluation._runner import evaluate as evaluate
    from dlmkit.evaluation._runner import evaluate_bound as evaluate_bound
    from dlmkit.evaluation._sweep import SamplerSweep as SamplerSweep
    from dlmkit.evaluation._sweep import sweep_samplers as sweep_samplers
    from dlmkit.evaluation._tasks import GenerationRequest as GenerationRequest
    from dlmkit.evaluation._tasks import GenerationTask as GenerationTask
    from dlmkit.evaluation._tasks import ModelScoringTask as ModelScoringTask
    from dlmkit.evaluation._tasks import Task as Task
    from dlmkit.evaluation._tasks import TaskScores as TaskScores
    from dlmkit.evaluation._tasks import make_task as make_task
    from dlmkit.evaluation._tasks import register_task as register_task
    from dlmkit.evaluation._tasks import registered_tasks as registered_tasks
    from dlmkit.evaluation._tasks import task_class as task_class
    from dlmkit.evaluation.metrics.discrete_time import (
        DiscreteTimeBound as DiscreteTimeBound,
    )
    from dlmkit.evaluation.metrics.discrete_time import (
        check_discrete_time_bound as check_discrete_time_bound,
    )
    from dlmkit.evaluation.metrics.discrete_time import (
        discrete_time_nelbo as discrete_time_nelbo,
    )
    from dlmkit.evaluation.metrics.entropy import (
        sequence_unigram_entropy as sequence_unigram_entropy,
    )
    from dlmkit.evaluation.metrics.entropy import unigram_entropy as unigram_entropy
    from dlmkit.evaluation.metrics.likelihood import LikelihoodBound as LikelihoodBound
    from dlmkit.evaluation.metrics.likelihood import (
        check_masked_bound as check_masked_bound,
    )
    from dlmkit.evaluation.metrics.likelihood import (
        masked_diffusion_nelbo as masked_diffusion_nelbo,
    )
    from dlmkit.evaluation.metrics.mauve import MauveScore as MauveScore
    from dlmkit.evaluation.metrics.mauve import MauveSeeds as MauveSeeds
    from dlmkit.evaluation.metrics.mauve import (
        mauve_over_seeds as mauve_over_seeds,
    )
    from dlmkit.evaluation.metrics.mauve import mauve_score as mauve_score
    from dlmkit.evaluation.metrics.perplexity import (
        GenerativePerplexity as GenerativePerplexity,
    )
    from dlmkit.evaluation.metrics.perplexity import (
        generative_perplexity as generative_perplexity,
    )
    from dlmkit.evaluation.metrics.perplexity import (
        perplexity_from_nll as perplexity_from_nll,
    )
    from dlmkit.evaluation.metrics.pins import GPT2_LARGE as GPT2_LARGE
    from dlmkit.evaluation.metrics.pins import ScorerPin as ScorerPin
    from dlmkit.evaluation.metrics.score_entropy import (
        ScoreEntropyBound as ScoreEntropyBound,
    )
    from dlmkit.evaluation.metrics.score_entropy import (
        check_score_entropy_bound as check_score_entropy_bound,
    )
    from dlmkit.evaluation.metrics.score_entropy import (
        score_entropy_nelbo as score_entropy_nelbo,
    )
    from dlmkit.evaluation.metrics.scorer import Scorer as Scorer
    from dlmkit.evaluation.metrics.scorer import load_scorer as load_scorer
    from dlmkit.evaluation.metrics.scoring import ScoredTexts as ScoredTexts
    from dlmkit.evaluation.metrics.scoring import TextFeatures as TextFeatures
    from dlmkit.evaluation.metrics.scoring import score_texts as score_texts
    from dlmkit.evaluation.metrics.scoring import text_features as text_features
    from dlmkit.evaluation.metrics.words import (
        frequent_word_share as frequent_word_share,
    )
    from dlmkit.evaluation.metrics.words import (
        reference_word_counts as reference_word_counts,
    )
    from dlmkit.evaluation.metrics.words import text_words as text_words
    from dlmkit.evaluation.metrics.words import token_words as token_words
    from dlmkit.evaluation.tasks.countdown import (
        CountdownPrompted as CountdownPrompted,
    )
    from dlmkit.evaluation.tasks.countdown import (
        check_countdown_answer as check_countdown_answer,
    )
    from dlmkit.evaluation.tasks.countdown import (
        extract_countdown_expression as extract_countdown_expression,
    )
    from dlmkit.evaluation.tasks.discrete_time_likelihood import (
        DiscreteTimeLikelihoodBound as DiscreteTimeLikelihoodBound,
    )
    from dlmkit.evaluation.tasks.held_out_loss import (
        HeldOutBatchOneLoss as HeldOutBatchOneLoss,
    )
    from dlmkit.evaluation.tasks.humaneval import (
        HUMANEVAL_INFILLING as HUMANEVAL_INFILLING,
    )
    from dlmkit.evaluation.tasks.humaneval import (
        HumanEvalInfilling as HumanEvalInfilling,
    )
    from dlmkit.evaluation.tasks.humaneval import normalise_lines as normalise_lines
    from dlmkit.evaluation.tasks.masked_likelihood import (
        MaskedLikelihoodBound as MaskedLikelihoodBound,
    )
    from dlmkit.evaluation.tasks.score_entropy_likelihood import (
        ScoreEntropyLikelihoodBound as ScoreEntropyLikelihoodBound,
    )
    from dlmkit.evaluation.tasks.sudoku import SudokuInfilling as SudokuInfilling
    from dlmkit.evaluation.tasks.sudoku import generate_sudoku as generate_sudoku
    from dlmkit.evaluation.tasks.sudoku import is_solution as is_solution
    from dlmkit.evaluation.tasks.sudoku_4x4 import (
        Sudoku4x4Prompted as Sudoku4x4Prompted,
    )
    from dlmkit.evaluation.tasks.sudoku_4x4 import (
        extract_sudoku_answer as extract_sudoku_answer,
    )
    from dlmkit.evaluation.tasks.sudoku_4x4 import (
        generate_sudoku_4x4 as generate_sudoku_4x4,
    )
    from dlmkit.evaluation.tasks.sudoku_4x4 import is_solution_4x4 as is_solution_4x4
    from dlmkit.evaluation.tasks.sudoku_4x4 import (
        score_sudoku_answer as score_sudoku_answer,
    )
    from dlmkit.evaluation.tasks.unconditional import (
        UnconditionalGeneration as UnconditionalGeneration,
    )

_DEFINED_IN = {
    "EquivalenceVerdict": "dlmkit.evaluation._comparison",
    "SeedClusterInterval": "dlmkit.evaluation._comparison",
    "equivalence_verdict": "dlmkit.evaluation._comparison",
    "seed_cluster_interval": "dlmkit.evaluation._comparison",
    "CountdownPrompted": "dlmkit.evaluation.tasks.countdown",
    "check_countdown_answer": "dlmkit.evaluation.tasks.countdown",
    "extract_countdown_expression": "dlmkit.evaluation.tasks.countdown",
    "DiscreteTimeBound": "dlmkit.evaluation.metrics.discrete_time",
    "check_discrete_time_bound": "dlmkit.evaluation.metrics.discrete_time",
    "discrete_time_nelbo": "dlmkit.evaluation.metrics.discrete_time",
    "DiscreteTimeLikelihoodBound": "dlmkit.evaluation.tasks.discrete_time_likelihood",
    "sequence_unigram_entropy": "dlmkit.evaluation.metrics.entropy",
    "unigram_entropy": "dlmkit.evaluation.metrics.entropy",
    "HUMANEVAL_INFILLING": "dlmkit.evaluation.tasks.humaneval",
    "HumanEvalInfilling": "dlmkit.evaluation.tasks.humaneval",
    "normalise_lines": "dlmkit.evaluation.tasks.humaneval",
    "LikelihoodBound": "dlmkit.evaluation.metrics.likelihood",
    "check_masked_bound": "dlmkit.evaluation.metrics.likelihood",
    "masked_diffusion_nelbo": "dlmkit.evaluation.metrics.likelihood",
    "ScoreEntropyBound": "dlmkit.evaluation.metrics.score_entropy",
    "check_score_entropy_bound": "dlmkit.evaluation.metrics.score_entropy",
    "score_entropy_nelbo": "dlmkit.evaluation.metrics.score_entropy",
    "ScoreEntropyLikelihoodBound": ("dlmkit.evaluation.tasks.score_entropy_likelihood"),
    "Scorer": "dlmkit.evaluation.metrics.scorer",
    "load_scorer": "dlmkit.evaluation.metrics.scorer",
    "generative_perplexity": "dlmkit.evaluation.metrics.perplexity",
    "MauveScore": "dlmkit.evaluation.metrics.mauve",
    "MauveSeeds": "dlmkit.evaluation.metrics.mauve",
    "mauve_over_seeds": "dlmkit.evaluation.metrics.mauve",
    "mauve_score": "dlmkit.evaluation.metrics.mauve",
    "perplexity_from_nll": "dlmkit.evaluation.metrics.perplexity",
    "GPT2_LARGE": "dlmkit.evaluation.metrics.pins",
    "ScorerPin": "dlmkit.evaluation.metrics.pins",
    "EvaluationResult": "dlmkit.evaluation._runner",
    "evaluate": "dlmkit.evaluation._runner",
    "evaluate_bound": "dlmkit.evaluation._runner",
    "ScoredTexts": "dlmkit.evaluation.metrics.scoring",
    "score_texts": "dlmkit.evaluation.metrics.scoring",
    "TextFeatures": "dlmkit.evaluation.metrics.scoring",
    "text_features": "dlmkit.evaluation.metrics.scoring",
    "SudokuInfilling": "dlmkit.evaluation.tasks.sudoku",
    "generate_sudoku": "dlmkit.evaluation.tasks.sudoku",
    "is_solution": "dlmkit.evaluation.tasks.sudoku",
    "Sudoku4x4Prompted": "dlmkit.evaluation.tasks.sudoku_4x4",
    "extract_sudoku_answer": "dlmkit.evaluation.tasks.sudoku_4x4",
    "generate_sudoku_4x4": "dlmkit.evaluation.tasks.sudoku_4x4",
    "is_solution_4x4": "dlmkit.evaluation.tasks.sudoku_4x4",
    "score_sudoku_answer": "dlmkit.evaluation.tasks.sudoku_4x4",
    "SamplerSweep": "dlmkit.evaluation._sweep",
    "sweep_samplers": "dlmkit.evaluation._sweep",
    "GenerationRequest": "dlmkit.evaluation._tasks",
    "GenerationTask": "dlmkit.evaluation._tasks",
    "ModelScoringTask": "dlmkit.evaluation._tasks",
    "MaskedLikelihoodBound": "dlmkit.evaluation.tasks.masked_likelihood",
    "HeldOutBatchOneLoss": "dlmkit.evaluation.tasks.held_out_loss",
    "GenerativePerplexity": "dlmkit.evaluation.metrics.perplexity",
    "Task": "dlmkit.evaluation._tasks",
    "TaskScores": "dlmkit.evaluation._tasks",
    "make_task": "dlmkit.evaluation._tasks",
    "register_task": "dlmkit.evaluation._tasks",
    "registered_tasks": "dlmkit.evaluation._tasks",
    "task_class": "dlmkit.evaluation._tasks",
    "UnconditionalGeneration": "dlmkit.evaluation.tasks.unconditional",
    "frequent_word_share": "dlmkit.evaluation.metrics.words",
    "reference_word_counts": "dlmkit.evaluation.metrics.words",
    "text_words": "dlmkit.evaluation.metrics.words",
    "token_words": "dlmkit.evaluation.metrics.words",
}
"""The module that defines each public name, imported on first use."""

__all__ = sorted(_DEFINED_IN)


def __getattr__(name: str) -> Any:
    module = _DEFINED_IN.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
