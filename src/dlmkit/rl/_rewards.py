"""Evaluation tasks as reward functions."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol


class ScoresAnswers(Protocol):
    """A task that scores one decoded answer
    (:class:`~dlmkit.evaluation.tasks.prompted.PromptedTask`)."""

    def score_answer(
        self, example: Mapping[str, Any], answer: str
    ) -> dict[str, float]: ...


def task_reward(task: ScoresAnswers, metric: str) -> Callable[..., list[float]]:
    """A reward function from an evaluation task: the metric ``metric`` of
    ``task.score_answer``.

    For :class:`~dlmkit.training.DiffusionRLTrainer`, with a dataset whose
    columns are those of the task's examples::

        Dataset.from_list(
            [{"prompt": task.prompt_text(e), **e} for e in task.examples()]
        )
        reward = task_reward(task, "correct")

    The example given to ``score_answer`` is made of the columns other than
    ``prompt``, which :class:`~dlmkit.evaluation.CountdownPrompted` and
    :class:`~dlmkit.evaluation.Sudoku4x4Prompted` do not read; the answer
    is the completion's text as the trainer decodes it (up to the first
    end-of-sequence token, without special tokens), while
    :func:`~dlmkit.evaluation.evaluate` scores the text of all generated
    positions with special tokens kept (for a sampler without an
    end-of-sequence rule). The metric's name is the function's ``__name__``,
    which the trainer logs.

    Args:
        task: A task with ``score_answer``, such as
            :class:`~dlmkit.evaluation.CountdownPrompted` or
            :class:`~dlmkit.evaluation.Sudoku4x4Prompted`.
        metric: The name of one of the metrics that ``score_answer`` returns,
            such as ``"correct"`` (Countdown) or ``"correct_cells"``, a count
            (Sudoku).

    Returns:
        A function of ``completions`` and the dataset's columns. It raises
        ``ValueError`` if ``score_answer`` does not return ``metric``.

    Raises:
        TypeError: If ``task`` has no ``score_answer``.
    """
    if not callable(getattr(task, "score_answer", None)):
        raise TypeError(f"{type(task).__name__} has no score_answer")

    def reward(
        *,
        completions: Sequence[str | Sequence[Mapping[str, str]]],
        prompts: object = None,
        completion_ids: object = None,
        **columns: Sequence[Any],
    ) -> list[float]:
        del prompts, completion_ids
        rewards = []
        for index, completion in enumerate(completions):
            example = {name: values[index] for name, values in columns.items()}
            answer = (
                completion if isinstance(completion, str) else completion[0]["content"]
            )
            scores = task.score_answer(example, answer)
            if metric not in scores:
                raise ValueError(
                    f"{type(task).__name__} has no metric {metric!r}; it gives "
                    f"{', '.join(scores)}"
                )
            rewards.append(float(scores[metric]))
        return rewards

    reward.__name__ = metric
    return reward
