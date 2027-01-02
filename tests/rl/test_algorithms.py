"""The algorithms of ``DiffusionRLTrainer`` and ``task_reward``, without a
trainer."""

from typing import Any

import pytest
import torch

from dlmkit.evaluation import CountdownPrompted, Sudoku4x4Prompted
from dlmkit.functional.policy import grpo_loss, wd1_loss
from dlmkit.rl import WD1, DiffuGRPO, task_reward
from dlmkit.rl._algorithms import Update
from tests.evaluation.stand_ins import CharTokenizer


def test_the_defaults_are_the_published_settings() -> None:
    # d1's and wd1's train.yaml.
    grpo = DiffuGRPO()
    assert (grpo.clip_epsilon, grpo.kl_coef, grpo.prompt_mask_prob) == (0.5, 0.04, 0.15)
    assert WD1().prompt_mask_prob == 0.15


@pytest.mark.parametrize(
    ("build", "name"),
    [
        (lambda: DiffuGRPO(clip_epsilon=0.0), "clip_epsilon"),
        (lambda: DiffuGRPO(kl_coef=-0.1), "kl_coef"),
        (lambda: DiffuGRPO(kl_coef=float("nan")), "kl_coef"),
        (lambda: DiffuGRPO(prompt_mask_prob=1.1), "prompt_mask_prob"),
        (lambda: WD1(prompt_mask_prob=-0.1), "prompt_mask_prob"),
    ],
)
def test_settings_out_of_range_are_refused(build: Any, name: str) -> None:
    with pytest.raises(ValueError, match=name):
        build()


def _update() -> tuple[torch.Tensor, Update]:
    draws = torch.Generator().manual_seed(0)

    def normal() -> torch.Tensor:
        return torch.randn(4, 3, generator=draws)

    counted = torch.ones(4, 3, dtype=torch.bool)
    counted[1, 2] = False
    update = Update(
        advantages=torch.tensor([0.5, -0.5, 1.0, -1.0]),
        counted=counted,
        num_generations=2,
        old=normal(),
        reference=normal(),
    )
    return normal(), update


def test_the_losses_are_those_of_the_functions() -> None:
    log_probs, update = _update()
    assert update.old is not None
    expected = grpo_loss(
        log_probs,
        update.old,
        update.advantages,
        update.counted,
        clip_epsilon=0.3,
        ref_log_probs=update.reference,
        kl_coef=0.2,
    )
    algorithm = DiffuGRPO(clip_epsilon=0.3, kl_coef=0.2)
    assert torch.equal(algorithm._loss(log_probs, update), expected)
    expected = wd1_loss((log_probs * update.counted).sum(-1), update.advantages, 2)
    assert torch.equal(WD1()._loss(log_probs, update), expected)


def test_wd1_ignores_a_value_that_is_not_finite_outside_the_counted_tokens() -> None:
    log_probs, update = _update()
    log_probs[1, 2] = -torch.inf
    assert WD1()._loss(log_probs, update).isfinite()


def test_the_policies_each_algorithm_compares() -> None:
    def used(algorithm: DiffuGRPO | WD1) -> tuple[bool, bool]:
        return algorithm._uses_old, algorithm._uses_reference

    assert used(DiffuGRPO()) == (True, True)
    assert used(DiffuGRPO(kl_coef=0)) == (True, False)
    assert used(WD1()) == (False, False)


def test_the_metrics_of_grpo() -> None:
    """Ratios 2, 0.25 and 1 with the range [0.5, 1.5]. With a positive
    advantage only the ratio above the range gives the clipped term, with a
    negative one only the ratio below it; the last token is not counted."""
    log_probs = torch.tensor([[2.0, 0.25, 1.0], [2.0, 0.25, 9.0]]).log()
    update = Update(
        advantages=torch.tensor([1.0, -1.0]),
        counted=torch.tensor([[True, True, True], [True, True, False]]),
        num_generations=2,
        old=torch.zeros(2, 3),
        reference=log_probs + 1.0,
    )
    metrics = DiffuGRPO()._metrics(log_probs, update)
    assert metrics.keys() == {"clip_ratio", "kl"}
    assert metrics["clip_ratio"].item() == pytest.approx(2 / 5)
    assert metrics["kl"].item() == pytest.approx(torch.e - 2, rel=1e-5)
    assert WD1()._metrics(log_probs, update) == {}


# --- task_reward --------------------------------------------------------------------


def _columns(examples: list[dict[str, Any]]) -> dict[str, list[Any]]:
    return {name: [example[name] for example in examples] for name in examples[0]}


def test_a_countdown_reward_reads_the_columns_and_the_text() -> None:
    task = CountdownPrompted(
        [([1, 2, 3], 6), ([4, 5], 9)], tokenizer=CharTokenizer(), gen_length=8
    )
    reward = task_reward(task, "correct")
    assert getattr(reward, "__name__", None) == "correct"
    columns = _columns(task.examples())
    given = {"prompts": ["p", "q"], "completion_ids": [[1], [2]], **columns}
    assert reward(completions=["\\boxed{1+2+3}", "\\boxed{5-4}"], **given) == [1.0, 0.0]
    # The same answers as chat messages.
    messages = [
        [{"role": "assistant", "content": text}]
        for text in ("\\boxed{3+2}", "\\boxed{4+5}")
    ]
    assert reward(completions=messages, **given) == [0.0, 1.0]
    assert task_reward(task, "uses_numbers")(completions=messages, **given) == [0, 1]


def test_a_sudoku_reward_is_one_of_the_tasks_counts() -> None:
    task = Sudoku4x4Prompted(
        ["1234341221434300"],
        ["1234341221434321"],
        tokenizer=CharTokenizer(),
        gen_length=8,
    )
    reward = task_reward(task, "correct_cells")
    columns = _columns(task.examples())
    right = "<answer>\n1234341221434321\n</answer>"
    wrong = "<answer>\n1234341221434322\n</answer>"
    assert reward(completions=[right], **columns) == [2.0]
    assert reward(completions=[wrong], **columns) == [1.0]


def test_what_is_no_task_or_metric_is_refused() -> None:
    task = CountdownPrompted([([1], 1)], tokenizer=CharTokenizer(), gen_length=8)
    with pytest.raises(ValueError, match="no metric 'accuracy'; it gives correct"):
        task_reward(task, "accuracy")(completions=["1"], **_columns(task.examples()))
    not_a_task: Any = object()
    with pytest.raises(TypeError, match="no score_answer"):
        task_reward(not_a_task, "correct")
