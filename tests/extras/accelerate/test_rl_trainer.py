"""``DiffusionRLTrainer`` on a tiny random LLaDA, on the CPU, in float32 (and
one test in bfloat16 autocast), without an adapter; the reference policy and
LoRA are in ``tests/extras/peft/test_rl_trainer.py``.

Checked: the order of the prompts; what an update reads and that its loss is
the one assembled by hand from ``dlmkit.rl`` and ``dlmkit.functional.policy``;
what the reward functions receive and how their values combine; the logged
values; the calls of the model; resuming; epochs; the refusals; that the
reward rises on a small task; and, in two processes, that the gradients are
the mean of those of each process's own rollouts.
"""

import importlib.util
import inspect
import math
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from transformers import HfArgumentParser, Trainer, TrainerCallback

from dlmkit.evaluation import CountdownPrompted
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.policy import group_advantages, grpo_loss, wd1_loss
from dlmkit.methods import (
    diffucoder_sampler,
    dream_method,
    llada_method,
    sedd_uniform_method,
)
from dlmkit.models import LLaDAModelLM
from dlmkit.rl import WD1, CoupledGRPO, DiffuGRPO, response_log_probs, task_reward
from dlmkit.rl._algorithms import Algorithm
from dlmkit.samplers import DreamSampler, LLaDASampler, SamplerOutput
from dlmkit.training import (
    DiffusionRLArguments,
    DiffusionRLTrainer,
    EMATrainerCallback,
    EvaluationTrainerCallback,
    derive_seed,
)
from dlmkit.training._rl_trainer import RolloutOrder
from tests.support import rollouts
from tests.support.comparisons import assert_same
from tests.support.rollouts import LENGTH, MASK, PAD, Recording, Scripted
from tests.support.sessions import run_sessions

pytestmark = pytest.mark.filterwarnings("error")

SCRIPT = Path(__file__).with_name("rl_trainer_ddp_script.py")
GRPO = DiffuGRPO(kl_coef=0)
COUPLED = CoupledGRPO(kl_coef=0)
ALGORITHMS = [
    pytest.param(GRPO, id="grpo"),
    pytest.param(WD1(), id="wd1"),
    pytest.param(COUPLED, id="coupled"),
]


def trainer(
    work: Path, algorithm: Algorithm = GRPO, *, rows: Any = None, **options: Any
) -> Recording:
    """The trainer under test; ``options`` beyond its own arguments go to
    ``DiffusionRLArguments``."""
    own = {
        name: options.pop(name)
        for name in ("sampler", "reward_funcs", "callbacks", "model", "args", "method")
        if name in options
    }
    return Recording(
        own.pop("model", None) or rollouts.model(),
        own.pop("method", None) or llada_method(mask_token_id=MASK),
        algorithm,
        own.pop("args", None) or rollouts.arguments(work, **options),
        train_dataset=rollouts.prompts(8) if rows is None else rows,
        processing_class=rollouts.tokenizer(),
        **{
            "sampler": rollouts.sampler(),
            "reward_funcs": rollouts.share_of_a,
            **own,
        },
    )


# --- the order of the prompts ---------------------------------------------------


def test_the_order_repeats_prompts_and_blocks() -> None:
    order = RolloutOrder(7, block=2, num_generations=3, updates=2, seed=5)
    indices = list(order)
    assert len(indices) == len(order) == 3 * 2 * 3 * 2
    blocks = [indices[i : i + 6] for i in range(0, len(indices), 6)]
    assert blocks[0::2] == blocks[1::2]
    for block in blocks:
        assert block[:3] == [block[0]] * 3
        assert block[3:] == [block[3]] * 3
    used = [index for block in blocks[::2] for index in (block[0], block[3])]
    assert len(set(used)) == 6
    order.set_epoch(1)
    assert list(order) != indices
    order.set_epoch(0)
    assert list(order) == indices


def test_trainer_builds_its_loader_with_the_order() -> None:
    """The order replaces a private method of ``Trainer``: this fails when
    transformers renames it, changes its signature or stops calling it."""
    parameters = inspect.signature(Trainer._get_train_sampler).parameters
    assert list(parameters) == ["self", "train_dataset"]
    assert parameters["train_dataset"].default is None
    source = inspect.getsource(Trainer.get_train_dataloader)
    assert "self._get_train_sampler" in source


@pytest.mark.parametrize("accumulation", [1, 2])
def test_each_rollout_serves_its_updates_and_each_prompt_its_epoch(
    accumulation: int, tmp_path: Path
) -> None:
    indices: list[list[int]] = []

    def reward(*, index: list[int], **columns: Any) -> list[float]:
        indices.append(index)
        return [0.0, 1.0] * 2

    under_test = trainer(
        tmp_path,
        reward_funcs=reward,
        rows=rollouts.prompts(9),
        max_steps=-1,
        num_train_epochs=2,
        updates_per_rollout=3,
        gradient_accumulation_steps=accumulation,
    )
    under_test.train()
    # Of nine prompts, blocks of 2 * accumulation: eight are used.
    steps = 2 * (8 // (2 * accumulation)) * 3
    assert under_test.state.global_step == steps
    assert [(s["step"], s["update"]) for s in under_test.seen] == [
        (step, step % 3) for step in range(steps) for _ in range(accumulation)
    ]
    made = []
    for start in range(0, len(under_test.seen), 3 * accumulation):
        group = under_test.seen[start : start + 3 * accumulation]
        for slot in range(accumulation):
            held = [each["rollout"] for each in group[slot::accumulation]]
            assert all(each is held[0] for each in held)
            made.append(held[0])
    assert len({id(each) for each in made}) == len(made) == len(indices)
    for index in indices:
        assert index[0] == index[1] and index[2] == index[3]
    flat = [i for index in indices for i in index[::2]]
    assert len(set(flat[:8])) == len(set(flat[8:])) == 8
    assert flat[:8] != flat[8:]


# --- an update --------------------------------------------------------------------


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_the_loss_is_the_one_assembled_by_hand(
    algorithm: Algorithm, tmp_path: Path
) -> None:
    under_test = trainer(tmp_path, algorithm, gradient_accumulation_steps=2)
    under_test.train()
    method = llada_method(mask_token_id=MASK)
    network = rollouts.model().eval()
    words = rollouts.VOCABULARY
    ended = 0
    for each in under_test.seen:
        rollout, index = each["rollout"], each["update"]
        ids, views = rollout.input_ids, rollout.views[index]
        network.load_state_dict(each["weights"])
        log_probs = response_log_probs(method.bind(network), ids, views)
        counted = rollouts.counted(ids)
        ended += int((counted.sum(1) < LENGTH).sum())
        rewards = ((ids == words.index("a")) & counted).sum(1) / LENGTH
        advantages = group_advantages(rewards, 2)
        if algorithm is COUPLED:  # Leave-one-out, for two: the difference.
            pairs = rewards.view(-1, 2)
            advantages = (pairs - pairs.flip(1)).view(-1)
        if not isinstance(algorithm, WD1):
            first = next(s for s in under_test.seen if s["rollout"] is rollout)
            network.load_state_dict(first["weights"])
            with torch.no_grad():
                old = response_log_probs(method.bind(network), ids, views)
            assert_same(rollout.updates[index].old, old, "old")
            loss = grpo_loss(log_probs, old, advantages, counted, clip_epsilon=0.5)
        else:
            loss = wd1_loss((log_probs * counted).sum(-1), advantages, 2)
        torch.testing.assert_close(each["loss"], loss.detach())
    assert ended  # Some completion ended before its last position.


def test_the_views_of_a_rollout(tmp_path: Path) -> None:
    """Every response position is masked, those after the end included; each
    update masks other prompt tokens; the padding is hidden from the model, and
    neither masked nor scored."""
    under_test = trainer(
        tmp_path,
        DiffuGRPO(kl_coef=0, prompt_mask_prob=0.5),
        rows=[{"prompt": "a b c d"}, {"prompt": "e"}],
        max_steps=2,
    )
    under_test.train()
    rollout = under_test.seen[0]["rollout"]
    ids = rollout.input_ids
    (first,), (second,) = rollout.views
    for view in (first, second):
        padding = ~view.state.attention_mask
        assert sorted(padding.sum(1).tolist()) == [0, 0, 3, 3]
        assert (ids[:, 0] == PAD).eq(padding[:, 0]).all()
        assert (view.state.x[:, -LENGTH:] == MASK).all()
        assert (view.state.x[padding] == PAD).all()
        assert (view.weight[:, :-LENGTH] == 0).all()
        assert (view.weight[:, -LENGTH:] == 1).all()
    assert not torch.equal(first.state.x, second.state.x)


def test_the_views_of_coupled_grpo(tmp_path: Path) -> None:
    """Three views for each update: the whole response masked, a part, and
    the rest, weighted by the inverse of the ratio, which is another in each
    update; neither the prompt nor the padding is masked or scored."""
    low, high = 0.3, 0.6
    under_test = trainer(
        tmp_path,
        CoupledGRPO(kl_coef=0, mask_ratio_range=(low, high)),
        rows=[{"prompt": "a b c d"}, {"prompt": "e"}] * 4,
        max_steps=3,
        updates_per_rollout=3,
        per_device_train_batch_size=16,
    )
    under_test.train()
    rollout = under_test.seen[0]["rollout"]
    ids = rollout.input_ids
    assert len(rollout.views) == 3
    ratios = []
    for views in rollout.views:
        masked = [view.state.x != ids for view in views]
        full, first, second = masked
        scored = [view.weight != 0 for view in views]
        # A mask token in the completion would be equal in every view.
        plain = ids != MASK
        assert not any(mask[:, :-LENGTH].any() for mask in masked + scored)
        assert torch.equal(full[:, -LENGTH:], plain[:, -LENGTH:])
        assert torch.equal(first ^ second, full)
        assert scored[0][:, -LENGTH:].all()
        assert torch.equal(scored[1] ^ scored[2], scored[0])
        assert all(
            torch.equal(m, s & plain) for m, s in zip(masked, scored, strict=True)
        )
        padding = ~views[0].state.attention_mask
        assert padding.any()
        assert all(torch.equal(~view.state.attention_mask, padding) for view in views)
        assert (views[0].weight[scored[0]] == 0.5).all()
        (one,), (two,) = (v.weight[v.weight != 0].unique() for v in views[1:])
        ratio = 0.5 / one.item()
        assert low <= ratio <= high
        assert two.item() == pytest.approx(0.5 / (1 - ratio))
        ratios.append(ratio)
    assert len(set(ratios)) == 3


def test_the_leave_one_out_baseline(tmp_path: Path) -> None:
    """Groups of four: each reward minus the mean of the three others."""
    rewards = [1.0, 2.0, 3.0, 6.0]
    under_test = trainer(
        tmp_path,
        COUPLED,
        rows=rollouts.prompts(1),
        sampler=Scripted(COMPLETIONS),
        reward_funcs=lambda **_: rewards,
        num_generations=4,
        max_steps=2,
    )
    under_test.train()
    advantages = under_test.seen[0]["rollout"].updates[0].advantages
    expected = [1 - 11 / 3, 2 - 10 / 3, 0.0, 6 - 2]
    torch.testing.assert_close(advantages, torch.tensor(expected))
    logged = under_test.state.log_history[0]
    assert logged["reward"] == 3.0
    assert logged["reward_std"] == pytest.approx(torch.tensor(rewards).std().item())
    assert logged["zero_std_ratio"] == 0
    assert logged["clip_ratio"] == 0
    assert "kl" not in logged


@pytest.mark.parametrize(
    "sampler",
    [
        pytest.param(diffucoder_sampler(), id="diffucoder_sampler"),
        # With the options that DiffuCoder's trainer passes.
        pytest.param(
            DreamSampler(
                LENGTH,
                eps=1e-12,
                algorithm="entropy",
                temperature=1.0,
                top_p=0.95,
                top_k=None,
            ),
            id="entropy",
        ),
    ],
)
def test_coupled_grpo_on_the_network_of_diffucoder(
    sampler: DreamSampler, tmp_path: Path
) -> None:
    """Completions of its samplers, prompts of different lengths; the loss is
    the one assembled from the recorded weights."""
    under_test = trainer(
        tmp_path,
        COUPLED,
        model=rollouts.dream_model(),
        method=dream_method(mask_token_id=MASK),
        sampler=sampler,
        rows=rollouts.prompts(4),
        per_device_train_batch_size=8,
        max_steps=4,
    )
    under_test.train()
    assert len(under_test.seen) == 4
    method = dream_method(mask_token_id=MASK)
    network, former = rollouts.dream_model().eval(), rollouts.dream_model().eval()
    for each in under_test.seen:
        rollout, index = each["rollout"], each["update"]
        ids, views = rollout.input_ids, rollout.views[index]
        assert not views[0].state.attention_mask.all()
        first = next(s for s in under_test.seen if s["rollout"] is rollout)
        network.load_state_dict(each["weights"])
        former.load_state_dict(first["weights"])
        with torch.no_grad():
            log_probs = response_log_probs(method.bind(network), ids, views)
            old = response_log_probs(method.bind(former), ids, views)
        counted = rollouts.counted(ids)
        pairs = ((ids == rollouts.VOCABULARY.index("a")) & counted).sum(1) / LENGTH
        pairs = pairs.view(-1, 2)
        advantages = (pairs - pairs.flip(1)).view(-1)
        loss = grpo_loss(log_probs, old, advantages, counted, clip_epsilon=0.5)
        torch.testing.assert_close(each["loss"], loss)
    assert not torch.equal(
        under_test.seen[0]["log_probs"], under_test.seen[1]["log_probs"]
    )


def test_the_padding_of_a_shorter_prompt_changes_nothing(tmp_path: Path) -> None:
    rows = [{"prompt": "a b c d"}, {"prompt": "e"}]
    under_test = trainer(
        tmp_path, DiffuGRPO(kl_coef=0, prompt_mask_prob=0), rows=rows, max_steps=2
    )
    under_test.train()
    first = under_test.seen[0]
    ids, log_probs = first["rollout"].input_ids, first["log_probs"]
    method = llada_method(mask_token_id=MASK)
    network = rollouts.model().eval()
    lengths = []
    for row, values in zip(ids, log_probs, strict=True):
        alone = row[3 if row[0] == PAD else 0 :].unsqueeze(0)
        lengths.append(alone.shape[1])
        response = torch.zeros_like(alone, dtype=torch.bool)
        response[:, -LENGTH:] = True
        views = WD1(prompt_mask_prob=0)._views(
            alone,
            response,
            method.process,  # ty: ignore[invalid-argument-type] - it is absorbing.
            attention_mask=None,
            generator=torch.Generator(),
        )
        with torch.no_grad():
            expected = response_log_probs(method.bind(network), alone, views)
        torch.testing.assert_close(values[-LENGTH:], expected[0, -LENGTH:])
    assert sorted(lengths) == [1 + LENGTH] * 2 + [4 + LENGTH] * 2


def test_the_first_ratio_is_one_and_the_old_policy_stays(tmp_path: Path) -> None:
    under_test = trainer(tmp_path)
    under_test.train()
    for each in under_test.seen:
        old = each["rollout"].updates[each["update"]].old
        if each["update"] == 0:
            assert_same(old, each["log_probs"], "first update")
        else:
            assert not torch.equal(old, each["log_probs"])


def test_under_bf16_the_first_ratio_is_one(tmp_path: Path) -> None:
    under_test = trainer(tmp_path, bf16=True)
    under_test.train()
    first, second = under_test.seen[:2]
    assert_same(first["rollout"].updates[0].old, first["log_probs"], "first update")
    assert not torch.equal(second["rollout"].updates[1].old, second["log_probs"])
    assert first["log_probs"].dtype == torch.float32
    # The log-probabilities are those of autocast, not of float32.
    network = rollouts.model().eval()
    bound = llada_method(mask_token_id=MASK).bind(network)
    rollout = first["rollout"]
    exact = response_log_probs(bound, rollout.input_ids, rollout.views[0])
    assert not torch.equal(first["log_probs"], exact)


def test_the_completions_are_the_samplers(tmp_path: Path) -> None:
    """``sampler.sample`` with the seed of the rollout gives the tokens, and
    torch's default generator is not drawn from."""
    rows = [{"prompt": "a b c d"}, {"prompt": "e"}]
    given: list[dict[str, Any]] = []

    class Observed(LLaDASampler):
        def sample_bound(self, *args: Any, **kwargs: Any) -> SamplerOutput:
            given.append(kwargs)
            return super().sample_bound(*args, **kwargs)

    sampler = Observed(2, temperature=1.0)
    under_test = trainer(tmp_path, rows=rows, max_steps=2, seed=3, sampler=sampler)
    under_test.train()
    rollout = under_test.seen[0]["rollout"]
    ids = rollout.input_ids
    valid = rollout.views[0][0].state.attention_mask
    assert not valid.all()
    assert torch.equal(given[0]["attention_mask"], valid[:, :-LENGTH])
    network = rollouts.model()
    output = rollouts.sampler().sample(
        network,
        method=llada_method(mask_token_id=MASK),
        prompt_ids=ids[:, :-LENGTH],
        attention_mask=valid[:, :-LENGTH],
        seq_len=ids.shape[1],
        generator=torch.Generator().manual_seed(derive_seed("rollout", 3, 0, 0, 0)),
    )
    assert torch.equal(output.tokens, ids)
    under_test.trained.train()
    state = torch.get_rng_state()
    under_test._roll_out(rollouts.prompts(2)[:1] * 4, 0)
    assert torch.equal(torch.get_rng_state(), state)
    assert all(module.training for module in under_test.trained.modules())


@pytest.mark.parametrize(
    ("algorithm", "views", "passes"),
    [
        pytest.param(GRPO, 1, 2, id="grpo"),
        pytest.param(WD1(), 1, 1, id="wd1"),
        pytest.param(COUPLED, 3, 2, id="coupled"),
    ],
)
def test_the_calls_of_the_model(
    algorithm: Algorithm, views: int, passes: int, tmp_path: Path
) -> None:
    """Two sampling steps for each rollout, one call for each view of each
    update, and with GRPO as many again for the old policy."""
    network = rollouts.model()
    calls: list[bool] = []
    network.register_forward_hook(lambda *_: calls.append(torch.is_grad_enabled()))
    trainer(tmp_path, algorithm, model=network, updates_per_rollout=4).train()
    assert calls.count(True) == 4 * views
    assert calls.count(False) == 2 + 4 * views * (passes - 1)


# --- rewards ----------------------------------------------------------------------

COMPLETIONS = ["a b <eos> a", "a <user> a b", "b b b b", "<eos> a a a"]


def _one_rollout(
    work: Path, reward_funcs: Any, rows: Any = None, **options: Any
) -> Recording:
    under_test = trainer(
        work,
        sampler=Scripted(COMPLETIONS),
        reward_funcs=reward_funcs,
        rows=rows or [{"prompt": "a b", "n": 1}, {"prompt": "c d", "n": 2}],
        max_steps=2,
        **options,
    )
    under_test.train()
    return under_test


def test_what_a_reward_function_receives(tmp_path: Path) -> None:
    given: dict[str, Any] = {}

    def reward(**kwargs: Any) -> list[float]:
        given.update(kwargs)
        return [1.0, 2.0, 3.0, 4.0]

    under_test = _one_rollout(tmp_path, reward)
    assert given.keys() == {"prompts", "completions", "completion_ids", "n"}
    assert given["completions"] == ["a b", "a a b", "b b b b", ""]
    assert given["completion_ids"] == [
        [rollouts.VOCABULARY.index(word) for word in text.split()]
        for text in ("a b <eos>", "a <user> a b", "b b b b", "<eos>")
    ]
    expected = [("a b", 1)] * 2 + [("c d", 2)] * 2
    pairs = list(zip(given["prompts"], given["n"], strict=True))
    assert pairs in (expected, expected[::-1])
    update = under_test.seen[0]["rollout"].updates[0]
    assert update.advantages.tolist() == [-0.5, 0.5, -0.5, 0.5]
    assert update.counted[:, -LENGTH:].sum(1).tolist() == [3, 4, 4, 1]


def test_a_prompt_of_messages(tmp_path: Path) -> None:
    given: dict[str, Any] = {}

    def reward(**kwargs: Any) -> list[float]:
        given.update(kwargs)
        return [0.0] * 4

    message = [{"role": "user", "content": "a b"}]
    under_test = _one_rollout(tmp_path, reward, [{"prompt": message}] * 2)
    assert given["prompts"] == [message] * 4
    assert given["completions"][0] == [{"role": "assistant", "content": "a b"}]
    ids = under_test.seen[0]["rollout"].input_ids[0, :-LENGTH].tolist()
    words = ["<user>", "a", "b", "<assistant>"]
    assert ids == [rollouts.VOCABULARY.index(word) for word in words]


def test_the_weighted_sum_skips_what_does_not_apply(tmp_path: Path) -> None:
    def first(**_: Any) -> list[float | None]:
        return [1.0, None, 3.0, 1.0]

    def second(**_: Any) -> list[float | None]:
        return [None, 2.0, 1.0, 5.0]

    under_test = _one_rollout(tmp_path, [first, second], reward_weights=[2.0, 0.5])
    # 2, 1 | 6.5, 4.5
    update = under_test.seen[0]["rollout"].updates[0]
    assert update.advantages.tolist() == [0.5, -0.5, 1.0, -1.0]
    logged = under_test.state.log_history[0]
    assert logged["rewards/first"] == pytest.approx(5 / 3)
    assert logged["rewards/second"] == pytest.approx(8 / 3)
    assert logged["reward"] == pytest.approx(3.5)
    assert logged["reward_std"] == pytest.approx((math.sqrt(0.5) + math.sqrt(2)) / 2)
    assert logged["zero_std_ratio"] == 0
    assert logged["completion_length"] == pytest.approx(3.0)
    assert logged["clip_ratio"] == 0  # The ratio is 1 in the first update.
    assert "kl" not in logged
    # Nothing of a rollout is logged twice.
    assert "reward" not in under_test.state.log_history[1]
    assert "clip_ratio" in under_test.state.log_history[1]


def test_logged_values_are_means_since_the_last_log(tmp_path: Path) -> None:
    values = iter([[0.0, 0.0, 0.0, 0.0], [1.0, 3.0, 2.0, 2.0]])

    def reward(**_: Any) -> list[float]:
        return next(values)

    under_test = trainer(tmp_path, reward_funcs=reward, logging_steps=4, max_steps=4)
    under_test.train()
    logged = under_test.state.log_history[0]
    assert logged["reward"] == 1.0
    assert logged["zero_std_ratio"] == 0.75


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([1.0], "reward gave 1 values for 4 completions"),
        ([1.0, 2.0, float("nan"), 1.0], "reward gave a value that is not finite"),
        ([1.0, None, 1.0, 1.0], "every reward function gave None"),
    ],
)
def test_reward_values_that_are_refused(
    values: list[float | None], message: str, tmp_path: Path
) -> None:
    def reward(**_: Any) -> list[float | None]:
        return values

    with pytest.raises(ValueError, match=message):
        _one_rollout(tmp_path, reward)


# --- with Trainer -------------------------------------------------------------------


class SaveAt(TrainerCallback):
    def __init__(self, step: int) -> None:
        self.step = step

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        control.should_save = state.global_step == self.step


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_resumed_run_is_the_uninterrupted_one(
    algorithm: Algorithm, tmp_path: Path
) -> None:
    options = {
        "max_steps": 12,
        "save_strategy": "steps",
        "save_steps": 6,
        "gradient_accumulation_steps": 2,
    }
    whole = trainer(tmp_path, algorithm, **options)
    whole.train()
    # Eight prompts in blocks of four: step 6 is inside the second epoch.
    resumed = trainer(tmp_path, algorithm, **options)
    resumed.train(resume_from_checkpoint=str(tmp_path / "checkpoint-6"))
    assert [each["step"] for each in resumed.seen] == [
        step for step in range(6, 12) for _ in range(2)
    ]
    for ours, theirs in zip(resumed.seen, whole.seen[12:], strict=True):
        assert torch.equal(ours["rollout"].input_ids, theirs["rollout"].input_ids)
        assert_same(ours["loss"], theirs["loss"], "loss")
    for name, value in whole.trained.state_dict().items():
        assert_same(resumed.trained.state_dict()[name], value, name)


class SwitchedByTraining(LLaDAModelLM):
    """Computes with another implementation from the first ``train()`` on, as
    transformers' models on a GPU do when they were loaded on the CPU and the
    package ``kernels`` is installed: layers are replaced when the mode
    changes, for the device that the weights are on at that time."""

    switched = False

    def train(self, mode: bool = True) -> "SwitchedByTraining":
        self.switched = self.switched or mode
        return super().train(mode)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        output = super().forward(*args, **kwargs)
        if self.switched:
            assert output.logits is not None
            output.logits = output.logits.flip(-1)
        return output


def test_a_resumed_run_generates_with_the_implementation_of_the_whole_run(
    tmp_path: Path,
) -> None:
    def network() -> SwitchedByTraining:
        model = SwitchedByTraining(rollouts.model().config)
        model.load_state_dict(rollouts.model().state_dict())
        model.switched = False
        return model.eval()

    options = {"max_steps": 4, "save_strategy": "steps", "save_steps": 2}
    whole = trainer(tmp_path, WD1(), model=network(), **options)
    whole.train()
    resumed = trainer(tmp_path, WD1(), model=network(), **options)
    resumed.train(resume_from_checkpoint=str(tmp_path / "checkpoint-2"))
    for ours, theirs in zip(resumed.seen, whole.seen[2:], strict=True):
        assert_same(
            ours["rollout"].input_ids, theirs["rollout"].input_ids, "completions"
        )
        assert_same(ours["loss"], theirs["loss"], "loss")


def test_checkpoints_of_whole_epochs_can_be_resumed(tmp_path: Path) -> None:
    """Nine prompts in blocks of two: one is left out, and an epoch is four
    rollouts of three steps."""
    options: dict[str, Any] = {
        "rows": rollouts.prompts(9),
        "max_steps": -1,
        "num_train_epochs": 2,
        "updates_per_rollout": 3,
        "save_strategy": "epoch",
    }
    whole = trainer(tmp_path, **options)
    whole.train()
    names = {path.name for path in tmp_path.glob("checkpoint-*")}
    assert names == {"checkpoint-12", "checkpoint-24"}
    resumed = trainer(tmp_path, **options)
    resumed.train(resume_from_checkpoint=str(tmp_path / "checkpoint-12"))
    assert [each["step"] for each in resumed.seen] == list(range(12, 24))
    for name, value in whole.trained.state_dict().items():
        assert_same(resumed.trained.state_dict()[name], value, name)


def test_resuming_inside_a_rollout_is_refused(tmp_path: Path) -> None:
    trainer(tmp_path, callbacks=[SaveAt(3)]).train()
    with pytest.raises(ValueError, match="step 3 is inside a rollout"):
        trainer(tmp_path).train(resume_from_checkpoint=str(tmp_path / "checkpoint-3"))


def test_training_again_starts_with_a_new_rollout(tmp_path: Path) -> None:
    under_test = trainer(tmp_path, max_steps=2)
    under_test.train()
    under_test.train()
    made = [each["rollout"] for each in under_test.seen]
    assert made[0] is made[1] and made[2] is made[3] and made[0] is not made[2]


def test_the_evaluation_callback_and_a_task_as_reward(tmp_path: Path) -> None:
    tokenizer: Any = rollouts.tokenizer()
    task = CountdownPrompted(
        [([1, 2], 3), ([2, 2], 4)],
        tokenizer=tokenizer,
        gen_length=LENGTH,
        system_prompt="a",
        prefill="",
    )
    rows = [{"prompt": task.prompt_text(e), **e} for e in task.examples()]
    under_test = trainer(
        tmp_path,
        rows=rows,
        reward_funcs=task_reward(task, "correct"),
        callbacks=[
            EvaluationTrainerCallback(
                {"countdown": task},
                name="during",
                every_n_steps=2,
                seed=0,
                sampler=LLaDASampler(2),
                batch_size=2,
                pad_token_id=PAD,
            )
        ],
    )
    under_test.train()
    history = under_test.state.log_history
    assert sum("rewards/correct" in entry for entry in history) == 2
    assert sum(any(k.startswith("eval/") for k in entry) for entry in history) == 2


def test_the_arguments_and_algorithms_parse_from_a_command_line(
    tmp_path: Path,
) -> None:
    types: list[Any] = [DiffusionRLArguments, DiffuGRPO]
    parsed: tuple[Any, ...] = HfArgumentParser(types).parse_args_into_dataclasses(
        f"--output_dir {tmp_path} --num_generations 4 --use_cpu "
        "--reward_weights 1 0.5 --kl_coef 0.01".split()
    )
    arguments, algorithm = parsed
    assert arguments.num_generations == 4
    assert arguments.reward_weights == [1.0, 0.5]
    assert algorithm == DiffuGRPO(kl_coef=0.01)


def test_the_default_arguments(tmp_path: Path) -> None:
    arguments = DiffusionRLArguments(output_dir=str(tmp_path), use_cpu=True)
    assert arguments.num_generations == 6
    assert arguments.updates_per_rollout == 12
    assert arguments.max_completion_length == 256
    assert arguments.reward_weights is None
    assert arguments.remove_unused_columns is False
    assert arguments.per_device_train_batch_size == 6
    assert arguments.save_steps == 480


def test_a_trainer_without_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # The default output_dir is relative.
    under_test = DiffusionRLTrainer(
        rollouts.model(),
        llada_method(mask_token_id=MASK),
        GRPO,
        sampler=rollouts.sampler(),
        reward_funcs=rollouts.share_of_a,
        train_dataset=rollouts.prompts(8),
        processing_class=rollouts.tokenizer(),
    )
    # Each of the eight prompts fills a rollout.
    assert len(under_test.get_train_dataloader()) == 8 * 12


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_the_reward_rises(algorithm: Algorithm, tmp_path: Path) -> None:
    """Fifteen rollouts raise the share of one word from about one in fifteen.
    The margin of 0.5 was set after trying seeds 7, 8 and 9, which
    this test does not use; they rose by more than 0.8 in as many rollouts
    of a run twice as long. Those of coupled-GRPO rose by more than 0.7 in a run
    of this length."""
    under_test = trainer(
        tmp_path,
        algorithm,
        rows=rollouts.prompts(40),
        seed=11,
        max_steps=30,
        per_device_train_batch_size=32,
        num_generations=8,
    )
    under_test.train()
    rewards = [e["reward"] for e in under_test.state.log_history if "reward" in e]
    assert len(rewards) == 15
    assert sum(rewards[-3:]) / 3 > rewards[0] + 0.5


# --- refusals ---------------------------------------------------------------------


class Rows(torch.utils.data.IterableDataset[dict[str, Any]]):
    def __iter__(self) -> Any:
        return iter(rollouts.prompts(8))


async def _async_reward(**_: Any) -> list[float]:
    return []


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"algorithm": "d1"}, TypeError, "algorithm must be"),
        ({"algorithm": DiffuGRPO()}, ValueError, "not a PeftModel"),
        ({"algorithm": CoupledGRPO()}, ValueError, "not a PeftModel"),
        ({"sampler": "llada"}, TypeError, "sampler must be"),
        ({"sampler": rollouts.sampler(0.0)}, ValueError, "temperature is 0"),
        ({"reward_funcs": []}, ValueError, "reward_funcs is empty"),
        ({"reward_funcs": [1]}, TypeError, "must be a callable"),
        ({"reward_funcs": _async_reward}, TypeError, "not async"),
        ({"reward_funcs": [rollouts.share_of_a] * 2}, ValueError, "must differ"),
        ({"reward_weights": [1.0, 2.0]}, ValueError, "2 weights for 1"),
        ({"reward_weights": [float("nan")]}, ValueError, "must be finite"),
        ({"reward_weights": [float("inf")]}, ValueError, "must be finite"),
        ({"per_device_train_batch_size": 3}, ValueError, "multiple of num_gener"),
        ({"max_steps": 3}, ValueError, "max_steps counts optimizer steps"),
        ({"max_steps": 0}, ValueError, "max_steps counts optimizer steps"),
        (
            {"max_steps": -1, "num_train_epochs": 1.5},
            ValueError,
            "num_train_epochs must be a whole number",
        ),
        ({"ignore_data_skip": True}, ValueError, "ignore_data_skip"),
        (
            {"save_strategy": "steps", "save_steps": 3},
            ValueError,
            "save_steps must be a multiple",
        ),
        (
            {"save_strategy": "steps", "save_steps": 0.5},
            ValueError,
            "save_steps must be a multiple",
        ),
        ({"remove_unused_columns": True}, ValueError, "remove_unused_columns"),
        ({"auto_find_batch_size": True}, ValueError, "auto_find_batch_size"),
        ({"eval_strategy": "steps", "eval_steps": 2}, ValueError, "eval_strategy"),
        (
            {"train_sampling_strategy": "sequential"},
            ValueError,
            "train_sampling_strategy",
        ),
        (
            {"accelerator_config": {"split_batches": True}},
            ValueError,
            "split_batches",
        ),
        ({"callbacks": [EMATrainerCallback(0.9)]}, ValueError, "EMATrainerCallback"),
        ({"callbacks": [EMATrainerCallback]}, ValueError, "EMATrainerCallback"),
        ({"rows": Rows()}, ValueError, "iterable datasets"),
        ({"rows": [{"text": "a"}] * 8}, ValueError, "needs a column 'prompt'"),
        (
            {"rows": [{"prompt": "a", "completions": 1}] * 8},
            ValueError,
            "columns completions of train_dataset",
        ),
        ({"rows": rollouts.prompts(1)}, ValueError, "one rollout takes 2 prompts"),
        ({"torch_compile": True}, ValueError, "torch_compile"),
        (
            {"method": sedd_uniform_method(vocab_size=15)},
            IncompatibleComponentsError,
            "does not mask tokens",
        ),
    ],
)
def test_what_is_not_supported_is_refused(
    options: dict[str, Any], error: type[Exception], message: str, tmp_path: Path
) -> None:
    options = dict(options)
    algorithm = options.pop("algorithm", GRPO)
    with pytest.raises(error, match=message):
        trainer(tmp_path, algorithm, **options)


@pytest.mark.parametrize("callback", [EMATrainerCallback(0.9), EMATrainerCallback])
def test_an_ema_callback_added_later_is_refused(callback: Any, tmp_path: Path) -> None:
    under_test = trainer(tmp_path)
    with pytest.raises(ValueError, match="EMATrainerCallback"):
        under_test.add_callback(callback)
    callbacks = under_test.callback_handler.callbacks
    assert not any(isinstance(each, EMATrainerCallback) for each in callbacks)


def test_plain_training_arguments_are_refused(tmp_path: Path) -> None:
    from transformers import TrainingArguments

    plain = TrainingArguments(output_dir=str(tmp_path), use_cpu=True)
    with pytest.raises(TypeError, match="args must be DiffusionRLArguments"):
        trainer(tmp_path, args=plain)


@pytest.mark.parametrize("name", ["pad_token_id", "eos_token_id"])
def test_a_tokenizer_without_a_needed_token_is_refused(
    name: str, tmp_path: Path
) -> None:
    tokenizer = rollouts.tokenizer()
    setattr(tokenizer, name.removesuffix("_id"), None)
    with pytest.raises(ValueError, match=f"has no {name}"):
        DiffusionRLTrainer(
            rollouts.model(),
            llada_method(mask_token_id=MASK),
            GRPO,
            rollouts.arguments(tmp_path),
            sampler=rollouts.sampler(),
            reward_funcs=rollouts.share_of_a,
            train_dataset=rollouts.prompts(8),
            processing_class=tokenizer,
        )


@pytest.mark.parametrize("name", ["is_deepspeed_enabled", "is_fsdp_enabled"])
def test_deepspeed_and_fsdp_are_refused(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither is set up here: ``Trainer``'s flag is set after it has built the
    accelerator."""
    create = Trainer.create_accelerator_and_postprocess

    def flagged(self: Trainer) -> None:
        create(self)
        setattr(self, name, True)

    monkeypatch.setattr(Trainer, "create_accelerator_and_postprocess", flagged)
    with pytest.raises(ValueError, match="DeepSpeed or FSDP"):
        trainer(tmp_path)


def test_a_sampler_that_stops_at_the_end_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="stopped at the end-of-sequence"):
        trainer(tmp_path, sampler=Scripted(COMPLETIONS, lengths=True)).train()


def test_evaluating_through_trainer_is_refused(tmp_path: Path) -> None:
    under_test = trainer(tmp_path)
    rows: Any = rollouts.prompts(4)
    for call in (under_test.evaluate, under_test.predict):
        with pytest.raises(NotImplementedError, match="EvaluationTrainerCallback"):
            call(rows)


def test_a_loss_that_is_not_finite_stops_the_run(tmp_path: Path) -> None:
    network = rollouts.model()
    under_test = trainer(tmp_path, WD1(), model=network, sampler=Scripted(COMPLETIONS))
    with torch.no_grad():
        next(network.parameters()).fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="the loss is nan at optimizer step 0"):
        under_test.train()


def test_one_completion_of_a_prompt_has_no_baseline(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="num_generations must be at least 2, got 1"):
        rollouts.arguments(tmp_path, num_generations=1)


@pytest.mark.parametrize(
    "name", ["num_generations", "updates_per_rollout", "max_completion_length"]
)
def test_arguments_out_of_range_are_refused(name: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=name):
        rollouts.arguments(tmp_path, **{name: 0})


# --- two processes: DDP on the CPU --------------------------------------------------


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("rl_trainer_ddp_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.ddp
@pytest.mark.parametrize("name", ["grpo", "coupled"])
def test_two_processes_train_on_the_mean_of_their_gradients(
    name: str, tmp_path: Path
) -> None:
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    for variable in ("MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK", "RANK", "WORLD_SIZE"):
        environment.pop(variable, None)
    launcher = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    command = [*launcher, "--nproc_per_node", "2", str(SCRIPT), str(tmp_path), name]
    result = run_sessions(
        {"launcher": command}, output=tmp_path, seconds=300, env=environment
    )["launcher"]
    assert result.returncode == 0, result.stderr[-4000:]
    script = _script()
    runs = [torch.load(tmp_path / f"rank{rank}.pt") for rank in (0, 1)]
    assert [len(run["steps"]) for run in runs] == [script.STEPS] * 2
    prompts = [set(run["indices"]) for run in runs]
    assert len(prompts[0]) == len(prompts[1]) == script.STEPS // 2 * 2
    assert not prompts[0] & prompts[1]
    method = llada_method(mask_token_id=MASK)
    for index in range(script.STEPS):
        steps = [run["steps"][index] for run in runs]
        gradients = []
        for step in steps:
            assert step["model"] == "DistributedDataParallel"
            network = rollouts.model()
            network.load_state_dict(step["weights"])
            ids, update = step["input_ids"], step["fields"]
            counted = rollouts.counted(ids)
            log_probs = response_log_probs(
                method.bind(network), ids, script.views(step)
            )
            loss = grpo_loss(
                log_probs,
                update["old"],
                update["advantages"],
                counted,
                clip_epsilon=0.5,
            )
            loss.backward()
            gradients.append({n: p.grad for n, p in network.named_parameters()})
        assert not torch.equal(steps[0]["input_ids"], steps[1]["input_ids"])
        for key, value in steps[0]["gradients"].items():
            assert_same(value, steps[1]["gradients"][key], f"{index}/{key}")
            first, second = gradients[0][key], gradients[1][key]
            assert first is not None and second is not None
            torch.testing.assert_close(
                value, (first + second) / 2, rtol=1e-4, atol=1e-6
            )
    for key, value in runs[0]["final"].items():
        assert_same(value, runs[1]["final"][key], key)
    # Both log the mean over the processes.
    logged = [[e.get("reward") for e in run["log_history"]] for run in runs]
    assert logged[0] == logged[1]
    own = [run["rewards"] for run in runs]
    assert own[0] != own[1]
    means = [r for r in logged[0] if r is not None]
    for i, mean in enumerate(means):
        both = own[0][i] + own[1][i]
        assert mean == pytest.approx(sum(both) / len(both))
