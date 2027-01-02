"""``DiffusionRLTrainer`` with a LoRA adapter on a tiny random LLaDA (CPU,
float32): the reference policy of the KL penalty is the base model; the loss
and its gradient, KL penalty included, are those assembled by hand; the
policies it is compared with are computed without dropout; only the adapter is
trained and saved; a resumed run is the uninterrupted one."""

from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers import TrainerCallback

pytest.importorskip("accelerate")

from peft import LoraConfig, PeftModel, get_peft_model

from dlmkit.functional.policy import group_advantages, grpo_loss
from dlmkit.methods import dream_method, llada_method
from dlmkit.rl import WD1, CoupledGRPO, DiffuGRPO, response_log_probs
from dlmkit.rl._algorithms import Algorithm
from dlmkit.samplers import DreamSampler
from tests.support import rollouts
from tests.support.comparisons import assert_same
from tests.support.rollouts import LENGTH, MASK, VOCABULARY, Recording

pytestmark = pytest.mark.filterwarnings("error")


def adapted(dropout: float = 0.0, base: Any = None) -> PeftModel:
    base = rollouts.model() if base is None else base
    config = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=dropout, target_modules=["q_proj", "v_proj"]
    )
    model = get_peft_model(base, config)
    assert isinstance(model, PeftModel)
    return model


def trainer(
    work: Path, algorithm: Algorithm, model: PeftModel, **options: Any
) -> Recording:
    return Recording(
        model,
        llada_method(mask_token_id=MASK),
        algorithm,
        rollouts.arguments(work, **options),
        sampler=rollouts.sampler(),
        reward_funcs=rollouts.share_of_a,
        train_dataset=rollouts.prompts(8),
        processing_class=rollouts.tokenizer(),
    )


def test_the_reference_is_the_base_model(tmp_path: Path) -> None:
    under_test = trainer(tmp_path, DiffuGRPO(kl_coef=0.5), adapted())
    under_test.train()
    base = llada_method(mask_token_id=MASK).bind(rollouts.model().eval())
    for each in under_test.seen:
        rollout, index = each["rollout"], each["update"]
        with torch.no_grad():
            expected = response_log_probs(base, rollout.input_ids, rollout.views[index])
        assert_same(rollout.updates[index].reference, expected, "reference")
    # The new adapter is zero, so the KL is 0 in the first update only.
    logged = [entry["kl"] for entry in under_test.state.log_history if "kl" in entry]
    assert len(logged) == 4
    assert logged[0] == 0
    assert all(value > 0 for value in logged[1:])
    old = under_test.seen[2]["rollout"].updates[0]
    assert not torch.equal(old.old, old.reference)


class Gradients(TrainerCallback):
    """Keeps the gradients of every optimizer step."""

    def __init__(self) -> None:
        self.kept: list[dict[str, Tensor]] = []

    def on_pre_optimizer_step(
        self, args: Any, state: Any, control: Any, **kwargs: Any
    ) -> None:
        parameters = kwargs["model"].named_parameters()
        self.kept.append(
            {n: p.grad.clone() for n, p in parameters if p.grad is not None}
        )


@pytest.mark.parametrize(
    "algorithm",
    [DiffuGRPO(kl_coef=0.5), CoupledGRPO(kl_coef=0.5)],
    ids=lambda a: type(a).__name__,
)
def test_the_loss_and_gradient_with_the_kl_penalty(
    algorithm: Algorithm, tmp_path: Path
) -> None:
    """Assembled from the recorded weights and completions, with three
    networks: the current policy, the one that began the rollout, and the base
    model without an adapter."""
    under_test = trainer(tmp_path, algorithm, adapted(), max_grad_norm=0)
    gradients = Gradients()
    under_test.add_callback(gradients)
    under_test.train()
    method = llada_method(mask_token_id=MASK)
    base = rollouts.model().eval()
    assert len(under_test.seen) == len(gradients.kept) == 4
    for each, kept in zip(under_test.seen, gradients.kept, strict=True):
        rollout, index = each["rollout"], each["update"]
        ids, views = rollout.input_ids, rollout.views[index]
        first = next(s for s in under_test.seen if s["rollout"] is rollout)
        current, former = adapted().eval(), adapted().eval()
        current.load_state_dict(each["weights"])
        former.load_state_dict(first["weights"])
        counted = rollouts.counted(ids)
        rewards = ((ids == VOCABULARY.index("a")) & counted).sum(1) / LENGTH
        advantages = group_advantages(rewards, 2)
        if isinstance(algorithm, CoupledGRPO):  # Leave-one-out, for two.
            advantages = 2 * advantages
        log_probs = response_log_probs(method.bind(current), ids, views)
        with torch.no_grad():
            old = response_log_probs(method.bind(former), ids, views)
            reference = response_log_probs(method.bind(base), ids, views)
        losses = [
            grpo_loss(
                log_probs,
                old,
                advantages,
                counted,
                clip_epsilon=0.5,
                ref_log_probs=reference,
                kl_coef=coefficient,
            )
            for coefficient in (0.5, 0.0)
        ]
        torch.testing.assert_close(each["loss"], losses[0].detach())
        names = [n for n, p in current.named_parameters() if p.requires_grad]
        parameters = [p for p in current.parameters() if p.requires_grad]
        with_kl, without = (
            torch.autograd.grad(loss, parameters, retain_graph=True) for loss in losses
        )
        assert set(names) == kept.keys()
        for name, expected in zip(names, with_kl, strict=True):
            torch.testing.assert_close(kept[name], expected, msg=name)
        if each["step"]:  # The adapter is no longer zero: the penalty counts.
            assert (losses[0] - losses[1]).item() > 1e-5
            assert any(
                not torch.allclose(a, b, rtol=1e-2)
                for a, b in zip(with_kl, without, strict=True)
            )


def test_coupled_grpo_with_an_adapter_on_the_network_of_diffucoder(
    tmp_path: Path,
) -> None:
    def alternate(**_: Any) -> list[float]:
        return [0.0, 1.0] * 2  # Every rollout gives a gradient.

    method = dream_method(mask_token_id=MASK)
    under_test = Recording(
        adapted(base=rollouts.dream_model()),
        method,
        CoupledGRPO(),
        rollouts.arguments(tmp_path),
        sampler=DreamSampler(4, eps=1e-12, algorithm="entropy", top_p=0.95),
        reward_funcs=alternate,
        train_dataset=rollouts.prompts(8),
        processing_class=rollouts.tokenizer(),
    )
    under_test.train()
    base = method.bind(rollouts.dream_model().eval())
    for each in under_test.seen:
        rollout, index = each["rollout"], each["update"]
        with torch.no_grad():
            expected = response_log_probs(base, rollout.input_ids, rollout.views[index])
        assert_same(rollout.updates[index].reference, expected, "reference")
    logged = [entry["kl"] for entry in under_test.state.log_history if "kl" in entry]
    assert logged[0] == 0
    assert all(value > 0 for value in logged[1:])


def test_the_old_policy_has_no_dropout_and_the_current_one_has(tmp_path: Path) -> None:
    under_test = trainer(tmp_path, DiffuGRPO(kl_coef=0), adapted(dropout=0.5))
    under_test.train()
    each = under_test.seen[2]  # The first update of the second rollout.
    rollout = each["rollout"]
    fresh = adapted(dropout=0.5)
    fresh.load_state_dict(each["weights"])
    bound = llada_method(mask_token_id=MASK).bind(fresh.eval())
    with torch.no_grad():
        expected = response_log_probs(bound, rollout.input_ids, rollout.views[0])
    assert_same(rollout.updates[0].old, expected, "old")
    assert not torch.equal(each["log_probs"], expected)


def test_the_calls_of_the_model(tmp_path: Path) -> None:
    """Two sampling steps for each rollout; the old, the reference and the
    current policy once for each update, the reference alone without the
    adapter."""
    model = adapted()
    calls: list[tuple[bool, bool]] = []
    module = next(m for n, m in model.named_modules() if n.endswith("q_proj"))
    module.register_forward_hook(
        lambda m, *_: calls.append((torch.is_grad_enabled(), m.disable_adapters))
    )
    trainer(tmp_path, DiffuGRPO(), model, updates_per_rollout=4).train()
    assert calls.count((False, False)) == 2 + 4
    assert calls.count((False, True)) == 4
    assert calls.count((True, False)) == 4


@pytest.mark.parametrize(
    "algorithm", [DiffuGRPO(), WD1(), CoupledGRPO()], ids=lambda a: type(a).__name__
)
def test_only_the_adapter_is_trained_and_saved_and_a_run_resumes(
    algorithm: Algorithm, tmp_path: Path
) -> None:
    options: dict[str, Any] = {"save_strategy": "steps", "save_steps": 2}
    whole = trainer(tmp_path, algorithm, adapted(0.1), **options)
    before = {k: v.clone() for k, v in whole.trained.state_dict().items()}
    whole.train()
    after = whole.trained.state_dict()
    changed = {name for name in before if not torch.equal(before[name], after[name])}
    assert changed == {name for name in before if "lora_" in name}
    saved = load_file(tmp_path / "checkpoint-2" / "adapter_model.safetensors")
    assert saved and all("lora_" in name for name in saved)
    resumed = trainer(tmp_path, algorithm, adapted(0.1), **options)
    resumed.train(resume_from_checkpoint=str(tmp_path / "checkpoint-2"))
    assert [each["step"] for each in resumed.seen] == [2, 3]
    for name, value in resumed.trained.state_dict().items():
        assert_same(value, after[name], name)
