"""Train the tiny LLaDA with ``DiffusionRLTrainer`` in each process that
torch's launcher started (CPU, gloo, two processes), and save, from each
process, what the test compares.

Usage: python -m torch.distributed.run --standalone --nproc_per_node 2
rl_trainer_ddp_script.py OUTPUT_DIRECTORY ALGORITHM. Each process writes
``rank<r>.pt``: for every step, its rollout, views and weights, and the
synchronised gradients; the prompts' indices and the rewards of its rollouts;
the logs and the final weights.
"""

import sys
from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dlmkit.methods import llada_method  # noqa: E402
from dlmkit.rl import CoupledGRPO, DiffuGRPO, MaskedView  # noqa: E402
from dlmkit.types import DiffusionState  # noqa: E402
from tests.support import rollouts  # noqa: E402

STEPS = 4
ALGORITHMS = {"grpo": DiffuGRPO(kl_coef=0), "coupled": CoupledGRPO(kl_coef=0)}


def views(step: dict[str, Any]) -> list[MaskedView]:
    """The views of a saved step."""
    return [
        MaskedView(
            state=DiffusionState(
                x=fields["x"], t=fields["t"], attention_mask=fields["attention_mask"]
            ),
            weight=fields["weight"],
        )
        for fields in step["views"]
    ]


class Gradients(TrainerCallback):
    """Copies the synchronised gradients before every optimizer step."""

    def __init__(self) -> None:
        self.steps: list[dict[str, torch.Tensor]] = []

    def on_pre_optimizer_step(
        self, args: Any, state: Any, control: Any, **kwargs: Any
    ) -> None:
        self.steps.append(
            {
                name: parameter.grad.detach().clone()
                for name, parameter in kwargs["model"].named_parameters()
                if parameter.grad is not None
            }
        )


def main(output: Path, algorithm: str) -> None:
    indices: list[int] = []
    rewards: list[list[float]] = []

    def reward(*, completions: list[str], index: list[int], **_: Any) -> list[float]:
        indices.extend(index)
        rewards.append(rollouts.share_of_a(completions=completions))
        return rewards[-1]

    gradients = Gradients()
    arguments = rollouts.arguments(
        output / "out",
        max_steps=STEPS,
        # Not clipped, so that the gradients before the optimizer step are
        # the synchronised ones as computed.
        max_grad_norm=0.0,
        ddp_backend="gloo",
    )
    trainer = rollouts.Recording(
        rollouts.model(),
        llada_method(mask_token_id=rollouts.MASK),
        ALGORITHMS[algorithm],
        arguments,
        sampler=rollouts.sampler(),
        reward_funcs=reward,
        train_dataset=rollouts.prompts(20),
        processing_class=rollouts.tokenizer(),
        callbacks=[gradients],
    )
    trainer.train()
    steps = []
    for seen, synchronised in zip(trainer.seen, gradients.steps, strict=True):
        rollout, index = seen["rollout"], seen["update"]
        update = rollout.updates[index]
        steps.append(
            {
                "model": seen["model"],
                "weights": seen["weights"],
                "input_ids": rollout.input_ids,
                "views": [
                    {
                        "x": view.state.x,
                        "t": view.state.t,
                        "attention_mask": view.state.attention_mask,
                        "weight": view.weight,
                    }
                    for view in rollout.views[index]
                ],
                "fields": {"old": update.old, "advantages": update.advantages},
                "gradients": synchronised,
            }
        )
    torch.save(
        {
            "steps": steps,
            "indices": indices,
            "rewards": rewards,
            "log_history": trainer.state.log_history,
            "final": trainer.trained.state_dict(),
        },
        output / f"rank{arguments.process_index}.pt",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
