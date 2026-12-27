"""Train a model through ``DiffusionTrainer`` for three optimizer steps
in each process that torch's launcher started (CPU, gloo, two processes),
and save, from each process, what the test compares: the Transformer with
MDLM (``transformer``), or the publisher-named LLaDA (``llada``), Dream
(``dream``), MDLM (``mdlm``), BD3-LM (``bd3lm``) or Nemotron-Labs-Diffusion
(``nemotron``), or a family of
``tests/support/bound_families.py``, with its method.

Usage: python -m torch.distributed.run --standalone --nproc_per_node 2
trainer_ddp_script.py MODEL OUTPUT_DIRECTORY [--all-used], the last with
``ddp_find_unused_parameters=False``, which ELF needs. Each process writes
``rank<r>.pt``: for every step, the model that ``compute_loss`` received
(its class), the batch, torch's CPU generator state when the loss starts
drawing, the weights before the step and the synchronised gradients before
the optimizer step; the number of calls of the wrapper's ``forward``; and
the final weights. The test rebuilds each process's loss alone from them.
"""

import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import Dataset
from transformers import TrainerCallback, TrainingArguments

from dlmkit.methods.method import DiffusionMethod
from dlmkit.methods.presets import (
    bd3lm_method,
    dream_method,
    llada_method,
    mdlm_method,
    nemotron_diffusion_method,
)
from dlmkit.models import TransformerConfig, TransformerModel
from dlmkit.models.ddit.configuration_published_ddit import BD3LMConfig, MDLMConfig
from dlmkit.models.ddit.modeling_published_ddit import BD3LM, MDLM
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.models.llada.modeling_llada import LLaDAModelLM
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronLabsDiffusionModel,
)
from dlmkit.training import DiffusionCollator, StepSeedCallback
from dlmkit.training._diffusion_trainer import DiffusionTrainer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.support import bound_families as families  # noqa: E402

STEPS = 3
SEED = 13
VOCAB = 16
MASK = VOCAB - 1


SHARED = ("sedd", "sedd_uniform", "udlm", "gaussian", "embedding_flow", "elf")
"""The kinds built by ``bound_families``; the others are built here."""

DDIT: dict[str, Any] = {
    "vocab_size": VOCAB, "hidden_dim": 16, "n_blocks": 1, "n_heads": 2,
    "cond_dim": 8, "dropout": 0.1,
}  # fmt: skip
BLOCK = 4
TIME_RANGE = {"sampling_eps_min": 0.45, "sampling_eps_max": 0.95, "var_min": True}


def build(kind: str) -> nn.Module:
    torch.manual_seed(0)
    if kind in SHARED:
        return families.bound(kind, dropout=0.1).network
    if kind == "llada":
        return LLaDAModelLM(
            LLaDAConfig(
                d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, mlp_hidden_size=24,
                embedding_size=VOCAB, vocab_size=VOCAB, max_sequence_length=64,
                mask_token_id=MASK, pad_token_id=0, eos_token_id=1,
            )
        )  # fmt: skip
    if kind == "dream":
        return DreamModel(
            DreamConfig(
                vocab_size=VOCAB, hidden_size=16, intermediate_size=24,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                max_position_embeddings=64, mask_token_id=MASK, pad_token_id=0,
                bos_token_id=1, eos_token_id=1, use_cache=True,
            )
        )  # fmt: skip
    if kind == "nemotron":
        return NemotronLabsDiffusionModel(
            NemotronLabsDiffusionConfig(
                vocab_size=VOCAB, hidden_size=16, intermediate_size=24,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                head_dim=8, max_position_embeddings=64, mask_token_id=MASK,
                pad_token_id=0, bos_token_id=2, eos_token_id=1,
                rope_parameters={
                    "rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0,
                    "original_max_position_embeddings": 4,
                    "llama_4_scaling_beta": 0.1,
                },
            )
        )  # fmt: skip
    if kind == "mdlm":
        return drawn(MDLM(MDLMConfig(**DDIT)))
    if kind == "bd3lm":
        return drawn(BD3LM(BD3LMConfig(**DDIT, block_size=BLOCK, **TIME_RANGE)))
    config = TransformerConfig(
        vocab_size=VOCAB, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8,
        dropout=0.0,
    )  # fmt: skip
    return TransformerModel(config)


def drawn(model: nn.Module) -> nn.Module:
    """The model with every parameter drawn at random. A new DDiT has output
    and modulation weights of zero, with which most gradients of its first
    step are zero."""
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.2)
    return model


def method(kind: str) -> DiffusionMethod:
    if kind in SHARED:
        # Building seeds the default generator, as below.
        with torch.random.fork_rng(devices=[]):
            return families.bound(kind).method
    if kind == "bd3lm":
        # Building seeds the default generator, from which a loss may be
        # about to draw.
        with torch.random.fork_rng(devices=[]):
            model = build(kind)
        assert isinstance(model, BD3LM)
        return bd3lm_method(
            mask_token_id=MASK,
            block_size=model.config.block_size,
            time_range=model.time_range(),
        )
    if kind == "llada":
        return llada_method(mask_token_id=MASK)
    if kind == "dream":
        return dream_method(mask_token_id=MASK)
    if kind == "nemotron":
        return nemotron_diffusion_method(mask_token_id=MASK)
    return mdlm_method(mask_token_id=MASK)


class Rows(Dataset[dict[str, list[int]]]):
    """Sixteen sequences of different lengths: each process reads its own
    half of every global batch. For BD3-LM the lengths are whole blocks."""

    def __init__(self, kind: str) -> None:
        self.kind = kind

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        length = BLOCK * (1 + index % 3) if self.kind == "bd3lm" else 5 + index % 4
        return {"input_ids": [(3 * index + k) % MASK for k in range(length)]}

    def __len__(self) -> int:
        return 16


def collator() -> DiffusionCollator:
    return DiffusionCollator(pad_token_id=0)


def clone(values: dict[str, Tensor]) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in values.items()}


class Recording(DiffusionTrainer):
    """Records what each loss starts from, then computes it unchanged."""

    def __init__(self, model: nn.Module, *args: Any, **kwargs: Any) -> None:
        super().__init__(model, *args, **kwargs)
        self.unwrapped = model
        self.steps: list[dict[str, Any]] = []
        self.wrapper_calls = 0
        self._hooked: nn.Module | None = None

    def _count(self, module: nn.Module, args: Any, output: Any) -> None:
        self.wrapper_calls += 1

    def compute_loss(self, model: nn.Module, inputs: Any, *args: Any, **kwargs: Any):
        if self._hooked is None:
            model.register_forward_hook(self._count)
            self._hooked = model
        assert model is self._hooked
        self.steps.append(
            {
                "class": type(model).__name__,
                "inputs": clone(inputs),
                "rng_state": torch.get_rng_state(),
                "weights": clone(self.unwrapped.state_dict()),
            }
        )
        return super().compute_loss(model, inputs, *args, **kwargs)


class Gradients(TrainerCallback):
    """Copies the synchronised gradients before every optimizer step."""

    def __init__(self, trainer: list[Recording]) -> None:
        self.trainer = trainer

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any):
        (trainer,) = self.trainer
        trainer.steps[-1]["gradients"] = {
            name: p.grad.detach().clone()
            for name, p in trainer.unwrapped.named_parameters()
            if p.grad is not None
        }


def main(kind: str, output: Path, find_unused: bool | None) -> None:
    arguments = TrainingArguments(
        output_dir=str(output / "out"),
        max_steps=STEPS,
        per_device_train_batch_size=2,
        learning_rate=1e-2,
        # Not clipped, so that the gradients before the optimizer step are
        # the synchronised ones as computed.
        max_grad_norm=0.0,
        seed=SEED,
        use_cpu=True,
        ddp_backend="gloo",
        ddp_find_unused_parameters=find_unused,
        report_to=[],
        save_strategy="no",
        logging_strategy="no",
        disable_tqdm=True,
        dataloader_num_workers=0,
    )
    holder: list[Recording] = []
    trainer = Recording(
        build(kind),
        method(kind),
        arguments,
        train_dataset=Rows(kind),
        data_collator=collator(),
        callbacks=[StepSeedCallback(), Gradients(holder)],
    )
    holder.append(trainer)
    trainer.train()
    torch.save(
        {
            "world_size": arguments.world_size,
            "steps": trainer.steps,
            "wrapper_calls": trainer.wrapper_calls,
            "final": clone(trainer.unwrapped.state_dict()),
        },
        output / f"rank{arguments.process_index}.pt",
    )


if __name__ == "__main__":
    main(
        sys.argv[1],
        Path(sys.argv[2]),
        find_unused=False if "--all-used" in sys.argv[3:] else None,
    )
