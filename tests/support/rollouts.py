"""A tiny LLaDA and a tiny Dream, a word-level tokenizer with a chat template,
prompts and arguments for the tests of ``DiffusionRLTrainer``.

It imports the trainer's module, so accelerate must be installed.
"""

from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from torch import Tensor, nn
from transformers import PreTrainedTokenizerFast

from dlmkit.models import DreamConfig, DreamModel, LLaDAConfig, LLaDAModelLM
from dlmkit.samplers import LLaDASampler, SamplerOutput
from dlmkit.training import DiffusionRLArguments, DiffusionRLTrainer

SPECIAL = ["<pad>", "<eos>", "<mask>", "<user>", "<assistant>"]
WORDS = [*"abcdefghij"]
VOCABULARY = [*SPECIAL, *WORDS]
PAD, EOS, MASK = 0, 1, 2
LENGTH = 4
"""The completions' length."""

TEMPLATE = (
    "{% for m in messages %}<user> {{ m['content'] }} {% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)


def tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(
        models.WordLevel(
            {word: i for i, word in enumerate(VOCABULARY)}, unk_token="<pad>"
        )
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        mask_token="<mask>",
        additional_special_tokens=["<user>", "<assistant>"],
        chat_template=TEMPLATE,
    )


def model(**options: Any) -> LLaDAModelLM:
    torch.manual_seed(0)
    values: dict[str, Any] = {
        "d_model": 16,
        "n_layers": 1,
        "n_heads": 2,
        "mlp_hidden_size": 24,
        "vocab_size": len(VOCABULARY),
        "embedding_size": len(VOCABULARY),
        "max_sequence_length": 64,
        "mask_token_id": MASK,
        "pad_token_id": PAD,
        "eos_token_id": EOS,
        **options,
    }
    return LLaDAModelLM(LLaDAConfig(**values))


def dream_model() -> DreamModel:
    """The network of Dream and DiffuCoder, small and random."""
    torch.manual_seed(0)
    return DreamModel(
        DreamConfig(
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=len(VOCABULARY),
            max_position_embeddings=64,
            mask_token_id=MASK,
            bos_token_id=None,
            eos_token_id=EOS,
            pad_token_id=PAD,
        )
    )


def sampler(temperature: float = 1.0) -> LLaDASampler:
    return LLaDASampler(2, temperature=temperature)


def prompts(number: int) -> list[dict[str, Any]]:
    """Rows of a prompt of two to four words, different in every row, and the
    column ``index``."""
    rows = []
    for index in range(number):
        words = [WORDS[index // 10], WORDS[index % 10], "a", "b"]
        rows.append({"prompt": " ".join(words[: 2 + index % 3]), "index": index})
    return rows


def share_of_a(*, completions: list[str], **columns: Any) -> list[float]:
    """The reward: the share of the word ``a`` among the completion's
    positions."""
    return [text.split().count("a") / LENGTH for text in completions]


def counted(input_ids: Tensor) -> Tensor:
    """The completions' positions up to and including the first end."""
    marked = torch.zeros_like(input_ids, dtype=torch.bool)
    for row, tokens in enumerate(input_ids.tolist()):
        for position in range(len(tokens) - LENGTH, len(tokens)):
            marked[row, position] = True
            if tokens[position] == EOS:
                break
    return marked


def arguments(work: Path, **options: Any) -> DiffusionRLArguments:
    values: dict[str, Any] = {
        "output_dir": str(work),
        "max_steps": 4,
        "per_device_train_batch_size": 4,
        "num_generations": 2,
        "updates_per_rollout": 2,
        "max_completion_length": LENGTH,
        "learning_rate": 1e-2,
        "seed": 7,
        "use_cpu": True,
        "report_to": [],
        "save_strategy": "no",
        "logging_steps": 1,
        "disable_tqdm": True,
        "dataloader_num_workers": 0,
        **options,
    }
    return DiffusionRLArguments(**values)


class Scripted(LLaDASampler):
    """Gives written completions in turn, whatever the model."""

    def __init__(self, completions: list[str], lengths: bool = False) -> None:
        super().__init__(2, temperature=1.0)
        words = [text.split() for text in completions]
        self.ids = torch.tensor([[VOCABULARY.index(w) for w in row] for row in words])
        self.lengths = lengths

    def sample_bound(
        self, bound: Any, *, prompt_ids: Tensor | None = None, **kwargs: Any
    ) -> SamplerOutput:
        assert prompt_ids is not None
        tokens = torch.cat([prompt_ids, self.ids[: len(prompt_ids)]], dim=1)
        ends = torch.full((len(tokens),), tokens.shape[1])
        return SamplerOutput(tokens=tokens, lengths=ends if self.lengths else None)


class Recording(DiffusionRLTrainer):
    """Keeps, of every loss, its step, the rollout, the update's index, the
    weights, the log-probabilities and the loss, and computes it unchanged."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.seen: list[dict[str, Any]] = []
        self._last: Tensor | None = None

    @property
    def trained(self) -> nn.Module:
        assert self.model is not None
        return self.model

    def _log_probs(self, *args: Any, **kwargs: Any) -> Tensor:
        self._last = super()._log_probs(*args, **kwargs)
        return self._last

    def compute_loss(
        self, model: nn.Module, inputs: Any, *args: Any, **kwargs: Any
    ) -> Any:
        weights = {k: v.detach().clone() for k, v in self.trained.state_dict().items()}
        loss = super().compute_loss(model, inputs, *args, **kwargs)
        assert isinstance(self._last, Tensor) and isinstance(loss, Tensor)
        self.seen.append(
            {
                "step": self.state.global_step,
                "rollout": inputs["rollout"],
                "update": inputs["update"],
                "model": type(model).__name__,
                "weights": weights,
                "log_probs": self._last.detach().clone(),
                "loss": loss.detach().clone(),
            }
        )
        return loss
