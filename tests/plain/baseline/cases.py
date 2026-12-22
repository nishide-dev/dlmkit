"""The small random cases of the baseline: configurations, seeds, batches and
states.

``record.py`` builds its cases from these functions, in the environment of
the pinned commit, and ``tests/plain/test_baseline.py`` builds the same cases
on the current branch. They must therefore work at the pinned commit: this
module imports only torch, public transformers names and public DLMKit
names that existed there, never the code that the later changes add
(``tests/plain/test_cases_imports.py`` checks the spelling of the imports).
Every value is a function of the arguments: weights come from seeded
generators, never from torch's default generator.

Importing this module registers nothing: the user tasks are registered with
``register_task`` by :func:`register_user_tasks`, which the evaluation cases
call inside a restored task registry.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from dlmkit.data import DiffusionLanguageModelCollator
from dlmkit.evaluation import (
    CountdownPrompted,
    GenerationRequest,
    GenerationTask,
    HeldOutBatchOneLoss,
    MaskedLikelihoodBound,
    ModelScoringTask,
    TaskScores,
    UnconditionalGeneration,
    register_task,
)
from dlmkit.functional.block import block_causal_structure
from dlmkit.models import (
    DiffusionLanguageModel,
    LLaDAConfig,
    TransformerConfig,
    llada_config,
    mdlm_config,
)
from dlmkit.samplers import LLaDASampler, MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState

VOCAB = 32
MASK = VOCAB - 1
"""The mask token of both models: the last id."""
PAD = 0
SCALE = 0.2
"""The scale of the random weights: large enough for the attention to be far
from uniform, so that a wrong key, position or mask shows."""


def randomize(module: nn.Module, seed: int) -> nn.Module:
    """Overwrite every parameter, in the order of ``named_parameters``, with
    seeded normal noise times :data:`SCALE`."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.copy_(SCALE * noise.to(parameter.dtype))
    return module


def transformer_network(dropout: float = 0.0) -> TransformerConfig:
    return TransformerConfig(
        vocab_size=VOCAB, hidden_size=16, num_layers=2, num_heads=2, dropout=dropout
    )


def transformer_mdlm(seed: int = 0, dropout: float = 0.0) -> DiffusionLanguageModel:
    """MDLM with DLMKit's Transformer network, with random weights."""
    model = DiffusionLanguageModel(mdlm_config(network=transformer_network(dropout)))
    randomize(model, seed)
    return model


def llada_network() -> LLaDAConfig:
    return LLaDAConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=160,
        rope_theta=10000.0,
        mask_token_id=MASK,
        pad_token_id=PAD,
        eos_token_id=1,
    )


def llada(seed: int = 1) -> DiffusionLanguageModel:
    """LLaDA's preset with a small port of the network, with random weights."""
    model = DiffusionLanguageModel(llada_config(network=llada_network()))
    randomize(model, seed)
    return model


def tokens(batch: int, length: int, seed: int) -> Tensor:
    """Token ids below the mask token."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, MASK, (batch, length), generator=generator)


def masked_state(clean: Tensor, seed: int) -> DiffusionState:
    """A noisy state of absorbing diffusion: a time per row, and each
    position masked with that probability (at least one per row)."""
    generator = torch.Generator().manual_seed(seed)
    t = torch.rand(clean.shape[0], generator=generator) * 0.8 + 0.1
    masked = torch.rand(clean.shape, generator=generator) < t[:, None]
    masked[:, 0] = True
    return DiffusionState(x=clean.masked_fill(masked, MASK), t=t)


def block_states(clean: Tensor, block: int, seed: int) -> list[DiffusionState]:
    """The states of a block-by-block call with a cache of the clean prefix:
    for each block, the clean prefix and the block partly masked, under the
    block-causal structure, with explicit positions."""
    generator = torch.Generator().manual_seed(seed)
    length = clean.shape[1]
    states = []
    for end in range(block, length + 1, block):
        x = clean[:, :end].clone()
        masked = torch.rand(x.shape, generator=generator) < 0.5
        masked[:, : end - block] = False
        x[masked] = MASK
        t = torch.zeros(clean.shape[0], end)
        t[:, end - block : end] = 0.5
        states.append(
            DiffusionState(
                x=x,
                t=t,
                attention_structure=block_causal_structure(end, block),
                position_ids=torch.arange(end)[None],
            )
        )
    return states


def examples() -> list[dict[str, list[int]]]:
    """Training examples of every form the collator takes: plain sequences
    of different lengths, explicit labels with context, and prompt and
    completion."""
    return [
        {"input_ids": [3, 4, 5, 6, 7, 8, 9, 10]},
        {"input_ids": [11, 12, 13, 14, 15]},
        {"input_ids": [2, 9, 4, 20, 21, 22], "labels": [-100, -100, 4, 20, 21, 22]},
        {"prompt_ids": [5, 6, 7], "completion_ids": [8, 9, 10, 11, 12, 13]},
        {"input_ids": [30, 29, 28, 27, 26, 25, 24]},
        {"prompt_ids": [1, 2], "completion_ids": [3, 4, 5]},
        {"input_ids": [16, 17, 18, 19, 20, 21, 22, 23, 24]},
        {"input_ids": [7, 7, 8, 8, 9, 9]},
    ]


def collator() -> DiffusionLanguageModelCollator:
    return DiffusionLanguageModelCollator(pad_token_id=PAD)


def batches() -> list[dict[str, Tensor]]:
    """The examples in two batches of four, through the collator."""
    rows = examples()
    return [collator()(rows[:4]), collator()(rows[4:])]


def ancestral_sampler() -> MaskedAncestralSampler:
    return MaskedAncestralSampler(LinearTimeGrid(num_steps=6))


def llada_samplers() -> dict[str, LLaDASampler]:
    """The routine's argmax with low-confidence remasking, and sampling at a
    temperature with random remasking (which draws from the generator)."""
    return {
        "argmax": LLaDASampler(num_steps=4, block_length=4),
        "random": LLaDASampler(
            num_steps=4, block_length=4, temperature=0.7, remasking="random"
        ),
    }


def more_llada_samplers() -> dict[str, LLaDASampler]:
    """The routine's defaults (128 steps, one block) and classifier-free
    guidance."""
    return {
        "default": LLaDASampler(),
        "cfg": LLaDASampler(num_steps=4, block_length=4, cfg_scale=1.5),
    }


class PromptedCopy(GenerationTask):
    """A user's generation task with a prompt: how many generated tokens
    repeat the prompt's first token."""

    def __init__(self, prompts: Sequence[Sequence[int]], seq_len: int) -> None:
        self.prompts = [list(prompt) for prompt in prompts]
        self.seq_len = seq_len

    def examples(self) -> Sequence[Mapping[str, Any]]:
        return [{"prompt": prompt} for prompt in self.prompts]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        prompt = list(example["prompt"])
        ids = torch.tensor(prompt + [PAD] * (self.seq_len - len(prompt)))
        mask = torch.arange(self.seq_len) < len(prompt)
        return GenerationRequest(seq_len=self.seq_len, prompt_ids=ids, prompt_mask=mask)

    def score(
        self, examples: Sequence[Mapping[str, Any]], tokens: Tensor
    ) -> TaskScores:
        rows = []
        for example, row in zip(examples, tokens, strict=True):
            first = example["prompt"][0]
            generated = row[len(example["prompt"]) :]
            rows.append({"copies": float((generated == first).sum())})
        return TaskScores(per_example=rows)

    def aggregate(self, scores: Sequence[TaskScores]) -> dict[str, float]:
        values = [row["copies"] for score in scores for row in score.per_example]
        return {"copies_mean": sum(values) / len(values)}

    def config(self) -> dict[str, Any]:
        return {"prompts": self.prompts, "seq_len": self.seq_len}


class TokenLoss(ModelScoringTask):
    """A user's scoring task: the model's training loss on each example,
    with the times drawn from the generator it is given."""

    def __init__(self, sequences: Sequence[Sequence[int]]) -> None:
        self.sequences = [list(sequence) for sequence in sequences]

    def examples(self) -> Sequence[Mapping[str, Any]]:
        return [{"input_ids": sequence} for sequence in self.sequences]

    def score_with_model(
        self,
        model: Any,
        examples: Sequence[Mapping[str, Any]],
        *,
        generator: torch.Generator,
    ) -> TaskScores:
        rows = []
        with torch.no_grad():
            for example in examples:
                ids = torch.tensor([example["input_ids"]])
                loss = model(input_ids=ids, generator=generator).loss
                rows.append({"loss": float(loss)})
        return TaskScores(per_example=rows)

    def aggregate(self, scores: Sequence[TaskScores]) -> dict[str, float]:
        values = [row["loss"] for score in scores for row in score.per_example]
        return {"loss_mean": sum(values) / len(values)}

    def config(self) -> dict[str, Any]:
        return {"sequences": self.sequences}


def evaluation_sequences() -> list[list[int]]:
    return tokens(6, 10, seed=40).tolist()


def evaluation_tasks() -> dict[str, Any]:
    """The tasks of evaluation: the likelihood bound and the held-out loss of
    masked diffusion, unconditional generation, and two user tasks
    registered with ``register_task`` (a prompted generation task and a
    scoring task)."""
    sequences = evaluation_sequences()
    return {
        "bound": MaskedLikelihoodBound(sequences, num_time_samples=2, num_replicates=2),
        "heldout": HeldOutBatchOneLoss(sequences, num_replicates=2),
        "uncond": UnconditionalGeneration(num_samples=3, seq_len=10),
        "prompted": PromptedCopy([[3, 4], [5, 6, 7], [8, 9]], seq_len=10),
        "user_loss": TokenLoss(sequences[:3]),
    }


def training_tasks() -> dict[str, Any]:
    """The tasks that the training callbacks evaluate."""
    sequences = evaluation_sequences()
    return {
        "bound": MaskedLikelihoodBound(sequences, num_time_samples=2, num_replicates=1),
        "heldout": HeldOutBatchOneLoss(sequences, num_replicates=1),
        "uncond": UnconditionalGeneration(num_samples=2, seq_len=8),
    }


USER_TASKS = {
    "plain_baseline_prompted_copy": PromptedCopy,
    "plain_baseline_token_loss": TokenLoss,
}
"""The user tasks, by the name they are registered under."""


def register_user_tasks() -> None:
    """Register the user tasks with ``register_task`` (process-wide: call it
    inside a restored task registry)."""
    for name, task in USER_TASKS.items():
        register_task(name)(task)


class CharacterTokenizer:
    """A stand-in chat tokenizer over the small vocabulary: a character's id
    is its code point modulo the ids below the mask token, and an id decodes
    to the letter at that offset. Enough for a prompted task's requests and
    scoring to be a function of the generated ids."""

    name_or_path = "plain-baseline-characters"
    chat_template = "[u]{content}[a]"

    def apply_chat_template(self, conversation: Any, /, **kwargs: Any) -> str:
        (message,) = conversation
        return f"[u]{message['content']}[a]"

    def encode(self, text: str, /, **kwargs: Any) -> list[int]:
        return [ord(character) % MASK for character in text]

    def decode(self, token_ids: Any, /, **kwargs: Any) -> str:
        return "".join(chr(ord("0") + int(i)) for i in token_ids)


def llada_prompted_task() -> CountdownPrompted:
    """A built-in prompted generation task (a chat prompt and free positions
    after it) on the stand-in tokenizer, for LLaDA."""
    return CountdownPrompted(
        [([3, 5, 7], 8), ([2, 4, 6], 12)],
        tokenizer=CharacterTokenizer(),
        gen_length=8,
        system_prompt="Solve.",
    )


def llada_prompted_sampler() -> LLaDASampler:
    return LLaDASampler(num_steps=4, block_length=4)
