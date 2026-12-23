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
    DiffusionGemmaConfig,
    DiffusionLanguageModel,
    DreamConfig,
    LLaDAConfig,
    NemotronDiffusionConfig,
    TransformerConfig,
    diffusion_gemma_config,
    dream_config,
    llada_config,
    mdlm_config,
    nemotron_diffusion_config,
)
from dlmkit.objectives import MDLMObjective
from dlmkit.samplers import (
    DiffusionGemmaSampler,
    DreamSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    NemotronDiffusionSampler,
)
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


# --- the composed families of the published networks ---------------------------

EOS = 1
"""The end-of-sequence id of the configurations below (Dream's, Nemotron's
and DiffusionGemma's), below the mask token."""


def dream_network(shift: bool = True) -> DreamConfig:
    """A small port of the Dream network, with the published shift of its
    outputs or without it."""
    return DreamConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=160,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        mask_token_id=MASK,
        shift_logits=shift,
        pad_token_id=PAD,
        bos_token_id=EOS,
        eos_token_id=EOS,
    )


def dream(
    seed: int = 1, shift: bool = True, cart: bool = False
) -> DiffusionLanguageModel:
    """Dream's preset with a small port of the network, with random weights;
    with ``cart``, the objective of Dream's published fine-tuning (each
    masked token weighted by its context-adaptive weight, normalised by
    the masked tokens)."""
    objective = MDLMObjective(cart_p=0.1, normalization="masked") if cart else None
    config = dream_config(network=dream_network(shift), objective=objective)
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def padded_state(clean: Tensor, padding: Sequence[int], seed: int) -> DiffusionState:
    """:func:`masked_state` with each row's first ``padding[b]`` positions
    marked invalid (left padding) and holding the padding token."""
    state = masked_state(clean, seed)
    valid = torch.arange(clean.shape[1])[None] >= torch.tensor(padding)[:, None]
    return DiffusionState(
        x=state.x.masked_fill(~valid, PAD), t=state.t, attention_mask=valid
    )


def dream_samplers() -> dict[str, DreamSampler]:
    """Each algorithm of Dream's routine at a few steps (drawing and not),
    and the routine's defaults (512 steps) for Dream and for DiffuCoder."""
    return {
        "origin": DreamSampler(6),
        "entropy": DreamSampler(6, algorithm="entropy", temperature=0.5, top_p=0.9),
        "margin": DreamSampler(6, algorithm="topk_margin", temperature=0.0),
        "maskgit": DreamSampler(
            6, algorithm="maskgit_plus", top_k=8, algorithm_temperature=0.5
        ),
        "default": DreamSampler(),
        "diffucoder": DreamSampler(eps=1e-12),
    }


def nemotron_network() -> NemotronDiffusionConfig:
    """A small port of the Nemotron-Labs-Diffusion network with the
    published kind of rotary embedding (YaRN with Llama 4's query scaling),
    its original length short enough for the calls below to cross it."""
    return NemotronDiffusionConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=160,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 8,
            "llama_4_scaling_beta": 0.1,
        },
        mask_token_id=MASK,
        pad_token_id=PAD,
        bos_token_id=2,
        eos_token_id=EOS,
    )


def nemotron(seed: int = 1) -> DiffusionLanguageModel:
    """Nemotron-Labs-Diffusion's preset with a small port of the network,
    with random weights."""
    model = DiffusionLanguageModel(
        nemotron_diffusion_config(network=nemotron_network())
    )
    randomize(model, seed)
    return model


def causal(length: int) -> Tensor:
    """``[1, 1, n, n]``: each position attends to itself and those before."""
    return torch.ones(length, length, dtype=torch.bool).tril()[None, None]


def prefix_block(lo: int, hi: int) -> Tensor:
    """``[1, 1, hi, hi]``: causal before ``lo``, and every position of the
    block ``lo .. hi - 1`` attends to every position up to ``hi - 1``."""
    structure = torch.ones(hi, hi, dtype=torch.bool).tril()
    structure[lo:hi] = True
    return structure[None, None]


def nemotron_states(
    clean: Tensor, prompt: int, block: int, seed: int
) -> list[tuple[str, DiffusionState, int | None]]:
    """The calls of Nemotron's block decoding, in the order of a run with a
    cache, with the length to keep in the cache after each (``None``: keep
    nothing): the prompt call (causal), then per block a block call (the
    prefix causal, the block partly masked and bidirectional, one time per
    row) and, before the next block, the causal call over the blocks so
    far."""
    generator = torch.Generator().manual_seed(seed)
    batch, length = clean.shape
    zero = torch.zeros(batch)
    calls: list[tuple[str, DiffusionState, int | None]] = []
    calls.append(("prompt", _causal_state(clean[:, :prompt], zero), prompt))
    for lo in range(prompt, length, block):
        hi = lo + block
        x = clean[:, :hi].clone()
        masked = torch.rand(batch, block, generator=generator) < 0.6
        masked[:, 0] = True
        x[:, lo:hi] = x[:, lo:hi].masked_fill(masked, MASK)
        t = torch.rand(batch, generator=generator) * 0.8 + 0.1
        state = DiffusionState(
            x=x,
            t=t,
            attention_structure=prefix_block(lo, hi),
            position_ids=torch.arange(hi)[None],
        )
        calls.append((f"block/{lo}", state, None))
        if hi < length:
            calls.append((f"causal/{hi}", _causal_state(clean[:, :hi], zero), hi))
    return calls


def _causal_state(x: Tensor, t: Tensor) -> DiffusionState:
    return DiffusionState(
        x=x,
        t=t,
        attention_structure=causal(x.shape[1]),
        position_ids=torch.arange(x.shape[1])[None],
    )


def nemotron_samplers() -> dict[str, NemotronDiffusionSampler]:
    """Nemotron's routine by count at temperature 0, and with a threshold,
    a temperature and the end-of-sequence rule; each without and with the
    cache of the clean prefix."""
    samplers = {}
    for cached in (False, True):
        suffix = "/cached" if cached else ""
        samplers["count" + suffix] = NemotronDiffusionSampler(4, use_cache=cached)
        samplers["eos" + suffix] = NemotronDiffusionSampler(
            4,
            threshold=0.2,
            temperature=0.8,
            eos_token_id=[EOS, 3, 4],
            pad_token_id=PAD,
            use_cache=cached,
        )
    return samplers


CANVAS = 6
WINDOW = 8
"""The canvas length and the sliding window of the DiffusionGemma
configuration: prefixes of 5 and of 11 or more positions fall on both sides
of the window."""


def diffusion_gemma_network() -> DiffusionGemmaConfig:
    """A small port of the DiffusionGemma text network: three sliding-window
    layers and one full-attention layer, with experts."""
    return DiffusionGemmaConfig(
        text_config={
            "vocab_size": VOCAB,
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 16,
            "num_global_key_value_heads": 1,
            "sliding_window": WINDOW,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "num_experts": 4,
            "top_k_experts": 2,
            "moe_intermediate_size": 8,
            "use_bidirectional_attention": "vision",
            "max_position_embeddings": 160,
            "pad_token_id": PAD,
            "bos_token_id": 2,
            "eos_token_id": EOS,
        },
        canvas_length=CANVAS,
        eos_token_id=[EOS],
    )


def diffusion_gemma(seed: int = 1) -> DiffusionLanguageModel:
    """DiffusionGemma's preset with a small port of the text network, with
    random weights."""
    model = DiffusionLanguageModel(
        diffusion_gemma_config(network=diffusion_gemma_network())
    )
    randomize(model, seed)
    return model


def canvas_state(
    tokens: Tensor, clean: int, self_condition: Tensor | None = None
) -> DiffusionState:
    """DiffusionGemma's one accepted state: the clean prefix ``0 .. clean -
    1`` at time 0 and causal, then a canvas at time 0.4 that attends to
    every position, with the positions ``0 .. L - 1``."""
    batch, length = tokens.shape
    t = torch.full((batch, length), 0.4)
    t[:, :clean] = 0.0
    rows = torch.arange(length)[:, None]
    columns = torch.arange(length)[None, :]
    return DiffusionState(
        x=tokens,
        t=t,
        attention_structure=((columns <= rows) | (rows >= clean))[None, None],
        position_ids=torch.arange(length)[None],
        self_condition=self_condition,
    )


def self_conditions(
    batch: int, length: int, clean: int, seed: int
) -> dict[str, Tensor]:
    """The self-conditioning inputs of a canvas state: no estimate (every
    value ``-inf``), an estimate in every row, and one in the first row
    only."""
    generator = torch.Generator().manual_seed(seed)
    none = torch.full((batch, length, VOCAB), float("-inf"))
    every = none.clone()
    every[:, clean:] = torch.randn(batch, length - clean, VOCAB, generator=generator)
    mixed = every.clone()
    mixed[1:] = float("-inf")
    return {"none": none, "every": every, "mixed": mixed}


def diffusion_gemma_samplers() -> dict[str, DiffusionGemmaSampler]:
    """DiffusionGemma's routine at a few steps per canvas, without the
    end-of-sequence rule and with it, each with and without the cache."""
    samplers = {}
    for cached in (True, False):
        suffix = "" if cached else "/uncached"
        samplers["plain" + suffix] = DiffusionGemmaSampler(
            6, canvas_length=CANVAS, eos_token_id=None, use_cache=cached
        )
        samplers["eos" + suffix] = DiffusionGemmaSampler(
            6,
            canvas_length=CANVAS,
            eos_token_id=[EOS, 3, 4],
            pad_token_id=PAD,
            use_cache=cached,
        )
    return samplers
