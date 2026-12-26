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

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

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
    DDiTConfig,
    DiffusionGemmaConfig,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    DreamConfig,
    EmbeddingRepresentationConfig,
    FLUNGConfig,
    LLaDAConfig,
    NemotronDiffusionConfig,
    NemotronSigmaConfig,
    TransformerConfig,
    bd3lm_config,
    diffusion_gemma_config,
    dream_config,
    duo_config,
    elf_config,
    flung_8b_config,
    flung_config,
    llada_config,
    mdlm_config,
    nemotron_diffusion_config,
    nemotron_sigma_config,
    sedd_config,
    udlm_config,
)
from dlmkit.objectives import (
    BlockDiffusionObjective,
    D3PMObjective,
    ELFObjective,
    ELFState,
    GaussianX0Objective,
    MDLMObjective,
)
from dlmkit.parameterizations import (
    SoftmaxParameterization,
    VelocityParameterization,
    X0Parameterization,
)
from dlmkit.processes import GaussianDiffusion, UniformDiffusion
from dlmkit.samplers import (
    AnalyticScoreSampler,
    BlockDiffusionSampler,
    DiffusionGemmaSampler,
    DreamSampler,
    ELFSampler,
    FLUNGBlockSampler,
    FLUNGSampler,
    GaussianAncestralSampler,
    GaussianODESampler,
    InterpolatingAncestralSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    NemotronDiffusionSampler,
    NemotronSigmaSampler,
    ReMDMSampler,
)
from dlmkit.schedules import (
    ClippedUniformTimeSampler,
    CosineGaussianSchedule,
    LinearGaussianSchedule,
    LinearTimeGrid,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)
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


# --- the DDiT of MDLM and BD3-LM -----------------------------------------------


def ddit_network(rotary_frequencies: str) -> DDiTConfig:
    """A small DDiT without time conditioning, as the published MDLM and
    BD3-LM weights have, with either expression of the rotary frequencies
    (``"negative_power"`` for MDLM, ``"reciprocal"`` for BD3-LM). The width
    per head is 16 (8 frequencies): the two expressions round to other
    float32 values at some of them."""
    return DDiTConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
        time_conditioning=False,
        rotary_frequencies=rotary_frequencies,
    )


def ddit_mdlm(seed: int) -> DiffusionLanguageModel:
    """MDLM's preset with a small DDiT, with random weights."""
    config = mdlm_config(network=ddit_network("negative_power"))
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def ddit_mdlm_samplers() -> dict[str, MaskedAncestralSampler | ReMDMSampler]:
    """The ancestral sampler with each last step (``"argmax"`` is the
    preset's), and the remasking sampler with each remasking schedule, once
    without and once with the loop."""
    grid = LinearTimeGrid(num_steps=8, t_end=1e-5)
    return {
        "ancestral": MaskedAncestralSampler(LinearTimeGrid(num_steps=8)),
        "ancestral/argmax": MaskedAncestralSampler(grid, final_step="argmax"),
        "remdm": ReMDMSampler(LinearTimeGrid(num_steps=8), eta=0.3, top_p=0.9),
        "remdm/loop": ReMDMSampler(
            grid,
            eta=0.5,
            sigma_schedule="rescaled",
            t_on=0.8,
            t_off=0.2,
            alpha_on=0.5,
            final_step="argmax",
        ),
    }


# --- block diffusion -----------------------------------------------------------

BLOCK = 4
"""The block size of the block-diffusion cases."""


def block_model(
    network: DDiTConfig | LLaDAConfig | NemotronDiffusionConfig,
    seed: int,
    clipped: bool = False,
) -> DiffusionLanguageModel:
    """BD3-LM's preset over ``network``, with random weights; with
    ``clipped``, the times of its objective are drawn in the range stored in
    the published block-size-4 checkpoint."""
    config = bd3lm_config(
        block_size=BLOCK,
        network=network,
        time_sampler=ClippedUniformTimeSampler(0.45, 0.95) if clipped else None,
    )
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def nemotron_causal_block(seed: int) -> DiffusionLanguageModel:
    """Nemotron-Labs-Diffusion's preset with the objective of its joint
    training: a clean stream causal token by token, one time per row, and the
    autoregressive term on the clean stream."""
    objective = BlockDiffusionObjective(
        BLOCK,
        UniformTimeSampler(eps=1e-3, low_discrepancy=False),
        clean_stream="causal",
        time_per="row",
        ar_weight=1.0,
        diffusion_weight=0.3,
    )
    model = DiffusionLanguageModel(
        nemotron_diffusion_config(network=nemotron_network(), objective=objective)
    )
    randomize(model, seed)
    return model


def block_batches() -> list[dict[str, Tensor]]:
    """Two training batches of a whole number of blocks (lengths 8 and 12),
    with padding and context, through the collator."""
    first = [
        {"input_ids": [3, 4, 5, 6, 7, 8, 9, 10]},
        {"input_ids": [11, 12, 13, 14, 15]},
        {"input_ids": [2, 9, 4, 20, 21, 22], "labels": [-100, -100, 4, 20, 21, 22]},
    ]
    second = [
        {"input_ids": [30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19]},
        {"prompt_ids": [5, 6, 7, 8, 9], "completion_ids": [10, 11, 12, 13]},
        {"input_ids": [16, 17, 18, 19, 20, 21, 22]},
    ]
    return [collator()(first), collator()(second)]


def bound_batch() -> tuple[Tensor, Tensor, Tensor]:
    """The input of the block likelihood bound (the ids, the valid positions
    and the scored ones): a full row, and a row whose first positions are
    context and whose last ones are padding."""
    ids = tokens(2, 12, seed=170)
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, 10:] = False
    target = valid.clone()
    target[1, :3] = False
    return ids.masked_fill(~valid, PAD), valid, target


def block_samplers() -> dict[str, BlockDiffusionSampler]:
    """Each way to reveal a block, each without and with the cache of the
    clean prefix."""
    samplers = {}
    for cached in (False, True):
        suffix = "/cached" if cached else ""
        samplers["first_hitting" + suffix] = BlockDiffusionSampler(
            BLOCK, use_cache=cached
        )
        samplers["ancestral" + suffix] = BlockDiffusionSampler(
            BLOCK,
            reveal="ancestral",
            time_grid=LinearTimeGrid(num_steps=5),
            top_p=0.9,
            use_cache=cached,
        )
    return samplers


# --- FLUNG 8B ------------------------------------------------------------------


def flung(seed: int) -> DiffusionLanguageModel:
    """FLUNG 8B's preset with a small network, with random weights."""
    network = FLUNGConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        num_layers=2,
        num_heads=2,
        intermediate_size=24,
    )
    model = DiffusionLanguageModel(flung_8b_config(network=network))
    randomize(model, seed)
    return model


def flung_states(
    clean: Tensor, block: int, seed: int
) -> list[tuple[str, DiffusionState, int | None]]:
    """The calls of FLUNG's block generation over the clean states ``clean``
    ``[B, L, D]``, in the order of a run with a cache, with the length to keep
    in the cache after each (``None``: keep nothing). Per block after the
    first: a step without an estimate (a zero self-conditioning input) and one
    with an estimate, each at a time and with a target time; then every block
    but the last is written (time 0, its clean state as its own
    self-conditioning input, no target time)."""
    generator = torch.Generator().manual_seed(seed)
    batch, length, _ = clean.shape
    calls: list[tuple[str, DiffusionState, int | None]] = []

    def state(end: int, **fields: Any) -> DiffusionState:
        return DiffusionState(
            attention_structure=block_causal_structure(end, block),
            position_ids=torch.arange(end)[None] + block,
            **fields,
        )

    for lo in range(0, length, block):
        hi = lo + block
        x = clean[:, :hi]
        for step, (time, target) in enumerate(((0.9, 0.7), (0.6, 0.25))):
            if lo == 0:
                break
            noise = torch.randn(x[:, lo:].shape, generator=generator)
            noisy = (1 - time) * x[:, lo:] + time * noise
            estimate = torch.randn(noisy.shape, generator=generator) * SCALE * step
            t = torch.zeros(batch, hi)
            t[:, lo:] = time
            calls.append(
                (
                    f"step/{lo}/{step}",
                    state(
                        hi,
                        x=torch.cat([x[:, :lo], noisy], dim=1),
                        t=t,
                        self_condition=torch.cat([x[:, :lo], estimate], dim=1),
                        target_time=torch.full((batch, hi), target),
                    ),
                    None,
                )
            )
        if hi < length:
            written = state(hi, x=x, t=torch.zeros(batch, hi), self_condition=x)
            calls.append((f"write/{lo}", written, hi))
    return calls


def flung_row_states(
    batch: int, length: int, width: int, seed: int
) -> dict[str, DiffusionState]:
    """States with one time and one target time per row and no structure:
    without and with a self-conditioning input, at two target times."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, length, width, generator=generator)
    estimate = SCALE * torch.randn(x.shape, generator=generator)
    t = torch.rand(batch, generator=generator) * 0.5 + 0.4
    return {
        "none": DiffusionState(x=x, t=t, target_time=t / 2),
        "estimate": DiffusionState(
            x=x, t=t, target_time=t / 2, self_condition=estimate
        ),
        "target": DiffusionState(x=x, t=t, target_time=t / 8, self_condition=estimate),
    }


ABSENT = VOCAB
"""An end token outside the vocabulary, which no run generates."""
FREQUENT = 29
"""The token that the small FLUNG model of ``record.py`` generates most: a
run that ends at it ends early."""


def flung_samplers() -> dict[str, tuple[FLUNGBlockSampler, int]]:
    """FLUNG's routine at a few steps with the length of its prompt: past
    the end of its fixed block of 128 positions, without and with a prompt; a
    block that the early stop ends; and a run that the end token ends."""

    def sampler(
        steps: int, new: int, stop: int, eos: int, **options: float
    ) -> FLUNGBlockSampler:
        return FLUNGBlockSampler(
            steps,
            stable_stop=stop,
            max_new_tokens=new,
            eos_token_id=eos,
            pad_token_id=PAD,
            **options,
        )

    return {
        "blocks": (sampler(3, 140, 0, ABSENT), 0),
        "blocks/prompt": (sampler(3, 140, 0, ABSENT), 5),
        "stop": (sampler(24, 2, 1, ABSENT), 5),
        "eos": (sampler(6, 12, 0, FREQUENT, temperature=1.0, top_p=1.0), 5),
    }


# --- Nemotron-Labs-Sigma -------------------------------------------------------

SIGMA_WIDTH = 8
"""The width of the continuous state of the Sigma configuration."""
SIGMA_STEPS = 4


def sigma(seed: int, distilled: bool = False) -> DiffusionLanguageModel:
    """Nemotron-Labs-Sigma's preset with a small network, with random
    weights and the noise-level ends of a new network; with ``distilled``,
    the configuration of a distilled checkpoint (its number of steps and its
    own ends of the noise level)."""
    settings: dict[str, Any] = (
        {
            "native_family": "phased_dmd",
            "native_nfe": SIGMA_STEPS,
            "sampling_gamma_bounds": [-4.0, 5.0],
        }
        if distilled
        else {}
    )
    network = NemotronSigmaConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        embed_dim=SIGMA_WIDTH,
        eos_token_id=EOS,
        **settings,
    )
    model = DiffusionLanguageModel(nemotron_sigma_config(network=network))
    ends = model.network.get_parameter("gamma_bounds.endpoint_values")
    learned = ends.detach().clone()
    randomize(model, seed)
    with torch.no_grad():
        ends.copy_(learned)
    return model


def sigma_states(
    clean: Tensor, prompt: int, block: int, seed: int
) -> list[tuple[str, DiffusionState, int | None]]:
    """The calls of Sigma's block generation, in the order of a run with a
    cache, with the length to keep in the cache after each (``None``: keep
    nothing): the prompt (causal, at time 0), then per block a call without
    an estimate, one with an estimate at a lower noise level, and, before the
    next block, the causal write of the block."""
    generator = torch.Generator().manual_seed(seed)
    batch, length = clean.shape
    calls: list[tuple[str, DiffusionState, int | None]] = []
    calls.append(("prompt", _sigma_written(clean[:, :prompt]), prompt))
    for lo in range(prompt, length, block):
        hi = lo + block
        for step, gamma in enumerate((3.0, -1.0)):
            z = torch.zeros(batch, hi, SIGMA_WIDTH, dtype=torch.float64)
            z[:, lo:] = torch.randn(
                batch, block, SIGMA_WIDTH, generator=generator, dtype=torch.float64
            )
            estimate = torch.full((batch, hi, SIGMA_WIDTH), -math.inf)
            if step:
                estimate[:, lo:] = SCALE * torch.randn(
                    batch, block, SIGMA_WIDTH, generator=generator
                )
            t = torch.zeros(batch, hi, dtype=torch.float64)
            t[:, lo:] = _sigma_time(gamma)
            state = DiffusionState(
                x=z,
                t=t,
                attention_structure=prefix_block(lo, hi),
                position_ids=torch.arange(hi)[None],
                self_condition=estimate,
                clean_tokens=clean[:, :hi],
                log_snr=torch.tensor([-gamma], dtype=torch.float64),
            )
            calls.append((f"step/{lo}/{step}", state, None))
        if hi < length:
            calls.append((f"write/{lo}", _sigma_written(clean[:, :hi]), hi))
    return calls


def _sigma_time(gamma: float) -> float:
    """The time of the preset's cosine process at the noise level ``gamma``."""
    return math.atan(math.exp(gamma / 2)) * 2 / math.pi


def _sigma_written(ids: Tensor) -> DiffusionState:
    batch, length = ids.shape
    return DiffusionState(
        x=torch.zeros(batch, length, SIGMA_WIDTH, dtype=torch.float64),
        t=torch.zeros(batch, length, dtype=torch.float64),
        attention_structure=causal(length),
        position_ids=torch.arange(length)[None],
        self_condition=torch.full((batch, length, SIGMA_WIDTH), -math.inf),
        clean_tokens=ids,
    )


def sigma_block_state(batch: int, first: int, block: int, seed: int) -> DiffusionState:
    """The unconditional call of the guidance: a block alone at its
    positions, every position noisy, without a structure or an estimate."""
    generator = torch.Generator().manual_seed(seed)
    z = torch.randn(batch, block, SIGMA_WIDTH, generator=generator, dtype=torch.float64)
    gamma = 1.0
    return DiffusionState(
        x=z,
        t=torch.full((batch, block), _sigma_time(gamma), dtype=torch.float64),
        position_ids=torch.arange(first, first + block)[None],
        log_snr=torch.tensor([-gamma], dtype=torch.float64),
    )


SIGMA_NEW_TOKENS = 10


def sigma_samplers() -> dict[str, NemotronSigmaSampler]:
    """The ancestral and the deterministic transitions, each without and with
    guidance, over two whole blocks and a cut one."""
    samplers = {}
    for method in ("ddpm", "ddim"):
        for guidance in (1.0, 1.5):
            suffix = "" if guidance == 1.0 else "/guided"
            samplers[method + suffix] = NemotronSigmaSampler(
                SIGMA_STEPS,
                method=method,
                block_length=BLOCK,
                guidance_scale=guidance,
                max_new_tokens=SIGMA_NEW_TOKENS,
            )
    return samplers


def distilled_sigma_sampler() -> NemotronSigmaSampler:
    """The distilled checkpoints' generation (fresh noise around the clean
    estimate, no score temperature), at the configuration's steps and ends."""
    return NemotronSigmaSampler(
        SIGMA_STEPS,
        method="fresh_x0",
        block_length=BLOCK,
        score_temp=1.0,
        max_new_tokens=SIGMA_NEW_TOKENS,
    )


# --- the discrete families on the total noise or the time: SEDD, UDLM, Duo, D3PM


def noise_network() -> DDiTConfig:
    """A small time-conditioned DDiT with the publishers' expression of the
    rotary frequencies, as SEDD, UDLM and Duo have it. The width per head is
    16, where the two expressions round to other float32 values."""
    return DDiTConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
        time_conditioning=True,
        rotary_frequencies="reciprocal",
    )


def sedd(seed: int, graph: Literal["absorbing", "uniform"]) -> DiffusionLanguageModel:
    """SEDD's preset (``"absorbing"`` or ``"uniform"``) with a small DDiT,
    with random weights."""
    config = sedd_config(graph=graph, network=noise_network())
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def udlm(seed: int) -> DiffusionLanguageModel:
    """UDLM's preset with a small DDiT, with random weights."""
    model = DiffusionLanguageModel(udlm_config(network=noise_network()))
    randomize(model, seed)
    return model


def duo(seed: int) -> DiffusionLanguageModel:
    """Duo's preset with a small DDiT, with random weights."""
    model = DiffusionLanguageModel(duo_config(network=noise_network()))
    randomize(model, seed)
    return model


D3PM_STEPS = 8
"""The number of steps of D3PM's chain."""


def d3pm(seed: int, graph: Literal["absorbing", "uniform"]) -> DiffusionLanguageModel:
    """D3PM's objective with DLMKit's Transformer network on absorbing or
    uniform diffusion (a schedule that ends in the prior), with random
    weights."""
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    objective = D3PMObjective(D3PM_STEPS)
    if graph == "absorbing":
        config = mdlm_config(
            network=transformer_network(), schedule=schedule, objective=objective
        )
    else:
        config = DiffusionLanguageModelConfig(
            network=transformer_network(),
            process=UniformDiffusion(schedule, VOCAB),
            parameterization=SoftmaxParameterization(),
            objective=objective,
        )
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def uniform_state(clean: Tensor, seed: int) -> DiffusionState:
    """A noisy state of uniform diffusion: a time per row, and each position
    replaced by a token of the whole vocabulary with that probability (at
    least one per row)."""
    generator = torch.Generator().manual_seed(seed)
    t = torch.rand(clean.shape[0], generator=generator) * 0.8 + 0.1
    replaced = torch.rand(clean.shape, generator=generator) < t[:, None]
    replaced[:, 0] = True
    drawn = torch.randint(0, VOCAB, clean.shape, generator=generator)
    return DiffusionState(x=torch.where(replaced, drawn, clean), t=t)


def with_right_padding(state: DiffusionState, padding: Sequence[int]) -> DiffusionState:
    """The state with each row's last ``padding[b]`` positions marked invalid
    (tokens become the padding token; a continuous state stays)."""
    length = state.x.shape[1]
    valid = torch.arange(length)[None] < length - torch.tensor(padding)[:, None]
    x = state.x.masked_fill(~valid, PAD) if state.x.ndim == 2 else state.x
    return DiffusionState(
        x=x, t=state.t, attention_mask=valid, self_condition=state.self_condition
    )


def whole_batches() -> list[dict[str, Tensor]]:
    """Two training batches without context (which only absorbing diffusion
    takes), the rows of different lengths, through the collator."""
    first = [
        {"input_ids": [3, 4, 5, 6, 7, 8, 9, 10]},
        {"input_ids": [11, 12, 13, 14, 15]},
        {"input_ids": [2, 9, 4, 20, 21, 22]},
        {"input_ids": [27, 26, 25, 24, 23, 22, 21]},
    ]
    second = [
        {"input_ids": [16, 17, 18, 19, 20, 21, 22, 23, 24]},
        {"input_ids": [7, 7, 8, 8, 9, 9]},
        {"input_ids": [1, 2, 3]},
        {"input_ids": [30, 29, 28, 27, 26, 25, 24, 23]},
    ]
    return [collator()(first), collator()(second)]


def bound_context(ids: Tensor) -> Tensor:
    """The scored positions of a likelihood bound with a context: all of the
    first row, all but the first three of the others."""
    target = torch.ones_like(ids, dtype=torch.bool)
    target[1:, :3] = False
    return target


def analytic_samplers() -> dict[str, AnalyticScoreSampler]:
    """SEDD's sampler with each last step, in the model's precision and in
    float64."""
    grid = LinearTimeGrid(num_steps=8, t_end=1e-5)
    return {
        "to_zero": AnalyticScoreSampler(grid),
        "denoise": AnalyticScoreSampler(grid, final_step="denoise"),
        "denoise/float64": AnalyticScoreSampler(
            grid, sampling_dtype="float64", final_step="denoise"
        ),
    }


def interpolating_samplers(
    sampling_dtype: str | None,
) -> dict[str, InterpolatingAncestralSampler]:
    """The generic ancestral sampler with each last step."""
    grid = LinearTimeGrid(num_steps=8, t_end=1e-5)
    return {
        "to_zero": InterpolatingAncestralSampler(grid, sampling_dtype=sampling_dtype),
        "stop": InterpolatingAncestralSampler(
            grid, sampling_dtype=sampling_dtype, final_step="stop"
        ),
        "denoise": InterpolatingAncestralSampler(
            grid, sampling_dtype=sampling_dtype, final_step="denoise"
        ),
        "greedy": InterpolatingAncestralSampler(
            grid, sampling_dtype=sampling_dtype, final_step="greedy"
        ),
    }


def bound_sampler() -> InterpolatingAncestralSampler:
    """The sampler whose chain the discrete-time bound is of."""
    return InterpolatingAncestralSampler(LinearTimeGrid(D3PM_STEPS, t_end=0.0))


# --- diffusion over learned embeddings: Gaussian diffusion and FLUNG's method ---

EMBEDDING_WIDTH = 8
"""The width of the state of the Gaussian embedding diffusion."""


def gaussian(seed: int, prediction: str) -> DiffusionLanguageModel:
    """Gaussian diffusion of a learned embedding table, with random weights:
    ``"x0"`` predicts the clean state with the Transformer on the cosine
    schedule; ``"velocity"`` predicts the velocity with a time-conditioned
    DDiT on the straight path, with the objective weighted for it."""
    representation = EmbeddingRepresentationConfig(VOCAB, EMBEDDING_WIDTH)
    if prediction == "x0":
        config = DiffusionLanguageModelConfig(
            network=TransformerConfig(
                embedding_dim=EMBEDDING_WIDTH,
                hidden_size=16,
                num_layers=2,
                num_heads=2,
                dropout=0.0,
            ),
            representation=representation,
            process=GaussianDiffusion(CosineGaussianSchedule()),
            parameterization=X0Parameterization(),
            objective=GaussianX0Objective(),
        )
    else:
        config = DiffusionLanguageModelConfig(
            network=DDiTConfig(
                embedding_dim=EMBEDDING_WIDTH,
                hidden_size=32,
                num_layers=2,
                num_heads=2,
                cond_dim=8,
                dropout=0.0,
                time_conditioning=True,
            ),
            representation=representation,
            process=GaussianDiffusion(LinearGaussianSchedule()),
            parameterization=VelocityParameterization(),
            objective=GaussianX0Objective(weighting="velocity"),
        )
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def gaussian_samplers() -> dict[str, GaussianAncestralSampler | GaussianODESampler]:
    """The ancestral sampler with the posterior in float32 and in float64,
    and the ODE sampler with each method."""
    return {
        "ancestral": GaussianAncestralSampler(LinearTimeGrid(8)),
        "ancestral/float64": GaussianAncestralSampler(
            LinearTimeGrid(8), float64_posterior=True
        ),
        "ode/euler": GaussianODESampler(LinearTimeGrid(8, t_end=0.0)),
        "ode/heun": GaussianODESampler(LinearTimeGrid(4, t_end=0.0), method="heun"),
    }


FLOW_WIDTH = 16
"""The width of the state of FLUNG's embedding (wide enough for the
decodability boundary of the preset to exist)."""


def embedding_flow(
    seed: int, self_condition_probability: float | None = None
) -> DiffusionLanguageModel:
    """FLUNG's preset over a learned embedding with a small DDiT, with random
    weights; with ``self_condition_probability``, that probability of
    self-conditioning in place of the preset's 0.5, and the rest of the
    preset's objective (its distribution of times) as it is."""
    config = flung_config(
        vocab_size=VOCAB,
        embedding_dim=FLOW_WIDTH,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
    )
    if self_condition_probability is not None:
        assert config.objective is not None  # the preset has one
        config.objective = {
            **config.objective,
            "self_condition_probability": self_condition_probability,
        }
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def embedding_flow_samplers() -> dict[str, FLUNGSampler]:
    """The preset's settings at a few steps; a temperature and a nucleus; and
    no backtracking."""
    grid = LinearTimeGrid(8, t_end=0.01)
    return {
        "preset": FLUNGSampler(grid),
        "nucleus": FLUNGSampler(grid, temperature=0.7, top_p=0.9),
        "no_backtrack": FLUNGSampler(grid, gamma=0.0),
    }


def continuous_states(
    batch: int, length: int, width: int, seed: int
) -> dict[str, DiffusionState]:
    """Continuous states with a time per row: whole, with right padding, and
    with a previous estimate as the self-conditioning input."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, length, width, generator=generator)
    estimate = SCALE * torch.randn(x.shape, generator=generator)
    t = torch.rand(batch, generator=generator) * 0.8 + 0.1
    whole = DiffusionState(x=x, t=t)
    padding = [3] + [0] * (batch - 1)
    return {
        "whole": whole,
        "padded": with_right_padding(whole, padding),
        "estimate": DiffusionState(x=x, t=t, self_condition=estimate),
        "padded_estimate": with_right_padding(
            DiffusionState(x=x, t=t, self_condition=estimate), padding
        ),
    }


# --- ELF -----------------------------------------------------------------------


def elf(seed: int, objective: ELFObjective | None = None) -> DiffusionLanguageModel:
    """ELF's preset with a small network and a tiny T5 encoder, both with
    random weights."""
    config = elf_config(
        encoder={
            "model_type": "t5",
            "vocab_size": VOCAB,
            "d_model": 16,
            "d_kv": 4,
            "d_ff": 32,
            "num_layers": 2,
            "num_heads": 4,
            "dropout_rate": 0.0,
        },
        allow_random_encoder=True,
        vocab_size=VOCAB,
        objective=objective,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        max_position_embeddings=16,
        bottleneck_dim=8,
    )
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def elf_objectives() -> dict[str, ELFObjective | None]:
    """The preset's objective (``None``), every row denoised with
    self-conditioning, and every row decoded."""
    return {
        "preset": None,
        "self_conditioned": ELFObjective(
            decode_probability=0.0,
            self_condition_probability=1.0,
            mask_padding_in_denoiser=False,
        ),
        "decoded": ELFObjective(decode_probability=1.0),
    }


def elf_states(batch: int, length: int, width: int, seed: int) -> dict[str, ELFState]:
    """States of both modes: denoising without and with a previous estimate,
    at two guidance scales; decoding at time 0; and a batch of both modes with
    right padding."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, length, width, generator=generator)
    estimate = SCALE * torch.randn(x.shape, generator=generator)
    t = torch.rand(batch, generator=generator) * 0.8 + 0.1
    denoise = torch.zeros(batch, dtype=torch.bool)
    mixed = torch.arange(batch) % 2 == 1
    valid = torch.ones(batch, length, dtype=torch.bool)
    valid[0, length - 3 :] = False
    zero = torch.zeros_like(x)

    def state(**fields: Any) -> ELFState:
        given = {
            "x": x,
            "t": t,
            "decode": denoise,
            "self_condition": zero,
            "guidance_scale": torch.full((batch,), 3.0),
        }
        return ELFState(**{**given, **fields})

    return {
        "none": state(),
        "estimate": state(self_condition=estimate),
        "estimate/unguided": state(
            self_condition=estimate, guidance_scale=torch.ones(batch)
        ),
        "decode": state(t=torch.zeros(batch), decode=~denoise),
        "mixed/padded": state(
            t=t.masked_fill(mixed, 0.0), decode=mixed, attention_mask=valid
        ),
    }


def elf_samplers() -> dict[str, ELFSampler]:
    """ELF's sampler with guidance and without (a scale of 1), and without
    the stepping back toward noise."""
    return {
        "guided": ELFSampler(4, gamma=1.5, guidance_scale=3.0),
        "unguided": ELFSampler(4, gamma=1.5, guidance_scale=1.0),
        "deterministic": ELFSampler(4, gamma=0.0, guidance_scale=3.0),
    }
