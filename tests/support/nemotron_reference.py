"""A small random Nemotron-Labs-Diffusion model, a bias on its output layer
that places chosen tokens at chosen positions, and a reference of the
publisher's generation routine written from a description of it in words.

The reference is a test specification, not the publisher's code (whose
licence is undetermined, so it is neither copied nor paraphrased here). It
follows the routine's described control flow: a causal call on the prompt
that fills a transformers cache and gives the first token of the first block
(its seed) from the last position; for each block, the seed followed by mask
tokens, up to ``block_length`` bidirectional calls on the block that read the
cache without keeping it (no call once no row's block holds a mask), each
revealing by confidence (and the threshold); after any call that leaves, in
some row, an EOS in the block with no mask before it, the block ends for
every row; then a causal call on the block that keeps it in the cache and
gives the next seed from its last position. After a block, when every row
holds an EOS somewhere in its generated part, it returns the rows cut one
past the latest of their first EOS tokens. It counts the block calls and
the causal calls after the blocks, not the call on the prompt. It drives
DLMKit's network in the publisher's call shape: the backbone
``network.encoder`` with transformers' ``DynamicCache`` and its ``is_causal``
switch.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle
from transformers import DynamicCache

from dlmkit.methods import nemotron_diffusion_method
from dlmkit.methods.method import BoundMethod
from dlmkit.models._network import DiffusionModelOutput
from dlmkit.models._prefix_cache import call_backbone
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronLabsDiffusionModel,
)

VOCAB = 64
MASK = 60
EOS = 2
PAD = 0
MAX_POSITIONS = 64
# Large enough to decide an argmax and a softmax, small enough that its
# exponential stays finite in float64 (the Gumbel scores exponentiate).
BIG = 100.0


def network_config() -> NemotronLabsDiffusionConfig:
    """A tiny Ministral 3 shape with the published rotary embedding (YaRN)
    and query scaling."""
    return NemotronLabsDiffusionConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        max_position_embeddings=MAX_POSITIONS,
        mask_token_id=MASK,
        bos_token_id=1,
        eos_token_id=EOS,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 4.0,
            "original_max_position_embeddings": MAX_POSITIONS,
            "llama_4_scaling_beta": 0.1,
        },
    )


def bound(dtype: torch.dtype = torch.float64, seed: int = 0) -> BoundMethod:
    """The tiny network bound to the preset, every weight replaced by random
    values large enough for the attention to be far from uniform."""
    network = NemotronLabsDiffusionModel(network_config())
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
                * 0.3
            )
    network.set_attn_implementation("sdpa")
    method = nemotron_diffusion_method(mask_token_id=MASK)
    return method.bind(network).to(dtype).eval()


def network_of(bound: BoundMethod) -> NemotronLabsDiffusionModel:
    network = bound.network
    assert isinstance(network, NemotronLabsDiffusionModel)
    return network


@dataclass(frozen=True)
class Rule:
    """Add ``strength`` to the logit of ``token`` at the output position
    ``position`` of a call whose attention is lower triangular (``causal``)
    or not, in the rows whose first token is ``row`` (every row for
    ``None``)."""

    causal: bool
    position: int
    token: int
    row: int | None = None
    strength: float = BIG


@dataclass(frozen=True)
class Bias:
    """A function of the network's output: the tokens of ``suppressed`` lose
    ``BIG`` everywhere (so that they appear only where a rule puts them),
    then each rule applies. It depends on the absolute position of an output
    and on whether the call's attention is lower triangular, so the same
    computation gets the same bias in a one-pass call and in a call on a
    cache."""

    rules: Sequence[Rule] = ()
    suppressed: Sequence[int] = (EOS, MASK)

    def __call__(
        self, logits: Tensor, first_tokens: Tensor, offset: int, causal: bool
    ) -> Tensor:
        out = logits.clone()
        out[..., list(self.suppressed)] -= BIG
        for rule in self.rules:
            index = rule.position - offset
            if rule.causal != causal or not 0 <= index < out.shape[1]:
                continue
            rows = (
                torch.ones_like(first_tokens, dtype=torch.bool)
                if rule.row is None
                else first_tokens == rule.row
            )
            out[rows, index, rule.token] = (
                logits[rows, index, rule.token] + rule.strength
            )
        return out


def _offset(mask: object, ids: Tensor) -> int:
    """The number of cached positions before a call's ``q`` new ones: its
    structured mask is ``[B, 1, q, p + q]`` (0 without a structured mask)."""
    if isinstance(mask, Tensor) and mask.dim() == 4:
        return mask.shape[-1] - ids.shape[1]
    return 0


def _lower_triangular(mask: object, offset: int) -> bool:
    """Whether a structured mask lets each new position see the cached
    positions, itself and the new positions before it, and nothing else."""
    return (
        isinstance(mask, Tensor)
        and mask.dim() == 4
        and torch.equal(mask, torch.ones_like(mask).tril(diagonal=offset))
    )


def install(network: nn.Module, bias: Bias) -> RemovableHandle:
    """Apply ``bias`` to every call of ``network``, uncached (the output at
    index ``i`` is the position ``i``) or on a cache of ``p`` positions (the
    output at index ``i`` is the position ``p + i``; the rows are told apart
    by their first tokens as given to the last call on no cache)."""
    first: list[Tensor] = []

    def hook(
        module: nn.Module,
        args: Any,
        kwargs: dict[str, Any],
        output: DiffusionModelOutput,
    ) -> DiffusionModelOutput:
        mask = kwargs.get("attention_mask")
        ids = kwargs["input_ids"]
        offset = _offset(mask, ids)
        causal = _lower_triangular(mask, offset)
        if offset == 0:
            first[:] = [ids[:, 0]]
        assert output.logits is not None
        return DiffusionModelOutput(
            logits=bias(output.logits, first[0], offset, causal)
        )

    return network.register_forward_hook(hook, with_kwargs=True)


@dataclass
class Reference:
    """What the reference returns: the tokens (prompt included, cut as the
    routine cuts them), its count of calls, each call made, in order
    (``"prompt"``, ``"block"`` or ``"commit"``), and the tokens each call
    stands for: the prompt, or every token up to the end of its block (the
    cache and the call's input together)."""

    tokens: Tensor
    nfe: int
    calls: list[str] = field(default_factory=list)
    inputs: list[Tensor] = field(default_factory=list)


def _counts(masked: Tensor, steps: int) -> Tensor:
    """``n // steps`` reveals per step and one more in the first ``n % steps``
    steps, for each row's ``n`` masked positions, ``[B, steps]``."""
    n = masked[:, None]
    step = torch.arange(steps)[None, :]
    return n // steps + (step < n % steps).long()


def _reveal(
    logits: Tensor,
    block: Tensor,
    counts: Tensor,
    threshold: float | None,
    temperature: float,
    generator: torch.Generator | None,
) -> Tensor:
    """One reveal of the routine, from its description: the candidate is the
    argmax of the logits (with Gumbel scores from float64 uniforms at a
    positive temperature); the confidence is the candidate's probability
    under the softmax in the logits' dtype, at masked positions only; each
    row ranks its positions with one ``topk``, of its count, or with a
    threshold of its number of masked positions, keeping the first and,
    with a threshold, the later ones not below it."""
    if temperature > 0:
        wide = logits.to(torch.float64)
        uniform = torch.rand(wide.shape, dtype=torch.float64, generator=generator)
        candidates = (wide.exp() / (-uniform.log()) ** temperature).argmax(-1)
    else:
        candidates = logits.argmax(-1)
    probabilities = logits.softmax(-1)
    confidence = probabilities.gather(-1, candidates[..., None])[..., 0]
    masked = block == MASK
    confidence = torch.where(masked, confidence, -torch.inf)
    chosen = torch.zeros_like(masked)
    for row in range(block.shape[0]):
        k = int(masked[row].sum()) if threshold is not None else int(counts[row])
        order = confidence[row].topk(k).indices
        for rank, index in enumerate(order.tolist()):
            if (
                rank > 0
                and threshold is not None
                and confidence[row, index] < threshold
            ):
                continue
            chosen[row, index] = True
    return torch.where(chosen & masked, candidates, block)


def _seed(
    last: Tensor, temperature: float, generator: torch.Generator | None
) -> Tensor:
    if temperature > 0:
        probabilities = torch.softmax(last / temperature, dim=-1)
        return torch.multinomial(probabilities, 1, generator=generator)[:, 0]
    return last.argmax(-1)


def _ends_block(block: Tensor, eos: int) -> bool:
    """Whether some row holds an EOS in the block with no mask before its
    first one."""
    for row in block:
        where = (row == eos).nonzero()
        if len(where) and not bool((row[: int(where[0])] == MASK).any()):
            return True
    return False


def reference(
    network: NemotronLabsDiffusionModel, *args: Any, **options: Any
) -> Reference:
    """:func:`run_reference` on ``network``'s backbone and output layer."""
    return run_reference(network.encoder, network.diffusion_head, *args, **options)


@torch.no_grad()
def run_reference(
    backbone: nn.Module,
    head: nn.Module,
    prompt_ids: Tensor,
    max_new_tokens: int,
    block_length: int,
    *,
    threshold: float | None = None,
    temperature: float = 0.0,
    eos_token_id: int | None = None,
    generator: torch.Generator | None = None,
    bias: Bias | None = None,
) -> Reference:
    """The routine as described (see the module), on a network's
    backbone and output layer, with ``bias`` applied to every output.
    ``eos_token_id=None`` checks no EOS (the routine itself would then read
    the configuration's EOS; that default is not reproduced here)."""
    assert max_new_tokens % block_length == 0
    batch, prompt_length = prompt_ids.shape
    first_tokens = prompt_ids[:, 0]
    cache = DynamicCache()
    calls: list[str] = []
    inputs: list[Tensor] = []

    def run(ids: Tensor, offset: int, is_causal: bool) -> Tensor:
        hidden = call_backbone(
            backbone, cache, input_ids=ids, is_causal=is_causal
        ).last_hidden_state
        logits = head(hidden)
        # A block of one position attending to the cache and itself is a
        # causal call.
        causal = is_causal or ids.shape[1] == 1
        return logits if bias is None else bias(logits, first_tokens, offset, causal)

    calls.append("prompt")
    inputs.append(prompt_ids.clone())
    seed = _seed(run(prompt_ids, 0, True)[:, -1], temperature, generator)
    x = prompt_ids.clone()
    nfe = 0
    for b in range(max_new_tokens // block_length):
        lo = prompt_length + b * block_length
        block = torch.full((batch, block_length), MASK, dtype=x.dtype)
        block[:, 0] = seed
        x = torch.cat([x, block], dim=1)
        counts = _counts((x[:, lo:] == MASK).sum(-1), block_length)
        for step in range(block_length):
            if not bool((x[:, lo:] == MASK).any()):
                break
            nfe += 1
            calls.append("block")
            inputs.append(x.clone())
            logits = run(x[:, lo:], lo, False)
            # The block call does not keep its keys and values.
            cache.crop(-block_length)
            x[:, lo:] = _reveal(
                logits, x[:, lo:], counts[:, step], threshold, temperature, generator
            )
            if eos_token_id is not None and _ends_block(x[:, lo:], eos_token_id):
                break
        nfe += 1
        calls.append("commit")
        inputs.append(x.clone())
        seed = _seed(run(x[:, lo:], lo, True)[:, -1], temperature, generator)
        if eos_token_id is not None:
            is_eos = x[:, prompt_length:] == eos_token_id
            if bool(is_eos.any(-1).all()):
                last = int(is_eos.long().argmax(-1).max())
                return Reference(x[:, : prompt_length + last + 1], nfe, calls, inputs)
    return Reference(x, nfe, calls, inputs)


def record_calls(network: nn.Module) -> tuple[list[str], RemovableHandle]:
    """The kind of each call of ``network`` (``"causal"`` for a
    lower-triangular attention, on a cache or not, ``"block"`` otherwise), in
    order."""
    kinds: list[str] = []

    def hook(module: nn.Module, args: Any, kwargs: dict[str, Any]) -> None:
        mask = kwargs.get("attention_mask")
        assert isinstance(mask, Tensor)
        lower = _lower_triangular(mask, _offset(mask, kwargs["input_ids"]))
        kinds.append("causal" if lower else "block")

    handle = network.register_forward_pre_hook(hook, with_kwargs=True)
    return kinds, handle
