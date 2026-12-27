"""The publisher-named MDLM, BD3-LM, FLUNG 8B and Nemotron-Labs-Sigma in the
form that the tests of the entrances share (training, evaluation, adapters,
placement, saving): each composed model of the baseline's sizes and the plain
model with the same weights, the names of one's tensors in the other, and
states to predict on.

The sizes and the renaming are those of ``tests/plain/test_<family>_method.py``;
FLUNG's MLP has the width that the published rule gives, so that the plain
model reads back what it saved.
"""

from functools import cache
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import flung_8b_method
from dlmkit.models import DiffusionLanguageModel, FLUNGConfig, flung_8b_config
from dlmkit.models.ddit._plain_modeling import BD3LM, MDLM, SEDD
from dlmkit.models.ddit._plain_udlm_duo import DUO, UDLM
from dlmkit.models.flung._plain_configuration import FlungConfig
from dlmkit.models.flung._plain_modeling import FlungModel
from dlmkit.types import DiffusionState
from tests.models.ports import sigma_cases
from tests.plain import test_bd3lm_method as bd3lm
from tests.plain import test_flung_method as flung
from tests.plain import test_sigma_method as sigma
from tests.plain.baseline import cases, inputs

Pair = tuple[DiffusionLanguageModel, BoundMethod]

# --- MDLM and BD3-LM ----------------------------------------------------------------

DDIT_ONLY = (
    "backbone.rotary_emb.inv_freq",
    "rotary_emb.inv_freq",
    "sampling_eps_min",
    "sampling_eps_max",
)
"""The tensors that a published file of the DDiT family stores and the network
does not compute with: buffers of the plain model, absent from the composed
one. SEDD's names have no prefix."""


def ddit_shared(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """``state`` without the tensors of :data:`DDIT_ONLY`; the state of any
    other family, which has none of these names, as it is."""
    return {name: value for name, value in state.items() if name not in DDIT_ONLY}


def without_stored_buffers(identities: list[dict[str, Any]], network: Any) -> None:
    """In the ``conditions["model"]`` of evaluation records of a plain model
    of the DDiT family (MDLM, BD3-LM, SEDD, UDLM, Duo), check that the numbers
    of elements by dtype are exactly those of the buffers of :data:`DDIT_ONLY`
    that ``network`` holds, and leave none, as in the composed model's record.
    Nothing for the other families."""
    if not isinstance(network, MDLM | BD3LM | SEDD | UDLM | DUO):
        return
    held: dict[str, int] = {}
    for name, value in network.named_buffers():
        if name in DDIT_ONLY:
            dtype = str(value.dtype).removeprefix("torch.")
            held[dtype] = held.get(dtype, 0) + value.numel()
    assert identities and held
    for identity in identities:
        assert identity["buffer_dtypes"] == held
        identity["buffer_dtypes"] = {}


def ddit_network_name(name: str) -> str:
    """The name in the composed model's network of a tensor of the plain
    model, an adapter's included: the inverse of ``files.published_name``."""
    for published, today in (
        ("backbone.vocab_embed.lora_", "embedding.lora_"),
        ("backbone.vocab_embed.embedding", "embedding.weight"),
        ("backbone.output_layer.linear.", "head."),
    ):
        if name.startswith(published):
            return today + name.removeprefix(published)
    return name


def bd3lm_pair(
    seed: int = 9, dtype: torch.dtype = torch.float32, *, dropout: float = 0.0
) -> Pair:
    """BD3-LM with a stored range of times, which the caller reads from the
    plain model and passes to the preset."""
    composed, bound = bd3lm.pair(seed, dtype, clipped=True, dropout=dropout)
    assert isinstance(bound.network, BD3LM)
    assert bound.network.time_range() is not None
    return composed, bound


def block_examples() -> list[dict[str, list[int]]]:
    """Training examples of every form the collator takes, each a whole
    number of BD3-LM's blocks long (8 or 12): so is every batch of them,
    whichever rows it holds. The lengths of ``cases.examples`` are not, and
    the block-diffusion objective refuses such a batch."""
    return [
        {"input_ids": [3, 4, 5, 6, 7, 8, 9, 10]},
        {"input_ids": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]},
        {
            "input_ids": [2, 9, 4, 20, 21, 22, 23, 24],
            "labels": [-100, -100, 4, 20, 21, 22, 23, 24],
        },
        {"prompt_ids": [5, 6, 7], "completion_ids": [8, 9, 10, 11, 12, 13, 14, 15, 16]},
        {"input_ids": [30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19]},
        {"prompt_ids": [1, 2], "completion_ids": [3, 4, 5, 6, 7, 8]},
        {"input_ids": [16, 17, 18, 19, 20, 21, 22, 23]},
        {"input_ids": [7, 7, 8, 8, 9, 9, 10, 10]},
    ]


def give_bd3lm_whole_blocks(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For a test with a parameter that names BD3-LM, replace the examples of
    ``cases`` (and so its batches, and what ``record``'s procedures train on)
    with :func:`block_examples`, for the composed and the plain model alike."""
    call = getattr(request.node, "callspec", None)
    if call is not None and any("bd3lm" in str(v) for v in call.params.values()):
        for module in (cases, inputs):
            monkeypatch.setattr(module, "examples", block_examples)


# --- FLUNG 8B -----------------------------------------------------------------------

FLUNG_WIDTH = 16


def flung_pair(seed: int = 1) -> Pair:
    config = FlungConfig(
        vocab_size=cases.VOCAB, d_model=FLUNG_WIDTH, depth=2, n_heads=2
    )
    network = FLUNGConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.d_model,
        num_layers=config.depth,
        num_heads=config.n_heads,
        intermediate_size=config.intermediate_size,
    )
    composed = DiffusionLanguageModel(flung_8b_config(network=network))
    cases.randomize(composed, seed)
    model = FlungModel(config)
    weights = composed.state_dict()
    model.load_state_dict(
        {name: weights[flung.composed_name(name)] for name in model.state_dict()}
    )
    return composed, flung_8b_method().bind(model.train(composed.training))


def flung_states() -> dict[str, DiffusionState]:
    """The calls of a block generation (without a cache) and calls with one
    time per row."""
    generator = torch.Generator().manual_seed(30)
    clean = torch.randn(2, 12, FLUNG_WIDTH, generator=generator)
    calls = cases.flung_states(clean, cases.BLOCK, seed=31)
    return {
        **{name: state for name, state, _ in calls},
        **cases.flung_row_states(2, 6, FLUNG_WIDTH, seed=32),
    }


# --- Nemotron-Labs-Sigma ------------------------------------------------------------


def sigma_pair(seed: int = 1) -> Pair:
    composed = cases.sigma(seed)
    return composed, sigma.bound_of(composed)


@cache
def _sigma_network_names() -> dict[str, str]:
    composed, _ = sigma_pair()
    return {
        sigma_cases.published_name(name): name for name in composed.network.state_dict()
    }


def sigma_network_name(name: str) -> str:
    """The name in the composed model's network of a tensor of the plain
    model."""
    return _sigma_network_names()[name]


def sigma_states() -> dict[str, DiffusionState]:
    """The calls of a block generation (without a cache) and the
    unconditional call of the guidance."""
    clean = cases.tokens(2, 11, seed=250)
    calls = cases.sigma_states(clean, prompt=3, block=cases.BLOCK, seed=251)
    return {
        **{name: state for name, state, _ in calls},
        "alone": cases.sigma_block_state(2, 3, cases.BLOCK, seed=252),
    }
