"""``BlockDiffusionSampler(use_cache=True)``: every call passes the start of
its block as ``commit_until``, so the first call of a block writes the
previous block (fully fixed prompt blocks in the first call) and the others
only read; the plan of calls, and so ``nfe``, is that of the uncached run.

The comparison that is promised is teacher-forced: each cached call's
prediction is compared with the uncached prediction of the same state.
Token equality between a cached and an uncached run is not promised (a
small numerical difference can change a discrete choice); the fixed-seed
float64 comparison below is a regression observation, not a proof of
equivalence.

With ``use_cache=False`` (the default) the sampler's outputs are those it
produced before the cache existed, bit for bit (recorded below).
"""

from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import BoundMethod, dream_method, nemotron_diffusion_method
from dlmkit.models import NemotronLabsDiffusionConfig, NemotronLabsDiffusionModel
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.registry import from_config, register, to_config
from dlmkit.samplers import BlockDiffusionSampler, Sampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState, Prediction
from tests.samplers.networks import bd3lm, swapped

V = 16


def _model(
    dtype: torch.dtype = torch.float32, *, layers: int = 2, block: int = 4
) -> BoundMethod:
    model = bd3lm(
        V,
        block,
        hidden_size=16,
        num_layers=layers,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
    ).eval()
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.2)
    return model.to(dtype)


class _Calls:
    """Wraps ``model.predict`` and records each call: the state, the cache's
    length before the call, ``commit_until``, the prediction and the
    network's raw output."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.original = model.predict
        self.calls: list[dict[str, Any]] = []
        self.raw: list[Tensor] = []
        model.network.register_forward_hook(self._hook)
        model.predict = self._predict

    def _hook(self, module: nn.Module, args: Any, output: Any) -> None:
        self.raw.append(output.logits.detach().clone())

    def uncached(self, state: DiffusionState) -> tuple[Tensor, Tensor]:
        """The uncached log-probabilities and raw output for ``state``."""
        with torch.no_grad():
            log_probs = cast(Tensor, self.original(state).log_probs)
        return log_probs, self.raw.pop()

    def _predict(self, state: DiffusionState, **options: Any) -> Prediction:
        cache = options.get("cache")
        before = None
        if cache is not None:
            lengths = {layer.get_seq_length() for layer in cache.layers}
            before = lengths.pop() if lengths else 0
        prediction = self.original(state, **options)
        self.calls.append(
            {
                "state": state,
                "p": before,
                "commit_until": options.get("commit_until"),
                "log_probs": cast(Tensor, prediction.log_probs).clone(),
                "raw": self.raw.pop(),
            }
        )
        return prediction


SAMPLERS = {
    "first_hitting": lambda **o: BlockDiffusionSampler(4, **o),
    "first_hitting_float32": lambda **o: BlockDiffusionSampler(
        4, sampling_dtype="float32", **o
    ),
    "top_p": lambda **o: BlockDiffusionSampler(4, top_p=0.9, **o),
    "ancestral": lambda **o: BlockDiffusionSampler(
        4, reveal="ancestral", time_grid=LinearTimeGrid(5), **o
    ),
}
PROMPTS: dict[str, dict[str, Any]] = {
    "no_prompt": {"batch_size": 2, "seq_len": 16},
    # Two whole blocks and one position of the third fixed.
    "prompt": {
        "prompt_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]] * 2),
        "seq_len": 16,
    },
}


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
@pytest.mark.parametrize("prompt", list(PROMPTS))
@pytest.mark.parametrize("label", list(SAMPLERS))
def test_each_cached_call_agrees_with_the_uncached_call_on_its_state(
    label: str, prompt: str, dtype: torch.dtype
) -> None:
    model = _model(dtype)
    calls = _Calls(model)
    out = SAMPLERS[label](use_cache=True).sample_bound(
        model, generator=torch.Generator().manual_seed(3), **PROMPTS[prompt]
    )
    assert out.nfe == len(calls.calls)
    p = 0
    for call in calls.calls:
        state = call["state"]
        lo = state.x.shape[1] - 4
        # Every call commits up to the start of its block, so a block's first
        # call starts at the previous block's start and the others at its own.
        assert call["commit_until"] == lo
        assert call["p"] == p
        expected, expected_raw = calls.uncached(state)
        assert call["raw"].shape[1] == state.x.shape[1] - p
        if dtype == torch.float64:
            torch.testing.assert_close(
                call["raw"], expected_raw[:, p:], rtol=0.0, atol=1e-10
            )
        else:
            torch.testing.assert_close(call["raw"], expected_raw[:, p:])
        # The log-probabilities are float32 whatever the network's dtype
        # (SUBS normalises in float32).
        torch.testing.assert_close(call["log_probs"], expected[:, p:])
        p = lo
    if prompt == "prompt":
        # The fixed blocks are skipped and committed in the first call.
        first = calls.calls[0]
        assert first["p"] == 0 and first["commit_until"] == 8
        assert first["state"].x.shape[1] == 12


@pytest.mark.parametrize("prompt", list(PROMPTS))
@pytest.mark.parametrize("label", list(SAMPLERS))
def test_the_number_of_calls_is_that_of_the_uncached_run(
    label: str, prompt: str
) -> None:
    model = _model()
    cached = SAMPLERS[label](use_cache=True).sample_bound(
        model, generator=torch.Generator().manual_seed(1), **PROMPTS[prompt]
    )
    uncached = SAMPLERS[label]().sample_bound(
        model, generator=torch.Generator().manual_seed(1), **PROMPTS[prompt]
    )
    assert cached.nfe == uncached.nfe


@pytest.mark.parametrize("prompt", list(PROMPTS))
@pytest.mark.parametrize("label", list(SAMPLERS))
def test_tokens_of_a_cached_float64_run_as_a_fixed_seed_regression(
    label: str, prompt: str
) -> None:
    """A regression observation, not a promise: on this float64 model and
    these seeds the cached run draws the uncached run's tokens. A small
    numerical difference at a discrete choice can make two runs differ."""
    model = _model(torch.float64)
    outputs = [
        SAMPLERS[label](use_cache=use_cache).sample_bound(
            model, generator=torch.Generator().manual_seed(seed), **PROMPTS[prompt]
        )
        for seed in (0, 1)
        for use_cache in (False, True)
    ]
    assert torch.equal(outputs[0].tokens, outputs[1].tokens)
    assert torch.equal(outputs[2].tokens, outputs[3].tokens)


# Recorded with the sampler before the cache existed (the same model, prompt
# and seeds), so that the default stays bit for bit what it was.
RECORDED = {
    "first_hitting": (
        [
            [3, 4, 5, 6, 7, 4, 12, 12, 12, 13, 3, 13],
            [6, 7, 8, 9, 10, 10, 9, 10, 7, 8, 14, 4],
        ],
        7,
        [[9, 13, 13, 8, 7, 11, 1, 3], [2, 1, 13, 9, 4, 11, 12, 12]],
        8,
    ),
    "first_hitting_float32": (
        [
            [3, 4, 5, 6, 7, 12, 12, 7, 5, 1, 3, 2],
            [6, 7, 8, 9, 10, 2, 3, 4, 13, 0, 5, 3],
        ],
        7,
        [[4, 4, 8, 4, 2, 2, 4, 1], [10, 5, 7, 9, 5, 14, 1, 6]],
        8,
    ),
    "top_p": (
        [
            [3, 4, 5, 6, 7, 4, 12, 12, 12, 13, 3, 13],
            [6, 7, 8, 9, 10, 10, 9, 10, 7, 1, 14, 4],
        ],
        7,
        [[9, 13, 13, 13, 7, 11, 1, 3], [2, 1, 13, 9, 4, 11, 12, 12]],
        8,
    ),
    "ancestral": (
        [
            [3, 4, 5, 6, 7, 3, 4, 13, 5, 7, 0, 10],
            [6, 7, 8, 9, 10, 9, 9, 14, 0, 9, 4, 7],
        ],
        10,
        [[7, 13, 8, 3, 4, 14, 8, 13], [6, 11, 7, 2, 2, 9, 4, 4]],
        10,
    ),
}


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("label", list(SAMPLERS))
def test_without_the_cache_the_outputs_are_unchanged_bit_for_bit(
    label: str, explicit: bool
) -> None:
    model = _model()
    options = {"use_cache": False} if explicit else {}
    prompted = SAMPLERS[label](**options).sample_bound(
        model,
        prompt_ids=torch.tensor([[3, 4, 5, 6, 7], [6, 7, 8, 9, 10]]),
        seq_len=12,
        generator=torch.Generator().manual_seed(5),
    )
    free = SAMPLERS[label](**options).sample_bound(
        model, batch_size=2, seq_len=8, generator=torch.Generator().manual_seed(6)
    )
    tokens, nfe, free_tokens, free_nfe = RECORDED[label]
    assert prompted.tokens.tolist() == tokens and prompted.nfe == nfe
    assert free.tokens.tolist() == free_tokens and free.nfe == free_nfe


def test_the_step_form_is_refused_with_the_cache() -> None:
    model = _model()
    with pytest.raises(ValueError, match="use_cache"):
        BlockDiffusionSampler(4, use_cache=True).scheduler_bound(model)
    BlockDiffusionSampler(4).scheduler_bound(model)


def test_use_cache_is_a_bool_kept_in_the_configuration() -> None:
    with pytest.raises(TypeError, match="use_cache"):
        BlockDiffusionSampler(4, use_cache=cast(Any, 1))
    assert "use_cache" not in to_config(BlockDiffusionSampler(4))
    config = to_config(BlockDiffusionSampler(4, use_cache=True))
    assert config["use_cache"] is True
    rebuilt = cast(BlockDiffusionSampler, from_config(config, kind=Sampler))
    assert rebuilt.use_cache is True
    assert "prefix_cache" in rebuilt.requires_network
    assert "prefix_cache" not in BlockDiffusionSampler(4).requires_network


def _without_the_cache(name: str) -> BoundMethod:
    """Dream or Nemotron-Labs-Diffusion under a rotary embedding that changes
    with the call."""
    sizes: dict[str, Any] = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 32,
        "mask_token_id": 60,
    }
    rope = {"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0}
    if name == "dream":
        network = DreamModel(
            DreamConfig(
                **sizes,
                shift_logits=False,
                pad_token_id=0,
                bos_token_id=0,
                eos_token_id=0,
            )
        )
        # Its configuration takes no such embedding as an argument; the network
        # reads its configuration when it is asked for its capabilities.
        network.config.rope_parameters = rope
        return dream_method(mask_token_id=60).bind(network).eval()
    nemotron = NemotronLabsDiffusionModel(
        NemotronLabsDiffusionConfig(
            **sizes,
            head_dim=8,
            rope_parameters={
                **rope,
                "llama_4_scaling_beta": 0.1,
                "original_max_position_embeddings": 32,
            },
            bos_token_id=1,
            eos_token_id=2,
        )
    )
    return nemotron_diffusion_method(mask_token_id=60).bind(nemotron).eval()


@pytest.mark.parametrize("name", ["dream", "nemotron"])
def test_a_network_without_the_cache_is_refused_before_any_call(name: str) -> None:
    # Networks that declare every capability the uncached sampler requires
    # of the network, but not the cache.
    model = _without_the_cache(name)
    network = cast(Any, model.network)
    assert set(BlockDiffusionSampler(4).requires_network) <= set(network.capabilities)
    calls = _Calls(model)
    with pytest.raises(IncompatibleComponentsError, match="prefix_cache"):
        BlockDiffusionSampler(4, use_cache=True).sample_bound(
            model, batch_size=2, seq_len=8, generator=torch.Generator().manual_seed(0)
        )
    assert not calls.calls


class _Mean(SUBSParameterization):
    """Averages the logits over the positions, and does not declare again."""

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: Any
    ) -> Prediction:
        mean = raw.mean(dim=1, keepdim=True).expand_as(raw)
        return super().forward(mean, state, process=process)


@register("test_block_diffusion_cache_mean")
class _RegisteredMean(_Mean):
    pass


def test_a_parameterization_that_is_not_positionwise_is_refused() -> None:
    model = swapped(_model(), parameterization=_RegisteredMean())
    calls = _Calls(model)
    with pytest.raises(IncompatibleComponentsError, match="positionwise"):
        BlockDiffusionSampler(4, use_cache=True).sample_bound(
            model, batch_size=2, seq_len=8, generator=torch.Generator().manual_seed(0)
        )
    assert not calls.calls
    # Without the cache it samples as before.
    BlockDiffusionSampler(4).sample_bound(
        model, batch_size=2, seq_len=8, generator=torch.Generator().manual_seed(0)
    )


class _NoNetwork(nn.Module):
    pass


def test_a_model_without_a_network_is_refused() -> None:
    model = _model()
    stand_in = cast(Any, _NoNetwork())
    stand_in.process = model.process
    stand_in.representation = None
    stand_in.parameterization = model.parameterization
    stand_in.objective = model.objective
    stand_in.predict = model.predict
    with pytest.raises(IncompatibleComponentsError, match="no network"):
        BlockDiffusionSampler(4, use_cache=True).check(stand_in)
