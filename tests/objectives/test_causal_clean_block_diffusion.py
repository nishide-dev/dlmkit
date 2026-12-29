"""Block diffusion with a causal clean stream and the autoregressive term, on
a tiny Nemotron-Labs-Diffusion model in float64 on the CPU (random weights).

The one forward pass over the noisy and the clean sequence is compared with
the separate calls it stands for: the clean half with a causal call on the
clean sequence alone and with transformers' own causal model of the same
weights, each noisy block with the uncached block call of
``NemotronDiffusionSampler``, and the loss and its gradient with the sum of
those calls' terms. Also: which inputs receive a gradient from each term,
one block with a time per row against ``MDLMObjective``, and the
autoregressive term alone against the shifted cross-entropy of a causal call.
"""

from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import Ministral3Config, Ministral3ForCausalLM

from dlmkit.functional.masked import mdlm_weight
from dlmkit.methods import BoundMethod, nemotron_diffusion_method
from dlmkit.objectives import BlockDiffusionObjective, MDLMObjective
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.samplers.nemotron_diffusion import _block_structure
from dlmkit.schedules import UniformTimeSampler
from dlmkit.types import DiffusionState, Prediction
from tests.support.published_layouts import NEMOTRON_MASK as MASK
from tests.support.published_layouts import tiny_model

B, L, S = 2, 12, 4
SAMPLER = UniformTimeSampler(eps=1e-3, low_discrepancy=False)


def _model(**options: Any) -> BoundMethod:
    objective = BlockDiffusionObjective(
        options.pop("block_size", S), SAMPLER, clean_stream="causal", **options
    )
    method = nemotron_diffusion_method(mask_token_id=MASK, objective=objective)
    return method.bind(tiny_model("nemotron", seed=0)).double().eval()


def _causal_lm(model: BoundMethod) -> Ministral3ForCausalLM:
    """transformers' causal model (its default: attention is causal) with the
    configuration and the weights of the bound model."""
    fields = {
        name: getattr(model.config, name)
        for name in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "hidden_act",
            "max_position_embeddings",
            "rms_norm_eps",
            "rope_parameters",
            "sliding_window",
            "tie_word_embeddings",
        )
    }
    causal = Ministral3ForCausalLM(Ministral3Config(**fields)).double()
    names = {"encoder": "model", "diffusion_head": "lm_head"}
    state = {}
    for name, value in model.network.state_dict().items():
        head, rest = name.split(".", 1)
        state[f"{names[head]}.{rest}"] = value
    causal.load_state_dict(state, strict=True)
    return causal.eval()


def _tokens(seed: int = 1) -> Tensor:
    return torch.randint(3, MASK, (B, L), generator=torch.Generator().manual_seed(seed))


def _capture(
    monkeypatch: pytest.MonkeyPatch, model: BoundMethod
) -> list[tuple[DiffusionState, Prediction]]:
    seen: list[tuple[DiffusionState, Prediction]] = []
    predict = model.predict

    def recording(state: DiffusionState, **kwargs: Any) -> Prediction:
        prediction = predict(state, **kwargs)
        seen.append((state, prediction))
        return prediction

    monkeypatch.setattr(model, "predict", recording)
    return seen


def _causal_state(x: Tensor) -> DiffusionState:
    length = x.shape[1]
    return DiffusionState(
        x=x,
        t=torch.zeros(x.shape[0], dtype=torch.float64),
        attention_structure=torch.ones(length, length, dtype=torch.bool).tril()[
            None, None
        ],
        position_ids=torch.arange(length)[None],
    )


def _block_call(x0: Tensor, xt: Tensor, lo: int, hi: int) -> DiffusionState:
    """The sampler's uncached call for the block ``lo .. hi - 1``: the clean
    tokens before it, then the block, under the sampler's structure."""
    return DiffusionState(
        x=torch.cat([x0[:, :lo], xt[:, lo:hi]], dim=1),
        t=torch.zeros(x0.shape[0], dtype=torch.float64),
        attention_structure=_block_structure(lo, hi, x0.device),
        position_ids=torch.arange(hi)[None],
    )


def _logits(prediction: Prediction) -> Tensor:
    assert prediction.logits is not None
    return prediction.logits


def test_the_clean_half_is_the_causal_call_and_transformers_causal_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(ar_weight=1.0, diffusion_weight=0.3)
    seen = _capture(monkeypatch, model)
    ids = _tokens()
    with torch.no_grad():
        model(input_ids=ids, generator=torch.Generator().manual_seed(2))
        clean = _logits(seen[0][1])[:, L:]
        alone = _logits(model.predict(_causal_state(ids)))
    causal = _causal_lm(model)
    with torch.no_grad():
        theirs = causal(input_ids=ids).logits
    assert torch.equal(clean, alone)
    assert torch.equal(clean, theirs)


@pytest.mark.recorded_cpu
def test_each_noisy_block_is_the_samplers_block_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(ar_weight=1.0, diffusion_weight=0.3)
    seen = _capture(monkeypatch, model)
    ids = _tokens()
    with torch.no_grad():
        model(input_ids=ids, generator=torch.Generator().manual_seed(2))
        state, prediction = seen[0]
        xt = state.x[:, :L]
        assert bool((xt == MASK).any())
        for lo in range(0, L, S):
            hi = lo + S
            block = _logits(model.predict(_block_call(ids, xt, lo, hi)))[:, lo:hi]
            assert torch.equal(_logits(prediction)[:, lo:hi], block), lo


def test_each_term_reaches_only_the_inputs_it_conditions_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With padding and context: the autoregressive term reaches no noisy
    # input, and the diffusion term of block b reaches no clean input of
    # block b or later and no noisy input of another block.
    model = _model(ar_weight=1.0, diffusion_weight=1.0)
    embeddings: list[Tensor] = []

    def keep(module: nn.Module, args: Any, output: Tensor) -> None:
        output.retain_grad()
        embeddings.append(output)

    model.get_input_embeddings().register_forward_hook(keep)
    seen = _capture(monkeypatch, model)
    ids = _tokens()
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[1, -3:] = False
    labels = ids.masked_fill(~mask, -100)
    labels[0, :2] = -100
    model(
        input_ids=ids,
        attention_mask=mask,
        labels=labels,
        generator=torch.Generator().manual_seed(2),
    )
    embedded = embeddings[0]
    state, prediction = seen[0]
    xt = state.x[:, :L]

    # The autoregressive term alone: the same draws with the diffusion term
    # weighted by 0.
    ar_only = _model(ar_weight=1.0, diffusion_weight=0.0)
    ar_embeddings: list[Tensor] = []

    def keep_ar(module: nn.Module, args: Any, output: Tensor) -> None:
        output.retain_grad()
        ar_embeddings.append(output)

    ar_only.get_input_embeddings().register_forward_hook(keep_ar)
    ar_out = ar_only(
        input_ids=ids,
        attention_mask=mask,
        labels=labels,
        generator=torch.Generator().manual_seed(2),
    )
    ar_out.loss.backward()
    grad = ar_embeddings[0].grad
    assert grad is not None
    assert bool((grad[:, :L] == 0).all())
    assert bool((grad[:, L:][mask] != 0).any())

    log_probs = prediction.log_probs
    assert log_probs is not None
    scored = labels != -100
    for b in range(L // S):
        lo, hi = b * S, (b + 1) * S
        masked = (xt[:, lo:hi] == MASK) & scored[:, lo:hi]
        if not bool(masked.any()):
            continue
        nll = -log_probs[:, lo:hi].gather(-1, ids[:, lo:hi, None])[..., 0]
        embedded.grad = None
        (nll * masked).sum().backward(retain_graph=True)
        grad = embedded.grad
        assert grad is not None
        assert bool((grad[:, L + lo :] == 0).all()), b
        assert bool((grad[:, :lo] == 0).all()) and bool((grad[:, hi:L] == 0).all()), b
        assert bool((grad[:, lo:hi] != 0).any()), b


def test_one_block_with_a_time_per_row_is_mdlm() -> None:
    model = _model(block_size=L, time_per="row")
    ids = _tokens()
    with torch.no_grad():
        block = model(input_ids=ids, generator=torch.Generator().manual_seed(3))
        swapped = model.method.swap(objective=MDLMObjective(SAMPLER)).bind(model.model)
        mdlm = swapped(input_ids=ids, generator=torch.Generator().manual_seed(3))
    # The same draws and the same noisy positions; the calls differ only by
    # the clean half that no noisy position attends to, so the losses agree
    # to float64 rounding.
    torch.testing.assert_close(block.loss, mdlm.loss, rtol=1e-12, atol=0.0)


def test_the_autoregressive_term_alone_is_the_shifted_cross_entropy() -> None:
    model = _model(ar_weight=1.0, diffusion_weight=0.0)
    ids = _tokens()
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[1, -3:] = False
    labels = ids.masked_fill(~mask, -100)
    labels[0, :2] = -100
    with torch.no_grad():
        out = model(
            input_ids=ids,
            attention_mask=mask,
            labels=labels,
            generator=torch.Generator().manual_seed(2),
        )
        logits = _logits(model.predict(_causal_state(ids)))
    counted = (labels[:, 1:] != -100) & mask[:, :-1]
    # In float32, as the term (and the parameterization's log-softmax).
    nll = torch.nn.functional.cross_entropy(
        logits[:, :-1].float().transpose(1, 2), ids[:, 1:], reduction="none"
    )
    # Row 1's padding is at the end, so its valid prefix is the causal call
    # on the whole row: the clean half equals the causal call there too.
    torch.testing.assert_close(out.loss, nll[counted].mean(), rtol=1e-6, atol=0.0)


def test_the_loss_and_gradient_are_those_of_the_separate_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(time_per="row", ar_weight=1.0, diffusion_weight=0.3)
    seen = _capture(monkeypatch, model)
    ids = _tokens()
    out = model(input_ids=ids, generator=torch.Generator().manual_seed(2))
    out.loss.backward()
    one_pass = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }
    model.zero_grad()
    state = seen[0][0]
    xt, t = state.x[:, :L], state.t[:, :L]

    schedule = cast(HasMaskingSchedule, model.process).schedule
    # The log-probabilities, and so both terms, are float32 (the
    # parameterization's log-softmax); the comparison is to float32 rounding.
    diffusion = torch.zeros(())
    for lo in range(0, L, S):
        hi = lo + S
        log_probs = model.predict(_block_call(ids, xt, lo, hi)).log_probs
        assert log_probs is not None
        nll = -log_probs[:, lo:hi].gather(-1, ids[:, lo:hi, None])[..., 0]
        tb = t[:, lo]
        weight = mdlm_weight(schedule.alpha(tb), schedule.alpha_prime(tb))
        diffusion = diffusion + (weight[:, None] * nll * (xt[:, lo:hi] == MASK)).sum()
    diffusion = diffusion / ids.numel()
    logits = _logits(model.predict(_causal_state(ids)))
    ar = torch.nn.functional.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)
    )
    separate = 0.3 * diffusion + 1.0 * ar
    separate.backward()
    torch.testing.assert_close(out.loss, separate, rtol=1e-6, atol=0.0)
    torch.testing.assert_close(out.metrics["ar_loss"], ar.detach(), rtol=1e-6, atol=0.0)
    for name, parameter in model.named_parameters():
        if name in one_pass:
            assert parameter.grad is not None, name
            torch.testing.assert_close(
                one_pass[name], parameter.grad, rtol=1e-5, atol=1e-7, msg=name
            )
    assert one_pass.keys() == {
        n for n, p in model.named_parameters() if p.grad is not None
    }
