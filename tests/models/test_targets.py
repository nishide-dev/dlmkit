"""Context positions (labels of -100) in training: kept clean, attended to and
not scored, for the objectives of masked diffusion; refused by the others; and
a batch without context positions trains exactly as before."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.functional.masked import mdlm_weight
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    elf_method,
    mdlm_method,
    sedd_uniform_method,
)
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    EmbeddingDiffusionConfig,
    EmbeddingDiffusionModel,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    TransformerModel,
)
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.objectives import D3PMObjective, GaussianX0Objective, ScoreEntropyObjective
from dlmkit.parameterizations import SoftmaxParameterization, X0Parameterization
from dlmkit.processes import GaussianDiffusion, UniformDiffusion
from dlmkit.schedules import CosineGaussianSchedule, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState

SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}
VOCAB = 64
MASK = VOCAB - 1


def _randomized(model: BoundMethod) -> BoundMethod:
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))
    return model.train()


def _ddit(time_conditioning: bool) -> DDiTModel:
    return DDiTModel(
        DDiTConfig(
            vocab_size=VOCAB,
            cond_dim=16,
            dropout=0.0,
            time_conditioning=time_conditioning,
            **SIZES,
        )
    )


def _mdlm(**options: Any) -> BoundMethod:
    return _randomized(mdlm_method(mask_token_id=MASK, **options).bind(_ddit(False)))


def _prompt_completion() -> tuple[Tensor, Tensor, Tensor]:
    """A batch of 3 sequences of 12: a prompt of 5 tokens (labels -100), the
    completion, and row 1 padded at its last 3 positions."""
    generator = torch.Generator().manual_seed(11)
    ids = torch.randint(0, MASK, (3, 12), generator=generator)
    mask = torch.ones(3, 12, dtype=torch.bool)
    mask[1, 9:] = False
    labels = ids.clone()
    labels[:, :5] = -100
    labels[~mask] = -100
    return ids, mask, labels


class _Recorder:
    """Records the network's inputs and keeps the gradient of its output."""

    def __init__(self, model: BoundMethod) -> None:
        self.calls: list[tuple[dict[str, Any], Tensor]] = []
        self.handle = model.network.register_forward_hook(self._hook, with_kwargs=True)

    def _hook(self, module: Any, args: tuple, kwargs: dict, output: Any) -> None:
        output.logits.retain_grad()
        self.calls.append((dict(kwargs), output.logits))


def test_context_reaches_the_network_clean_and_attended_and_is_not_scored() -> None:
    model = _mdlm()
    ids, mask, labels = _prompt_completion()
    context = (labels == -100) & mask
    target = (labels != -100) & mask
    for seed in range(8):
        recorder = _Recorder(model)
        out = model(
            input_ids=ids,
            attention_mask=mask,
            labels=labels,
            generator=torch.Generator().manual_seed(seed),
        )
        recorder.handle.remove()
        assert out.loss is not None and out.metrics is not None
        ((kwargs, logits),) = recorder.calls
        xt, t = kwargs["input_ids"], kwargs["timestep"]
        # Clean and attended at every drawn time.
        assert torch.equal(xt[context], ids[context])
        assert torch.equal(kwargs["attention_mask"], mask)
        # The loss by hand: the MDLM weight times the NLL of the masked targets,
        # per target token.
        with torch.no_grad():
            state = DiffusionState(x=xt, t=t, attention_mask=mask)
            log_probs = model.predict(state).log_probs
        assert log_probs is not None
        nll = -log_probs.gather(-1, ids[..., None])[..., 0]
        schedule = LogLinearInterpolatingSchedule(eps=1e-3)
        weight = mdlm_weight(schedule.alpha(t), schedule.alpha_prime(t))
        scored = target & (xt == MASK)
        expected = (
            weight[:, None] * torch.where(scored, nll, 0.0)
        ).sum() / target.sum()
        torch.testing.assert_close(out.loss.detach(), expected)
        assert torch.equal(out.metrics["diffusion_loss"], out.loss.detach())
        # No gradient reaches the network's output at context positions.
        out.loss.backward()
        assert logits.grad is not None
        assert not logits.grad[context].any()
        assert logits.grad[scored].abs().sum() > 0
        model.zero_grad()


@pytest.mark.parametrize(
    "objective",
    [
        lambda: D3PMObjective(16),
        lambda: ScoreEntropyObjective(score_from="log_probs"),
    ],
)
def test_masked_family_keeps_the_context_clean(objective: Callable[[], Any]) -> None:
    model = _mdlm(
        schedule=LogLinearInterpolatingSchedule(eps=0.0), objective=objective()
    )
    ids, mask, labels = _prompt_completion()
    context = (labels == -100) & mask
    recorder = _Recorder(model)
    out = model(
        input_ids=ids,
        attention_mask=mask,
        labels=labels,
        generator=torch.Generator().manual_seed(0),
    )
    recorder.handle.remove()
    assert out.loss is not None and bool(out.loss.isfinite())
    ((kwargs, logits),) = recorder.calls
    assert torch.equal(kwargs["input_ids"][context], ids[context])
    out.loss.backward()
    assert logits.grad is not None and not logits.grad[context].any()


def _gaussian() -> BoundMethod:
    config = EmbeddingDiffusionConfig(
        network=TransformerConfig(embedding_dim=8, **SIZES),
        representation=EmbeddingRepresentationConfig(vocab_size=VOCAB, embedding_dim=8),
    )
    method = DiffusionMethod(
        GaussianDiffusion(CosineGaussianSchedule()),
        X0Parameterization(),
        GaussianX0Objective(),
    )
    return method.bind(EmbeddingDiffusionModel(config))


def _uniform_d3pm() -> BoundMethod:
    method = DiffusionMethod(
        UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), VOCAB),
        SoftmaxParameterization(),
        D3PMObjective(16),
    )
    return method.bind(TransformerModel(TransformerConfig(vocab_size=VOCAB, **SIZES)))


def _elf() -> BoundMethod:
    config = ELFConfig(
        encoder={
            "model_type": "t5",
            "vocab_size": VOCAB,
            "d_model": 16,
            "d_kv": 4,
            "d_ff": 32,
            "num_layers": 1,
            "num_heads": 4,
        },
        allow_random_encoder=True,
        vocab_size=60,
        max_position_embeddings=16,
        bottleneck_dim=4,
        **SIZES,
    )
    return elf_method().bind(ELF(config))


UNSUPPORTED: dict[str, Callable[[], BoundMethod]] = {
    "uniform_d3pm": _uniform_d3pm,
    "uniform": lambda: sedd_uniform_method(vocab_size=VOCAB).bind(_ddit(True)),
    "gaussian": _gaussian,
    "elf": _elf,
}


@pytest.mark.parametrize("name", sorted(UNSUPPORTED))
def test_objectives_that_cannot_keep_a_context_refuse_it(name: str) -> None:
    model = UNSUPPORTED[name]()
    ids, mask, labels = _prompt_completion()
    ids, labels = ids % 60, labels.where(labels == -100, labels % 60)
    with pytest.raises(ValueError, match="does not support a target mask"):
        model(input_ids=ids, attention_mask=mask, labels=labels)
    # Without context positions the same batch trains.
    full = labels.where(~((labels == -100) & mask), ids)
    out = model(
        input_ids=ids,
        attention_mask=mask,
        labels=full,
        generator=torch.Generator().manual_seed(0),
    )
    assert out.loss is not None and bool(out.loss.isfinite())


def test_labels_without_context_train_exactly_as_input_ids() -> None:
    model = _mdlm()
    ids, mask, _ = _prompt_completion()

    def loss(**batch: Tensor) -> Tensor:
        out = model(generator=torch.Generator().manual_seed(5), **batch)
        assert out.loss is not None
        return out.loss

    reference = loss(input_ids=ids, attention_mask=mask)
    assert torch.equal(loss(input_ids=ids, attention_mask=mask, labels=ids), reference)
    # -100 only at padding marks nothing as context.
    padded = ids.masked_fill(~mask, -100)
    assert torch.equal(
        loss(input_ids=ids, attention_mask=mask, labels=padded), reference
    )
    assert torch.equal(loss(attention_mask=mask, labels=padded), reference)


def test_an_all_target_mask_is_the_unmasked_loss() -> None:
    model = _mdlm()
    ids, mask, _ = _prompt_completion()
    objective = model.objective

    def loss(target_mask: Tensor | None) -> Tensor:
        return objective(
            model,
            ids,
            mask,
            generator=torch.Generator().manual_seed(2),
            target_mask=target_mask,
        ).loss

    assert torch.equal(loss(torch.ones_like(mask)), loss(None))
    with pytest.raises(TypeError, match=r"torch\.bool"):
        loss(torch.ones_like(ids))
    with pytest.raises(ValueError, match="no valid target token"):
        loss(torch.zeros_like(mask))


def test_context_needs_its_tokens() -> None:
    model = _mdlm()
    _, mask, labels = _prompt_completion()
    with pytest.raises(ValueError, match="give input_ids"):
        model(attention_mask=mask, labels=labels)


def _manual_mdlm_loss(
    model: BoundMethod, kwargs: dict[str, Any], clean: Tensor, target: Tensor
) -> Tensor:
    """The MDLM loss by hand from the network's recorded input."""
    xt, t, mask = kwargs["input_ids"], kwargs["timestep"], kwargs["attention_mask"]
    with torch.no_grad():
        log_probs = model.predict(DiffusionState(x=xt, t=t, attention_mask=mask))
    assert log_probs.log_probs is not None
    nll = -log_probs.log_probs.gather(-1, clean[..., None])[..., 0]
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    weight = mdlm_weight(schedule.alpha(t), schedule.alpha_prime(t))
    scored = target & (xt == MASK)
    return (weight[:, None] * torch.where(scored, nll, 0.0)).sum() / target.sum()


def test_labels_are_the_targets_and_input_ids_the_context() -> None:
    model = _mdlm()
    ids, mask, labels = _prompt_completion()
    # Labels that differ from input_ids at the targets: the labels are the
    # clean targets; input_ids supplies only the context.
    labels = labels.where(labels == -100, (labels + 7) % MASK)
    ids_seen = ids.clone()
    ids_seen[:, 5:] = 0
    target = (labels != -100) & mask
    clean = torch.where(labels == -100, ids, labels)
    for seed in range(4):
        recorder = _Recorder(model)
        out = model(
            input_ids=ids_seen,
            attention_mask=mask,
            labels=labels,
            generator=torch.Generator().manual_seed(seed),
        )
        recorder.handle.remove()
        ((kwargs, _),) = recorder.calls
        xt = kwargs["input_ids"]
        assert torch.equal(xt[~target & mask], ids_seen[~target & mask])
        unmasked = target & (xt != MASK)
        assert torch.equal(xt[unmasked], labels[unmasked])
        assert out.loss is not None
        torch.testing.assert_close(
            out.loss.detach(), _manual_mdlm_loss(model, kwargs, clean, target)
        )


def test_a_row_without_targets_contributes_nothing() -> None:
    model = _mdlm()
    ids, mask, labels = _prompt_completion()
    labels[2] = -100  # row 2 is all context
    target = (labels != -100) & mask
    for seed in range(4):
        recorder = _Recorder(model)
        out = model(
            input_ids=ids,
            attention_mask=mask,
            labels=labels,
            generator=torch.Generator().manual_seed(seed),
        )
        recorder.handle.remove()
        ((kwargs, logits),) = recorder.calls
        assert torch.equal(kwargs["input_ids"][2], ids[2])
        assert out.loss is not None
        # The denominator counts the targets of the other rows only.
        torch.testing.assert_close(
            out.loss.detach(), _manual_mdlm_loss(model, kwargs, ids, target)
        )
        out.loss.backward()
        assert logits.grad is not None and not logits.grad[2].any()
        model.zero_grad()
