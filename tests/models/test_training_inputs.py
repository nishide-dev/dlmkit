"""Extra keyword inputs of a bound method's ``forward`` reach the objective.

transformers' ``Trainer`` and the Lightning module call ``model(**batch)``,
so a method conditioned on something besides the tokens (a class label, a
guidance signal) needs the batch's extra keys to reach its objective. The
rule: in training, a keyword that ``forward`` does not name itself is passed
to the objective when the objective's ``forward`` names it as a parameter
that can be passed by keyword, other than the three it receives
positionally and ``generator`` and ``target_mask``, which ``forward`` fills;
any other keyword raises ``TypeError``, naming the objective and the
keyword. The tests below use the class-conditional masked diffusion of
``tests.support.class_conditional``.
"""

import inspect
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from dlmkit.data import DiffusionCollator
from dlmkit.methods import BoundMethod, mdlm_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.objectives import DenoisingModel, MDLMObjective
from dlmkit.registry import register
from dlmkit.types import LossOutput
from tests.support.class_conditional import (
    LENGTH,
    LETTERS,
    MASK,
    LabeledMDLM,
    LabeledSampler,
    LabeledState,
    LabelNet,
    LabelNetConfig,
    conditional_method,
    letters,
    second_letter_accuracy,
)


def _batch(size: int = 4, seed: int = 0) -> tuple[Tensor, Tensor]:
    data = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 2, (size,), generator=data)
    return letters(labels, data), labels


def _unconditional(objective: MDLMObjective) -> BoundMethod:
    torch.manual_seed(0)
    network = DDiTModel(
        DDiTConfig(vocab_size=LETTERS + 1, hidden_size=16, num_layers=1, num_heads=2)
    )
    return mdlm_method(mask_token_id=LETTERS, objective=objective).bind(network)


def test_a_keyword_the_objective_names_reaches_it() -> None:
    model = conditional_method().train()
    ids, labels = _batch()
    received: list[dict[str, Any]] = []
    model.objective.register_forward_pre_hook(
        lambda module, args, kwargs: received.append(dict(kwargs)), with_kwargs=True
    )
    loss = model(
        input_ids=ids, label=labels, generator=torch.Generator().manual_seed(1)
    )
    assert torch.equal(received[0]["label"], labels)
    # Exactly the loss of the objective called with the keyword.
    direct = model.objective(
        model, ids, None, generator=torch.Generator().manual_seed(1), label=labels
    )
    assert torch.equal(loss.loss, direct.loss)


def test_the_keyword_changes_the_loss() -> None:
    model = conditional_method().train()
    ids, labels = _batch(8)
    with_label = model(
        input_ids=ids, label=labels, generator=torch.Generator().manual_seed(1)
    ).loss
    without = model(input_ids=ids, generator=torch.Generator().manual_seed(1)).loss
    assert not torch.equal(with_label, without)


def test_a_collated_batch_with_an_extra_key_trains() -> None:
    model = conditional_method().train()
    ids, labels = _batch()
    batch = DiffusionCollator(pad_token_id=0)([{"input_ids": row} for row in ids])
    batch["label"] = labels
    loss = model(**batch, generator=torch.Generator().manual_seed(1)).loss
    direct = model.objective(
        model,
        ids,
        batch["attention_mask"].bool(),
        generator=torch.Generator().manual_seed(1),
        label=labels,
    )
    assert torch.equal(loss, direct.loss)


def test_a_batch_with_context_passes_the_target_mask_and_the_keyword() -> None:
    model = conditional_method().train()
    ids, labels = _batch()
    received: list[dict[str, Any]] = []
    model.objective.register_forward_pre_hook(
        lambda module, args, kwargs: received.append(dict(kwargs)), with_kwargs=True
    )
    batch = DiffusionCollator(pad_token_id=0)(
        [{"prompt_ids": row[:2], "completion_ids": row[2:]} for row in ids.tolist()]
    )
    model(**batch, label=labels, generator=torch.Generator().manual_seed(1))
    assert torch.equal(received[0]["label"], labels)
    assert not bool(received[0]["target_mask"][:, :2].any())


def test_a_keyword_the_objective_does_not_name_is_refused() -> None:
    plain = _unconditional(MDLMObjective()).train()
    ids, labels = _batch()
    with pytest.raises(TypeError) as caught:
        plain(input_ids=ids, label=labels)
    message = str(caught.value)
    assert "MDLMObjective" in message and "'label'" in message
    assert "takes none" in message

    model = conditional_method().train()
    with pytest.raises(TypeError) as caught:
        model(input_ids=ids, label=labels, guidance=labels)
    message = str(caught.value)
    assert "LabeledMDLM" in message and "'guidance'" in message
    assert "takes: label" in message


@register("test_keyword_names_objective")
class _NamesTheFilledArguments(MDLMObjective):
    """An objective whose forward names the arguments the model fills."""

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        return super().forward(
            model,
            input_ids,
            attention_mask,
            generator=generator,
            target_mask=target_mask,
        )


@register("test_keyword_var_objective")
class _TakesAnyKeyword(MDLMObjective):
    """An objective whose forward takes ``**kwargs`` and names nothing."""

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        **kwargs: Any,
    ) -> LossOutput:
        return super().forward(model, input_ids, attention_mask, **kwargs)


@pytest.mark.parametrize("name", ["model", "target_mask"])
def test_the_arguments_the_model_fills_are_refused(name: str) -> None:
    model = _unconditional(_NamesTheFilledArguments()).train()
    ids, _ = _batch()
    with pytest.raises(TypeError, match=f"'{name}'") as caught:
        model(input_ids=ids, **{name: torch.ones_like(ids, dtype=torch.bool)})
    assert "takes none" in str(caught.value)


def test_a_var_keyword_parameter_names_nothing() -> None:
    model = _unconditional(_TakesAnyKeyword()).train()
    ids, labels = _batch()
    assert any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        for p in inspect.signature(model.objective.forward).parameters.values()
    )
    with pytest.raises(TypeError, match="'label'"):
        model(input_ids=ids, label=labels)


def test_latents_stay_an_input_of_a_prediction() -> None:
    model = conditional_method().train()
    with pytest.raises(TypeError, match="prediction"):
        model(latents=torch.zeros(4, LENGTH, 2))


# --- the worked example: class-conditional training, sampling, saving -----------


def _trained(steps: int = 150) -> BoundMethod:
    model = conditional_method().train()
    data = torch.Generator().manual_seed(0)
    draws = torch.Generator().manual_seed(1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(steps):
        labels = torch.randint(0, 2, (32,), generator=data)
        loss = model(input_ids=letters(labels, data), label=labels, generator=draws)
        optimizer.zero_grad()
        loss.loss.backward()
        optimizer.step()
    return model.eval()


def test_training_through_forward_learns_to_read_the_label() -> None:
    labels = torch.arange(64) % 2
    untrained = conditional_method().eval()
    assert second_letter_accuracy(untrained, labels, labels) < 0.5
    model = _trained()
    assert second_letter_accuracy(model, labels, labels) == 1.0
    # With the other label, the other direction.
    assert second_letter_accuracy(model, labels, 1 - labels) == 0.0


def test_the_sampler_generates_each_row_in_its_label_direction() -> None:
    model = _trained()
    labels = [0, 1] * 8
    out = LabeledSampler(labels=labels, num_steps=LENGTH).sample_bound(
        model,
        batch_size=len(labels),
        seq_len=LENGTH,
        generator=torch.Generator().manual_seed(2),
    )
    assert out.tokens.shape == (16, LENGTH) and out.nfe == LENGTH
    assert not bool((out.tokens == MASK).any())
    step = (out.tokens[:, 1:] - out.tokens[:, :-1]) % LETTERS
    expected = torch.tensor([1 if label == 0 else LETTERS - 1 for label in labels])
    agree = (step == expected[:, None]).float().mean()
    # One position at a time, left to right: each draw sees its left
    # neighbours and the label.
    assert float(agree) > 0.9


def test_the_built_in_sampler_cannot_build_labelled_states() -> None:
    from dlmkit.samplers import ConfidenceUnmaskingSampler

    model = conditional_method().eval()
    with pytest.raises(TypeError, match="reads LabeledState"):
        ConfidenceUnmaskingSampler(num_steps=2).sample_bound(
            model,
            batch_size=2,
            seq_len=LENGTH,
            generator=torch.Generator().manual_seed(0),
        )


def test_the_conditional_network_reads_back_its_weights(tmp_path: Path) -> None:
    """transformers refuses to save the network's configuration, whose
    ``max_length`` is the name of a generation parameter, so the weights are
    saved without it."""
    model = _trained(20)
    ids, labels = _batch()
    t = torch.full((4,), 0.7)
    file = tmp_path / "model.safetensors"
    save_file(model.network.state_dict(), file)
    network = LabelNet(LabelNetConfig())
    network.load_state_dict(load_file(file), strict=True)
    reloaded = model.method.bind(network).eval()
    assert isinstance(reloaded.objective, LabeledMDLM)
    state = LabeledState(x=ids, t=t, label=labels)
    expected = model.predict(state).log_probs
    assert expected is not None
    actual = reloaded.predict(state).log_probs
    assert actual is not None
    assert torch.equal(actual, expected)
    loss = reloaded.train()(
        input_ids=ids, label=labels, generator=torch.Generator().manual_seed(3)
    ).loss
    assert torch.isfinite(loss)
