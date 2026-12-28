"""A class-conditional masked diffusion written with the public API only.

The tests of the training inputs use it: a state subclass that carries a
class label, a network that reads it (``state_type`` and ``state_inputs``),
an objective whose ``forward`` takes ``label=`` (the batch key that
``Trainer`` and the Lightning module pass to the model's ``forward``) and a
sampler that builds labelled states. The data makes the label matter: class
0 counts up through the letters, class 1 counts down, from a random first
letter, so a model that reads the label predicts the second letter from the
first; one that does not is right half of the time at best.

The names registered here differ from those of the documentation's example,
so both can be defined in one process.
"""

from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.functional import sample_categorical
from dlmkit.functional.masked import masked_nll, mdlm_weight
from dlmkit.methods import mdlm_method
from dlmkit.methods.method import BoundMethod
from dlmkit.models import DiffusionModelOutput, DiffusionPreTrainedModel
from dlmkit.objectives import (
    DenoisingModel,
    Objective,
    check_target_mask,
    keep_context,
    scored_positions,
)
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.registry import register
from dlmkit.samplers import Canvas, Sampler, SamplerOutput, SamplingModel
from dlmkit.schedules import UniformTimeSampler
from dlmkit.types import DiffusionState, LossOutput

LETTERS = 8
MASK = LETTERS
LENGTH = 8
CLASSES = 2


def letters(labels: Tensor, generator: torch.Generator) -> Tensor:
    """Sequences that count up (label 0) or down (label 1) through the
    letters, modulo ``LETTERS``, from a random first letter."""
    start = torch.randint(0, LETTERS, (labels.shape[0], 1), generator=generator)
    step = 1 - 2 * labels[:, None]
    return (start + step * torch.arange(LENGTH)) % LETTERS


@dataclass
class LabeledState(DiffusionState):
    """A state with the class label of each row, ``[B]`` long; ``None``
    asks the network for its unconditional prediction."""

    label: Tensor | None = field(default=None, kw_only=True)


class LabelNetConfig(PreTrainedConfig):
    model_type = "test_label_net"

    def __init__(
        self,
        vocab_size: int = LETTERS + 1,
        num_classes: int = CLASSES,
        hidden_size: int = 32,
        max_length: int = LENGTH,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.max_length = max_length
        super().__init__(**kwargs)


class LabelNet(DiffusionPreTrainedModel):
    """Token, position and label embeddings, then two convolutions along the
    sequence. It ignores the time."""

    config_class = LabelNetConfig
    reads_time = False
    capabilities = ()
    state_type = LabeledState
    state_inputs = {"class_labels": "label"}  # noqa: RUF012 - the base's annotation

    def __init__(self, config: LabelNetConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        hidden = config.hidden_size
        self.tokens = nn.Embedding(config.vocab_size, hidden)
        self.positions = nn.Embedding(config.max_length, hidden)
        # The last row is the unconditional ("no label") embedding.
        self.labels = nn.Embedding(config.num_classes + 1, hidden)
        self.mix1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.mix2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.head = nn.Linear(hidden, config.vocab_size)
        self.post_init()

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        class_labels: Tensor | None = None,
        **kwargs: object,
    ) -> DiffusionModelOutput:
        assert input_ids is not None
        batch, length = input_ids.shape
        if class_labels is None:
            class_labels = torch.full(
                (batch,), self.config.num_classes, device=input_ids.device
            )
        h = (
            self.tokens(input_ids)
            + self.positions(torch.arange(length, device=input_ids.device))
            + self.labels(class_labels)[:, None, :]
        )
        h = h + torch.relu(self.mix1(h.transpose(1, 2))).transpose(1, 2)
        h = h + torch.relu(self.mix2(h.transpose(1, 2))).transpose(1, 2)
        return DiffusionModelOutput(logits=self.head(h))


AutoConfig.register("test_label_net", LabelNetConfig, exist_ok=True)
AutoModel.register(LabelNetConfig, LabelNet, exist_ok=True)


@register("test_labeled_mdlm")
class LabeledMDLM(Objective):
    """MDLM's loss on states that carry the batch's labels."""

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    state_type = LabeledState

    def __init__(self) -> None:
        super().__init__()
        self.time_sampler = UniformTimeSampler()

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
        label: Tensor | None = None,
    ) -> LossOutput:
        check_target_mask(target_mask, input_ids)
        process = cast(HasMaskingSchedule, model.process)
        scored = scored_positions(attention_mask, target_mask)
        t = self.time_sampler.sample(
            input_ids.shape[0], device=input_ids.device, generator=generator
        )
        noisy = model.process.corrupt(
            input_ids, t, attention_mask=attention_mask, generator=generator
        ).state
        state = LabeledState(
            x=noisy.x, t=noisy.t, attention_mask=noisy.attention_mask, label=label
        )
        state = keep_context(state, input_ids, target_mask)
        log_probs = model.predict(state).log_probs
        assert log_probs is not None
        weight = mdlm_weight(process.schedule.alpha(t), process.schedule.alpha_prime(t))
        nll = masked_nll(log_probs, input_ids, state.x, process.mask_token_id, scored)
        num_tokens = input_ids.numel() if scored is None else int(scored.sum())
        return LossOutput(loss=(weight * nll).sum() / num_tokens)


@register("test_labeled_unmasking")
class LabeledSampler(Sampler):
    """Reveal an equal share of the positions per step, left to right, each
    drawn from the prediction for the row's label."""

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)

    def __init__(self, labels: list[int], num_steps: int = 4) -> None:
        self.labels = list(labels)
        self.num_steps = num_steps

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        if canvas.batch_size != len(self.labels):
            raise ValueError(
                f"{len(self.labels)} labels for a batch of {canvas.batch_size}"
            )
        process = cast(HasMaskingSchedule, model.process)
        label = torch.tensor(self.labels, device=canvas.device)
        shape = (canvas.batch_size, canvas.seq_len)
        x = model.process.sample_prior(shape, device=canvas.device, generator=generator)
        per_step = -(-canvas.seq_len // self.num_steps)
        for step in range(self.num_steps):
            masked = x == process.mask_token_id
            t = process.schedule.time_at_masked_fraction(masked.float().mean(-1))
            state = LabeledState(x=x, t=t, label=label)
            log_probs = model.predict(state).log_probs
            assert log_probs is not None
            draws = sample_categorical(log_probs, generator=generator)
            reveal = torch.zeros(shape, dtype=torch.bool, device=canvas.device)
            reveal[:, step * per_step : (step + 1) * per_step] = True
            x = torch.where(reveal & masked, draws, x)
        return SamplerOutput(tokens=x, nfe=self.num_steps)


def conditional_method() -> BoundMethod:
    """A fresh model: the network above bound to the masked-diffusion preset
    with the objective above."""
    torch.manual_seed(0)
    method = mdlm_method(mask_token_id=MASK, objective=LabeledMDLM())
    return method.bind(LabelNet(LabelNetConfig()))


def second_letter_accuracy(
    model: SamplingModel, labels: Tensor, given: Tensor | None
) -> float:
    """How often the most probable second letter, given only the first letter
    and the label ``given``, is the second letter of sequences of class
    ``labels``. With ``given`` equal to ``labels`` a model that reads the
    label reaches 1; with the other label, 0."""
    generator = torch.Generator().manual_seed(123)
    clean = letters(labels, generator)
    x = torch.full_like(clean, MASK)
    x[:, 0] = clean[:, 0]
    state = LabeledState(x=x, t=torch.full((labels.shape[0],), 0.99), label=given)
    with torch.no_grad():
        log_probs = model.predict(state).log_probs
    assert log_probs is not None
    return float((log_probs[:, 1].argmax(-1) == clean[:, 1]).float().mean())
