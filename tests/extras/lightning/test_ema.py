"""EMACallback: the average of the weights, its use for validation, its place
in checkpoints, and saving it as a transformers model."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightning as L
import pytest
import torch
from torch import Tensor, nn
from transformers import PreTrainedConfig

from dlmkit.methods import mdlm_method
from dlmkit.models import (
    MDLM,
    DiffusionModelOutput,
    DiffusionPreTrainedModel,
    MDLMConfig,
)
from dlmkit.training import DiffusionModule, EMACallback
from dlmkit.training._lightning import EMA_CHECKPOINT_KEY

State = dict[str, Tensor]
VOCAB = 5
MASK = VOCAB
DECAY = 0.5


class _ToyConfig(PreTrainedConfig):
    model_type = "test_ema_toy"


class _Toy(DiffusionPreTrainedModel):
    """A network with a trainable layer and a buffer it overwrites (each
    training call increments ``running``, so an average of buffers would not
    reproduce it)."""

    config_class = _ToyConfig
    reads_time = False
    capabilities = ()

    def __init__(self) -> None:
        super().__init__(_ToyConfig())
        torch.manual_seed(0)
        self.vocab_size = VOCAB + 1
        self.embed = nn.Embedding(VOCAB + 1, 3)
        self.head = nn.Linear(3, VOCAB + 1)
        self.running: Tensor
        self.register_buffer("running", torch.zeros(()))
        self.seen_in_validation: list[State] = []
        self.fail_validation = False

    def forward(
        self, input_ids: Tensor | None = None, **kwargs: object
    ) -> DiffusionModelOutput:
        assert input_ids is not None
        if self.training:
            self.running += 1
        else:
            self.seen_in_validation.append(_clone(self))
            if self.fail_validation:
                raise RuntimeError("validation failed")
        return DiffusionModelOutput(logits=self.head(self.embed(input_ids)))


def _module(model: nn.Module, **options: Any) -> DiffusionModule:
    return DiffusionModule(model, mdlm_method(mask_token_id=MASK), **options)


def _batches(n: int) -> list[dict[str, Tensor]]:
    generator = torch.Generator().manual_seed(0)
    return [
        {"input_ids": torch.randint(0, VOCAB, (2, 4), generator=generator)}
        for _ in range(n)
    ]


def _clone(module: nn.Module) -> State:
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def _ema_state(ema: EMACallback, module: DiffusionModule) -> State:
    with ema.ema_weights(module):
        return _clone(module.model)


def _equal(a: State, b: State) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


class _RecordWeights(L.Callback):
    """The model before the first step and after every batch."""

    def __init__(self) -> None:
        self.states: list[State] = []

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if not self.states:
            self.states.append(_clone(pl_module.get_submodule("model")))

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self.states.append(_clone(pl_module.get_submodule("model")))


@pytest.mark.parametrize("accumulate", [1, 2])
def test_the_average_follows_each_optimizer_step(
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    accumulate: int,
) -> None:
    module = _module(_Toy(), learning_rate=0.1)
    ema = EMACallback(decay=DECAY)
    recorder = _RecordWeights()
    make_trainer(
        max_epochs=1, accumulate_grad_batches=accumulate, callbacks=[ema, recorder]
    ).fit(module, make_loader(_batches(4)), make_loader(_batches(1)))

    # ema_0 = theta_0; ema_k = decay * ema_{k-1} + (1 - decay) * theta_k after
    # each optimizer step.
    initial, *after_batches = recorder.states
    stepped = after_batches[accumulate - 1 :: accumulate]
    expected = dict(initial)
    for theta in stepped:
        for name in ("embed.weight", "head.weight", "head.bias"):
            expected[name] = DECAY * expected[name] + (1 - DECAY) * theta[name]
    # Buffers are copied, not averaged.
    expected["running"] = stepped[-1]["running"]
    actual = _ema_state(ema, module)
    for name, value in actual.items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=1e-6)


def test_validation_runs_on_the_average_and_restores_the_weights(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    model = _Toy()
    module = _module(model, learning_rate=0.1)
    ema = EMACallback(decay=DECAY)
    recorder = _RecordWeights()
    make_trainer(max_epochs=1, callbacks=[ema, recorder]).fit(
        module, make_loader(_batches(3)), make_loader(_batches(1))
    )
    trained = recorder.states[-1]
    average = _ema_state(ema, module)
    assert not _equal(average, trained)
    assert len(model.seen_in_validation) == 1
    assert _equal(model.seen_in_validation[0], average)
    assert _equal(_clone(model), trained)


def test_the_weights_are_restored_when_validation_raises(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    model = _Toy()
    model.fail_validation = True
    recorder = _RecordWeights()
    trainer = make_trainer(max_epochs=1, callbacks=[EMACallback(DECAY), recorder])
    with pytest.raises(RuntimeError, match="validation failed"):
        trainer.fit(
            _module(model, learning_rate=0.1),
            make_loader(_batches(3)),
            make_loader(_batches(1)),
        )
    assert _equal(_clone(model), recorder.states[-1])


def test_a_checkpoint_holds_the_training_weights_and_the_average(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    module = _module(_Toy(), learning_rate=0.1)
    ema = EMACallback(decay=DECAY)
    trainer = make_trainer(max_epochs=1, callbacks=[ema])
    trainer.fit(module, make_loader(_batches(3)), make_loader(_batches(1)))
    path = tmp_path / "last.ckpt"
    with ema.ema_weights(module):
        # Saved while the average is swapped in.
        trainer.save_checkpoint(path)
    checkpoint = torch.load(path, weights_only=True)
    trained = _clone(module.model)
    saved = {k.removeprefix("model."): v for k, v in checkpoint["state_dict"].items()}
    assert _equal(saved, trained)
    assert _equal(checkpoint[EMA_CHECKPOINT_KEY], _ema_state(ema, module))

    resumed = EMACallback(decay=DECAY)
    make_trainer(max_epochs=1, callbacks=[resumed]).validate(
        _module(_Toy()), make_loader(_batches(1)), ckpt_path=path,
        verbose=False,
    )  # fmt: skip
    assert resumed._ema is not None
    assert _equal(resumed._ema, checkpoint[EMA_CHECKPOINT_KEY])


def test_the_average_saves_as_a_transformers_model(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    torch.manual_seed(0)
    model = MDLM(
        MDLMConfig(vocab_size=8, hidden_dim=16, n_blocks=1, n_heads=2,
                   cond_dim=8, dropout=0.0)
    )  # fmt: skip
    module = DiffusionModule(model, mdlm_method(mask_token_id=7), learning_rate=1e-2)
    ema = EMACallback(decay=DECAY)
    batches = [{"input_ids": torch.randint(0, 7, (2, 6))} for _ in range(3)]
    make_trainer(max_steps=3, callbacks=[ema], limit_val_batches=0).fit(
        module, make_loader(batches), make_loader(batches[:1])
    )
    with ema.ema_weights(module):
        model.save_pretrained(tmp_path / "ema")
        average = _clone(model)
    reloaded = MDLM.from_pretrained(tmp_path / "ema")
    assert _equal(_clone(reloaded), average)
    assert not _equal(average, _clone(model))


@pytest.mark.parametrize("decay", [-0.1, 1.5])
def test_a_decay_outside_the_unit_interval_is_rejected(decay: float) -> None:
    with pytest.raises(ValueError, match="decay"):
        EMACallback(decay=decay)


def test_the_callback_needs_the_module() -> None:
    callback = EMACallback()
    with (
        pytest.raises(TypeError, match="DiffusionModule"),
        callback.ema_weights(L.LightningModule()),
    ):
        pass


def test_a_bf16_average_is_kept_in_float32_and_moves(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    # With bf16 accumulators, 0.9999 * ema + 0.0001 * theta rounds back to ema
    # and the average never moves.
    model = _Toy()
    module = _module(model, learning_rate=0.1)
    ema = EMACallback()  # the default decay, 0.9999
    recorder = _RecordWeights()
    make_trainer(max_epochs=1, precision="bf16-true", callbacks=[ema, recorder]).fit(
        module, make_loader(_batches(6)), make_loader(_batches(1))
    )

    initial, *steps = recorder.states
    assert {v.dtype for k, v in initial.items() if k != "running"} == {torch.bfloat16}
    expected = {name: value.float() for name, value in initial.items()}
    for theta in steps:
        for name in ("embed.weight", "head.weight", "head.bias"):
            expected[name].lerp_(theta[name].float(), 1 - ema.decay)
    assert ema._ema is not None
    for name in ("embed.weight", "head.weight", "head.bias"):
        assert ema._ema[name].dtype == torch.float32
        assert torch.equal(ema._ema[name], expected[name]), name
        assert not torch.equal(ema._ema[name], initial[name].float()), name
    # Swapped into the model in the model's dtype, and the weights come back.
    trained = _clone(model)
    with ema.ema_weights(module):
        assert model.head.weight.dtype == torch.bfloat16
        assert torch.equal(model.head.weight, expected["head.weight"].bfloat16())
    assert _equal(_clone(model), trained)


@pytest.mark.parametrize(
    ("first", "second"), [("32-true", "bf16-true"), ("bf16-true", "32-true")]
)
def test_a_checkpoint_resumes_under_another_precision(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    first: str,
    second: str,
) -> None:
    ema = EMACallback(decay=DECAY)
    trainer = make_trainer(max_steps=2, precision=first, callbacks=[ema])
    trainer.fit(
        _module(_Toy(), learning_rate=0.1),
        make_loader(_batches(2)),
        make_loader(_batches(1)),
    )
    path = tmp_path / "saved.ckpt"
    trainer.save_checkpoint(path)

    resumed = EMACallback(decay=DECAY)
    module = _module(_Toy(), learning_rate=0.1)
    make_trainer(max_steps=4, precision=second, callbacks=[resumed]).fit(
        module, make_loader(_batches(2)), make_loader(_batches(1)), ckpt_path=path
    )
    assert resumed._ema is not None and ema._ema is not None
    assert resumed._ema["head.weight"].dtype == torch.float32
    assert not torch.equal(resumed._ema["head.weight"], ema._ema["head.weight"])
