"""The Lightning module: training lowers the loss, the per-step seeds make runs
reproducible, validation is seeded, the optimizers and the warmup, bf16
parameters, prompt-completion batches."""

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import Tensor
from transformers.models.t5.configuration_t5 import T5Config

from dlmkit.data import ShuffledBatches
from dlmkit.models import DiffusionLanguageModel, elf_config, mdlm_config
from dlmkit.training import (
    DiffusionLanguageModelCollator,
    DiffusionLanguageModule,
    Muon,
    derive_seed,
)
from dlmkit.training._seeds import seeded_step

SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}
VOCAB = 64  # the mask token is 63
TINY_T5 = T5Config(
    vocab_size=64, d_model=16, d_kv=4, d_ff=32, num_layers=2, num_heads=4,
    dropout_rate=0.0,
)  # fmt: skip


def mdlm(dropout: float = 0.0, seed: int = 0) -> DiffusionLanguageModel:
    torch.manual_seed(seed)
    config = mdlm_config(vocab_size=VOCAB, dropout=dropout, cond_dim=16, **SIZES)
    return DiffusionLanguageModel(config)


def elf(seed: int = 0) -> DiffusionLanguageModel:
    torch.manual_seed(seed)
    config = elf_config(
        encoder=TINY_T5,
        allow_random_encoder=True,
        vocab_size=60,
        max_position_embeddings=16,
        bottleneck_dim=4,
        **SIZES,
    )
    return DiffusionLanguageModel(config)


def sequences(count: int = 8, length: int = 12) -> Tensor:
    """Learnable data: each row counts up from its own start, modulo 60 (the
    ELF model's vocabulary; the MDLM mask token is 63)."""
    start = torch.arange(count)[:, None] * 7
    return (start + torch.arange(length)) % 60


def batches(num: int = 4) -> list[dict[str, Tensor]]:
    ids = sequences()
    return [{"input_ids": ids[(i % 2) * 4 : (i % 2) * 4 + 4]} for i in range(num)]


def state(model: torch.nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def same(a: dict[str, Tensor], b: dict[str, Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def mean_loss(model: DiffusionLanguageModel, ids: Tensor) -> float:
    model.eval()
    with torch.no_grad():
        losses = [
            model(input_ids=ids, generator=torch.Generator().manual_seed(k)).loss
            for k in range(8)
        ]
    return float(torch.stack([loss for loss in losses if loss is not None]).mean())


def test_training_lowers_the_loss(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    model = mdlm()
    before = mean_loss(model, sequences())
    trainer = make_trainer(max_steps=60)
    trainer.fit(
        DiffusionLanguageModule(model, learning_rate=3e-3),
        make_loader(batches(60)),
        make_loader(batches(1)),
    )
    after = mean_loss(model, sequences())
    assert trainer.global_step == 60
    assert after < before - 0.5, (before, after)


def fit(
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    *,
    seed: int,
    steps: int = 3,
    validate_every: int | None = None,
    **trainer_options: Any,
) -> dict[str, Tensor]:
    # Dropout on, so that the default generators matter too.
    model = mdlm(dropout=0.1)
    options: dict[str, Any] = {"max_steps": steps, **trainer_options}
    if validate_every is None:
        options["limit_val_batches"] = 0
    else:
        options.update(val_check_interval=validate_every, check_val_every_n_epoch=None)
    make_trainer(**options).fit(
        DiffusionLanguageModule(model, seed=seed, learning_rate=1e-2),
        make_loader(batches(steps * 2)),
        make_loader(batches(2)),
    )
    return state(model)


def test_two_runs_with_one_seed_give_identical_weights(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    first = fit(make_trainer, make_loader, seed=3)
    second = fit(make_trainer, make_loader, seed=3)
    other = fit(make_trainer, make_loader, seed=4)
    assert same(first, second)
    assert not same(first, other)


def test_training_draws_do_not_depend_on_validation(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    without = fit(make_trainer, make_loader, seed=3, steps=4)
    with_validation = fit(make_trainer, make_loader, seed=3, steps=4, validate_every=1)
    assert same(without, with_validation)


class _Recording(torch.nn.Module):
    """Wraps a model and records the seed of each generator it is called with,
    and the first number drawn from the default generator."""

    def __init__(self, model: DiffusionLanguageModel) -> None:
        super().__init__()
        self.model = model
        self.seeds: list[int] = []
        self.default_draws: list[float] = []

    def forward(self, **kwargs: Any) -> Any:
        self.seeds.append(kwargs["generator"].initial_seed())
        self.default_draws.append(float(torch.rand(())))
        return self.model(**kwargs)


def test_each_step_draws_from_the_seeds_of_its_step_and_micro_batch(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    recording = _Recording(mdlm())
    before = torch.random.get_rng_state()
    make_trainer(max_steps=2, accumulate_grad_batches=2, limit_val_batches=0).fit(
        DiffusionLanguageModule(recording, seed=5),
        make_loader(batches(4)),
        make_loader(batches(1)),
    )
    # The steps restored the default generator: the fit left it as it was
    # (the batches come from a plain iterable, which draws nothing).
    assert torch.equal(torch.random.get_rng_state(), before)
    parts = [(step, micro) for step in range(2) for micro in range(2)]
    assert recording.seeds == [
        derive_seed("train", 5, step, 0, micro, "generator") for step, micro in parts
    ]
    # The default generators are seeded from the same parts in another stream
    # and restored after each step.
    expected = []
    for step, micro in parts:
        torch.manual_seed(derive_seed("train", 5, step, 0, micro, "default"))
        expected.append(float(torch.rand(())))
    assert recording.default_draws == expected


def test_without_a_seed_the_steps_draw_from_the_default_generators(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    seen: list[object] = []

    class Spy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = mdlm()

        def forward(self, **kwargs: Any) -> Any:
            seen.append(kwargs["generator"])
            return self.model(**kwargs)

    make_trainer(max_steps=1, limit_val_batches=0).fit(
        DiffusionLanguageModule(Spy(), seed=None),
        make_loader(batches(1)),
        make_loader(batches(1)),
    )
    assert seen == [None]


def test_the_rank_is_part_of_the_seed() -> None:
    assert derive_seed("train", 0, 0, 0, 0) != derive_seed("train", 0, 0, 1, 0)
    assert derive_seed("train", 1, 0, 0, 0) != derive_seed("train", 0, 1, 0, 0)
    with pytest.raises(TypeError, match="int or str"):
        derive_seed("train", True)


def test_seeded_validation_is_a_function_of_the_weights(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    module = DiffusionLanguageModule(mdlm(), val_seed=1)
    trainer = make_trainer()
    first = trainer.validate(module, make_loader(batches(2)), verbose=False)
    second = trainer.validate(module, make_loader(batches(2)), verbose=False)
    other = make_trainer().validate(
        DiffusionLanguageModule(mdlm(), val_seed=2),
        make_loader(batches(2)),
        verbose=False,
    )
    assert first == second
    assert first[0]["val/loss"] != other[0]["val/loss"]


def test_fit_puts_a_loaded_model_in_training_mode(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    mdlm(dropout=0.1).save_pretrained(tmp_path / "model")
    model = DiffusionLanguageModel.from_pretrained(tmp_path / "model")
    assert not model.training
    make_trainer(max_steps=1, limit_val_batches=0).fit(
        DiffusionLanguageModule(model), make_loader(batches(1)), make_loader(batches(1))
    )
    assert all(module.training for module in model.modules())


def test_metrics_are_logged(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    trainer = make_trainer(max_steps=1, limit_val_batches=0)
    trainer.fit(
        DiffusionLanguageModule(mdlm()),
        make_loader(batches(1)),
        make_loader(batches(1)),
    )
    assert "train/loss" in trainer.logged_metrics
    assert len(trainer.logged_metrics) > 1


def test_a_configuration_that_returns_tuples_still_trains(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    # A saved configuration may hold return_dict=False, which the composed
    # model honours as transformers' models do; the module reads the output's
    # fields whatever it says.
    model = mdlm()
    model.config.return_dict = False
    trainer = make_trainer(max_steps=2)
    trainer.fit(
        DiffusionLanguageModule(model),
        make_loader(batches(2)),
        make_loader(batches(1)),
    )
    assert trainer.global_step == 2
    assert "train/loss" in trainer.logged_metrics
    assert "val/loss" in trainer.logged_metrics


def test_a_batch_that_names_return_dict_is_not_given_it_twice(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    model = mdlm()
    model.config.return_dict = False
    trainer = make_trainer(max_steps=1)
    batch: dict[str, Any] = {"input_ids": sequences()[:4], "return_dict": False}
    trainer.fit(
        DiffusionLanguageModule(model), make_loader([batch]), make_loader([batch])
    )
    assert trainer.global_step == 1
    assert "val/loss" in trainer.logged_metrics


def test_a_batch_must_be_a_mapping() -> None:
    module = DiffusionLanguageModule(mdlm())
    with pytest.raises(TypeError, match="mapping"):
        module._step(sequences(), "train", None)  # ty: ignore[invalid-argument-type]


class _LearningRates(L.Callback):
    def __init__(self) -> None:
        self.rates: list[list[float]] = []

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        optimizer = trainer.optimizers[0]
        self.rates.append([group["lr"] for group in optimizer.param_groups])


@pytest.mark.parametrize(("offset", "first"), [(0, 0.0), (1, 0.25)])
def test_warmup(
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    offset: int,
    first: float,
) -> None:
    rates = _LearningRates()
    make_trainer(max_steps=6, limit_val_batches=0, callbacks=[rates]).fit(
        DiffusionLanguageModule(
            mdlm(), learning_rate=1.0, warmup_steps=4, warmup_offset=offset
        ),
        make_loader(batches(6)),
        make_loader(batches(1)),
    )
    expected = [min(1.0, (k + offset) / 4) for k in range(6)]
    assert [r[0] for r in rates.rates] == pytest.approx(expected)
    assert rates.rates[0][0] == first


def test_adamw_trains_only_the_trainable_parameters() -> None:
    model = mdlm()
    model.network.get_input_embeddings().requires_grad_(False)
    optimizer = DiffusionLanguageModule(model, weight_decay=0.1).configure_optimizers()
    assert isinstance(optimizer, torch.optim.AdamW)
    (group,) = optimizer.param_groups
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(group["params"]) == len(trainable) < len(list(model.parameters()))
    assert group["weight_decay"] == 0.1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"optimizer": "sgd"}, "optimizer must be"),
        ({"optimizer": "muon", "weight_decay": 0.1}, "weight_decay must be 0"),
        ({"max_grad_norm": 1.0}, "only with optimizer='muon'"),
        ({"optimizer": "muon", "max_grad_norm": 0.0}, "finite and positive"),
        ({"warmup_steps": -1}, "non-negative"),
        ({"warmup_offset": 1}, "without warmup"),
        ({"betas": (0.9, 1.0)}, "betas"),
        ({"eps": 0.0}, "eps"),
    ],
)
def test_invalid_settings_are_rejected(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DiffusionLanguageModule(mdlm(), **options)


def test_seeds_must_be_integers() -> None:
    with pytest.raises(TypeError, match="seed"):
        DiffusionLanguageModule(mdlm(), seed=1.5)  # ty: ignore[invalid-argument-type]


def test_muon_trains_the_elf_preset(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    # ELF's preset trains with Muon on the Linear weights and Adam on the rest,
    # clipped inside the optimizer; the frozen encoder is left out.
    model = elf()
    module = DiffusionLanguageModule(
        model, optimizer="muon", learning_rate=1e-3, max_grad_norm=1.0
    )
    optimizer = module.configure_optimizers()
    assert isinstance(optimizer, Muon)
    rules = {group["rule"] for group in optimizer.param_groups}
    assert rules == {"muon", "adam"}
    in_optimizer = {id(p) for g in optimizer.param_groups for p in g["params"]}
    representation = model.representation
    assert representation is not None
    encoder = representation.get_submodule("encoder")
    assert in_optimizer.isdisjoint(id(p) for p in encoder.parameters())

    frozen = state(encoder)
    trained = state(model.network)
    make_trainer(max_steps=2, limit_val_batches=0).fit(
        module, make_loader(batches(2)), make_loader(batches(1))
    )
    assert same(frozen, state(encoder))
    assert not same(trained, state(model.network))
    # The encoder's modules are the only ones left in eval mode.
    eval_modules = [m for m in model.modules() if not m.training]
    assert eval_modules == list(encoder.modules())


def test_muon_refuses_the_trainers_clipping(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    module = DiffusionLanguageModule(elf(), optimizer="muon")
    with pytest.raises(ValueError, match="gradient_clip_val"):
        make_trainer(max_steps=1, gradient_clip_val=1.0, limit_val_batches=0).fit(
            module, make_loader(batches(1)), make_loader(batches(1))
        )


@pytest.mark.parametrize("name", ["mdlm", "elf"])
def test_a_bf16_step_without_autocast(
    name: str,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    model = mdlm() if name == "mdlm" else elf()
    options: dict[str, Any] = (
        {} if name == "mdlm" else {"optimizer": "muon", "max_grad_norm": 1.0}
    )
    module = DiffusionLanguageModule(model, learning_rate=1e-3, **options)
    before = state(model.network)
    trainer = make_trainer(max_steps=2, precision="bf16-true", limit_val_batches=0)
    trainer.fit(module, make_loader(batches(2)), make_loader(batches(1)))
    after = state(model.network)
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    assert bool(torch.isfinite(trainer.logged_metrics["train/loss"]))
    assert not same({k: v.to(torch.bfloat16) for k, v in before.items()}, after)


def test_prompt_completion_batches_keep_the_prompt_clean(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    examples = [
        {"prompt_ids": [5, 6, 7], "completion_ids": [8, 9, 10, 11]},
        {"prompt_ids": [1, 2], "completion_ids": [3]},
    ]
    batch = collate(examples)
    model = mdlm()
    seen: list[Tensor] = []
    predict = model.predict

    def recording(state: Any) -> Any:
        seen.append(state.x)
        return predict(state)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model, "predict", recording)
        make_trainer(max_steps=3, limit_val_batches=0).fit(
            DiffusionLanguageModule(model),
            make_loader([batch] * 3),
            make_loader([batch]),
        )
    assert len(seen) == 3
    context = (batch["labels"] == -100) & batch["attention_mask"].bool()
    target = (batch["labels"] != -100) & batch["attention_mask"].bool()
    mask_token = 63
    for x in seen:
        # The context reaches the network clean; the targets are noised.
        assert torch.equal(x[context], batch["input_ids"][context])
    assert any(bool((x[target] == mask_token).any()) for x in seen)


def test_a_seeded_step_restores_the_default_generator() -> None:
    before = torch.random.get_rng_state()
    with seeded_step(("train", 0, 0, 0, 0), torch.device("cpu")) as generator:
        inside = float(torch.rand(()))
        drawn = float(torch.rand((), generator=generator))
    assert torch.equal(torch.random.get_rng_state(), before)
    torch.manual_seed(derive_seed("train", 0, 0, 0, 0, "default"))
    assert inside == float(torch.rand(()))
    expected = torch.Generator().manual_seed(
        derive_seed("train", 0, 0, 0, 0, "generator")
    )
    assert drawn == float(torch.rand((), generator=expected))


def test_a_seeded_step_restores_the_default_generator_when_it_raises() -> None:
    before = torch.random.get_rng_state()
    with (
        pytest.raises(RuntimeError, match="inside"),
        seeded_step(("train", 0, 0, 0, 0), torch.device("cpu")),
    ):
        torch.rand(3)
        raise RuntimeError("inside")
    assert torch.equal(torch.random.get_rng_state(), before)


def _input_ids(rows: list[Tensor]) -> dict[str, Tensor]:
    return {"input_ids": torch.stack(rows)}


class _Batches(L.Callback):
    """Records the rows of every training batch, by global step and
    micro-batch."""

    def __init__(self) -> None:
        self.read: list[tuple[int, list[list[int]]]] = []

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self.read.append((trainer.global_step, batch["input_ids"].tolist()))


def _fit_shuffled(
    root: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    max_steps: int,
    ckpt_path: Path | None = None,
    **options: Any,
) -> tuple[L.Trainer, _Batches]:
    # Dropout on and two batches per optimizer step; ShuffledBatches keeps
    # its position in its state, which Lightning saves in the checkpoint.
    # Ten rows in batches of two give five batches per epoch, and Lightning
    # steps on the last batch of an epoch alone: steps 1-3 read epoch 0,
    # steps 4-6 epoch 1, and the order changes every epoch.
    ids = torch.randint(0, 60, (10, 12), generator=torch.Generator().manual_seed(3))
    recorder = _Batches()
    trainer = make_trainer(
        max_steps=max_steps,
        accumulate_grad_batches=2,
        limit_val_batches=0,
        default_root_dir=root,
        callbacks=[recorder, *options.pop("callbacks", [])],
        **options,
    )
    module = DiffusionLanguageModule(
        mdlm(dropout=0.1), seed=11, learning_rate=1e-2, warmup_steps=3
    )
    loader = ShuffledBatches(ids, 2, seed=5, collate_fn=_input_ids)
    trainer.fit(module, loader, make_loader(batches(1)), ckpt_path=ckpt_path)
    return trainer, recorder


def _after(recorder: _Batches, step: int) -> list[tuple[int, list[list[int]]]]:
    return [(g, rows) for g, rows in recorder.read if g >= step]


@pytest.mark.parametrize(
    "stop",
    [
        pytest.param(1, id="mid-epoch"),
        pytest.param(3, id="end-of-epoch"),
        pytest.param(4, id="mid-second-epoch"),
    ],
)
def test_a_resumed_run_gives_the_batches_and_weights_of_an_uninterrupted_one(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    stop: int,
) -> None:
    # The run is interrupted after optimizer step ``stop`` and resumed from
    # two kinds of checkpoint: the one Lightning's ModelCheckpoint saved
    # during the uninterrupted run, and one saved after ``fit`` stopped at
    # ``max_steps``. A resumed run has the ModelCheckpoint of the run that
    # saved its checkpoint, as Lightning asks, with its directory emptied
    # (Lightning warns about a directory that is not empty).
    def fit(saves: str, max_steps: int, checkpoint: Path | None = None) -> Any:
        directory = tmp_path / saves
        if checkpoint is not None:
            shutil.rmtree(directory)
        saver = ModelCheckpoint(dirpath=directory, every_n_train_steps=1, save_top_k=-1)
        return _fit_shuffled(
            tmp_path / "root",
            make_trainer,
            make_loader,
            max_steps,
            checkpoint,
            callbacks=[saver],
            enable_checkpointing=True,
        )

    uninterrupted, read = fit("uninterrupted", 8)
    (during_fit,) = (tmp_path / "uninterrupted").glob(f"*-step={stop}.ckpt")
    during_fit = during_fit.rename(tmp_path / "during-fit.ckpt")
    first, _ = fit("first", stop)
    after_fit = tmp_path / "after-fit.ckpt"
    first.save_checkpoint(after_fit)
    expected = state(uninterrupted.lightning_module.get_submodule("model"))
    for saves, checkpoint in (("uninterrupted", during_fit), ("first", after_fit)):
        resumed, resumed_read = fit(saves, 8, checkpoint)
        assert resumed.global_step == uninterrupted.global_step == 8
        assert resumed_read.read == _after(read, stop)
        assert same(state(resumed.lightning_module.get_submodule("model")), expected)


class _Gradients(L.Callback):
    def __init__(self) -> None:
        self.grads: dict[str, Tensor] = {}

    def on_before_optimizer_step(
        self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: Any
    ) -> None:
        model = pl_module.get_submodule("model")
        self.grads = {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }


def test_accumulated_micro_batches_average_their_means(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    # Each forward returns the mean over its batch's target tokens; gradient
    # accumulation averages those means, whatever the numbers of target tokens
    # (here 2 and 24). It is not one mean over all the target tokens of the
    # optimizer step: changing that is a decision, and this test then changes.
    ids = sequences(4, 12)
    few = {"input_ids": ids[:2], "labels": ids[:2].clone()}
    few["labels"][:, 1:] = -100  # one target token per row
    many = {"input_ids": ids[2:], "labels": ids[2:].clone()}  # 12 per row
    gradients = _Gradients()
    make_trainer(
        max_steps=1,
        accumulate_grad_batches=2,
        limit_val_batches=0,
        callbacks=[gradients],
    ).fit(
        DiffusionLanguageModule(mdlm(), seed=2),
        make_loader([few, many]),
        make_loader([few]),
    )

    local = []
    for micro, batch in enumerate((few, many)):
        model = mdlm().train()
        with seeded_step(("train", 2, 0, 0, micro), torch.device("cpu")) as g:
            model(**batch, generator=g).loss.backward()
        local.append(
            {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        )
    weighted_differs = False
    for name, grad in gradients.grads.items():
        mean_of_means = (local[0][name] + local[1][name]) / 2
        torch.testing.assert_close(grad, mean_of_means, rtol=1e-5, atol=1e-7)
        per_token = (2 * local[0][name] + 24 * local[1][name]) / 26
        weighted_differs |= not torch.allclose(grad, per_token, rtol=1e-3, atol=1e-6)
    assert weighted_differs
