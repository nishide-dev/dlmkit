"""The baseline's cases on the publisher-named models with a method outside
them, with initial weights that need no other model.

``record.py`` records the outputs of the composed model, whose weights are
drawn in the order of its own parameters, so a comparison with those records
has to build the composed model. Here each case's model is a publisher-named
model bound to a method, and its weights are the same ones, drawn from a
recipe: the seed, and the order of the parameters, which the manifest
``weighted.json`` holds by family (``parameter_order``). The noise of
``cases.randomize`` is drawn parameter by parameter in that order. The recipe
is recorded instead of the tensors because it is much smaller and determines
them in the recorded environment, the only one in which the outputs are
compared.

:func:`run` runs a case: the procedure of the same name in ``record.py``, with
the builders of ``cases.py`` replaced by those of this module
(:data:`BUILDERS`, :data:`HELPERS`), or, for the training runs, whose entry
points take the model and the method apart, the procedure in
:data:`TRAINING`. Weights and gradients are named as the bound object names
them (``model.`` and the model's own name). An evaluation is recorded as its
results, without what describes the run (:func:`computed`): no module path,
class name or version of DLMKit is in the records.

To record, run this file in a checkout of the pinned commit with that
checkout's environment, as ``record.py`` describes::

    PYTHONPATH=<this checkout> uv run --locked --all-extras python \\
        <this checkout>/tests/plain/baseline/weighted.py \\
        --out <this checkout>/tests/plain/baseline --part <N>

It writes ``<commit[:12]>-<N>.safetensors`` and ``.json`` with every case (or
those of ``--cases``); list the part in ``weighted.json``, whose form is the
one that ``manifest.py`` describes. ``tests/plain/test_weighted_baseline.py``
compares.
"""

import argparse
import datetime
import json
import sys
import tempfile
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from safetensors.torch import save_file
from torch import Tensor
from transformers import DiffusionGemmaConfig as UpstreamGemmaConfig
from transformers import DiffusionGemmaForBlockDiffusion

from dlmkit._methods import presets
from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit.models import (
    DDiTConfig,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    TransformerModel,
)
from dlmkit.models.ddit._plain_configuration import (
    BD3LMConfig,
    MDLMConfig,
    SEDDConfig,
)
from dlmkit.models.ddit._plain_modeling import BD3LM, MDLM, SEDD
from dlmkit.models.ddit._plain_udlm_duo import DUO, UDLM, DUOConfig, UDLMConfig
from dlmkit.models.diffusion_gemma._plain_modeling import DiffusionGemmaWrapper
from dlmkit.models.dream._plain_configuration import DreamConfig
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.models.embedding._plain_configuration import EmbeddingDiffusionConfig
from dlmkit.models.embedding._plain_modeling import EmbeddingDiffusionModel
from dlmkit.models.flung._plain_configuration import FlungConfig
from dlmkit.models.flung._plain_modeling import FlungModel
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.models.nemotron_diffusion._plain_configuration import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from dlmkit.models.nemotron_sigma._plain_configuration import NemotronLabsSigmaConfig
from dlmkit.models.nemotron_sigma._plain_modeling import NemotronLabsSigmaModel
from dlmkit.objectives import (
    BlockDiffusionObjective,
    D3PMObjective,
    ELFObjective,
    GaussianCrossEntropyObjective,
    MDLMObjective,
)
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.schedules import LogLinearInterpolatingSchedule, UniformTimeSampler
from tests.plain.baseline import cases, record

MANIFEST = "weighted.json"


# --- the weights -----------------------------------------------------------------


@cache
def _orders() -> dict[str, list[str]]:
    return json.loads((record.HERE / MANIFEST).read_text())["parameter_order"]


def initialised(family: str, model: Any, seed: int, keep: tuple[str, ...] = ()) -> Any:
    """``model`` with the weights of ``cases.randomize(..., seed)`` drawn in
    the family's recorded order; the parameters ``keep`` keep their own values
    (their noise is drawn all the same). Every parameter must be in the
    order, except those of DiffusionGemma's vision part, which no case
    runs."""
    order = _orders()[family]
    parameters = dict(model.named_parameters())
    rest = {name for name in parameters if name not in order}
    vision = ("model.encoder.vision_tower.", "model.encoder.embed_vision.")
    unknown = {name for name in rest if not name.startswith(vision)}
    if unknown:
        raise ValueError(f"{family}: not in the recorded order: {sorted(unknown)}")
    generator = record.seeded(seed)
    with torch.no_grad():
        for name in order:
            parameter = parameters[name]
            noise = torch.randn(parameter.shape, generator=generator)
            if name not in keep:
                parameter.copy_(cases.SCALE * noise)
    return model


# --- the models of the cases -------------------------------------------------------


def transformer_mdlm(seed: int = 0, dropout: float = 0.0) -> BoundMethod:
    model = TransformerModel(cases.transformer_network(dropout))
    method = presets.mdlm_method(mask_token_id=cases.MASK)
    return method.bind(initialised("transformer", model, seed))


def d3pm(seed: int, graph: str) -> BoundMethod:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    objective = D3PMObjective(cases.D3PM_STEPS)
    if graph == "absorbing":
        method = presets.mdlm_method(
            mask_token_id=cases.MASK, schedule=schedule, objective=objective
        )
    else:
        process = UniformDiffusion(schedule, cases.VOCAB)
        method = DiffusionMethod(process, SoftmaxParameterization(), objective)
    model = TransformerModel(cases.transformer_network())
    return method.bind(initialised("transformer", model, seed))


def _llada_model(seed: int) -> LLaDAModelLM:
    config = LLaDAConfig(
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_size=24,
        embedding_size=cases.VOCAB,
        vocab_size=cases.VOCAB,
        max_sequence_length=160,
        rope_theta=10000.0,
        mask_token_id=cases.MASK,
        pad_token_id=cases.PAD,
        eos_token_id=1,
    )
    return initialised("llada", LLaDAModelLM(config), seed)


def llada(seed: int = 1) -> BoundMethod:
    return presets.llada_method(mask_token_id=cases.MASK).bind(_llada_model(seed))


def dream(seed: int = 1, shift: bool = True, cart: bool = False) -> BoundMethod:
    config = DreamConfig(
        vocab_size=cases.VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=160,
        rope_theta=10000.0,
        mask_token_id=cases.MASK,
        pad_token_id=cases.PAD,
        bos_token_id=cases.EOS,
        eos_token_id=cases.EOS,
        shift_logits=shift,
    )
    objective = MDLMObjective(cart_p=0.1, normalization="masked") if cart else None
    method = presets.dream_method(mask_token_id=cases.MASK, objective=objective)
    return method.bind(initialised("dream", DreamModel(config), seed))


def _nemotron_model(seed: int) -> NemotronLabsDiffusionModel:
    config = NemotronLabsDiffusionConfig(
        vocab_size=cases.VOCAB,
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
        mask_token_id=cases.MASK,
        pad_token_id=cases.PAD,
        bos_token_id=2,
        eos_token_id=cases.EOS,
    )
    return initialised("nemotron", NemotronLabsDiffusionModel(config), seed)


def nemotron(seed: int = 1) -> BoundMethod:
    method = presets.nemotron_diffusion_method(mask_token_id=cases.MASK)
    return method.bind(_nemotron_model(seed))


def nemotron_causal_block(seed: int) -> BoundMethod:
    objective = BlockDiffusionObjective(
        cases.BLOCK,
        UniformTimeSampler(eps=1e-3, low_discrepancy=False),
        clean_stream="causal",
        time_per="row",
        ar_weight=1.0,
        diffusion_weight=0.3,
    )
    method = presets.nemotron_diffusion_method(
        mask_token_id=cases.MASK, objective=objective
    )
    return method.bind(_nemotron_model(seed))


def diffusion_gemma(seed: int = 1) -> BoundMethod:
    """transformers' model in DLMKit's wrapper, with a small vision part,
    which its configuration requires and no case runs."""
    config = UpstreamGemmaConfig(
        text_config={
            "vocab_size": cases.VOCAB,
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 16,
            "num_global_key_value_heads": 1,
            "sliding_window": cases.WINDOW,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "num_experts": 4,
            "top_k_experts": 2,
            "moe_intermediate_size": 8,
            "use_bidirectional_attention": "vision",
            "max_position_embeddings": 160,
            "pad_token_id": cases.PAD,
            "bos_token_id": 2,
            "eos_token_id": cases.EOS,
        },
        vision_config={
            "model_type": "gemma4_vision",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "global_head_dim": 8,
        },
        canvas_length=cases.CANVAS,
    )
    upstream = DiffusionGemmaForBlockDiffusion(config)
    initialised("diffusion_gemma", upstream, seed)
    method = presets.diffusion_gemma_method(vocab_size=cases.VOCAB)
    return method.bind(DiffusionGemmaWrapper(upstream))


DDIT_SIZES: dict[str, Any] = {
    "vocab_size": cases.VOCAB,
    "hidden_dim": 32,
    "n_blocks": 2,
    "n_heads": 2,
    "cond_dim": 8,
    "dropout": 0.0,
}


def ddit_mdlm(seed: int) -> BoundMethod:
    model = initialised("mdlm", MDLM(MDLMConfig(**DDIT_SIZES)), seed)
    return presets.mdlm_method(mask_token_id=cases.MASK).bind(model)


def block_model(network: str, seed: int, clipped: bool = False) -> BoundMethod:
    """BD3-LM's method over the network of the family ``network``. BD3-LM's
    model holds the range of times itself."""
    if network != "bd3lm":
        method = presets.mdlm_method(
            mask_token_id=cases.MASK,
            schedule=LogLinearInterpolatingSchedule(eps=0.0),
            objective=BlockDiffusionObjective(cases.BLOCK),
        )
        build = {"llada": _llada_model, "nemotron": _nemotron_model}[network]
        return method.bind(build(seed))
    stored: dict[str, Any] = {"var_min": clipped}
    if clipped:
        stored |= {"sampling_eps_min": 0.45, "sampling_eps_max": 0.95}
    model = BD3LM(BD3LMConfig(**DDIT_SIZES, block_size=cases.BLOCK, **stored))
    initialised("bd3lm", model, seed)
    method = presets.bd3lm_method(
        mask_token_id=cases.MASK,
        block_size=cases.BLOCK,
        time_range=model.time_range(),
    )
    return method.bind(model)


class _NarrowFlungConfig(FlungConfig):
    """The width of the MLP of the small network is not a multiple of 64,
    which the published rule cannot give, so the property is replaced."""

    # Stated: transformers would generate one with the base fields only.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    @property
    def intermediate_size(self) -> int:
        return 24


def flung(seed: int) -> BoundMethod:
    config = _NarrowFlungConfig(vocab_size=cases.VOCAB, d_model=16, depth=2, n_heads=2)
    model = initialised("flung", FlungModel(config), seed)
    return presets.flung_8b_method().bind(model)


def sigma(seed: int, distilled: bool = False) -> BoundMethod:
    settings: dict[str, Any] = (
        {"native_family": "phased_dmd", "native_nfe": cases.SIGMA_STEPS}
        if distilled
        else {}
    )
    config = NemotronLabsSigmaConfig(
        vocab_size=cases.VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        embed_dim=cases.SIGMA_WIDTH,
        eos_token_id=cases.EOS,
        **settings,
    )
    model = NemotronLabsSigmaModel(config)
    if distilled:
        # Set on the built network: the configuration takes only the
        # published pair.
        model.config.sampling_gamma_bounds = [-4.0, 5.0]
    ends = ("gamma_bounds.endpoint_values",)
    return presets.nemotron_sigma_method().bind(
        initialised("sigma", model, seed, keep=ends)
    )


def sedd(seed: int, graph: str) -> BoundMethod:
    model = initialised("sedd", SEDD(SEDDConfig(**DDIT_SIZES)), seed)
    if graph == "uniform":
        return presets.sedd_uniform_method(vocab_size=cases.VOCAB).bind(model)
    return presets.sedd_method(mask_token_id=cases.MASK, time_range=None).bind(model)


def udlm(seed: int) -> BoundMethod:
    model = initialised("udlm", UDLM(UDLMConfig(**DDIT_SIZES)), seed)
    return presets.udlm_method(vocab_size=cases.VOCAB).bind(model)


def duo(seed: int) -> BoundMethod:
    model = initialised("duo", DUO(DUOConfig(**DDIT_SIZES)), seed)
    return presets.duo_method(vocab_size=cases.VOCAB).bind(model)


def gaussian(seed: int, prediction: str) -> BoundMethod:
    network: TransformerConfig | DDiTConfig
    if prediction == "x0":
        network = TransformerConfig(
            embedding_dim=cases.EMBEDDING_WIDTH,
            hidden_size=16,
            num_layers=2,
            num_heads=2,
            dropout=0.0,
        )
    else:
        network = DDiTConfig(
            embedding_dim=cases.EMBEDDING_WIDTH,
            hidden_size=32,
            num_layers=2,
            num_heads=2,
            cond_dim=8,
            dropout=0.0,
            time_conditioning=True,
        )
    config = EmbeddingDiffusionConfig(
        network=network,
        representation=EmbeddingRepresentationConfig(
            cases.VOCAB, cases.EMBEDDING_WIDTH
        ),
    )
    model = EmbeddingDiffusionModel(config)
    initialised(f"gaussian_{prediction}", model, seed)
    return presets.gaussian_embedding_method(prediction=prediction).bind(model)


def embedding_flow(
    seed: int, self_condition_probability: float | None = None
) -> BoundMethod:
    table = EmbeddingRepresentationConfig(cases.VOCAB, cases.FLOW_WIDTH, row_norm=1.2)
    network = DDiTConfig(
        embedding_dim=cases.FLOW_WIDTH,
        output="logits",
        vocab_size=cases.VOCAB,
        self_condition=True,
        time_conditioning=True,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
    )
    model = EmbeddingDiffusionModel(
        EmbeddingDiffusionConfig(network=network, representation=table)
    )
    assert table.row_norm is not None
    method = presets.flung_method(
        vocab_size=cases.VOCAB,
        embedding_dim=cases.FLOW_WIDTH,
        row_norm=table.row_norm,
    )
    if self_condition_probability is not None:
        preset = method.objective
        assert isinstance(preset, GaussianCrossEntropyObjective)
        method = method.swap(
            objective=GaussianCrossEntropyObjective(
                self_condition_probability, preset.time_sampler
            )
        )
    return method.bind(initialised("embedding_flow", model, seed))


def elf(seed: int, objective: ELFObjective | None = None) -> BoundMethod:
    config = ELFConfig(
        encoder={
            "model_type": "t5",
            "vocab_size": cases.VOCAB,
            "d_model": 16,
            "d_kv": 4,
            "d_ff": 32,
            "num_layers": 2,
            "num_heads": 4,
            "dropout_rate": 0.0,
        },
        allow_random_encoder=True,
        vocab_size=cases.VOCAB,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        max_position_embeddings=16,
        bottleneck_dim=8,
    )
    return presets.elf_method(objective=objective).bind(
        initialised("elf", ELF(config), seed)
    )


BUILDERS: dict[str, Any] = {
    "transformer_mdlm": transformer_mdlm,
    "d3pm": d3pm,
    "llada": llada,
    "dream": dream,
    "nemotron": nemotron,
    "nemotron_causal_block": nemotron_causal_block,
    "diffusion_gemma": diffusion_gemma,
    "ddit_mdlm": ddit_mdlm,
    "block_model": block_model,
    # What the block cases give to ``block_model``: here, the family's name.
    "llada_network": lambda: "llada",
    "nemotron_network": lambda: "nemotron",
    "ddit_network": lambda rotary_frequencies: "bd3lm",
    "flung": flung,
    "sigma": sigma,
    "sedd": sedd,
    "udlm": udlm,
    "duo": duo,
    "gaussian": gaussian,
    "embedding_flow": embedding_flow,
    "elf": elf,
}
"""What replaces the functions of ``cases.py`` that build a composed model or
the configuration of its network, by their names."""


# --- the losses and gradients ----------------------------------------------------


def _add_loss_and_gradients(
    outputs: record.Outputs,
    prefix: str,
    bound: BoundMethod,
    batch: dict[str, Tensor],
    seed: int,
) -> None:
    bound.zero_grad(set_to_none=True)
    output = bound(**batch, generator=record.seeded(seed))
    outputs.add(f"{prefix}/output", {"loss": output.loss, "metrics": output.metrics})
    output.loss.backward()
    without = []
    for name, parameter in bound.named_parameters():
        if parameter.grad is None:
            without.append(name)
        else:
            outputs.tensors[f"{prefix}/grad/{name}"] = parameter.grad.clone()
    outputs.values[f"{prefix}/without_gradient"] = without


def add_loss_and_gradients(
    outputs: record.Outputs, prefix: str, bound: BoundMethod, seed: int
) -> None:
    bound.train()
    _add_loss_and_gradients(outputs, prefix, bound, cases.batches()[0], seed)


def add_training(
    outputs: record.Outputs,
    prefix: str,
    bound: BoundMethod,
    batches: list[dict[str, Tensor]],
    seed: int,
) -> None:
    bound.train()
    for index, batch in enumerate(batches):
        _add_loss_and_gradients(
            outputs, f"{prefix}/{index}", bound, batch, seed + index
        )


HELPERS: dict[str, Any] = {
    "add_loss_and_gradients": add_loss_and_gradients,
    "add_training": add_training,
}
"""What replaces the functions of ``record.py`` that read the composed
model's training output, by their names: a method's output is another class."""


# --- the training runs ---------------------------------------------------------------


def _finished(
    outputs: record.Outputs,
    bound: BoundMethod,
    losses: record.TrainingLosses,
    global_step: int,
) -> record.Outputs:
    outputs.tensors["losses"] = losses.remove()
    record.add_weights(outputs, "weights", record.state_dict(bound))
    outputs.values["global_step"] = global_step
    return outputs


def _lightning(
    work: Path, bound: BoundMethod, optimizer: Any, *, callbacks: bool
) -> record.Outputs:
    """``record._lightning`` with the module that takes a model and a
    method."""
    import lightning as L

    from dlmkit.training import EMACallback, EvaluationCallback
    from dlmkit.training._lightning import DiffusionModule

    ema = EMACallback(decay=0.5)
    evaluation = EvaluationCallback(
        cases.training_tasks(),
        name="baseline",
        every_n_steps=record.TRAINING_STEPS,
        seed=60,
        sampler=cases.ancestral_sampler(),
        ema=ema,
        weights_sha256=True,
    )
    module = DiffusionModule(
        bound.model, bound.method, seed=61, learning_rate=1e-2, optimizer=optimizer
    )
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=record.TRAINING_STEPS,
        default_root_dir=work,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        callbacks=[ema, evaluation] if callbacks else [],
    )
    losses = record.TrainingLosses(bound.method.objective)
    batches = cases.batches()
    trainer.fit(
        module,
        record._Loader([batches[i % 2] for i in range(record.TRAINING_STEPS)]),
        record._Loader(batches[:1]),
    )
    outputs = _finished(record.Outputs(), bound, losses, trainer.global_step)
    if callbacks:
        with ema.ema_weights(module):
            record.add_weights(outputs, "ema", record.state_dict(bound))
        outputs.values["evaluation_step"] = evaluation.latest_step
        outputs.values["evaluation"] = record.evaluation_values(evaluation.latest)
    return outputs


def _trainer(
    work: Path, bound: BoundMethod, *, accumulation: int, callbacks: bool
) -> record.Outputs:
    """``record._trainer`` with the ``Trainer`` that takes a model and a
    method."""
    from transformers import TrainingArguments

    from dlmkit.training import (
        EMATrainerCallback,
        EvaluationTrainerCallback,
        StepSeedCallback,
    )
    from dlmkit.training._plain_trainer import DiffusionTrainer

    ema = EMATrainerCallback(decay=0.5)
    evaluation = EvaluationTrainerCallback(
        cases.training_tasks(),
        name="baseline",
        every_n_steps=record.TRAINING_STEPS,
        seed=70,
        sampler=cases.ancestral_sampler(),
        ema=ema,
        weights_sha256=True,
    )
    arguments = TrainingArguments(
        output_dir=str(work),
        max_steps=record.TRAINING_STEPS,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=accumulation,
        learning_rate=1e-2,
        seed=71,
        use_cpu=True,
        report_to=[],
        save_strategy="no",
        logging_strategy="no",
        disable_tqdm=True,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    losses = record.TrainingLosses(bound.method.objective)
    trainer = DiffusionTrainer(
        bound.model,
        bound.method,
        arguments,
        train_dataset=record._Examples(cases.examples()),
        data_collator=cases.collator(),
        callbacks=[StepSeedCallback(), ema, evaluation]
        if callbacks
        else [StepSeedCallback()],
    )
    trainer.train()
    outputs = _finished(record.Outputs(), bound, losses, trainer.state.global_step)
    if callbacks:
        assert ema.average is not None
        average = {f"model.{name}": value for name, value in ema.average.items()}
        record.add_weights(outputs, "ema", average)
        outputs.values["evaluation_step"] = evaluation.latest_step
        outputs.values["evaluation"] = record.evaluation_values(evaluation.latest)
    return outputs


def _frozen(bound: BoundMethod) -> BoundMethod:
    """The model with its input embedding table frozen, as Muon needs."""
    table = bound.get_input_embeddings().get_parameter("weight")
    table.requires_grad_(False)
    return bound


TRAINING: dict[str, Callable[[Path], record.Outputs]] = {
    "lightning": lambda work: _lightning(
        work, transformer_mdlm(3, 0.1), "adamw", callbacks=True
    ),
    "lightning_muon": lambda work: _lightning(
        work, _frozen(transformer_mdlm(3, 0.1)), "muon", callbacks=True
    ),
    "llada_lightning": lambda work: _lightning(
        work, llada(6), "adamw", callbacks=False
    ),
    "llada_lightning_muon": lambda work: _lightning(
        work, _frozen(llada(6)), "muon", callbacks=False
    ),
    "trainer": lambda work: _trainer(
        work, transformer_mdlm(4, 0.1), accumulation=1, callbacks=True
    ),
    "trainer_accumulation": lambda work: _trainer(
        work, transformer_mdlm(4, 0.1), accumulation=2, callbacks=False
    ),
    "llada_trainer": lambda work: _trainer(
        work, llada(7), accumulation=1, callbacks=False
    ),
    "llada_trainer_accumulation": lambda work: _trainer(
        work, llada(7), accumulation=2, callbacks=False
    ),
}


# --- running and recording ------------------------------------------------------


COMPUTED_CONDITIONS = (
    "generator",
    "nfe",
    "nfe_per_batch",
    "nfe_per_example",
    "num_examples",
)
"""The entries of an evaluation record's conditions that are kept."""


def computed(value: Any) -> Any:
    """The value with every evaluation record in it reduced to what was
    computed: without the task's name, and with only
    :data:`COMPUTED_CONDITIONS` of its conditions. The others name classes by
    their module path, the version of DLMKit and the settings."""
    if isinstance(value, dict):
        if "conditions" in value and "per_example" in value:
            conditions = value["conditions"]
            value = {key: item for key, item in value.items() if key != "task"}
            value["conditions"] = {
                key: conditions[key] for key in COMPUTED_CONDITIONS if key in conditions
            }
        return {key: computed(item) for key, item in value.items()}
    if isinstance(value, list):
        return [computed(item) for item in value]
    return value


def run(name: str, work: Path) -> record.Outputs:
    """Run one case with one intra-op thread."""
    with (
        record.one_thread(),
        mock.patch.multiple(cases, **BUILDERS),
        mock.patch.multiple(record, **HELPERS),
        # A bound object has no such method: the model inside it has.
        mock.patch.object(
            BoundMethod,
            "activation_checkpointing_enable",
            lambda bound: bound.network.activation_checkpointing_enable(),
            create=True,
        ),
    ):
        outputs = TRAINING.get(name, record.CASES[name])(work)
    outputs = record.finish(outputs)
    outputs.values = computed(outputs.values)
    return outputs


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", type=int, required=True)
    parser.add_argument("--cases", nargs="+", default=list(record.CASES))
    arguments = parser.parse_args(argv)
    commit = record.library_commit()
    path = arguments.out / f"{commit[:12]}-{arguments.part}.json"
    if path.exists():
        raise SystemExit(f"the record file {path.name} exists; use a new part")
    tensors: dict[str, Tensor] = {}
    recorded: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as scratch:
        for name in arguments.cases:
            work = Path(scratch) / name
            work.mkdir()
            outputs = run(name, work)
            tensors |= {f"{name}/{key}": v for key, v in outputs.tensors.items()}
            recorded[name] = {
                "tensors": sorted(outputs.tensors),
                "values": outputs.values,
            }
    with record.one_thread():
        conditions = record.environment()
    save_file(tensors, path.with_suffix(".safetensors"))
    provenance = {
        "commit": commit,
        "date": datetime.datetime.now(datetime.UTC).date().isoformat(),
        "environment": conditions,
    }
    content = {"provenance": provenance, "cases": recorded}
    path.write_text(json.dumps(content, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
