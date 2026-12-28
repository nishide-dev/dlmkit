"""The baseline's cases on the publisher-named models with a method outside
them, with initial weights drawn from a recipe.

Each case's model is a publisher-named model bound to a method. Its weights are
drawn from a recipe: the seed, and the order of the parameters, which the
manifest ``weighted.json`` holds by family (``parameter_order``). For each name
in that order, float32 normal noise from one generator on the CPU, times
``inputs.SCALE``, is copied into the parameter. The recipe is recorded instead
of the tensors because it is much smaller and determines them in the recorded
environment, the only one in which the outputs are compared. The recipe

- raises when a parameter is added, removed or renamed (:func:`initialised`);
- by design does not see the order in which a class registers its parameters:
  the weights stay the same;
- leaves the parameters of DiffusionGemma's vision part, which no case runs,
  out of the check and at their constructor's values;
- leaves Nemotron-Labs-Sigma's ``gamma_bounds.endpoint_values`` at its
  constructor's value (its noise is drawn and dropped).

:func:`run` runs a case: the procedure of the same name in ``procedures.py``,
which takes its inputs from ``inputs.py`` and its models from :data:`BUILDERS`,
or, for the training runs, whose entry points take the model and the method
apart, the one in :data:`TRAINING`. Weights and gradients are named as the bound
object names them (``model.`` and the model's own name). An evaluation is
recorded as its results, without what describes the run (:func:`computed`): no
module path, class name or version of DLMKit is in the records.

To record, run this file in a checkout of the pinned commit with that
checkout's environment, with CUDA hidden and one OpenMP and MKL thread::

    PYTHONPATH=<this checkout> uv run --locked --all-extras python \\
        <this checkout>/tests/baseline/weighted.py \\
        --out <this checkout>/tests/baseline --part <N>

It writes ``<commit[:12]>-<N>.safetensors`` and ``.json`` with every case (or
those of ``--cases``); list the part in ``weighted.json``, whose form is the
one that ``manifest.py`` describes. ``tests/baseline/test_weighted_baseline.py``
compares.
"""

import argparse
import datetime
import inspect
import json
import sys
import tempfile
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from functools import cache
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
from safetensors.torch import save_file
from torch import Tensor
from transformers import DiffusionGemmaConfig as UpstreamGemmaConfig

from dlmkit import evaluation
from dlmkit.evaluation.metrics import discrete_time, likelihood, score_entropy
from dlmkit.models import (
    DDiTConfig,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    TransformerModel,
)
from dlmkit.objectives import (
    BlockDiffusionObjective,
    D3PMObjective,
    ELFObjective,
    GaussianCrossEntropyObjective,
    MDLMObjective,
)
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.samplers import Sampler, StepSampler
from dlmkit.schedules import LogLinearInterpolatingSchedule, UniformTimeSampler
from dlmkit.types import LossOutput
from tests.baseline import inputs, procedures

# Recording runs this file with the library of the pinned commit, where the
# modules of these models had other names. The first module imported below is
# absent there; that alone selects the earlier names, for all of the models: at
# that commit some of the later names were those of modules with other classes of
# the same name.
# At that commit DiffusionGemma's network held transformers' model, whose class
# is now a base of DLMKit's: ``_gemma_holder`` is the class that held it.
_gemma_holder: Any = None
try:
    from dlmkit.models.ddit.configuration_published_ddit import (
        BD3LMConfig,
        MDLMConfig,
        SEDDConfig,
    )
    from dlmkit.models.ddit.modeling_published_ddit import BD3LM, MDLM, SEDD
    from dlmkit.models.ddit.modeling_udlm_duo import DUO, UDLM, DUOConfig, UDLMConfig
    from dlmkit.models.diffusion_gemma.modeling_diffusion_gemma import (
        DiffusionGemmaForBlockDiffusion,
    )
    from dlmkit.models.dream.configuration_dream import DreamConfig
    from dlmkit.models.dream.modeling_dream import DreamModel
    from dlmkit.models.elf.configuration_elf import ELFConfig
    from dlmkit.models.elf.modeling_elf import ELF
    from dlmkit.models.embedding.configuration_embedding_diffusion import (
        EmbeddingDiffusionConfig,
    )
    from dlmkit.models.embedding.modeling_embedding_diffusion import (
        EmbeddingDiffusionModel,
    )
    from dlmkit.models.flung.configuration_flung import FlungConfig
    from dlmkit.models.flung.modeling_flung import FlungModel
    from dlmkit.models.llada.configuration_llada import LLaDAConfig
    from dlmkit.models.llada.modeling_llada import LLaDAModelLM
    from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
        NemotronLabsDiffusionConfig,
    )
    from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
        NemotronLabsDiffusionModel,
    )
    from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
        NemotronLabsSigmaConfig,
    )
    from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import (
        NemotronLabsSigmaModel,
    )
except ModuleNotFoundError as error:
    if error.name != "dlmkit.models.ddit.configuration_published_ddit":
        raise

    def _pinned(module: str, name: str) -> Any:
        return getattr(import_module(f"dlmkit.models.{module}"), name)

    BD3LMConfig = _pinned("ddit._plain_configuration", "BD3LMConfig")
    MDLMConfig = _pinned("ddit._plain_configuration", "MDLMConfig")
    SEDDConfig = _pinned("ddit._plain_configuration", "SEDDConfig")
    BD3LM = _pinned("ddit._plain_modeling", "BD3LM")
    MDLM = _pinned("ddit._plain_modeling", "MDLM")
    SEDD = _pinned("ddit._plain_modeling", "SEDD")
    DUO = _pinned("ddit._plain_udlm_duo", "DUO")
    UDLM = _pinned("ddit._plain_udlm_duo", "UDLM")
    DUOConfig = _pinned("ddit._plain_udlm_duo", "DUOConfig")
    UDLMConfig = _pinned("ddit._plain_udlm_duo", "UDLMConfig")
    DiffusionGemmaForBlockDiffusion = import_module(
        "transformers"
    ).DiffusionGemmaForBlockDiffusion
    _gemma_holder = _pinned("diffusion_gemma._plain_modeling", "DiffusionGemmaWrapper")
    DreamConfig = _pinned("dream._plain_configuration", "DreamConfig")
    DreamModel = _pinned("dream._plain_modeling", "DreamModel")
    ELFConfig = _pinned("elf._plain_configuration", "ELFConfig")
    ELF = _pinned("elf._plain_modeling", "ELF")
    EmbeddingDiffusionConfig = _pinned(
        "embedding._plain_configuration", "EmbeddingDiffusionConfig"
    )
    EmbeddingDiffusionModel = _pinned(
        "embedding._plain_modeling", "EmbeddingDiffusionModel"
    )
    FlungConfig = _pinned("flung._plain_configuration", "FlungConfig")
    FlungModel = _pinned("flung._plain_modeling", "FlungModel")
    LLaDAConfig = _pinned("llada._plain_configuration", "LLaDAConfig")
    LLaDAModelLM = _pinned("llada._plain_modeling", "LLaDAModelLM")
    NemotronLabsDiffusionConfig = _pinned(
        "nemotron_diffusion._plain_configuration", "NemotronLabsDiffusionConfig"
    )
    NemotronLabsDiffusionModel = _pinned(
        "nemotron_diffusion._plain_modeling", "NemotronLabsDiffusionModel"
    )
    NemotronLabsSigmaConfig = _pinned(
        "nemotron_sigma._plain_configuration", "NemotronLabsSigmaConfig"
    )
    NemotronLabsSigmaModel = _pinned(
        "nemotron_sigma._plain_modeling", "NemotronLabsSigmaModel"
    )

# The package of the methods was private there too.
try:
    from dlmkit.methods import presets
    from dlmkit.methods.method import BoundMethod, DiffusionMethod
except ModuleNotFoundError as error:
    if error.name != "dlmkit.methods":
        raise
    presets = import_module("dlmkit._methods.presets")
    BoundMethod = import_module("dlmkit._methods.method").BoundMethod
    DiffusionMethod = import_module("dlmkit._methods.method").DiffusionMethod

MANIFEST = "weighted.json"


# --- the weights -----------------------------------------------------------------


@cache
def _orders() -> dict[str, list[str]]:
    return json.loads((procedures.HERE / MANIFEST).read_text())["parameter_order"]


def initialised(family: str, model: Any, seed: int, keep: tuple[str, ...] = ()) -> Any:
    """``model`` with the recipe's weights for the seed, drawn in the family's
    recorded order; the parameters ``keep`` keep their own values (their noise
    is drawn all the same). Every parameter must be in the order, except those
    of DiffusionGemma's vision part, and every name of the order must be a
    parameter."""
    order = _orders()[family]
    parameters = dict(model.named_parameters())
    rest = {name for name in parameters if name not in order}
    vision = ("model.encoder.vision_tower.", "model.encoder.embed_vision.")
    unknown = {name for name in rest if not name.startswith(vision)}
    if unknown:
        raise ValueError(f"{family}: not in the recorded order: {sorted(unknown)}")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name in order:
            parameter = parameters[name]
            noise = torch.randn(
                parameter.shape, generator=generator, dtype=torch.float32, device="cpu"
            )
            if name not in keep:
                parameter.copy_(inputs.SCALE * noise)
    return model


# --- the models of the cases -------------------------------------------------------


def transformer_mdlm(seed: int = 0, dropout: float = 0.0) -> BoundMethod:
    model = TransformerModel(inputs.transformer_network(dropout))
    method = presets.mdlm_method(mask_token_id=inputs.MASK)
    return method.bind(initialised("transformer", model, seed))


def d3pm(seed: int, graph: str) -> BoundMethod:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    objective = D3PMObjective(inputs.D3PM_STEPS)
    if graph == "absorbing":
        method = presets.mdlm_method(
            mask_token_id=inputs.MASK, schedule=schedule, objective=objective
        )
    else:
        process = UniformDiffusion(schedule, inputs.VOCAB)
        method = DiffusionMethod(process, SoftmaxParameterization(), objective)
    model = TransformerModel(inputs.transformer_network())
    return method.bind(initialised("transformer", model, seed))


def _llada_model(seed: int) -> LLaDAModelLM:
    config = LLaDAConfig(
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_size=24,
        embedding_size=inputs.VOCAB,
        vocab_size=inputs.VOCAB,
        max_sequence_length=160,
        rope_theta=10000.0,
        mask_token_id=inputs.MASK,
        pad_token_id=inputs.PAD,
        eos_token_id=1,
    )
    return initialised("llada", LLaDAModelLM(config), seed)


def llada(seed: int = 1) -> BoundMethod:
    return presets.llada_method(mask_token_id=inputs.MASK).bind(_llada_model(seed))


def dream(seed: int = 1, shift: bool = True, cart: bool = False) -> BoundMethod:
    config = DreamConfig(
        vocab_size=inputs.VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=160,
        rope_theta=10000.0,
        mask_token_id=inputs.MASK,
        pad_token_id=inputs.PAD,
        bos_token_id=inputs.EOS,
        eos_token_id=inputs.EOS,
        shift_logits=shift,
    )
    objective = MDLMObjective(cart_p=0.1, normalization="masked") if cart else None
    method = presets.dream_method(mask_token_id=inputs.MASK, objective=objective)
    return method.bind(initialised("dream", DreamModel(config), seed))


def _nemotron_model(seed: int) -> NemotronLabsDiffusionModel:
    config = NemotronLabsDiffusionConfig(
        vocab_size=inputs.VOCAB,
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
        mask_token_id=inputs.MASK,
        pad_token_id=inputs.PAD,
        bos_token_id=2,
        eos_token_id=inputs.EOS,
    )
    return initialised("nemotron", NemotronLabsDiffusionModel(config), seed)


def nemotron(seed: int = 1) -> BoundMethod:
    method = presets.nemotron_diffusion_method(mask_token_id=inputs.MASK)
    return method.bind(_nemotron_model(seed))


def nemotron_causal_block(seed: int) -> BoundMethod:
    objective = BlockDiffusionObjective(
        inputs.BLOCK,
        UniformTimeSampler(eps=1e-3, low_discrepancy=False),
        clean_stream="causal",
        time_per="row",
        ar_weight=1.0,
        diffusion_weight=0.3,
    )
    method = presets.nemotron_diffusion_method(
        mask_token_id=inputs.MASK, objective=objective
    )
    return method.bind(_nemotron_model(seed))


def diffusion_gemma(seed: int = 1) -> BoundMethod:
    """DiffusionGemma with a small vision part, which its configuration
    requires and no case runs."""
    config = UpstreamGemmaConfig(
        text_config={
            "vocab_size": inputs.VOCAB,
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 16,
            "num_global_key_value_heads": 1,
            "sliding_window": inputs.WINDOW,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "num_experts": 4,
            "top_k_experts": 2,
            "moe_intermediate_size": 8,
            "use_bidirectional_attention": "vision",
            "max_position_embeddings": 160,
            "pad_token_id": inputs.PAD,
            "bos_token_id": 2,
            "eos_token_id": inputs.EOS,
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
        canvas_length=inputs.CANVAS,
    )
    network: Any = DiffusionGemmaForBlockDiffusion(config)
    initialised("diffusion_gemma", network, seed)
    method = presets.diffusion_gemma_method(vocab_size=inputs.VOCAB)
    if _gemma_holder is not None:
        network = _gemma_holder(network)
    return method.bind(network)


DDIT_SIZES: dict[str, Any] = {
    "vocab_size": inputs.VOCAB,
    "hidden_dim": 32,
    "n_blocks": 2,
    "n_heads": 2,
    "cond_dim": 8,
    "dropout": 0.0,
}


def ddit_mdlm(seed: int) -> BoundMethod:
    model = initialised("mdlm", MDLM(MDLMConfig(**DDIT_SIZES)), seed)
    return presets.mdlm_method(mask_token_id=inputs.MASK).bind(model)


def block_model(network: str, seed: int, clipped: bool = False) -> BoundMethod:
    """BD3-LM's method over the network of the family ``network``. BD3-LM's
    model holds the range of times itself."""
    if network != "bd3lm":
        method = presets.mdlm_method(
            mask_token_id=inputs.MASK,
            schedule=LogLinearInterpolatingSchedule(eps=0.0),
            objective=BlockDiffusionObjective(inputs.BLOCK),
        )
        build = {"llada": _llada_model, "nemotron": _nemotron_model}[network]
        return method.bind(build(seed))
    stored: dict[str, Any] = {"var_min": clipped}
    if clipped:
        stored |= {"sampling_eps_min": 0.45, "sampling_eps_max": 0.95}
    model = BD3LM(BD3LMConfig(**DDIT_SIZES, block_size=inputs.BLOCK, **stored))
    initialised("bd3lm", model, seed)
    method = presets.bd3lm_method(
        mask_token_id=inputs.MASK,
        block_size=inputs.BLOCK,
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


def _flung_method(**table: Any) -> DiffusionMethod:
    """FLUNG's method, with its training objective for the ``table``'s values
    if they are given. The pinned commit has no ``flung_objective``: there the
    method without an objective and the one for a table are two functions."""
    if hasattr(presets, "flung_objective"):
        objective = presets.flung_objective(**table) if table else None
        return presets.flung_method(objective=objective)
    pinned: Any = presets
    return pinned.flung_method(**table) if table else pinned.flung_8b_method()


def flung(seed: int) -> BoundMethod:
    config = _NarrowFlungConfig(vocab_size=inputs.VOCAB, d_model=16, depth=2, n_heads=2)
    model = initialised("flung", FlungModel(config), seed)
    return _flung_method().bind(model)


def sigma(seed: int, distilled: bool = False) -> BoundMethod:
    settings: dict[str, Any] = (
        {"native_family": "phased_dmd", "native_nfe": inputs.SIGMA_STEPS}
        if distilled
        else {}
    )
    config = NemotronLabsSigmaConfig(
        vocab_size=inputs.VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        embed_dim=inputs.SIGMA_WIDTH,
        eos_token_id=inputs.EOS,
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
        return presets.sedd_uniform_method(vocab_size=inputs.VOCAB).bind(model)
    return presets.sedd_method(mask_token_id=inputs.MASK, time_range=None).bind(model)


def udlm(seed: int) -> BoundMethod:
    model = initialised("udlm", UDLM(UDLMConfig(**DDIT_SIZES)), seed)
    return presets.udlm_method(vocab_size=inputs.VOCAB).bind(model)


def duo(seed: int) -> BoundMethod:
    model = initialised("duo", DUO(DUOConfig(**DDIT_SIZES)), seed)
    return presets.duo_method(vocab_size=inputs.VOCAB).bind(model)


def gaussian(seed: int, prediction: str) -> BoundMethod:
    network: TransformerConfig | DDiTConfig
    if prediction == "x0":
        network = TransformerConfig(
            embedding_dim=inputs.EMBEDDING_WIDTH,
            hidden_size=16,
            num_layers=2,
            num_heads=2,
            dropout=0.0,
        )
    else:
        network = DDiTConfig(
            embedding_dim=inputs.EMBEDDING_WIDTH,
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
            inputs.VOCAB, inputs.EMBEDDING_WIDTH
        ),
    )
    model = EmbeddingDiffusionModel(config)
    initialised(f"gaussian_{prediction}", model, seed)
    return presets.gaussian_embedding_method(prediction=prediction).bind(model)


def embedding_flow(
    seed: int, self_condition_probability: float | None = None
) -> BoundMethod:
    table = EmbeddingRepresentationConfig(inputs.VOCAB, inputs.FLOW_WIDTH, row_norm=1.2)
    network = DDiTConfig(
        embedding_dim=inputs.FLOW_WIDTH,
        output="logits",
        vocab_size=inputs.VOCAB,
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
    method = _flung_method(
        vocab_size=inputs.VOCAB,
        embedding_dim=inputs.FLOW_WIDTH,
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
            "vocab_size": inputs.VOCAB,
            "d_model": 16,
            "d_kv": 4,
            "d_ff": 32,
            "num_layers": 2,
            "num_heads": 4,
            "dropout_rate": 0.0,
        },
        allow_random_encoder=True,
        vocab_size=inputs.VOCAB,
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
"""The functions that build the models, by the names that the procedures use."""


# --- the training runs ---------------------------------------------------------------


def _finished(
    outputs: procedures.Outputs,
    bound: BoundMethod,
    losses: procedures.TrainingLosses,
    global_step: int,
) -> procedures.Outputs:
    outputs.tensors["losses"] = losses.remove()
    procedures.add_weights(outputs, "weights", procedures.state_dict(bound))
    outputs.values["global_step"] = global_step
    return outputs


def _lightning(
    work: Path, bound: BoundMethod, optimizer: Any, *, callbacks: bool
) -> procedures.Outputs:
    """``DiffusionModule``, one process, three steps: the loss of each step and
    the final weights; with ``callbacks``, also ``EMACallback``'s averaged
    weights and ``EvaluationCallback``'s results."""
    import lightning as L

    from dlmkit.training import EMACallback, EvaluationCallback
    from dlmkit.training._lightning import DiffusionModule

    ema = EMACallback(decay=0.5)
    evaluation = EvaluationCallback(
        inputs.training_tasks(),
        name="baseline",
        every_n_steps=procedures.TRAINING_STEPS,
        seed=60,
        sampler=inputs.ancestral_sampler(),
        ema=ema,
        weights_sha256=True,
    )
    module = DiffusionModule(
        bound.model, bound.method, seed=61, learning_rate=1e-2, optimizer=optimizer
    )
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=procedures.TRAINING_STEPS,
        default_root_dir=work,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        callbacks=[ema, evaluation] if callbacks else [],
    )
    losses = procedures.TrainingLosses(bound.method.objective)
    batches = inputs.batches()
    trainer.fit(
        module,
        procedures._Loader([batches[i % 2] for i in range(procedures.TRAINING_STEPS)]),
        procedures._Loader(batches[:1]),
    )
    outputs = _finished(procedures.Outputs(), bound, losses, trainer.global_step)
    if callbacks:
        with ema.ema_weights(module):
            procedures.add_weights(outputs, "ema", procedures.state_dict(bound))
        outputs.values["evaluation_step"] = evaluation.latest_step
        outputs.values["evaluation"] = procedures.evaluation_values(evaluation.latest)
    return outputs


def _trainer(
    work: Path, bound: BoundMethod, *, accumulation: int, callbacks: bool
) -> procedures.Outputs:
    """``DiffusionTrainer``, one process, three optimizer steps, with the
    collator and ``StepSeedCallback``: the loss of every forward call and the
    final weights; with ``callbacks``, also ``EMATrainerCallback``'s averaged
    weights and ``EvaluationTrainerCallback``'s results."""
    from transformers import TrainingArguments

    from dlmkit.training import (
        EMATrainerCallback,
        EvaluationTrainerCallback,
        StepSeedCallback,
    )

    # The module had another name at the pinned commit, as those of the models.
    try:
        from dlmkit.training._diffusion_trainer import DiffusionTrainer
    except ModuleNotFoundError as error:
        if error.name != "dlmkit.training._diffusion_trainer":
            raise
        module = import_module("dlmkit.training._plain_trainer")
        DiffusionTrainer = module.DiffusionTrainer

    ema = EMATrainerCallback(decay=0.5)
    evaluation = EvaluationTrainerCallback(
        inputs.training_tasks(),
        name="baseline",
        every_n_steps=procedures.TRAINING_STEPS,
        seed=70,
        sampler=inputs.ancestral_sampler(),
        ema=ema,
        weights_sha256=True,
    )
    arguments = TrainingArguments(
        output_dir=str(work),
        max_steps=procedures.TRAINING_STEPS,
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
    losses = procedures.TrainingLosses(bound.method.objective)
    trainer = DiffusionTrainer(
        bound.model,
        bound.method,
        arguments,
        train_dataset=procedures._Examples(inputs.examples()),
        data_collator=inputs.collator(),
        callbacks=[StepSeedCallback(), ema, evaluation]
        if callbacks
        else [StepSeedCallback()],
    )
    trainer.train()
    outputs = _finished(procedures.Outputs(), bound, losses, trainer.state.global_step)
    if callbacks:
        assert ema.average is not None
        average = {f"model.{name}": value for name, value in ema.average.items()}
        procedures.add_weights(outputs, "ema", average)
        outputs.values["evaluation_step"] = evaluation.latest_step
        outputs.values["evaluation"] = procedures.evaluation_values(evaluation.latest)
    return outputs


TRAINING: dict[str, Callable[[Path], procedures.Outputs]] = {
    "lightning": lambda work: _lightning(
        work, transformer_mdlm(3, 0.1), "adamw", callbacks=True
    ),
    "lightning_muon": lambda work: _lightning(
        work,
        procedures.frozen_embedding(transformer_mdlm(3, 0.1)),
        "muon",
        callbacks=True,
    ),
    "llada_lightning": lambda work: _lightning(
        work, llada(6), "adamw", callbacks=False
    ),
    "llada_lightning_muon": lambda work: _lightning(
        work, procedures.frozen_embedding(llada(6)), "muon", callbacks=False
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


CASES: dict[str, Callable[[Path], procedures.Outputs]] = procedures.CASES | TRAINING
"""The cases, by name."""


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


EVALUATION_ENTRIES: tuple[tuple[Any, str, str], ...] = (
    (evaluation, "evaluate", "evaluate_bound"),
    (likelihood, "masked_diffusion_nelbo", "_masked_diffusion_nelbo"),
    (score_entropy, "score_entropy_nelbo", "_score_entropy_nelbo"),
    (discrete_time, "discrete_time_nelbo", "_discrete_time_nelbo"),
)
"""The functions that take the bound object: their module, their name at the
pinned commit and the name that the procedures call."""


@contextmanager
def _bound_entries() -> Generator[None]:
    """At the pinned commit ``sample``, ``scheduler``, ``evaluate``,
    ``sweep_samplers`` and the likelihood functions themselves take the bound
    object; there, give them the names and the form that the procedures call.
    Where the names exist, nothing is changed."""
    with ExitStack() as stack:
        for module, name, now in EVALUATION_ENTRIES:
            if not hasattr(module, now):
                stack.enter_context(
                    mock.patch.object(module, now, getattr(module, name), create=True)
                )
        if "method" not in inspect.signature(procedures.sweep_samplers).parameters:
            sweep = procedures.sweep_samplers

            def sweep_model(model: Any, *args: Any, method: Any, **options: Any):
                return sweep(method.bind(model), *args, **options)

            stack.enter_context(
                mock.patch.object(procedures, "sweep_samplers", sweep_model)
            )
        for owner in (Sampler, StepSampler):
            for name in ("sample", "scheduler"):
                if name not in vars(owner) or hasattr(owner, f"{name}_bound"):
                    continue

                def entry(self: Any, *args: Any, _name: str = name, **options: Any):
                    return getattr(self, _name)(*args, **options)

                stack.enter_context(
                    mock.patch.object(owner, f"{name}_bound", entry, create=True)
                )
        yield


def run(name: str, work: Path) -> procedures.Outputs:
    """Run one case with one intra-op thread."""
    models = SimpleNamespace(**{**vars(inputs), **BUILDERS})
    with (
        _bound_entries(),
        procedures.one_thread(),
        mock.patch.object(procedures, "cases", models),
        # The procedures use these two, which the bound object and its output
        # do not have.
        mock.patch.object(
            BoundMethod,
            "activation_checkpointing_enable",
            lambda bound: bound.network.activation_checkpointing_enable(),
            create=True,
        ),
        mock.patch.object(
            LossOutput, "items", lambda output: vars(output).items(), create=True
        ),
    ):
        outputs = CASES[name](work)
    outputs = procedures.finish(outputs)
    outputs.values = computed(outputs.values)
    return outputs


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", type=int, required=True)
    parser.add_argument("--cases", nargs="+", default=list(CASES))
    arguments = parser.parse_args(argv)
    commit = procedures.library_commit()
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
    with procedures.one_thread():
        conditions = procedures.environment()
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
