"""Record the baseline: the outputs of the current classes on the small cases
of ``cases.py``, computed at a pinned commit.

The baseline lets the tests of a later commit compare the current classes
with what the pinned commit computed, bit for bit, so that a change to code
that the old and new paths share cannot move both together unnoticed.

Recording
---------

Run this file in a checkout of the pinned commit, with that checkout's
environment, giving it this file and ``cases.py`` from the branch (so that
the procedure is the branch's and the library is the pinned commit's)::

    cd <a checkout of the pinned commit>
    uv sync --locked --all-extras
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        PYTHONPATH=<the branch's checkout> \\
        uv run --locked --all-extras python \\
        <the branch's checkout>/tests/plain/baseline/record.py \\
        --out <the branch's checkout>/tests/plain/baseline --part <N> \\
        --cases <name> [<name> ...]

It writes the record file ``<commit[:12]>-<N>.safetensors`` (the tensors,
under ``<case>/<name>``) and ``<commit[:12]>-<N>.json``: the commit of the
imported ``dlmkit`` (whose checkout must have no uncommitted changes), the
SHA-256 of this file, of ``cases.py`` and of the tensors file, the date,
the environment (:func:`environment`) and, per case, the SHA-256 of its
procedure (:func:`procedure_sha256`), the names of its tensors and its
other values. It computes with one intra-op thread. It refuses to write a
record file that exists or a case that another record file of the commit in
``--out`` holds: record files are never rewritten.

The whole-file hashes are provenance only. What guards a recorded case is
its procedure hash (:func:`procedure_parts` says exactly what it covers): the
syntax trees, without docstrings, of the case's function and of every
function and class of this module and of ``cases.py`` that it reaches, and
the constants they read.
``tests/plain/test_baseline.py`` fails when a recorded case's procedure
differs from the current one, so a case cannot change without a new
recording, while a change elsewhere in these files leaves it valid.

To add a case, write its function here (builders in ``cases.py``), list it
in :data:`CASES`, record it alone into a new record file with the next part
number, and list the part (its name, the SHA-256 of its two files and its
cases) in the manifest ``baseline.json`` (``manifest.py`` describes it); the
earlier record files stay as they are. To re-record a case whose procedure
must change, give the new procedure a new case name, record it into a new
part, remove the old name from :data:`CASES` and add a retirement to the
manifest with the reason and the new name as the replacement (its entry
stays in its record file). A record file that is not yet merged may be
recorded again as a whole.

To move the pin to another commit (the only time recorded parts are
replaced):

1. Record every case of :data:`CASES` at the new commit into a scratch
   directory, as the parts that are to be committed.
2. Compare those files with the parts of the earlier commit, case by case:
   the tensors' bits, the values and the procedure hashes. Explain each
   difference by a change between the two commits: the new parts become the
   expected values, an unintended change included.
3. Copy the compared files, unchanged, next to the manifest. Do not record
   again: another recording would not be the one that was compared.
4. Replace the manifest's commit and parts (with the hashes of the copied
   files), and only then remove the parts of the earlier commit.

``tests/plain/test_baseline.py`` runs the same functions (:data:`CASES`) on
the branch, in the same environment, and compares. This module imports only
public names that existed at the pinned commit (and the test helper that
restores the task registry); the optional libraries (Lightning, accelerate)
are imported by the cases that use them.
"""

import argparse
import ast
import contextlib
import datetime
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import torch
from safetensors.torch import save_file
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

import dlmkit
from dlmkit.evaluation import (
    EvaluationResult,
    GenerationTask,
    discrete_time_nelbo,
    evaluate,
    masked_diffusion_nelbo,
    score_entropy_nelbo,
    sweep_samplers,
)
from dlmkit.models import DiffusionLanguageModel
from dlmkit.samplers import MaskedAncestralSampler, StepSampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.training import Muon, muon_param_groups
from tests.plain.baseline import cases
from tests.support.task_registry import restored_task_registry

HERE = Path(__file__).resolve().parent
LIBRARIES = (
    "transformers",
    "lightning",
    "accelerate",
    "peft",
    "safetensors",
    "datasets",
)
"""The libraries whose installed versions are part of the environment (torch
is recorded with its build)."""
MIXED_PRECISION_VARIABLE = "ACCELERATE_MIXED_PRECISION"
"""The environment variable from which ``Trainer`` takes its mixed precision
when its arguments name none (``accelerate launch`` sets it)."""
TRAINING_STEPS = 3
UNRECORDED = ("seconds",)
"""Entries of an evaluation record's ``conditions["training"]`` that are not
recorded: the time the evaluation took differs between runs."""


@dataclass
class Outputs:
    """What one case computed: tensors, and other values as JSON values."""

    tensors: dict[str, Tensor] = field(default_factory=dict)
    values: dict[str, Any] = field(default_factory=dict)

    def add(self, prefix: str, items: Any) -> None:
        """Add every entry of a mapping (a model output, a prediction): a
        tensor as a tensor, a mapping of tensors (metrics) entry by entry,
        anything else as a value. ``None`` entries are skipped."""
        for key, value in items.items():
            name = f"{prefix}/{key}"
            if value is None:
                continue
            if isinstance(value, Tensor):
                self.tensors[name] = value
            elif isinstance(value, dict):
                self.add(name, value)
            else:
                self.values[name] = value


def _build_settings() -> dict[str, str | None]:
    """The BLAS, LAPACK and parallel libraries torch was built with and runs
    on, from ``torch.__config__``, without the hardware's thread count or the
    environment variables that it also reports."""
    shown = torch.__config__.show()
    parallel = torch.__config__.parallel_info()

    def setting(name: str) -> str | None:
        found = re.search(rf"\b{name}=([^,\s]+)", shown)
        return found.group(1) if found else None

    def line(pattern: str) -> str | None:
        found = re.search(rf"^((?:{pattern}).*)$", parallel, flags=re.MULTILINE)
        return found.group(1).strip() if found else None

    return {
        "blas": setting("BLAS_INFO"),
        "lapack": setting("LAPACK_INFO"),
        "parallel_backend": line("ATen parallel backend"),
        "openmp": line("OpenMP"),
        "mkl": line("Intel\\(R\\) oneAPI Math Kernel Library|Intel\\(R\\) Math"),
        "mkldnn": line("Intel\\(R\\) MKL-DNN|oneDNN"),
    }


def environment() -> dict[str, Any]:
    """The conditions on which bitwise agreement depends: Python, torch's
    full version (with its build tag) and build commit, the library versions,
    the intra-op and inter-op thread counts, the BLAS and parallel libraries,
    the CPU's vector capability and torch's numerical settings.

    :data:`MIXED_PRECISION_VARIABLE` is an item only where it is set to
    something other than ``"no"``, the value ``Trainer`` uses when it is
    unset: a record without the item was compared equal with it unset, and
    differs from an environment that has it."""
    versions: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    mixed_precision = os.environ.get(MIXED_PRECISION_VARIABLE, "no")
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_commit": torch.version.git_version,
        **versions,
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        **_build_settings(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "default_dtype": str(torch.get_default_dtype()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "sdp_flash": torch.backends.cuda.flash_sdp_enabled(),
        "sdp_mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "sdp_math": torch.backends.cuda.math_sdp_enabled(),
        "sdp_cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        **(
            {MIXED_PRECISION_VARIABLE: mixed_precision}
            if mixed_precision != "no"
            else {}
        ),
    }


@contextlib.contextmanager
def one_thread() -> Generator[None]:
    """One intra-op thread, restored afterwards."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def seeded(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def generator_state(generator: torch.Generator) -> Tensor:
    return generator.get_state().clone()


def state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def add_weights(outputs: Outputs, prefix: str, weights: dict[str, Tensor]) -> None:
    for name, value in weights.items():
        outputs.tensors[f"{prefix}/{name}"] = value.detach().clone()


def add_loss_and_gradients(
    outputs: Outputs, prefix: str, model: DiffusionLanguageModel, seed: int
) -> None:
    """The training output on the first batch (loss, metrics) and the
    gradients of the loss, by parameter name; the names of the trainable
    parameters without a gradient go to the values."""
    model.train()
    model.zero_grad(set_to_none=True)
    output = model(**cases.batches()[0], generator=seeded(seed))
    outputs.add(f"{prefix}/output", dict(output.items()))
    output.loss.backward()
    without = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            without.append(name)
        else:
            outputs.tensors[f"{prefix}/grad/{name}"] = parameter.grad.clone()
    outputs.values[f"{prefix}/without_gradient"] = without


def add_prediction(outputs: Outputs, prefix: str, prediction: Any) -> None:
    fields = ("log_probs", "x0", "log_score", "logits")
    outputs.add(prefix, {name: getattr(prediction, name) for name in fields})


def add_sample(outputs: Outputs, prefix: str, sample: Any, generator: Any) -> None:
    outputs.add(prefix, dict(sample.items()))
    outputs.tensors[f"{prefix}/generator_state"] = generator_state(generator)


def transformer_mdlm(work: Path) -> Outputs:
    """MDLM with the Transformer network: the prediction, the training loss
    and metrics on a padded batch with context, and the gradients."""
    outputs = Outputs()
    model = cases.transformer_mdlm(seed=0).eval()
    state = cases.masked_state(cases.tokens(3, 10, seed=10), seed=11)
    with torch.no_grad():
        add_prediction(outputs, "predict", model.predict(state))
    add_loss_and_gradients(outputs, "train", model, seed=12)
    return outputs


def transformer_mdlm_sampler(work: Path) -> Outputs:
    """MDLM's ancestral sampler with the Transformer network, without and
    with a prompt."""
    outputs = Outputs()
    model = cases.transformer_mdlm(seed=0)
    sampler = cases.ancestral_sampler()
    generator = seeded(30)
    sample = sampler.sample(model, batch_size=3, seq_len=10, generator=generator)
    add_sample(outputs, "unconditional", sample, generator)
    generator = seeded(31)
    prompt = cases.tokens(2, 3, seed=32)
    sample = sampler.sample(model, prompt_ids=prompt, seq_len=10, generator=generator)
    add_sample(outputs, "prompted", sample, generator)
    return outputs


def llada(work: Path) -> Outputs:
    """LLaDA: the prediction without a cache, the block-by-block predictions
    with and without a cache of the clean prefix, the training loss and
    gradients, and the same with gradient checkpointing."""
    outputs = Outputs()
    model = cases.llada(seed=1).eval()
    state = cases.masked_state(cases.tokens(2, 12, seed=20), seed=21)
    cache = DynamicCache()
    block = 4
    with torch.no_grad():
        add_prediction(outputs, "predict", model.predict(state))
        states = cases.block_states(cases.tokens(2, 12, seed=22), block, seed=23)
        for index, each in enumerate(states):
            prefix = each.x.shape[1] - block
            cached = model.predict(each, cache=cache, commit_until=prefix)
            add_prediction(outputs, f"cached/{index}", cached)
            add_prediction(outputs, f"uncached/{index}", model.predict(each))
    add_loss_and_gradients(outputs, "train", model, seed=24)
    checkpointed = cases.llada(seed=1)
    checkpointed.activation_checkpointing_enable()
    add_loss_and_gradients(outputs, "checkpointed", checkpointed, seed=24)
    return outputs


def _llada_samples(samplers: dict[str, Any], seed: int, seq_len: int) -> Outputs:
    outputs = Outputs()
    model = cases.llada(seed=1)
    prompt = cases.tokens(2, 2, seed=33)
    for index, (name, sampler) in enumerate(samplers.items()):
        generator = seeded(seed + index)
        sample = sampler.sample(
            model, prompt_ids=prompt, seq_len=seq_len, generator=generator
        )
        add_sample(outputs, name, sample, generator)
    return outputs


def llada_sampler(work: Path) -> Outputs:
    """``LLaDASampler`` on a prompt, by the routine's argmax and at a
    temperature with random remasking."""
    return _llada_samples(cases.llada_samplers(), seed=34, seq_len=10)


def llada_sampler_more(work: Path) -> Outputs:
    """``LLaDASampler`` with the routine's defaults (128 steps over 128
    positions, one block) and with classifier-free guidance."""
    samplers = cases.more_llada_samplers()
    outputs = _llada_samples({"cfg": samplers["cfg"]}, seed=36, seq_len=10)
    default = _llada_samples({"default": samplers["default"]}, seed=37, seq_len=130)
    outputs.tensors.update(default.tensors)
    outputs.values.update(default.values)
    return outputs


def collator(work: Path) -> Outputs:
    """The collator's batch of every example, and the two training batches."""
    outputs = Outputs()
    outputs.add("all", cases.collator()(cases.examples()))
    for index, batch in enumerate(cases.batches()):
        outputs.add(f"batch/{index}", batch)
    return outputs


def frozen_embedding(model: DiffusionLanguageModel) -> DiffusionLanguageModel:
    """The model with its input embedding table frozen: Muon's groups take
    only ``nn.Linear`` weights as matrices and refuse a trainable table."""
    model.network.get_input_embeddings().weight.requires_grad_(False)
    return model


def _muon(model: DiffusionLanguageModel) -> Outputs:
    """``muon_param_groups`` (by parameter name) and three steps of ``Muon``
    on the training batches: the loss of each step and the final weights."""
    outputs = Outputs()
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = muon_param_groups(model)
    outputs.values["groups"] = [
        {
            **{key: value for key, value in group.items() if key != "params"},
            "params": [names[id(parameter)] for parameter in group["params"]],
        }
        for group in groups
    ]
    optimizer = Muon(groups, lr=0.02)
    model.train()
    torch.manual_seed(50)
    losses = []
    for step in range(TRAINING_STEPS):
        optimizer.zero_grad(set_to_none=True)
        batch = cases.batches()[step % 2]
        loss = model(**batch, generator=seeded(51 + step)).loss
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    outputs.tensors["losses"] = torch.stack(losses)
    add_weights(outputs, "weights", state_dict(model))
    return outputs


def muon(work: Path) -> Outputs:
    """Muon on the Transformer MDLM (with dropout), embedding table frozen."""
    return _muon(frozen_embedding(cases.transformer_mdlm(seed=2, dropout=0.1)))


def llada_muon(work: Path) -> Outputs:
    """Muon on LLaDA, embedding table frozen."""
    return _muon(frozen_embedding(cases.llada(seed=2)))


class TrainingLosses:
    """Records the loss of every forward call of a model in training mode
    with gradients on (the training steps, not the evaluations)."""

    def __init__(self, model: nn.Module) -> None:
        self.losses: list[Tensor] = []
        self._handle = model.register_forward_hook(self._hook)

    def _hook(self, module: nn.Module, args: Any, output: Any) -> None:
        if module.training and torch.is_grad_enabled():
            self.losses.append(output.loss.detach().clone())

    def remove(self) -> Tensor:
        self._handle.remove()
        return torch.stack(self.losses)


def evaluation_values(results: dict[str, EvaluationResult]) -> dict[str, Any]:
    """Each evaluation record as JSON, without the entries in
    :data:`UNRECORDED`."""
    values = {}
    for label, result in results.items():
        record = result.to_dict()
        training = record["conditions"].get("training", {})
        for name in UNRECORDED:
            training.pop(name, None)
        values[label] = record
    return values


class _Loader:
    """A sized iterable of ready-made batches (Lightning reads a plain list
    as a list of loaders, and warns about a DataLoader without workers)."""

    def __init__(self, batches: list[dict[str, Tensor]]) -> None:
        self.batches = batches

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


def _lightning(
    work: Path,
    model: DiffusionLanguageModel,
    optimizer: Literal["adamw", "muon"],
    *,
    callbacks: bool,
) -> Outputs:
    """``DiffusionLanguageModule``, one process, three steps: the loss of each
    step and the final weights; with ``callbacks``, also ``EMACallback``'s
    averaged weights and ``EvaluationCallback``'s records."""
    import lightning as L

    from dlmkit.training import DiffusionLanguageModule, EMACallback, EvaluationCallback

    outputs = Outputs()
    ema = EMACallback(decay=0.5)
    evaluation = EvaluationCallback(
        cases.training_tasks(),
        name="baseline",
        every_n_steps=TRAINING_STEPS,
        seed=60,
        sampler=cases.ancestral_sampler(),
        ema=ema,
        weights_sha256=True,
    )
    module = DiffusionLanguageModule(
        model, seed=61, learning_rate=1e-2, optimizer=optimizer
    )
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=TRAINING_STEPS,
        default_root_dir=work,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        callbacks=[ema, evaluation] if callbacks else [],
    )
    losses = TrainingLosses(model)
    batches = cases.batches()
    # The validation loader is not read (limit_val_batches=0); without one,
    # Lightning warns that the module's validation_step has no loader.
    trainer.fit(
        module,
        _Loader([batches[i % 2] for i in range(TRAINING_STEPS)]),
        _Loader(batches[:1]),
    )
    outputs.tensors["losses"] = losses.remove()
    add_weights(outputs, "weights", state_dict(model))
    outputs.values["global_step"] = trainer.global_step
    if callbacks:
        with ema.ema_weights(module):
            add_weights(outputs, "ema", state_dict(model))
        outputs.values["evaluation_step"] = evaluation.latest_step
        outputs.values["evaluation"] = evaluation_values(evaluation.latest)
    return outputs


def lightning(work: Path) -> Outputs:
    """Lightning with AdamW on the Transformer MDLM, with ``EMACallback`` and
    ``EvaluationCallback``."""
    model = cases.transformer_mdlm(seed=3, dropout=0.1)
    return _lightning(work, model, "adamw", callbacks=True)


def lightning_muon(work: Path) -> Outputs:
    """The same with ``optimizer="muon"`` (the embedding table frozen)."""
    model = frozen_embedding(cases.transformer_mdlm(seed=3, dropout=0.1))
    return _lightning(work, model, "muon", callbacks=True)


def llada_lightning(work: Path) -> Outputs:
    """Lightning with AdamW on LLaDA, without callbacks."""
    return _lightning(work, cases.llada(seed=6), "adamw", callbacks=False)


def llada_lightning_muon(work: Path) -> Outputs:
    """Lightning with ``optimizer="muon"`` on LLaDA (the embedding table
    frozen), without callbacks."""
    model = frozen_embedding(cases.llada(seed=6))
    return _lightning(work, model, "muon", callbacks=False)


class _Examples(torch.utils.data.Dataset):
    """A map-style dataset of ready-made examples."""

    def __init__(self, examples: list[dict[str, list[int]]]) -> None:
        self.examples = examples

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]

    def __len__(self) -> int:
        return len(self.examples)


def _trainer(
    work: Path,
    model: DiffusionLanguageModel,
    *,
    accumulation: int,
    callbacks: bool,
) -> Outputs:
    """transformers' ``Trainer``, one process, three optimizer steps, with
    the collator and ``StepSeedCallback``: the loss of every forward call
    and the final weights; with ``callbacks``, also ``EMATrainerCallback``'s
    averaged weights and ``EvaluationTrainerCallback``'s records."""
    from transformers import Trainer, TrainingArguments

    from dlmkit.training import (
        EMATrainerCallback,
        EvaluationTrainerCallback,
        StepSeedCallback,
    )

    outputs = Outputs()
    ema = EMATrainerCallback(decay=0.5)
    evaluation = EvaluationTrainerCallback(
        cases.training_tasks(),
        name="baseline",
        every_n_steps=TRAINING_STEPS,
        seed=70,
        sampler=cases.ancestral_sampler(),
        ema=ema,
        weights_sha256=True,
    )
    arguments = TrainingArguments(
        output_dir=str(work),
        max_steps=TRAINING_STEPS,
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
    losses = TrainingLosses(model)
    run = Trainer(
        model=model,
        args=arguments,
        train_dataset=_Examples(cases.examples()),
        data_collator=cases.collator(),
        callbacks=[StepSeedCallback(), ema, evaluation]
        if callbacks
        else [StepSeedCallback()],
    )
    run.train()
    outputs.tensors["losses"] = losses.remove()
    add_weights(outputs, "weights", state_dict(model))
    outputs.values["global_step"] = run.state.global_step
    if callbacks:
        assert ema.average is not None
        add_weights(outputs, "ema", ema.average)
        outputs.values["evaluation_step"] = evaluation.latest_step
        outputs.values["evaluation"] = evaluation_values(evaluation.latest)
    return outputs


def trainer(work: Path) -> Outputs:
    """``Trainer`` on the Transformer MDLM with ``EMATrainerCallback`` and
    ``EvaluationTrainerCallback``."""
    model = cases.transformer_mdlm(seed=4, dropout=0.1)
    return _trainer(work, model, accumulation=1, callbacks=True)


def trainer_accumulation(work: Path) -> Outputs:
    """``Trainer`` on the Transformer MDLM with gradient accumulation of
    two."""
    model = cases.transformer_mdlm(seed=4, dropout=0.1)
    return _trainer(work, model, accumulation=2, callbacks=False)


def llada_trainer(work: Path) -> Outputs:
    """``Trainer`` on LLaDA."""
    return _trainer(work, cases.llada(seed=7), accumulation=1, callbacks=False)


def llada_trainer_accumulation(work: Path) -> Outputs:
    """``Trainer`` on LLaDA with gradient accumulation of two."""
    return _trainer(work, cases.llada(seed=7), accumulation=2, callbacks=False)


def evaluation(work: Path) -> Outputs:
    """``evaluate`` on every task of ``cases.evaluation_tasks`` (generation
    tasks with the ancestral sampler, tokens kept, weights hashed), and
    ``sweep_samplers`` over two step counts of unconditional generation. The
    user tasks are registered for this case only."""
    outputs = Outputs()
    model = cases.transformer_mdlm(seed=5)
    results = {}
    with restored_task_registry():
        cases.register_user_tasks()
        for index, (label, task) in enumerate(cases.evaluation_tasks().items()):
            generation = isinstance(task, GenerationTask)
            results[label] = evaluate(
                model,
                task,
                generator=seeded(80 + index),
                sampler=cases.ancestral_sampler() if generation else None,
                batch_size=2,
                keep_tokens=generation,
                weights_sha256=True,
            )
    outputs.values["evaluate"] = evaluation_values(results)
    sweep = sweep_samplers(
        model,
        cases.evaluation_tasks()["uncond"],
        {
            "steps=3": MaskedAncestralSampler(LinearTimeGrid(num_steps=3)),
            "steps=6": cases.ancestral_sampler(),
        },
        seed=90,
        batch_size=2,
        keep_tokens=True,
    )
    outputs.values["sweep"] = {
        "task": sweep.task,
        "seed": sweep.seed,
        "results": evaluation_values(sweep.results),
    }
    return outputs


def llada_evaluation(work: Path) -> Outputs:
    """``evaluate`` of a prompted generation task on LLaDA with
    ``LLaDASampler`` (tokens kept, weights hashed)."""
    outputs = Outputs()
    result = evaluate(
        cases.llada(seed=8),
        cases.llada_prompted_task(),
        generator=seeded(95),
        sampler=cases.llada_prompted_sampler(),
        batch_size=2,
        keep_tokens=True,
        weights_sha256=True,
    )
    outputs.values["evaluate"] = evaluation_values({"prompted": result})
    return outputs


def add_cache(outputs: Outputs, prefix: str, cache: DynamicCache) -> None:
    """The keys and values that each layer of a cache holds, and the length
    the cache reports."""
    for index, layer in enumerate(cache.layers):
        assert isinstance(layer, DynamicLayer)
        assert layer.keys is not None and layer.values is not None
        outputs.tensors[f"{prefix}/{index}/keys"] = layer.keys
        outputs.tensors[f"{prefix}/{index}/values"] = layer.values
    outputs.values[f"{prefix}/length"] = cache.get_seq_length()


def dream(work: Path) -> Outputs:
    """Dream with the published shift: the prediction without and with left
    padding, the training loss, metrics and gradients with the preset's
    objective and with the published fine-tuning objective, and the same
    with gradient checkpointing."""
    outputs = Outputs()
    model = cases.dream(seed=1).eval()
    with torch.no_grad():
        state = cases.masked_state(cases.tokens(2, 12, seed=100), seed=101)
        add_prediction(outputs, "predict", model.predict(state))
        padded = cases.padded_state(cases.tokens(2, 12, seed=102), [3, 0], seed=103)
        add_prediction(outputs, "padded", model.predict(padded))
    add_loss_and_gradients(outputs, "train", model, seed=104)
    add_loss_and_gradients(outputs, "cart", cases.dream(seed=1, cart=True), seed=104)
    checkpointed = cases.dream(seed=1)
    checkpointed.activation_checkpointing_enable()
    add_loss_and_gradients(outputs, "checkpointed", checkpointed, seed=104)
    return outputs


def dream_unshifted(work: Path) -> Outputs:
    """Dream without the shift: the prediction without and with left
    padding, and the block-by-block predictions (a structure and positions)
    with and without a cache of the clean prefix, and what the cache holds
    at the end."""
    outputs = Outputs()
    model = cases.dream(seed=2, shift=False).eval()
    cache = DynamicCache()
    block = 4
    with torch.no_grad():
        state = cases.masked_state(cases.tokens(2, 12, seed=105), seed=106)
        add_prediction(outputs, "predict", model.predict(state))
        padded = cases.padded_state(cases.tokens(2, 12, seed=107), [3, 0], seed=108)
        add_prediction(outputs, "padded", model.predict(padded))
        states = cases.block_states(cases.tokens(2, 12, seed=109), block, seed=110)
        for index, each in enumerate(states):
            prefix = each.x.shape[1] - block
            cached = model.predict(each, cache=cache, commit_until=prefix)
            add_prediction(outputs, f"cached/{index}", cached)
            add_prediction(outputs, f"uncached/{index}", model.predict(each))
        add_cache(outputs, "cache", cache)
    return outputs


def _dream_samples(form: Literal["loop", "step"]) -> Outputs:
    """``DreamSampler`` (each of ``cases.dream_samplers``) on left-padded
    prompts, through ``sample`` or the generic loop of its step form."""
    outputs = Outputs()
    model = cases.dream(seed=3)
    prompt = cases.tokens(2, 4, seed=111)
    valid = torch.tensor([[False, True, True, True], [True, True, True, True]])
    prompt = prompt.masked_fill(~valid, cases.PAD)
    for index, (name, sampler) in enumerate(cases.dream_samplers().items()):
        generator = seeded(112 + index)
        sample = (
            sampler.sample
            if form == "loop"
            else StepSampler(sampler.scheduler(model)).sample
        )
        out = sample(
            model,
            prompt_ids=prompt,
            attention_mask=valid,
            seq_len=12,
            generator=generator,
        )
        add_sample(outputs, name, out, generator)
    return outputs


def dream_sampler(work: Path) -> Outputs:
    """``DreamSampler`` through ``sample``."""
    return _dream_samples("loop")


def dream_sampler_step(work: Path) -> Outputs:
    """``DreamSampler`` through the generic loop of its step form."""
    return _dream_samples("step")


def nemotron(work: Path) -> Outputs:
    """Nemotron-Labs-Diffusion: the bidirectional prediction; the
    predictions of the three calls of its block decoding (the causal prompt
    call, the block calls and the causal calls after them) without and with
    a cache of the clean prefix kept as a run keeps it, and what the cache
    holds at the end; the training loss and gradients, and the same with
    gradient checkpointing."""
    outputs = Outputs()
    model = cases.nemotron(seed=4).eval()
    cache = DynamicCache()
    with torch.no_grad():
        state = cases.masked_state(cases.tokens(2, 12, seed=120), seed=121)
        add_prediction(outputs, "predict", model.predict(state))
        calls = cases.nemotron_states(
            cases.tokens(2, 15, seed=122), prompt=3, block=4, seed=123
        )
        for name, each, keep in calls:
            add_prediction(outputs, f"uncached/{name}", model.predict(each))
            if keep is None:
                cached = model.predict(each, cache=cache)
            else:
                cached = model.predict(each, cache=cache, commit_until=keep)
            add_prediction(outputs, f"cached/{name}", cached)
        add_cache(outputs, "cache", cache)
    add_loss_and_gradients(outputs, "train", model, seed=124)
    checkpointed = cases.nemotron(seed=4)
    checkpointed.activation_checkpointing_enable()
    add_loss_and_gradients(outputs, "checkpointed", checkpointed, seed=124)
    return outputs


def nemotron_sampler(work: Path) -> Outputs:
    """``NemotronDiffusionSampler`` (each of ``cases.nemotron_samplers``) on
    a prompt."""
    outputs = Outputs()
    model = cases.nemotron(seed=5)
    prompt = cases.tokens(2, 3, seed=130)
    for index, (name, sampler) in enumerate(cases.nemotron_samplers().items()):
        generator = seeded(131 + index)
        out = sampler.sample(model, prompt_ids=prompt, seq_len=15, generator=generator)
        add_sample(outputs, name, out, generator)
    return outputs


def diffusion_gemma(work: Path) -> Outputs:
    """DiffusionGemma: the first, second and third canvases after a growing
    clean prefix (inside the window, then beyond it), without the cache and
    with the network's own cache committing each prefix, then reading it
    with a self-conditioning estimate; a prefix beyond the window written
    in one call; the self-conditioning forms (no estimate, every row, one
    row) without and with the cache; and what the caches hold."""
    outputs = Outputs()
    model = cases.diffusion_gemma(seed=6).eval()
    size = cases.CANVAS
    tokens = cases.tokens(2, 5 + 3 * size, seed=140)
    with torch.no_grad():
        cache = model.network.new_cache()
        for index, clean in enumerate((5, 5 + size, 5 + 2 * size)):
            state = cases.canvas_state(tokens[:, : clean + size], clean)
            add_prediction(outputs, f"uncached/{index}", model.predict(state))
            cached = model.predict(state, cache=cache, commit_until=clean)
            add_prediction(outputs, f"cached/{index}", cached)
            conditions = cases.self_conditions(2, clean + size, clean, seed=141 + index)
            read = cases.canvas_state(
                tokens[:, : clean + size], clean, conditions["every"]
            )
            add_prediction(outputs, f"read/{index}", model.predict(read, cache=cache))
        add_cache(outputs, "cache", cache)
        long = cases.canvas_state(tokens[:, : 13 + size], 13)
        add_prediction(outputs, "long/uncached", model.predict(long))
        fresh = model.network.new_cache()
        cached = model.predict(long, cache=fresh, commit_until=13)
        add_prediction(outputs, "long/cached", cached)
        add_cache(outputs, "long/cache", fresh)
        conditions = cases.self_conditions(2, 5 + size, 5, seed=145)
        for name, condition in conditions.items():
            state = cases.canvas_state(tokens[:, : 5 + size], 5, condition)
            add_prediction(outputs, f"self_condition/{name}", model.predict(state))
            fresh = model.network.new_cache()
            cached = model.predict(state, cache=fresh, commit_until=5)
            add_prediction(outputs, f"self_condition/{name}/cached", cached)
    return outputs


def diffusion_gemma_sampler(work: Path) -> Outputs:
    """``DiffusionGemmaSampler`` (each of ``cases.diffusion_gemma_samplers``)
    over three canvases after a prompt."""
    outputs = Outputs()
    model = cases.diffusion_gemma(seed=7)
    prompt = cases.tokens(2, 5, seed=150)
    samplers = cases.diffusion_gemma_samplers()
    for index, (name, sampler) in enumerate(samplers.items()):
        generator = seeded(151 + index)
        seq_len = 5 + 3 * cases.CANVAS
        out = sampler.sample(
            model, prompt_ids=prompt, seq_len=seq_len, generator=generator
        )
        add_sample(outputs, name, out, generator)
    return outputs


def add_training(
    outputs: Outputs,
    prefix: str,
    model: DiffusionLanguageModel,
    batches: list[dict[str, Tensor]],
    seed: int,
) -> None:
    """For each batch: the training output (loss, metrics) and the gradients
    of the loss, by parameter name, with the names of the trainable
    parameters without a gradient in the values."""
    model.train()
    for index, batch in enumerate(batches):
        model.zero_grad(set_to_none=True)
        output = model(**batch, generator=seeded(seed + index))
        outputs.add(f"{prefix}/{index}/output", dict(output.items()))
        output.loss.backward()
        gradients = {name: p.grad for name, p in model.named_parameters()}
        for name, gradient in gradients.items():
            if gradient is not None:
                outputs.tensors[f"{prefix}/{index}/grad/{name}"] = gradient.clone()
        outputs.values[f"{prefix}/{index}/without_gradient"] = [
            name for name, gradient in gradients.items() if gradient is None
        ]


def add_block_predictions(
    outputs: Outputs, model: DiffusionLanguageModel, seed: int
) -> None:
    """The block-by-block predictions with and without a cache of the clean
    prefix, and what the cache holds at the end."""
    cache = DynamicCache()
    clean = cases.tokens(2, 12, seed=seed)
    states = cases.block_states(clean, cases.BLOCK, seed=seed + 1)
    for index, each in enumerate(states):
        prefix = each.x.shape[1] - cases.BLOCK
        cached = model.predict(each, cache=cache, commit_until=prefix)
        add_prediction(outputs, f"cached/{index}", cached)
        add_prediction(outputs, f"uncached/{index}", model.predict(each))
    add_cache(outputs, "cache", cache)


def add_call_predictions(
    outputs: Outputs, model: DiffusionLanguageModel, calls: list[Any]
) -> None:
    """The predictions of the calls of a run (name, state, and the length to
    keep in the cache, ``None`` for nothing), without and with the cache, and
    what the cache holds at the end."""
    cache = DynamicCache()
    for name, each, keep in calls:
        add_prediction(outputs, f"uncached/{name}", model.predict(each))
        cached = model.predict(each, cache=cache, commit_until=keep)
        add_prediction(outputs, f"cached/{name}", cached)
    add_cache(outputs, "cache", cache)


def add_canvas_samples(
    outputs: Outputs,
    model: DiffusionLanguageModel,
    samplers: dict[str, Any],
    prompt: Tensor,
    seq_len: int,
    seed: int,
) -> None:
    """Each sampler over a canvas, without and with a prompt."""
    batch = prompt.shape[0]
    for index, (name, sampler) in enumerate(samplers.items()):
        generator = seeded(seed + 2 * index)
        sample = sampler.sample(
            model, batch_size=batch, seq_len=seq_len, generator=generator
        )
        add_sample(outputs, f"{name}/unconditional", sample, generator)
        generator = seeded(seed + 2 * index + 1)
        sample = sampler.sample(
            model, prompt_ids=prompt, seq_len=seq_len, generator=generator
        )
        add_sample(outputs, f"{name}/prompted", sample, generator)


def ddit_mdlm(work: Path) -> Outputs:
    """MDLM with the DDiT network: the prediction without and with left
    padding, the block-by-block predictions (a structure and positions) with
    and without a cache, and the training loss, metrics and gradients on two
    batches."""
    outputs = Outputs()
    model = cases.ddit_mdlm(seed=9).eval()
    with torch.no_grad():
        state = cases.masked_state(cases.tokens(2, 12, seed=160), seed=161)
        add_prediction(outputs, "predict", model.predict(state))
        padded = cases.padded_state(cases.tokens(2, 12, seed=162), [3, 0], seed=163)
        add_prediction(outputs, "padded", model.predict(padded))
        add_block_predictions(outputs, model, seed=164)
    add_training(outputs, "train", model, cases.batches(), seed=166)
    return outputs


def ddit_mdlm_sampler(work: Path) -> Outputs:
    """The ancestral and the remasking samplers (each of
    ``cases.ddit_mdlm_samplers``) with the DDiT network, without and with a
    prompt."""
    outputs = Outputs()
    model = cases.ddit_mdlm(seed=10)
    prompt = cases.tokens(2, 3, seed=168)
    samplers: dict[str, Any] = dict(cases.ddit_mdlm_samplers())
    add_canvas_samples(outputs, model, samplers, prompt, seq_len=14, seed=180)
    return outputs


def _block(network: Any, seed: int) -> Outputs:
    """BD3-LM's preset over a network: the block-by-block predictions with
    and without a cache, and the training loss, metrics and gradients on two
    batches."""
    outputs = Outputs()
    model = cases.block_model(network, seed=seed).eval()
    with torch.no_grad():
        add_block_predictions(outputs, model, seed=200)
    add_training(outputs, "train", model, cases.block_batches(), seed=202)
    return outputs


def _block_samples(network: Any, seed: int) -> Outputs:
    """``BlockDiffusionSampler`` (each of ``cases.block_samplers``), without
    and with a prompt that ends inside a block."""
    outputs = Outputs()
    model = cases.block_model(network, seed=seed)
    prompt = cases.tokens(2, 6, seed=204)
    samplers: dict[str, Any] = dict(cases.block_samplers())
    add_canvas_samples(outputs, model, samplers, prompt, seq_len=16, seed=210)
    return outputs


def _block_bound(network: Any, seed: int) -> Outputs:
    """The block likelihood bound on a padded batch with context."""
    outputs = Outputs()
    ids, valid, target = cases.bound_batch()
    bound = masked_diffusion_nelbo(
        cases.block_model(network, seed=seed),
        ids,
        valid,
        target_mask=target,
        num_time_samples=3,
        num_replicates=2,
        generator=seeded(220),
        block_size=cases.BLOCK,
    )
    outputs.values["bound"] = bound.to_dict()
    outputs.tensors["replicates"] = bound.replicates
    outputs.tensors["sequence_nll"] = bound.sequence_nll
    outputs.tensors["per_sequence"] = bound.per_sequence
    outputs.tensors["tokens_per_sequence"] = bound.tokens_per_sequence
    return outputs


def bd3lm(work: Path) -> Outputs:
    """BD3-LM with the DDiT network (``_block``), and the training loss,
    metrics and gradients with a clipped range of times."""
    network = cases.ddit_network("reciprocal")
    outputs = _block(network, seed=11)
    clipped = cases.block_model(network, seed=11, clipped=True)
    add_training(outputs, "clipped", clipped, cases.block_batches(), seed=202)
    return outputs


def bd3lm_sampler(work: Path) -> Outputs:
    """``BlockDiffusionSampler`` with BD3-LM's DDiT network."""
    return _block_samples(cases.ddit_network("reciprocal"), seed=12)


def bd3lm_bound(work: Path) -> Outputs:
    """The block likelihood bound with BD3-LM's DDiT network."""
    return _block_bound(cases.ddit_network("reciprocal"), seed=12)


def llada_block(work: Path) -> Outputs:
    """Block diffusion over the LLaDA network."""
    return _block(cases.llada_network(), seed=13)


def llada_block_sampler(work: Path) -> Outputs:
    """``BlockDiffusionSampler`` with the LLaDA network."""
    return _block_samples(cases.llada_network(), seed=14)


def llada_block_bound(work: Path) -> Outputs:
    """The block likelihood bound with the LLaDA network."""
    return _block_bound(cases.llada_network(), seed=14)


def nemotron_block(work: Path) -> Outputs:
    """Block diffusion over the Nemotron-Labs-Diffusion network."""
    return _block(cases.nemotron_network(), seed=15)


def nemotron_block_sampler(work: Path) -> Outputs:
    """``BlockDiffusionSampler`` with the Nemotron-Labs-Diffusion network."""
    return _block_samples(cases.nemotron_network(), seed=16)


def nemotron_block_bound(work: Path) -> Outputs:
    """The block likelihood bound with the Nemotron-Labs-Diffusion
    network."""
    return _block_bound(cases.nemotron_network(), seed=16)


def nemotron_block_causal(work: Path) -> Outputs:
    """Nemotron-Labs-Diffusion's joint objective (a causal clean stream and
    the autoregressive term): the training loss, both terms' metrics and the
    gradients on two batches."""
    outputs = Outputs()
    model = cases.nemotron_causal_block(seed=17)
    add_training(outputs, "train", model, cases.block_batches(), seed=206)
    return outputs


def flung(work: Path) -> Outputs:
    """FLUNG 8B: the predictions of the calls of its block generation (each
    with and without an estimate, and the writes of the clean blocks), without
    and with a cache, and what the cache holds; and predictions with one time
    per row, without and with a self-conditioning input, at two target
    times."""
    outputs = Outputs()
    model = cases.flung(seed=18).eval()
    with torch.no_grad():
        clean = model.representation.encode(cases.tokens(2, 12, seed=230))
        calls = cases.flung_states(clean, cases.BLOCK, seed=231)
        add_call_predictions(outputs, model, calls)
        for name, state in cases.flung_row_states(2, 6, 16, seed=232).items():
            add_prediction(outputs, f"row/{name}", model.predict(state))
    return outputs


def flung_sampler(work: Path) -> Outputs:
    """``FLUNGBlockSampler`` (each of ``cases.flung_samplers``)."""
    outputs = Outputs()
    model = cases.flung(seed=19)
    for index, (name, (sampler, length)) in enumerate(cases.flung_samplers().items()):
        generator = seeded(240 + index)
        prompt = cases.tokens(1, length, seed=236) if length else None
        sample = sampler.sample(
            model,
            prompt_ids=prompt,
            batch_size=None if length else 1,
            seq_len=length + sampler.max_new_tokens,
            generator=generator,
        )
        add_sample(outputs, name, sample, generator)
    return outputs


def sigma(work: Path) -> Outputs:
    """Nemotron-Labs-Sigma: the predictions of the calls of its block
    generation (the causal writes, and the block calls without and with an
    estimate), without and with a cache, what the cache holds, and the
    unconditional call of its guidance."""
    outputs = Outputs()
    model = cases.sigma(seed=20).eval()
    with torch.no_grad():
        clean = cases.tokens(2, 11, seed=250)
        calls = cases.sigma_states(clean, prompt=3, block=cases.BLOCK, seed=251)
        add_call_predictions(outputs, model, calls)
        alone = cases.sigma_block_state(2, first=7, block=cases.BLOCK, seed=252)
        add_prediction(outputs, "alone", model.predict(alone))
    return outputs


def sigma_sampler(work: Path) -> Outputs:
    """``NemotronSigmaSampler``: ``"ddpm"`` and ``"ddim"`` without and with
    guidance, and ``"fresh_x0"`` with a distilled configuration."""
    outputs = Outputs()
    prompt = cases.tokens(1, 3, seed=260)
    seq_len = 3 + cases.SIGMA_NEW_TOKENS
    model = cases.sigma(seed=21)
    distilled = cases.sigma(seed=21, distilled=True)
    runs = [(name, model, each) for name, each in cases.sigma_samplers().items()]
    runs.append(("fresh_x0", distilled, cases.distilled_sigma_sampler()))
    for index, (name, network, sampler) in enumerate(runs):
        generator = seeded(261 + index)
        sample = sampler.sample(
            network, prompt_ids=prompt, seq_len=seq_len, generator=generator
        )
        add_sample(outputs, name, sample, generator)
    return outputs


DTYPES = ("float32", "float64", "bfloat16")
"""The precisions of a model whose predictions are recorded in several."""


def add_discrete_predictions(
    outputs: Outputs, build: Callable[[], DiffusionLanguageModel], state: Any, pad: Any
) -> None:
    """The prediction on ``state`` in each of :data:`DTYPES`, and on the state
    ``pad``, which has padding, in float32."""
    with torch.no_grad():
        for dtype in DTYPES:
            model = build().eval().to(getattr(torch, dtype))
            add_prediction(outputs, f"predict/{dtype}", model.predict(state))
        add_prediction(outputs, "padded", build().eval().predict(pad))


def add_samples(
    outputs: Outputs,
    model: DiffusionLanguageModel,
    samplers: dict[str, Any],
    seq_len: int,
    seed: int,
) -> None:
    """Each sampler without a prompt."""
    for index, (name, sampler) in enumerate(samplers.items()):
        generator = seeded(seed + index)
        sample = sampler.sample(
            model, batch_size=2, seq_len=seq_len, generator=generator
        )
        add_sample(outputs, name, sample, generator)


def add_bound(outputs: Outputs, prefix: str, bound: Any) -> None:
    """A likelihood bound: its summary and each of its tensors."""
    outputs.values[f"{prefix}/bound"] = bound.to_dict()
    for name, value in vars(bound).items():
        if isinstance(value, Tensor):
            outputs.tensors[f"{prefix}/{name}"] = value


def add_score_entropy_bound(
    outputs: Outputs, model: DiffusionLanguageModel, context: bool, seed: int
) -> None:
    """The bound of the continuous-time chain of a log-score, on whole rows
    and, with ``context``, also with a context."""
    ids = cases.tokens(2, 10, seed=seed)
    masks = {"whole": None}
    if context:
        masks["context"] = cases.bound_context(ids)
    for index, (name, mask) in enumerate(masks.items()):
        bound = score_entropy_nelbo(
            model,
            ids,
            target_mask=mask,
            num_time_samples=3,
            num_replicates=2,
            generator=seeded(seed + 1 + index),
        )
        add_bound(outputs, f"score_entropy/{name}", bound)


def add_discrete_time_bound(
    outputs: Outputs, model: DiffusionLanguageModel, context: bool, seed: int
) -> None:
    """The bound of the discrete-time chain of the ancestral sampler, on whole
    rows (every step, and a sample of the steps) and, with ``context``, also
    with a context."""
    ids = cases.tokens(2, 10, seed=seed)
    runs = {"every_step": (None, None), "sampled_steps": (None, 3)}
    if context:
        runs["context"] = (cases.bound_context(ids), None)
    for index, (name, (mask, steps)) in enumerate(runs.items()):
        bound = discrete_time_nelbo(
            model,
            ids,
            sampler=cases.bound_sampler(),
            target_mask=mask,
            num_step_samples=steps,
            num_replicates=2,
            generator=seeded(seed + 1 + index),
        )
        add_bound(outputs, f"discrete_time/{name}", bound)


def sedd(work: Path) -> Outputs:
    """SEDD on absorbing diffusion with the DDiT network: the log-score in
    three precisions and with left padding, and the training loss, metrics and
    gradients on two batches with context."""
    outputs = Outputs()

    def build() -> DiffusionLanguageModel:
        return cases.sedd(22, "absorbing")

    state = cases.masked_state(cases.tokens(2, 12, seed=300), seed=301)
    padded = cases.padded_state(cases.tokens(2, 12, seed=302), [3, 0], seed=303)
    add_discrete_predictions(outputs, build, state, padded)
    add_training(outputs, "train", build(), cases.batches(), seed=304)
    return outputs


def sedd_sampler(work: Path) -> Outputs:
    """``AnalyticScoreSampler`` (each of ``cases.analytic_samplers``) on
    absorbing diffusion, without and with a prompt."""
    outputs = Outputs()
    model = cases.sedd(23, "absorbing")
    prompt = cases.tokens(2, 3, seed=306)
    samplers: dict[str, Any] = dict(cases.analytic_samplers())
    add_canvas_samples(outputs, model, samplers, prompt, seq_len=12, seed=307)
    return outputs


def sedd_bound(work: Path) -> Outputs:
    """The score-entropy bound of SEDD on absorbing diffusion, without and
    with a context."""
    outputs = Outputs()
    model = cases.sedd(23, "absorbing")
    add_score_entropy_bound(outputs, model, context=True, seed=315)
    return outputs


def _uniform_procedure(
    build: Callable[[], DiffusionLanguageModel], seed: int
) -> Outputs:
    """A model on uniform diffusion: its prediction in three precisions and
    with right padding, and the training loss, metrics and gradients on two
    batches."""
    outputs = Outputs()
    state = cases.uniform_state(cases.tokens(2, 12, seed=seed), seed=seed + 1)
    padded = cases.with_right_padding(
        cases.uniform_state(cases.tokens(2, 12, seed=seed + 2), seed=seed + 3), [3, 0]
    )
    add_discrete_predictions(outputs, build, state, padded)
    add_training(outputs, "train", build(), cases.whole_batches(), seed=seed + 4)
    return outputs


def sedd_uniform(work: Path) -> Outputs:
    """SEDD on uniform diffusion with the DDiT network
    (``_uniform_procedure``)."""
    return _uniform_procedure(lambda: cases.sedd(24, "uniform"), seed=320)


def sedd_uniform_sampler(work: Path) -> Outputs:
    """``AnalyticScoreSampler`` (each of ``cases.analytic_samplers``) on
    uniform diffusion."""
    outputs = Outputs()
    model = cases.sedd(25, "uniform")
    samplers: dict[str, Any] = dict(cases.analytic_samplers())
    add_samples(outputs, model, samplers, seq_len=12, seed=326)
    return outputs


def sedd_uniform_bound(work: Path) -> Outputs:
    """The score-entropy bound of SEDD on uniform diffusion."""
    outputs = Outputs()
    model = cases.sedd(25, "uniform")
    add_score_entropy_bound(outputs, model, context=False, seed=330)
    return outputs


def udlm(work: Path) -> Outputs:
    """UDLM with the DDiT network (``_uniform_procedure``)."""
    return _uniform_procedure(lambda: cases.udlm(26), seed=340)


def udlm_sampler(work: Path) -> Outputs:
    """``InterpolatingAncestralSampler`` with each last step, in the model's
    precision, with UDLM's preset."""
    outputs = Outputs()
    samplers: dict[str, Any] = dict(cases.interpolating_samplers(None))
    add_samples(outputs, cases.udlm(27), samplers, seq_len=12, seed=346)
    return outputs


def udlm_bound(work: Path) -> Outputs:
    """The score-entropy and the discrete-time bounds of UDLM."""
    outputs = Outputs()
    model = cases.udlm(27)
    add_score_entropy_bound(outputs, model, context=False, seed=350)
    add_discrete_time_bound(outputs, model, context=False, seed=353)
    return outputs


def duo(work: Path) -> Outputs:
    """Duo with the DDiT network (``_uniform_procedure``)."""
    return _uniform_procedure(lambda: cases.duo(28), seed=360)


def duo_sampler(work: Path) -> Outputs:
    """``InterpolatingAncestralSampler`` with each last step, in float64,
    with Duo's preset."""
    outputs = Outputs()
    samplers: dict[str, Any] = dict(cases.interpolating_samplers("float64"))
    add_samples(outputs, cases.duo(29), samplers, seq_len=12, seed=366)
    return outputs


def duo_bound(work: Path) -> Outputs:
    """The score-entropy and the discrete-time bounds of Duo."""
    outputs = Outputs()
    model = cases.duo(29)
    add_score_entropy_bound(outputs, model, context=False, seed=370)
    add_discrete_time_bound(outputs, model, context=False, seed=373)
    return outputs


def d3pm_absorbing(work: Path) -> Outputs:
    """D3PM's objective on absorbing diffusion with the Transformer network:
    the prediction without and with left padding, and the training loss,
    metrics and gradients on two batches with context."""
    outputs = Outputs()
    model = cases.d3pm(30, "absorbing").eval()
    state = cases.masked_state(cases.tokens(2, 12, seed=380), seed=381)
    padded = cases.padded_state(cases.tokens(2, 12, seed=382), [3, 0], seed=383)
    with torch.no_grad():
        add_prediction(outputs, "predict", model.predict(state))
        add_prediction(outputs, "padded", model.predict(padded))
    add_training(outputs, "train", model, cases.batches(), seed=384)
    return outputs


def d3pm_absorbing_sampler(work: Path) -> Outputs:
    """``InterpolatingAncestralSampler`` on absorbing diffusion with the two
    last steps that leave no mask, without and with a prompt."""
    outputs = Outputs()
    model = cases.d3pm(31, "absorbing")
    prompt = cases.tokens(2, 3, seed=386)
    every = cases.interpolating_samplers(None)
    samplers: dict[str, Any] = {name: every[name] for name in ("to_zero", "denoise")}
    add_canvas_samples(outputs, model, samplers, prompt, seq_len=12, seed=387)
    return outputs


def d3pm_absorbing_bound(work: Path) -> Outputs:
    """The discrete-time bound on absorbing diffusion, without and with a
    context."""
    outputs = Outputs()
    model = cases.d3pm(31, "absorbing")
    add_discrete_time_bound(outputs, model, context=True, seed=396)
    return outputs


def d3pm_uniform(work: Path) -> Outputs:
    """D3PM's objective on uniform diffusion with the Transformer network: the
    prediction without and with right padding, and the training loss, metrics
    and gradients on two batches."""
    outputs = Outputs()
    model = cases.d3pm(32, "uniform").eval()
    state = cases.uniform_state(cases.tokens(2, 12, seed=400), seed=401)
    other = cases.uniform_state(cases.tokens(2, 12, seed=402), seed=403)
    with torch.no_grad():
        add_prediction(outputs, "predict", model.predict(state))
        padded = cases.with_right_padding(other, [3, 0])
        add_prediction(outputs, "padded", model.predict(padded))
    add_training(outputs, "train", model, cases.whole_batches(), seed=404)
    return outputs


def d3pm_uniform_sampler(work: Path) -> Outputs:
    """``InterpolatingAncestralSampler`` with each last step on uniform
    diffusion."""
    outputs = Outputs()
    samplers: dict[str, Any] = dict(cases.interpolating_samplers(None))
    add_samples(outputs, cases.d3pm(33, "uniform"), samplers, seq_len=12, seed=406)
    return outputs


def d3pm_uniform_bound(work: Path) -> Outputs:
    """The discrete-time bound on uniform diffusion."""
    outputs = Outputs()
    model = cases.d3pm(33, "uniform")
    add_discrete_time_bound(outputs, model, context=False, seed=410)
    return outputs


def _gaussian(prediction: str, model_seed: int, seed: int) -> Outputs:
    """Gaussian diffusion over a learned embedding table: the encoded tokens,
    the predictions without and with right padding, and the training loss,
    metrics and gradients (the table's among them) on two batches."""
    outputs = Outputs()
    model = cases.gaussian(model_seed, prediction).eval()
    states = cases.continuous_states(2, 10, cases.EMBEDDING_WIDTH, seed=seed)
    with torch.no_grad():
        ids = cases.tokens(2, 10, seed=seed + 1)
        outputs.tensors["encoded"] = model.representation.encode(ids)
        for name in ("whole", "padded"):
            add_prediction(outputs, f"predict/{name}", model.predict(states[name]))
    add_training(outputs, "train", model, cases.whole_batches(), seed=seed + 2)
    return outputs


def gaussian_x0(work: Path) -> Outputs:
    """The prediction of the clean state with the Transformer network
    (``_gaussian``)."""
    return _gaussian("x0", model_seed=34, seed=420)


def gaussian_x0_sampler(work: Path) -> Outputs:
    """Each of ``cases.gaussian_samplers`` on the cosine schedule."""
    outputs = Outputs()
    samplers: dict[str, Any] = dict(cases.gaussian_samplers())
    add_samples(outputs, cases.gaussian(35, "x0"), samplers, seq_len=10, seed=425)
    return outputs


def gaussian_velocity(work: Path) -> Outputs:
    """The prediction of the velocity with the DDiT network
    (``_gaussian``)."""
    return _gaussian("velocity", model_seed=36, seed=430)


def gaussian_velocity_sampler(work: Path) -> Outputs:
    """Each of ``cases.gaussian_samplers`` on the straight path."""
    outputs = Outputs()
    model = cases.gaussian(37, "velocity")
    samplers: dict[str, Any] = dict(cases.gaussian_samplers())
    add_samples(outputs, model, samplers, seq_len=10, seed=435)
    return outputs


def embedding_flow(work: Path) -> Outputs:
    """FLUNG's method over a learned embedding: the encoded tokens, the
    predictions without and with a self-conditioning input and right padding,
    and the training loss, metrics and gradients on two batches with the
    preset's objective and with no row and every row self-conditioned."""
    outputs = Outputs()
    model = cases.embedding_flow(38).eval()
    states = cases.continuous_states(2, 10, cases.FLOW_WIDTH, seed=440)
    with torch.no_grad():
        ids = cases.tokens(2, 10, seed=441)
        outputs.tensors["encoded"] = model.representation.encode(ids)
        for name, state in states.items():
            add_prediction(outputs, f"predict/{name}", model.predict(state))
    batches = cases.whole_batches()
    add_training(outputs, "train/preset", model, batches, seed=442)
    for name, probability in (("never", 0.0), ("always", 1.0)):
        other = cases.embedding_flow(38, probability)
        add_training(outputs, f"train/{name}", other, batches, seed=442)
    return outputs


def embedding_flow_sampler(work: Path) -> Outputs:
    """``FLUNGSampler`` (each of ``cases.embedding_flow_samplers``)."""
    outputs = Outputs()
    samplers: dict[str, Any] = dict(cases.embedding_flow_samplers())
    add_samples(outputs, cases.embedding_flow(39), samplers, seq_len=10, seed=446)
    return outputs


def elf(work: Path) -> Outputs:
    """ELF with a tiny random encoder: the encoded tokens without and with
    padding, the predictions of both modes (each of ``cases.elf_states``) and
    the logits of the unembedding, and the training loss, metrics and
    gradients on two batches with each of ``cases.elf_objectives``."""
    outputs = Outputs()
    model = cases.elf(40).eval()
    batches = cases.whole_batches()
    with torch.no_grad():
        ids = cases.tokens(2, 10, seed=450)
        valid = torch.arange(10)[None] < torch.tensor([7, 10])[:, None]
        encode = model.representation.encode
        outputs.tensors["encoded/whole"] = encode(ids)
        outputs.tensors["encoded/padded"] = encode(ids, valid)
        for name, state in cases.elf_states(2, 10, 16, seed=451).items():
            prediction = model.predict(state)
            add_prediction(outputs, f"predict/{name}", prediction)
            logits = model.representation.unembed_logits(prediction.x0)
            outputs.tensors[f"predict/{name}/unembedded"] = logits
    for name, objective in cases.elf_objectives().items():
        trained = cases.elf(40, objective)
        add_training(outputs, f"train/{name}", trained, batches, seed=452)
    return outputs


def elf_sampler(work: Path) -> Outputs:
    """``ELFSampler`` (each of ``cases.elf_samplers``)."""
    outputs = Outputs()
    samplers: dict[str, Any] = dict(cases.elf_samplers())
    add_samples(outputs, cases.elf(41), samplers, seq_len=10, seed=456)
    return outputs


CASES: dict[str, Callable[[Path], Outputs]] = {
    "transformer_mdlm": transformer_mdlm,
    "transformer_mdlm_sampler": transformer_mdlm_sampler,
    "llada": llada,
    "llada_sampler": llada_sampler,
    "collator": collator,
    "muon": muon,
    "lightning": lightning,
    "lightning_muon": lightning_muon,
    "trainer": trainer,
    "evaluation": evaluation,
    "llada_sampler_more": llada_sampler_more,
    "llada_muon": llada_muon,
    "llada_lightning": llada_lightning,
    "llada_lightning_muon": llada_lightning_muon,
    "trainer_accumulation": trainer_accumulation,
    "llada_trainer": llada_trainer,
    "llada_trainer_accumulation": llada_trainer_accumulation,
    "llada_evaluation": llada_evaluation,
    "dream": dream,
    "dream_unshifted": dream_unshifted,
    "dream_sampler": dream_sampler,
    "dream_sampler_step": dream_sampler_step,
    "nemotron": nemotron,
    "nemotron_sampler": nemotron_sampler,
    "diffusion_gemma": diffusion_gemma,
    "diffusion_gemma_sampler": diffusion_gemma_sampler,
    "ddit_mdlm": ddit_mdlm,
    "ddit_mdlm_sampler": ddit_mdlm_sampler,
    "bd3lm": bd3lm,
    "bd3lm_sampler": bd3lm_sampler,
    "bd3lm_bound": bd3lm_bound,
    "llada_block": llada_block,
    "llada_block_sampler": llada_block_sampler,
    "llada_block_bound": llada_block_bound,
    "nemotron_block": nemotron_block,
    "nemotron_block_sampler": nemotron_block_sampler,
    "nemotron_block_bound": nemotron_block_bound,
    "nemotron_block_causal": nemotron_block_causal,
    "flung": flung,
    "flung_sampler": flung_sampler,
    "sigma": sigma,
    "sigma_sampler": sigma_sampler,
    "sedd": sedd,
    "sedd_sampler": sedd_sampler,
    "sedd_bound": sedd_bound,
    "sedd_uniform": sedd_uniform,
    "sedd_uniform_sampler": sedd_uniform_sampler,
    "sedd_uniform_bound": sedd_uniform_bound,
    "udlm": udlm,
    "udlm_sampler": udlm_sampler,
    "udlm_bound": udlm_bound,
    "duo": duo,
    "duo_sampler": duo_sampler,
    "duo_bound": duo_bound,
    "d3pm_absorbing": d3pm_absorbing,
    "d3pm_absorbing_sampler": d3pm_absorbing_sampler,
    "d3pm_absorbing_bound": d3pm_absorbing_bound,
    "d3pm_uniform": d3pm_uniform,
    "d3pm_uniform_sampler": d3pm_uniform_sampler,
    "d3pm_uniform_bound": d3pm_uniform_bound,
    "gaussian_x0": gaussian_x0,
    "gaussian_x0_sampler": gaussian_x0_sampler,
    "gaussian_velocity": gaussian_velocity,
    "gaussian_velocity_sampler": gaussian_velocity_sampler,
    "embedding_flow": embedding_flow,
    "embedding_flow_sampler": embedding_flow_sampler,
    "elf": elf,
    "elf_sampler": elf_sampler,
}
"""The cases, by the name of their function; each takes a directory for its
files."""


def finish(outputs: Outputs) -> Outputs:
    """The tensors as contiguous copies on the CPU, and the values as they
    read back from JSON."""
    outputs.tensors = {
        key: value.detach().to("cpu").contiguous().clone()
        for key, value in outputs.tensors.items()
    }
    outputs.values = json.loads(json.dumps(outputs.values, allow_nan=False))
    return outputs


def run(name: str, work: Path) -> Outputs:
    """Run one case with one intra-op thread."""
    with one_thread():
        outputs = CASES[name](work)
    return finish(outputs)


COMMON_PROCEDURE = ("one_thread", "finish")
"""The functions of this module that every case runs through (:func:`run`)."""
_CONSTANT_TYPES = (bool, int, float, str, type(None))


def _module_label(module: ModuleType) -> str:
    return "cases" if module is cases else "record"


def _top_level_names(module: ModuleType) -> set[str]:
    """The names a module's own top-level statements bind (not imports)."""
    tree = ast.parse(inspect.getsource(module))
    names: set[str] = set()
    for node in tree.body:
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.add(node.name)
        names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def _constant(value: Any) -> str:
    """A constant's text for the hash: numbers, strings, booleans, ``None``
    and tuples, lists and mappings of them (no path or object address)."""
    if isinstance(value, _CONSTANT_TYPES):
        return repr(value)
    if isinstance(value, tuple | list):
        return repr(type(value)([_constant(item) for item in value]))
    if isinstance(value, dict):
        return repr({_constant(k): _constant(v) for k, v in value.items()})
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    raise TypeError(f"the constant {value!r} cannot enter a procedure hash")


def normalised(source: str) -> str:
    """The syntax tree of ``source`` as text (``ast.dump``, without line
    numbers), with the docstrings of the module, functions and classes
    taken out: comments, docstrings and formatting do not change it."""
    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        if not isinstance(
            node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        ):
            continue
        body = node.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def procedure_parts(name: str) -> dict[str, str]:
    """The parts of a case's procedure, by ``<module>.<name>`` (``record`` or
    ``cases``).

    Covered: the case's function, :data:`COMMON_PROCEDURE`, and every
    function and class of this module and of ``cases.py`` that they reach by
    name, found statically (bare names of the same module that are not local
    to the function, and ``cases.<name>`` from this one), each as its
    :func:`normalised` syntax tree (decorators and default values included);
    and the values of the module-level constants they read.

    Not covered: code of other modules, among them the helpers these
    modules import (``tests/support/task_registry.py``), DLMKit and the
    libraries (a change there that moves an output is what the comparison
    itself detects), and the comparison code of ``tests/plain/
    test_baseline.py``; names reached only dynamically (``getattr``, a
    string); and a module-level name that a function shadows with a local
    one is not followed."""
    this = sys.modules[__name__]
    own = {this: _top_level_names(this), cases: _top_level_names(cases)}
    # A case is named after its function (checked here).
    if getattr(this, name, None) is not CASES[name]:
        raise ValueError(f"the case {name!r} is not the function of that name")
    pending = [(this, name)] + [(this, n) for n in COMMON_PROCEDURE]
    parts: dict[str, str] = {}
    while pending:
        module, attribute = pending.pop()
        key = f"{_module_label(module)}.{attribute}"
        if key in parts or attribute not in own[module]:
            continue
        value = getattr(module, attribute)
        if not (inspect.isfunction(value) or inspect.isclass(value)):
            parts[key] = _constant(value)
            continue
        source = inspect.getsource(value)
        parts[key] = normalised(source)
        tree = ast.parse(source)
        local = {arg.arg for arg in ast.walk(tree) if isinstance(arg, ast.arg)}
        local |= {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id not in local:
                pending.append((module, node.id))
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and module is this
                and node.value.id == "cases"
            ):
                pending.append((cases, node.attr))
    return parts


def procedure_sha256(name: str) -> str:
    """The SHA-256 of a case's procedure (:func:`procedure_parts`)."""
    parts = procedure_parts(name)
    digest = hashlib.sha256()
    for key in sorted(parts):
        digest.update(key.encode() + b"\0" + parts[key].encode() + b"\0")
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def library_commit() -> str:
    """The commit of the checkout that the imported ``dlmkit`` comes from,
    which must have no uncommitted changes."""
    source = Path(dlmkit.__file__).resolve().parent

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=source, capture_output=True, text=True, check=True
        ).stdout.strip()

    if git("status", "--porcelain"):
        raise SystemExit("the checkout of the imported dlmkit has uncommitted changes")
    return git("rev-parse", "HEAD")


def recorded_cases(directory: Path, commit: str) -> dict[str, Path]:
    """The cases that the record files of ``commit`` in ``directory`` hold,
    with the file that holds each."""
    found: dict[str, Path] = {}
    for path in sorted(directory.glob(f"{commit[:12]}-*.json")):
        for case in json.loads(path.read_text())["cases"]:
            found[case] = path
    return found


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", type=int, required=True)
    parser.add_argument("--cases", nargs="+", required=True, choices=list(CASES))
    arguments = parser.parse_args(argv)
    commit = library_commit()
    stem = arguments.out / f"{commit[:12]}-{arguments.part}"
    tensors_path = stem.with_suffix(".safetensors")
    record_path = stem.with_suffix(".json")
    if tensors_path.exists() or record_path.exists():
        raise SystemExit(f"the record file {stem.name} exists; use a new part")
    taken = recorded_cases(arguments.out, commit)
    if overlap := sorted(set(arguments.cases) & set(taken)):
        raise SystemExit(f"already recorded: {overlap}")
    tensors: dict[str, Tensor] = {}
    recorded: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as scratch:
        for name in arguments.cases:
            work = Path(scratch) / name
            work.mkdir()
            outputs = run(name, work)
            for key, value in outputs.tensors.items():
                tensors[f"{name}/{key}"] = value
            recorded[name] = {
                "procedure_sha256": procedure_sha256(name),
                "tensors": sorted(outputs.tensors),
                "values": outputs.values,
            }
    with one_thread():
        conditions = environment()
    arguments.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, tensors_path)
    provenance = {
        "commit": commit,
        "record_sha256": file_sha256(HERE / "record.py"),
        "cases_sha256": file_sha256(HERE / "cases.py"),
        "tensors_sha256": file_sha256(tensors_path),
        "date": datetime.datetime.now(datetime.UTC).date().isoformat(),
        "environment": conditions,
    }
    text = json.dumps(
        {"provenance": provenance, "cases": recorded}, indent=1, sort_keys=True
    )
    record_path.write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
