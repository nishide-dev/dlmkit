"""Record the baseline: the outputs of the current classes on the small cases
of ``cases.py``, computed at a pinned commit.

The baseline lets the tests of a later commit compare the current classes
with what the pinned commit computed, bit for bit, so that a change to code
that the old and new paths share cannot move both together unnoticed.

Run it in a checkout of the pinned commit, with that checkout's environment,
giving it this file and ``cases.py`` from the branch (so that the procedure
is the branch's, and the library is the pinned commit's)::

    cd <a checkout of the pinned commit>
    uv sync --locked --all-extras
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        PYTHONPATH=<the branch's checkout> \\
        uv run --locked --all-extras python \\
        <the branch's checkout>/tests/plain/baseline/record.py --out <directory>

It writes ``<commit[:12]>.safetensors`` (the tensors, under
``<case>/<name>``) and ``<commit[:12]>.json`` into the directory: the commit
of the imported ``dlmkit`` (whose checkout must have no uncommitted
changes), the SHA-256 of this file, of ``cases.py`` and of the tensors file,
the date, the environment (:func:`environment`) and, per case, the names of
its tensors and its other values. It computes with one intra-op thread.

``tests/plain/test_baseline.py`` runs the same functions (:data:`CASES`)
on the branch, in the same environment, and compares. This module imports
only public names that existed at the pinned commit; the optional libraries
(Lightning, accelerate) are imported by the cases that use them.
"""

import argparse
import contextlib
import datetime
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import tempfile
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors.torch import save_file
from torch import Tensor, nn
from transformers import DynamicCache

import dlmkit
from dlmkit.evaluation import (
    EvaluationResult,
    GenerationTask,
    evaluate,
    sweep_samplers,
)
from dlmkit.models import DiffusionLanguageModel
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.training import Muon, muon_param_groups
from tests.plain.baseline import cases

HERE = Path(__file__).resolve().parent
LIBRARIES = (
    "torch",
    "transformers",
    "lightning",
    "accelerate",
    "peft",
    "safetensors",
    "datasets",
)
"""The libraries whose versions are part of the environment."""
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


def environment() -> dict[str, Any]:
    """The conditions on which bitwise agreement depends: the library
    versions, the thread count, the CPU's vector capability and torch's
    numerical settings."""
    versions: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": platform.python_version(),
        **versions,
        "num_threads": torch.get_num_threads(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "default_dtype": str(torch.get_default_dtype()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "sdp_flash": torch.backends.cuda.flash_sdp_enabled(),
        "sdp_mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "sdp_math": torch.backends.cuda.math_sdp_enabled(),
        "sdp_cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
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


def llada_sampler(work: Path) -> Outputs:
    """``LLaDASampler`` on a prompt, by the routine's argmax and at a
    temperature with random remasking."""
    outputs = Outputs()
    model = cases.llada(seed=1)
    prompt = cases.tokens(2, 2, seed=33)
    for index, (name, sampler) in enumerate(cases.llada_samplers().items()):
        generator = seeded(34 + index)
        sample = sampler.sample(
            model, prompt_ids=prompt, seq_len=10, generator=generator
        )
        add_sample(outputs, name, sample, generator)
    return outputs


def collator(work: Path) -> Outputs:
    """The collator's batch of every example, and the two training batches."""
    outputs = Outputs()
    outputs.add("all", cases.collator()(cases.examples()))
    for index, batch in enumerate(cases.batches()):
        outputs.add(f"batch/{index}", batch)
    return outputs


def muon_model(seed: int) -> DiffusionLanguageModel:
    """The Transformer MDLM with its embedding table frozen: Muon's groups
    take only ``nn.Linear`` weights as matrices."""
    model = cases.transformer_mdlm(seed=seed, dropout=0.1)
    model.network.get_input_embeddings().weight.requires_grad_(False)
    return model


def muon(work: Path) -> Outputs:
    """``muon_param_groups`` (by parameter name) and three steps of ``Muon``
    on the training batches: the loss of each step and the final weights."""
    outputs = Outputs()
    model = muon_model(seed=2)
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


def _lightning(work: Path, optimizer: Literal["adamw", "muon"]) -> Outputs:
    import lightning as L

    from dlmkit.training import DiffusionLanguageModule, EMACallback, EvaluationCallback

    outputs = Outputs()
    model = (
        muon_model(seed=3)
        if optimizer == "muon"
        else cases.transformer_mdlm(seed=3, dropout=0.1)
    )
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
        callbacks=[ema, evaluation],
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
    with ema.ema_weights(module):
        add_weights(outputs, "ema", state_dict(model))
    outputs.values["global_step"] = trainer.global_step
    outputs.values["evaluation_step"] = evaluation.latest_step
    outputs.values["evaluation"] = evaluation_values(evaluation.latest)
    return outputs


def lightning(work: Path) -> Outputs:
    """``DiffusionLanguageModule`` with AdamW, one process, three steps, with
    ``EMACallback`` and ``EvaluationCallback``: the loss of each step, the
    final and averaged weights, and the evaluation records."""
    return _lightning(work, "adamw")


def lightning_muon(work: Path) -> Outputs:
    """The same with ``optimizer="muon"`` (the embedding table frozen)."""
    return _lightning(work, "muon")


def trainer(work: Path) -> Outputs:
    """transformers' ``Trainer``, one process, three steps, with the
    collator, ``StepSeedCallback``, ``EMATrainerCallback`` and
    ``EvaluationTrainerCallback``: the loss of each step, the final and
    averaged weights, and the evaluation records."""
    from transformers import Trainer, TrainingArguments

    from dlmkit.training import (
        EMATrainerCallback,
        EvaluationTrainerCallback,
        StepSeedCallback,
    )

    outputs = Outputs()
    model = cases.transformer_mdlm(seed=4, dropout=0.1)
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
        callbacks=[StepSeedCallback(), ema, evaluation],
    )
    run.train()
    outputs.tensors["losses"] = losses.remove()
    add_weights(outputs, "weights", state_dict(model))
    assert ema.average is not None
    add_weights(outputs, "ema", ema.average)
    outputs.values["global_step"] = run.state.global_step
    outputs.values["evaluation_step"] = evaluation.latest_step
    outputs.values["evaluation"] = evaluation_values(evaluation.latest)
    return outputs


class _Examples(torch.utils.data.Dataset):
    """A map-style dataset of ready-made examples."""

    def __init__(self, examples: list[dict[str, list[int]]]) -> None:
        self.examples = examples

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]

    def __len__(self) -> int:
        return len(self.examples)


def evaluation(work: Path) -> Outputs:
    """``evaluate`` on every task of ``cases.evaluation_tasks`` (generation
    tasks with the ancestral sampler, tokens kept, weights hashed), and
    ``sweep_samplers`` over two step counts of unconditional generation."""
    outputs = Outputs()
    model = cases.transformer_mdlm(seed=5)
    results = {}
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
}
"""The cases, by name; each takes a directory for its files."""


def run(name: str, work: Path) -> Outputs:
    """Run one case with one intra-op thread; the tensors are made
    contiguous copies on the CPU."""
    with one_thread():
        outputs = CASES[name](work)
    outputs.tensors = {
        key: value.detach().to("cpu").contiguous().clone()
        for key, value in outputs.tensors.items()
    }
    outputs.values = json.loads(json.dumps(outputs.values, allow_nan=False))
    return outputs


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


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    commit = library_commit()
    tensors: dict[str, Tensor] = {}
    recorded: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as scratch:
        for name in CASES:
            work = Path(scratch) / name
            work.mkdir()
            outputs = run(name, work)
            for key, value in outputs.tensors.items():
                tensors[f"{name}/{key}"] = value
            recorded[name] = {
                "tensors": sorted(outputs.tensors),
                "values": outputs.values,
            }
    with one_thread():
        conditions = environment()
    arguments.out.mkdir(parents=True, exist_ok=True)
    stem = arguments.out / commit[:12]
    tensors_path = stem.with_suffix(".safetensors")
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
    stem.with_suffix(".json").write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
