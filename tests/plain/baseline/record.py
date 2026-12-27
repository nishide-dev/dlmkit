"""Record the baseline: the outputs of the current classes on the small cases
of ``cases.py``, computed at a pinned commit.

The procedures of the cases and what they give the models are in
``procedures.py`` and ``inputs.py``, which do not need the composed model; this
module adds the composed models of ``cases.py`` and their training runs, and
takes the names of the other files as its own. Below, "this file" includes
``procedures.py``, and ``cases.py`` includes ``inputs.py``, except in the
whole-file hashes of a record's provenance.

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

To add a case, write its function in ``procedures.py`` (builders in
``cases.py``), list it in :data:`CASES`, record it alone into a new record file
with the next part number, and list the part (its name, the SHA-256 of its two
files and its cases) in the manifest ``baseline.json`` (``manifest.py``
describes it); the earlier record files stay as they are. To re-record a case
whose procedure must change, give the new procedure a new case name, record it
into a new part, remove the old name from :data:`CASES` and add a retirement to
the manifest with the reason and the new name as the replacement (its entry
stays in its record file). A record file that is not yet merged may be recorded
again as a whole.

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
import datetime
import hashlib
import inspect
import json
import sys
import tempfile
import textwrap
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

from safetensors.torch import save_file
from torch import Tensor

from dlmkit.models import DiffusionLanguageModel
from tests.plain.baseline import cases, inputs, procedures
from tests.plain.baseline.procedures import (  # noqa: F401
    DTYPES,
    HERE,
    LIBRARIES,
    MIXED_PRECISION_VARIABLE,
    TRAINING_STEPS,
    UNRECORDED,
    Outputs,
    TrainingLosses,
    _block,
    _block_bound,
    _block_samples,
    _build_settings,
    _dream_samples,
    _Examples,
    _gaussian,
    _llada_samples,
    _Loader,
    _muon,
    _uniform_procedure,
    add_block_predictions,
    add_bound,
    add_cache,
    add_call_predictions,
    add_canvas_samples,
    add_discrete_predictions,
    add_discrete_time_bound,
    add_loss_and_gradients,
    add_prediction,
    add_sample,
    add_samples,
    add_score_entropy_bound,
    add_training,
    add_weights,
    bd3lm,
    bd3lm_bound,
    bd3lm_sampler,
    collator,
    d3pm_absorbing,
    d3pm_absorbing_bound,
    d3pm_absorbing_sampler,
    d3pm_uniform,
    d3pm_uniform_bound,
    d3pm_uniform_sampler,
    ddit_mdlm,
    ddit_mdlm_sampler,
    diffusion_gemma,
    diffusion_gemma_sampler,
    dream,
    dream_sampler,
    dream_sampler_step,
    dream_unshifted,
    duo,
    duo_bound,
    duo_sampler,
    elf,
    elf_sampler,
    embedding_flow,
    embedding_flow_sampler,
    environment,
    evaluation,
    evaluation_values,
    finish,
    flung,
    flung_sampler,
    frozen_embedding,
    gaussian_velocity,
    gaussian_velocity_sampler,
    gaussian_x0,
    gaussian_x0_sampler,
    generator_state,
    library_commit,
    llada,
    llada_block,
    llada_block_bound,
    llada_block_sampler,
    llada_evaluation,
    llada_muon,
    llada_sampler,
    llada_sampler_more,
    muon,
    nemotron,
    nemotron_block,
    nemotron_block_bound,
    nemotron_block_causal,
    nemotron_block_sampler,
    nemotron_sampler,
    one_thread,
    sedd,
    sedd_bound,
    sedd_sampler,
    sedd_uniform,
    sedd_uniform_bound,
    sedd_uniform_sampler,
    seeded,
    sigma,
    sigma_sampler,
    state_dict,
    transformer_mdlm,
    transformer_mdlm_sampler,
    udlm,
    udlm_bound,
    udlm_sampler,
)

procedures.cases = cases  # The procedures build the composed models.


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
    evaluation = EvaluationCallback(  # noqa: F811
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
    evaluation = EvaluationTrainerCallback(  # noqa: F811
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


CASES: dict[str, Callable[[Path], Outputs]] = procedures.CASES | {
    "lightning": lightning,
    "lightning_muon": lightning_muon,
    "trainer": trainer,
    "llada_lightning": llada_lightning,
    "llada_lightning_muon": llada_lightning_muon,
    "trainer_accumulation": trainer_accumulation,
    "llada_trainer": llada_trainer,
    "llada_trainer_accumulation": llada_trainer_accumulation,
}
"""The cases, by the name of their function; each takes a directory for its
files."""


def run(name: str, work: Path) -> Outputs:
    """Run one case with one intra-op thread."""
    with one_thread():
        outputs = CASES[name](work)
    return finish(outputs)


COMMON_PROCEDURE = ("one_thread", "finish")
"""The functions of this module that every case runs through (:func:`run`)."""
_CONSTANT_TYPES = (bool, int, float, str, type(None))


def _top_level(*modules: ModuleType) -> dict[str, str | None]:
    """The names the modules' own top-level statements bind (not imports): a
    function or class with its source, anything else with ``None``. The source
    is read by position, since a class may name another module as its own."""
    found: dict[str, str | None] = {}
    for module in modules:
        text = inspect.getsource(module)
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                lines = text.splitlines()[first - 1 : node.end_lineno]
                found[node.name] = "\n".join(lines)
            elif isinstance(node, ast.Assign | ast.AnnAssign):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                found |= {t.id: None for t in targets if isinstance(t, ast.Name)}
    return found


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
    function and class of this module and of ``cases.py`` (``procedures.py``
    and ``inputs.py`` included, under the same two labels) that they reach by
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
    # A part keeps the label of the module it was in when it was recorded.
    modules = {"record": sys.modules[__name__], "cases": cases}
    own = {
        "record": _top_level(procedures, modules["record"]),
        "cases": _top_level(inputs, cases),
    }
    del own["record"]["cases"]  # The namespace, which was an imported module.
    # A case is named after its function (checked here).
    if getattr(modules["record"], name, None) is not CASES[name]:
        raise ValueError(f"the case {name!r} is not the function of that name")
    pending = [("record", name)] + [("record", n) for n in COMMON_PROCEDURE]
    parts: dict[str, str] = {}
    while pending:
        label, attribute = pending.pop()
        key = f"{label}.{attribute}"
        if key in parts or attribute not in own[label]:
            continue
        source = own[label][attribute]
        if source is None:
            parts[key] = _constant(getattr(modules[label], attribute))
            continue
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
                pending.append((label, node.id))
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and label == "record"
                and node.value.id == "cases"
            ):
                pending.append(("cases", node.attr))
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
