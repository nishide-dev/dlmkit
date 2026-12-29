"""The real-checkpoint entrance of the publisher-named Dream and
Nemotron-Labs-Diffusion (``published_gate_families.py``) and its check of the
files (``published_files.py``), proven on the CPU with tiny checkpoints.

Each tiny checkpoint has the published layout (names, configuration,
tokenizer files) with random weights. Its references are recorded here, in
the registered references' format, with the publisher-named models
themselves; the routine's
runs of the generation set come from the reference of the routine in
``tests/support/nemotron_reference.py`` over a small set of runs put in the
place of the registered one, with the names of its fields and its settings.

What this establishes: every checkpoint with published files listed and every registered
comparison is planned; the registered references and the published files are
the ones the entrance expects; it passes when the model reproduces
the references, and does not when a file, a revision, a reference, a
setting of the environment or one of the model's computations is
wrong, or when a computation raises or its process dies (not run).
The tiny references and files are not the registered ones, so a run that
reproduces them is never an unqualified ``pass``: its verdict is
``pass_not_authoritative``.
What it does not: anything about the real checkpoints' numbers.
"""

import dataclasses
import hashlib
import importlib.machinery
import importlib.util
import json
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen2 import Qwen2Tokenizer

from dlmkit.methods import nemotron_diffusion_method
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronLabsDiffusionModel,
)
from tests.models.ports import published_gate, weights_identity
from tests.models.ports import published_gate_families as gate
from tests.models.ports import test_nemotron_diffusion as nemotron_ports
from tests.models.ports import test_ports as dream_ports
from tests.models.ports.generate_references import environment, summarise
from tests.models.ports.published_files import (
    CHAT_TEMPLATES,
    LISTING,
    check_published_files,
    listing_entry,
    published_files,
    read_by_the_loaders,
)
from tests.support import nemotron_reference as routine
from tests.support.published_layouts import write_published

cases = gate.cases
DREAM = "dream-v0-instruct-7b"
NEMOTRON = "nemotron-labs-diffusion-8b-instruct"
TEMPLATE = (
    "{% for message in messages %}<|user|>{{ message['content'] }}<|eot|>"
    "{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
)
WORD_TEMPLATE = TEMPLATE.replace("|>{{", "|> {{").replace("}}<|", "}} <|")
MESSAGES = [
    [{"role": "user", "content": "w1 w2 w3"}],
    [{"role": "user", "content": "w4 w5 w6 w7 w8 w9"}],
]
PASSED = "pass_not_authoritative"
SECRET = "/home/someone/private/path"


# --- the tiny checkpoints -----------------------------------------------------------


def _dream_tokenizer(directory: Path) -> None:
    """The published files' form: ``vocab.json`` and ``merges.txt``, with a
    configuration that names a class of the publisher's code."""
    characters = "abcdefghijklmnopqrstuvwxyz0123456789?.\u0120\u010a"
    vocab = {character: index for index, character in enumerate(characters)}
    special = {
        "<|endoftext|>": 58,
        "<|user|>": 60,
        "<|assistant|>": 61,
        "<|eot|>": 62,
        "<|mask|>": dream_ports.MASK,
    }
    vocab.update(special)
    taken = set(vocab.values())
    unused = [i for i in range(dream_ports.VOCAB) if i not in taken]
    vocab.update({f"unused{i}": i for i in unused})
    (directory / "vocab.json").write_text(json.dumps(vocab))
    (directory / "merges.txt").write_text("#version: 0.2\n")
    (directory / "added_tokens.json").write_text(json.dumps(special))
    config = {
        "added_tokens_decoder": {
            str(index): {"content": token, "special": True, "normalized": False}
            for token, index in special.items()
        },
        "auto_map": {"AutoTokenizer": ["tokenization_dream.DreamTokenizer", None]},
        "chat_template": TEMPLATE,
        "eos_token": "<|endoftext|>",
        "mask_token": "<|mask|>",
        "pad_token": "<|endoftext|>",
        "tokenizer_class": "DreamTokenizer",
        "unk_token": None,
    }
    (directory / "tokenizer_config.json").write_text(json.dumps(config))


def _nemotron_tokenizer(directory: Path) -> None:
    special = ["[UNK]", "<|user|>", "<|assistant|>", "<|eot|>"]
    words = [f"w{i}" for i in range(nemotron_ports.VOCAB - len(special) - 1)]
    vocab = {token: i for i, token in enumerate([*special, *words])}
    displaced = next(t for t, i in vocab.items() if i == nemotron_ports.MASK)
    vocab[displaced] = nemotron_ports.VOCAB - 1
    vocab["<SPECIAL_100>"] = nemotron_ports.MASK
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", chat_template=WORD_TEMPLATE
    )
    tokenizer.save_pretrained(directory)
    path = directory / "tokenizer_config.json"
    config = json.loads(path.read_text())
    config["tokenizer_class"] = "PreTrainedTokenizerFast"
    path.write_text(json.dumps(config))


def _listed(name: str, directory: Path) -> dict[str, Any]:
    """The listing of ``directory``'s files, as the Hub would give it."""
    files = {}
    for path in sorted(directory.iterdir()):
        lfs = path.suffix == ".safetensors"
        algorithm = "sha256" if lfs else "git-blob-sha1"
        files[path.name] = {
            "algorithm": algorithm,
            "digest": weights_identity._digests(path, algorithm)[0],
            "size": path.stat().st_size,
        }
    known = published_gate.KNOWN[name]
    return {
        "repository": known["repository"],
        "revision": known["revision"],
        "files": files,
    }


def _environment() -> dict[str, Any]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return environment("cpu")
    finally:
        torch.set_num_threads(threads)


def _chat(tokenizer: Any) -> dict[str, Any]:
    return {
        "messages": MESSAGES,
        "input_ids": [gate._chat_ids(tokenizer, messages) for messages in MESSAGES],
    }


def _header(name: str, mode: gate.Mode = gate.CPU) -> dict[str, Any]:
    known = published_gate.KNOWN[name]
    return {
        "model": name,
        "repository": known["repository"],
        "revision": known["revision"],
        "dtype": mode.dtype_name,
        "environment": _environment(),
    }


def _write(root: Path, name: str, suffix: str, value: Any) -> None:
    (root / "references").mkdir(exist_ok=True)
    (root / "references" / f"{name}.{suffix}.json").write_text(json.dumps(value))


def _dream_reference(weights: Path, mode: gate.Mode = gate.CPU) -> dict[str, Any]:
    network: Any = DreamModel.from_pretrained(weights, dtype=mode.dtype).eval()
    network.config.shift_logits = False
    generator = torch.Generator().manual_seed(5)
    inputs, logits = {}, {}
    for case in published_gate.cases_of(mode.name):
        batch = 2 if case.endswith("pad") else 1
        ids = torch.randint(0, dream_ports.MASK, (batch, 16), generator=generator)
        mask = None
        if case != "s16":
            ids[:, 3::4] = dream_ports.MASK
        if case.endswith("pad"):
            mask = torch.ones(2, 16, dtype=torch.long)
            mask[1, :5] = 0
        with torch.no_grad():
            out = network(input_ids=ids, attention_mask=mask).logits
        logits[case] = summarise(out, mask)
        inputs[case] = {
            "input_ids": ids.tolist(),
            "attention_mask": None if mask is None else mask.tolist(),
        }
    chat = _chat(Qwen2Tokenizer.from_pretrained(weights))
    return {**_header(DREAM, mode), "chat": chat, "inputs": inputs, "logits": logits}


def _nemotron_reference(weights: Path) -> dict[str, Any]:
    network: Any = NemotronLabsDiffusionModel.from_pretrained(
        weights, dtype=torch.float32
    ).eval()
    generator = torch.Generator().manual_seed(5)
    inputs, logits = {}, {}
    for case, attention in gate.NETWORK_INPUTS.items():
        ids = torch.randint(0, nemotron_ports.MASK, (1, 16), generator=generator)
        prefix = 0
        with torch.no_grad():
            if attention == "block":
                prefix = 10
                out = gate._cached_block(network, ids, prefix)
            else:
                mask = torch.ones(1, 1, 16, 16, dtype=torch.bool).tril()
                out = network(
                    input_ids=ids,
                    attention_mask=mask if attention == "causal" else None,
                ).logits
        logits[case] = summarise(out, None)
        inputs[case] = {
            "attention": attention,
            "input_ids": ids.tolist(),
            "prefix": prefix,
        }
    chat = _chat(PreTrainedTokenizerFast.from_pretrained(weights))
    return {**_header(NEMOTRON), "chat": chat, "inputs": inputs, "logits": logits}


RUNS = (
    cases.Run("spider", "seed2", 8),
    cases.Run("gold", "eval", 16),
    cases.Run("spider", "seed1_t05", 4),
)
QUESTIONS = {"spider": "w1 w2 w3 w4", "gold": "w11 w12 w13"}


def _use_small_set(
    monkeypatch: pytest.MonkeyPatch,
    weights: Path,
    mode: gate.Mode = gate.CPU,
    runs: tuple[cases.Run, ...] = RUNS,
) -> None:
    """Put ``runs`` in the place of the registered set's runs, their
    prompts, the weights' SHA-256 and this environment's versions."""
    tokenizer = PreTrainedTokenizerFast.from_pretrained(weights)
    prompts = {
        name: cases.Prompt(
            question,
            tuple(gate._chat_ids(tokenizer, [{"role": "user", "content": question}])),
        )
        for name, question in QUESTIONS.items()
    }
    monkeypatch.setattr(cases, "PROMPTS", prompts)
    monkeypatch.setattr(cases, "DEVELOPMENT_PROMPTS", {})
    monkeypatch.setitem(
        cases.SETS, mode.set, dataclasses.replace(cases.SETS[mode.set], runs=runs)
    )
    digest = weights_identity._digests(weights / "model.safetensors", "sha256")[1]
    monkeypatch.setattr(cases, "WEIGHTS_SHA256", {"model.safetensors": digest})
    versions = {
        "python": ".".join(gate.guard.python_version().split(".")[:2]),
        "torch": published_gate._version("torch"),
        "transformers": published_gate._version("transformers"),
    }
    monkeypatch.setattr(cases, "DLMKIT_ENVIRONMENT", versions)


def _generation_references(
    weights: Path, mode: gate.Mode = gate.CPU
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The routine's record of the small set, and the comparison of the
    model with it."""
    network: Any = NemotronLabsDiffusionModel.from_pretrained(weights, dtype=mode.dtype)
    method = nemotron_diffusion_method(mask_token_id=network.config.mask_token_id)
    model = method.bind(network).eval()
    recorded_runs, compared_runs = [], []
    for run in gate.runs_of_the_set(mode):
        setting = cases.setting_of(run)
        ids = cases.PROMPTS[run.prompt].input_ids
        found = routine.reference(
            network,
            torch.tensor([ids]),
            run.max_new_tokens,
            setting.block_length,
            threshold=setting.threshold,
            temperature=setting.temperature,
            eos_token_id=cases.EOS_TOKEN_ID,
            generator=torch.Generator().manual_seed(setting.seed or 0),
        )
        calls: list[dict[str, Any]] = []
        for kind, tokens in zip(found.calls, found.inputs, strict=True):
            start = 0 if kind == "prompt" else tokens.shape[1] - setting.block_length
            calls.append(
                {
                    "kind": kind,
                    "cache_length": start,
                    "input_ids": tokens[0, start:].tolist(),
                }
            )
        recorded: dict[str, Any] = {
            "name": run.name,
            "prompt": run.prompt,
            "setting": run.setting,
            "setting_values": dataclasses.asdict(setting),
            "max_new_tokens": run.max_new_tokens,
            "input_ids": list(ids),
            "output_ids": found.tokens[0].tolist(),
            "nfe": found.nfe,
            "calls": calls,
        }
        tensors = gate.compare.teacher_forced(
            model,
            gate.compare.publisher_calls(recorded),
            len(ids),
            run.max_new_tokens,
            setting.block_length,
            True,
        )
        for call, logits in zip(calls, tensors, strict=True):
            call["logits"] = {
                "shape": list(logits.shape),
                "dtype": mode.dtype_name,
                "sha256": gate.compare.sha256(logits),
            }
        recorded_runs.append(recorded)
        compared = gate.compare.compare_run(
            model,
            run.name,
            setting,
            run.max_new_tokens,
            recorded,
            tensors,
            gate.FORMS,
            True,
        )
        assert compared["forms"]["cached"]["strict"]["passed"]
        compared_runs.append(
            {
                **compared,
                "publisher_run_sha256": gate.guard.digest_of(recorded),
                "publisher_run_evidence_sha256": gate.guard.digest_of(
                    gate.compare.routine_evidence(recorded)
                ),
            }
        )
    header: dict[str, Any] = {
        **_header(NEMOTRON, mode),
        "set": mode.set,
        "set_digest": gate.guard.set_digest(mode.set),
        "weights_sha256": cases.WEIGHTS_SHA256,
    }
    # The publisher's environment had a build of torch with a tag.
    published = dict(header["environment"])
    published["torch"] = published["torch"].split("+")[0] + "+cpu"
    record = {
        **header,
        "environment": published,
        "dlmkit_commit": cases.pinned_commit(mode.set),
        "eos_token_id": cases.EOS_TOKEN_ID,
        "runs": recorded_runs,
    }
    comparison = {
        **header,
        "publisher_record_sha256": gate.guard.digest_of(record),
        "runs": compared_runs,
    }
    return record, comparison


@pytest.fixture(scope="module")
def dream_files(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory with the tiny Dream checkpoint (``weights``) and its
    ``references``."""
    root = tmp_path_factory.mktemp("dream")
    write_published(root / "weights", "dream")
    _dream_tokenizer(root / "weights")
    _write(root, DREAM, "cpu", _dream_reference(root / "weights"))
    return root


@pytest.fixture(scope="module")
def nemotron_files(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("nemotron")
    weights = root / "weights"
    write_published(weights, "nemotron", torch_dtype="float32", eos_token_id=11)
    _nemotron_tokenizer(weights)
    with pytest.MonkeyPatch.context() as patch, torch.random.fork_rng(devices=[]):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            _use_small_set(patch, weights)
            _write(root, NEMOTRON, "cpu", _nemotron_reference(weights))
            record, comparison = _generation_references(weights)
        finally:
            torch.set_num_threads(threads)
        _write(root, NEMOTRON, f"generation.{gate.SET}", record)
        _write(root, NEMOTRON, f"generation-comparison.{gate.SET}", comparison)
    yield root


@pytest.fixture
def dream(dream_files: Path) -> Path:
    return dream_files


@pytest.fixture
def nemotron(nemotron_files: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _use_small_set(monkeypatch, nemotron_files / "weights")
    return nemotron_files


def _copy(root: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(root, tmp_path / "copy"))


def _run(name: str, root: Path, **options: Any) -> dict[str, Any]:
    weights = options.pop("weights", root / "weights")
    arguments: dict[str, Any] = {
        "revision": published_gate.KNOWN[name]["revision"],
        "references": root / "references",
        "listed": _listed(name, root / "weights"),
        **options,
    }
    return gate.run_gate(name, weights, **arguments)


def _verdicts(result: dict[str, Any], **match: Any) -> set[str]:
    found = {
        item["verdict"]
        for item in result["comparisons"]
        if all(item[key] == value for key, value in match.items())
    }
    assert found, match
    return found


def _not_passed(result: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (*published_gate._key(item), item["verdict"])
        for item in result["comparisons"]
        if item["verdict"] != "pass"
    ]


# --- what is planned ----------------------------------------------------------------


def test_every_checkpoint_with_a_listing_has_an_entrance() -> None:
    assert set(gate.CHECKPOINTS) == set(published_files())


def test_the_planned_comparisons_are_complete() -> None:
    """The registered runs, inputs and forms are read from the modules that
    register them."""
    planned = gate.planned_comparisons(gate.DREAM)
    for kind in ("logits", "shift"):
        assert [k[2] for k in planned if k[1] == kind] == ["s16", "m16", "pad"]
    assert ("publisher_named", "tokenizer", "chat", None) in planned
    assert ("publisher_named", "loading", "checkpoint", None) in planned
    assert len(planned) == len(set(planned)) == 3 + 3 + 1 + 1
    planned = gate.planned_comparisons(gate.NEMOTRON)
    runs = [run.name for run in cases.SETS["cpu-2"].runs]
    assert len(runs) == 16
    assert {k[0] for k in planned} == {"publisher_named"}
    assert [k[2] for k in planned if k[1] == "logits"] == ["s16", "m16", "causal_s16"]
    assert ("publisher_named", "loading", "checkpoint", None) in planned
    assert ("publisher_named", "block_cached", "block_short", None) in planned
    assert ("publisher_named", "block_one_pass", "block_short", None) in planned
    assert [k[2] for k in planned if k[1] == "tokenizer"] == ["chat", "prompts"]
    assert [k[2:] for k in planned if k[1] == "generation"] == [
        (run, form) for run in runs for form in ("cached", "uncached")
    ]
    for kind in ("strict", "teacher_forced", "generate"):
        assert [k[2] for k in planned if k[1] == kind] == runs
    assert len(planned) == len(set(planned)) == 3 + 2 + 2 + 5 * 16 + 1
    assert {k[1] for k in planned} <= set(gate.CRITERIA)


def test_the_registered_references_and_published_files_are_the_expected_ones() -> None:
    """The repository's own files: what the entrance checks before it loads
    anything holds for them."""
    for name, family in gate.CHECKPOINTS.items():
        references = {}
        for kind, suffix in family.references.items():
            path = published_gate.REFERENCES / f"{name}.{suffix}.json"
            reference, problems, _ = published_gate.read_reference(kind, path)
            assert not problems and reference is not None
            references[kind] = reference
        assert gate.validate(family, references) == []
        listed, known = published_files()[name], published_gate.KNOWN[name]
        assert (listed["repository"], listed["revision"]) == (
            known["repository"],
            known["revision"],
        )
        weights = [f for f in listed["files"] if f.endswith(".safetensors")]
        assert len(weights) == (4 if family is gate.DREAM else 1)
        assert all(listed["files"][f]["algorithm"] == "sha256" for f in weights)
    model = published_files()[NEMOTRON]["files"]["model.safetensors"]
    assert {"model.safetensors": model["digest"]} == cases.WEIGHTS_SHA256


# --- the entrance on the tiny checkpoints -------------------------------------------


def test_it_passes_when_the_publisher_named_dream_reproduces_the_references(
    dream: Path,
) -> None:
    result = _run(DREAM, dream)
    assert _not_passed(result) == []
    assert [published_gate._key(item) for item in result["comparisons"]] == (
        gate.planned_comparisons(gate.DREAM)
    )
    assert result["verdict"] == PASSED
    assert result["files"]["rule"] == "published_files"
    assert set(result["files"]["files"]) == {
        path.name for path in (dream / "weights").iterdir()
    }
    # AutoTokenizer does not read files that name the publisher's code.
    assert result["observations"]["auto_tokenizer"] == {
        "named_class": "Qwen2Tokenizer",
        "auto_reads": False,
        "error": "ValueError",
    }


def test_it_passes_when_the_publisher_named_nemotron_reproduces_the_references(
    nemotron: Path,
) -> None:
    result = _run(NEMOTRON, nemotron)
    assert _not_passed(result) == []
    assert [published_gate._key(item) for item in result["comparisons"]] == (
        gate.planned_comparisons(gate.NEMOTRON)
    )
    assert result["generation_set"]["verdict"] == {"publisher_named": PASSED}
    observed = result["observations"]["auto_tokenizer"]
    assert observed["auto_reads"] and observed["backend_equal"]


def test_workers_give_the_comparisons_of_one_process(nemotron: Path) -> None:
    alone, shared = _run(NEMOTRON, nemotron), _run(NEMOTRON, nemotron, workers=2)
    assert shared["comparisons"] == alone["comparisons"]


def test_a_snapshot_of_a_hub_cache_is_checked_as_one(
    dream: Path, tmp_path: Path
) -> None:
    known = published_gate.KNOWN[DREAM]
    folder = tmp_path / weights_identity.cache_folder(known["repository"])
    snapshot = folder / "snapshots" / known["revision"]
    snapshot.mkdir(parents=True)
    (folder / "blobs").mkdir()
    listed = _listed(DREAM, dream / "weights")
    for name, entry in listed["files"].items():
        blob = folder / "blobs" / entry["digest"]
        shutil.copyfile(dream / "weights" / name, blob)
        (snapshot / name).symlink_to(Path("..") / ".." / "blobs" / entry["digest"])
    integrity, rule = gate.check_files(snapshot, listed)
    assert integrity.intact, integrity.reason
    assert rule == "cache_snapshot_and_published_files"
    # A consistent cache whose files are not the published ones.
    listed["files"]["config.json"]["digest"] = "0" * 40
    integrity, _ = gate.check_files(snapshot, listed)
    assert not integrity.intact
    assert integrity.reason == "config.json is not the listed file of the revision"


# --- the files ----------------------------------------------------------------------


@pytest.mark.parametrize("change", ["weights", "tokenizer", "absent", "extra"])
def test_a_directory_unlike_the_published_files_loads_nothing(
    dream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    listed = _listed(DREAM, dream / "weights")
    root = _copy(dream, tmp_path)
    weights = root / "weights"
    if change == "weights":
        data = bytearray((weights / "model.safetensors").read_bytes())
        data[-1] ^= 1
        (weights / "model.safetensors").write_bytes(bytes(data))
    elif change == "tokenizer":
        (weights / "merges.txt").write_text("#version: 0.2\na b\n")
    elif change == "absent":
        (weights / "added_tokens.json").unlink()
    else:
        (weights / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(gate, "_run", _raising(AssertionError("loaded")))
    result = _run(DREAM, root, listed=listed)
    assert result["skipped"]["reason"] == "cache_integrity"
    assert _verdicts(result) == {"not_run"}
    assert str(tmp_path) not in json.dumps(result)


@pytest.mark.parametrize(
    "name",
    [
        "adapter_config.json",
        "additional_chat_templates/other.jinja",
        "chat_template.jinja",
        "consolidated.safetensors",
        "old-tokenizer.model.v3",
        "pytorch_model.bin",
        "tekken.json",
        "tiktoken.model",
    ],
)
def test_an_unlisted_file_the_loaders_look_for_is_refused(
    dream: Path, tmp_path: Path, name: str
) -> None:
    listed = _listed(DREAM, dream / "weights")
    weights = _copy(dream, tmp_path) / "weights"
    assert check_published_files(weights, listed["files"]).intact
    (weights / name).parent.mkdir(exist_ok=True)
    (weights / name).write_text("{}")
    integrity = check_published_files(weights, listed["files"])
    assert not integrity.intact
    assert integrity.reason == "1 files the loaders would read are not listed"


@pytest.mark.parametrize("name", [DREAM, NEMOTRON])
def test_the_instrumented_calls_request_no_name_outside_the_checked_names(
    dream: Path, nemotron: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The names under the checkpoint's directory that a whole run on a tiny
    checkpoint, with the installed transformers, requests through ``os.stat``,
    ``os.lstat``, ``os.listdir``, ``os.scandir``, ``os.path.isfile``,
    ``os.path.isdir``, ``os.path.exists`` and the built-in ``open`` (names
    that do not exist included). Not observed: other Python entry points
    (``io.open``, ``Path.open`` and ``os.open`` among them) and what native
    code accesses."""
    root = dream if name == DREAM else nemotron
    weights = root / "weights"
    prefix = f"{os.path.realpath(weights)}{os.sep}"
    asked: set[str] = set()

    def recorded(function: Callable[..., Any]) -> Callable[..., Any]:
        def call(path: Any = ".", *args: Any, **options: Any) -> Any:
            if isinstance(path, (str, os.PathLike)):
                full = os.path.abspath(os.fspath(path))
                if isinstance(full, str) and full.startswith(prefix):
                    asked.add(full.removeprefix(prefix))
            return function(path, *args, **options)

        return call

    for function in ("stat", "lstat", "listdir", "scandir"):
        monkeypatch.setattr(os, function, recorded(getattr(os, function)))
    for function in ("isfile", "isdir", "exists"):
        monkeypatch.setattr(os.path, function, recorded(getattr(os.path, function)))
    monkeypatch.setattr("builtins.open", recorded(open))
    result = _run(name, root)
    monkeypatch.undo()
    assert result["execution_errors"] == {"publisher_named": None}
    assert {"config.json", "adapter_config.json", CHAT_TEMPLATES} <= asked
    assert [found for found in sorted(asked) if not read_by_the_loaders(found)] == []


def test_a_listing_entry_is_built_from_the_answer_about_the_revision_only() -> None:
    answer = {
        "id": "a/b",
        "sha": "1" * 40,
        "siblings": [
            {"rfilename": "config.json", "blobId": "2" * 40, "size": 3},
            {
                "rfilename": "model.safetensors",
                "blobId": "4" * 40,
                "size": 5,
                "lfs": {"sha256": "6" * 64, "size": 5},
            },
            {"rfilename": "modeling.py", "blobId": "7" * 40, "size": 8},
            {"rfilename": "lora/adapter_config.json", "blobId": "9" * 40, "size": 1},
        ],
    }
    data = json.dumps(answer).encode()
    entry = listing_entry(data, "a/b", "1" * 40)
    assert entry["files"] == {
        "config.json": {"algorithm": "git-blob-sha1", "digest": "2" * 40, "size": 3},
        "model.safetensors": {"algorithm": "sha256", "digest": "6" * 64, "size": 5},
    }
    assert entry["answer_sha256"] == hashlib.sha256(data).hexdigest()
    for asked in (("a/c", "1" * 40), ("a/b", "0" * 40)):
        with pytest.raises(ValueError, match="another repository or revision"):
            listing_entry(data, *asked)


def test_other_files_of_the_repository_may_be_present(
    dream: Path, tmp_path: Path
) -> None:
    listed = _listed(DREAM, dream / "weights")
    weights = _copy(dream, tmp_path) / "weights"
    (weights / "modeling_dream.py").write_text("raise SystemExit")
    (weights / "README.md").write_text("x")
    assert check_published_files(weights, listed["files"]).intact


# --- wrong computations -------------------------------------------------------------


def _raising(error: BaseException) -> Callable[..., Any]:
    def raise_it(*_: Any, **__: Any) -> Any:
        raise error

    return raise_it


def _perturb(monkeypatch: pytest.MonkeyPatch, model: Any) -> None:
    """Move one logit of every call of ``model`` by a rounding's worth."""
    forward: Any = model.forward

    def moved(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = forward(self, *args, **kwargs)
        out.logits[..., 0] += 1e-4
        return out

    monkeypatch.setattr(model, "forward", moved)


def test_a_publisher_named_dream_that_computes_otherwise_fails(
    dream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _perturb(monkeypatch, DreamModel)
    result = _run(DREAM, dream)
    assert result["verdict"] == "fail"
    assert _verdicts(result, kind="logits") == {"fail"}
    assert _verdicts(result, entrance="publisher_named", kind="tokenizer") == {"pass"}


def test_a_publisher_named_dream_that_does_not_shift_fails_the_shift(
    dream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = gate._load_publisher_named

    def unshifted(*args: Any) -> Any:
        network, item = load(*args)
        network.config.shift_logits = False
        return network, item

    monkeypatch.setattr(gate, "_load_publisher_named", unshifted)
    result = _run(DREAM, dream)
    assert _verdicts(result, entrance="publisher_named", kind="logits") == {"pass"}
    assert _verdicts(result, entrance="publisher_named", kind="shift") == {"fail"}


def test_the_shift_is_checked_from_each_rows_first_valid_position() -> None:
    raw = torch.arange(24.0).view(2, 4, 3)
    valid = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 1]])
    shifted = torch.stack([raw[0, [0, 0, 1, 2]], raw[1, [3, 1, 1, 2]]])
    assert gate.shifted_as_published(raw, shifted, valid)
    assert not gate.shifted_as_published(raw, raw, valid)
    assert not gate.shifted_as_published(raw, shifted, None)
    # The first valid position must keep its own output.
    shifted[1, 1] = raw[1, 0]
    assert not gate.shifted_as_published(raw, shifted, valid)


def test_a_publisher_named_nemotron_that_computes_otherwise_fails_the_strict_criterion(
    nemotron: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _perturb(monkeypatch, NemotronLabsDiffusionModel)
    result = _run(NEMOTRON, nemotron)
    assert result["generation_set"]["verdict"] == {"publisher_named": "fail"}
    for kind in ("logits", "strict", "teacher_forced"):
        assert _verdicts(result, entrance="publisher_named", kind=kind) == {"fail"}
    # Within the registered bound of the one-pass block.
    assert _verdicts(result, entrance="publisher_named", kind="block_one_pass") == {
        "pass"
    }


@pytest.mark.parametrize("wrong", ["count", "ids"])
def test_a_generate_with_another_count_or_ids_fails_alone(
    nemotron: Path, monkeypatch: pytest.MonkeyPatch, wrong: str
) -> None:
    generate = NemotronLabsDiffusionModel.generate

    def other(self: Any, *args: Any, **kwargs: Any) -> Any:
        output: Any = generate(self, *args, **kwargs)
        if wrong == "count":
            output.nfe += 1
        else:
            output.sequences = output.sequences[:, :-1]
        return output

    monkeypatch.setattr(NemotronLabsDiffusionModel, "generate", other)
    result = _run(NEMOTRON, nemotron)
    assert {found[1] for found in _not_passed(result)} == {"generate"}
    assert _verdicts(result, kind="generate") == {"fail"}


def test_a_reference_the_model_does_not_reproduce_fails_its_case_alone(
    dream: Path, tmp_path: Path
) -> None:
    root = _copy(dream, tmp_path)
    path = root / "references" / f"{DREAM}.cpu.json"
    reference = json.loads(path.read_text())
    reference["logits"]["m16"]["sha256"] = "0" * 64
    path.write_text(json.dumps(reference))
    result = _run(DREAM, root)
    assert _not_passed(result) == [
        ("publisher_named", "logits", "m16", None, "fail"),
    ]
    assert result["verdict"] == "fail"


# --- what an unqualified pass requires ----------------------------------------------


def _passing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every check and comparison of a run passes, nothing being loaded."""

    def run(name: str, *_: Any) -> dict[str, dict[str, Any]]:
        record = published_gate._new_record()
        for key in gate.planned_comparisons(gate.CHECKPOINTS[name]):
            record["items"].append(gate._item(key, "pass"))
        return {"publisher_named": record}

    monkeypatch.setattr(gate, "_run", run)
    monkeypatch.setattr(gate, "_checks", lambda *_: None)
    clean = {"commit": "0" * 40, "clean": True}
    monkeypatch.setattr(published_gate, "code_state", lambda: clean)
    monkeypatch.setattr(gate, "modules_not_of_the_repository", list)


def _registered(name: str, **options: Any) -> dict[str, Any]:
    revision = published_gate.KNOWN[name]["revision"]
    return gate.run_gate(name, Path("unused"), revision=revision, **options)


@pytest.fixture
def tracked(monkeypatch: pytest.MonkeyPatch) -> None:
    """The repository's files as tracked, whatever the working tree is while
    the tests run (another file is not)."""

    def is_tracked(path: Path, data: bytes) -> bool:
        return path.resolve().is_relative_to(published_gate.ROOT)

    monkeypatch.setattr(published_gate, "tracked_at_commit", is_tracked)


@pytest.mark.parametrize("name", sorted(gate.CHECKPOINTS))
def test_the_registered_references_can_give_an_unqualified_pass(
    monkeypatch: pytest.MonkeyPatch, tracked: None, name: str
) -> None:
    _passing(monkeypatch)
    result = _registered(name)
    assert (result["authoritative"], result["not_authoritative_because"]) == (True, [])
    assert result["verdict"] == "pass"


@pytest.mark.parametrize("name", [DREAM, NEMOTRON])
def test_a_consistent_substituted_reference_gives_no_unqualified_pass(
    monkeypatch: pytest.MonkeyPatch, tracked: None, tmp_path: Path, name: str
) -> None:
    """Complete copies of the registered references, one with another
    expected digest: they are valid, and every comparison may pass."""
    for suffix in gate.CHECKPOINTS[name].references.values():
        file = f"{name}.{suffix}.json"
        shutil.copyfile(published_gate.REFERENCES / file, tmp_path / file)
    path = tmp_path / f"{name}.cpu.json"
    reference = json.loads(path.read_text())
    reference["logits"]["m16"]["sha256"] = "0" * 64
    path.write_text(json.dumps(reference))
    _passing(monkeypatch)
    result = _registered(name, references=tmp_path)
    assert _not_passed(result) == []
    assert result["reference_errors"] == []
    assert result["verdict"] == PASSED
    assert result["authoritative"] is False
    assert (
        "the cpu reference is not the registered file"
        in (result["not_authoritative_because"])
    )
    if name == NEMOTRON:
        assert result["generation_set"]["verdict"] == {"publisher_named": PASSED}


@pytest.mark.parametrize("wrong", ["edited", "listing", "code", "elsewhere"])
def test_each_condition_of_an_unqualified_pass_is_needed(
    monkeypatch: pytest.MonkeyPatch, tracked: None, tmp_path: Path, wrong: str
) -> None:
    _passing(monkeypatch)
    options: dict[str, Any] = {}
    if wrong == "edited":
        # The registered path, with content that is not the commit's.
        monkeypatch.setattr(
            published_gate, "tracked_at_commit", lambda path, _: path == LISTING
        )
        reason = "the cpu reference is not the registered file"
    elif wrong == "elsewhere":
        # Tracked, at another path of the repository.
        monkeypatch.setattr(published_gate, "tracked_at_commit", lambda *_: True)
        file = f"{DREAM}.cpu.json"
        shutil.copyfile(published_gate.REFERENCES / file, tmp_path / file)
        options["references"] = tmp_path
        reason = "the cpu reference is not the registered file"
    elif wrong == "listing":
        options["listed"] = published_files()[DREAM]
        reason = "the list of published files is not the registered one"
    else:
        dirty = {"commit": "0" * 40, "clean": False}
        monkeypatch.setattr(published_gate, "code_state", lambda: dirty)
        reason = "the code is not that of the recorded commit"
    result = _registered(DREAM, **options)
    assert result["not_authoritative_because"] == [reason]
    assert result["verdict"] == PASSED


def test_a_module_from_outside_the_repository_declines_the_authority(
    monkeypatch: pytest.MonkeyPatch, tracked: None, tmp_path: Path
) -> None:
    """The check itself, on a module that is really loaded from elsewhere."""
    check = gate.modules_not_of_the_repository
    path = tmp_path / "elsewhere.py"
    path.write_text("VALUE = 1\n")
    spec = importlib.util.spec_from_file_location("dlmkit._elsewhere", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "dlmkit._elsewhere", module)
    _passing(monkeypatch)
    monkeypatch.setattr(gate, "modules_not_of_the_repository", check)
    result = _registered(DREAM)
    assert "dlmkit._elsewhere" in result["imports"]["other_modules"]
    assert result["imports"]["all_tracked_files_of_the_repository"] is False
    assert (
        "a loaded module is not a tracked file of the repository"
        in (result["not_authoritative_because"])
    )
    assert (result["authoritative"], result["verdict"]) == (False, PASSED)
    assert str(tmp_path) not in json.dumps(result)


def test_a_module_file_that_git_ignores_is_not_of_the_repository(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    (tmp_path / ".gitignore").write_text("ignored.py\n")
    for name in ("known", "ignored", "new"):
        (tmp_path / f"{name}.py").write_text("")
        module = types.ModuleType(f"dlmkit._{name}")
        module.__file__ = str(tmp_path / f"{name}.py")
        monkeypatch.setitem(sys.modules, f"dlmkit._{name}", module)
    git("add", "known.py", ".gitignore")
    monkeypatch.setattr(published_gate, "ROOT", tmp_path)
    found = gate.modules_not_of_the_repository()
    assert "dlmkit._known" not in found
    assert {"dlmkit._ignored", "dlmkit._new"} <= set(found)


def _namespace(name: str, path: Path) -> types.ModuleType:
    """The namespace package that Python makes of a directory."""
    spec = importlib.machinery.PathFinder.find_spec(name, [str(path.parent)])
    assert spec is not None and spec.origin is None
    return importlib.util.module_from_spec(spec)


def test_only_a_namespace_package_inside_the_repository_needs_no_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "repository"
    for directory in (root / "inside", tmp_path / "outside"):
        directory.mkdir(parents=True)
    monkeypatch.setattr(published_gate, "ROOT", root)
    # A package that code made, with a path inside the repository.
    made = types.ModuleType("dlmkit._made")
    made.__path__ = [str(root / "inside")]
    # A namespace package given a further directory outside.
    both = _namespace("inside", root / "inside")
    both.__path__ = [str(root / "inside"), str(tmp_path / "outside")]
    emptied = _namespace("inside", root / "inside")
    emptied.__path__ = []
    # A namespace package's specification on a module without a path.
    pathless = _namespace("inside", root / "inside")
    del pathless.__path__
    modules = {
        "dlmkit._inside": _namespace("inside", root / "inside"),
        "dlmkit._outside": _namespace("outside", tmp_path / "outside"),
        "dlmkit._made": made,
        "dlmkit._both": both,
        "dlmkit._emptied": emptied,
        "dlmkit._pathless": pathless,
        "dlmkit._bare": types.ModuleType("dlmkit._bare"),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    found = gate.modules_not_of_the_repository()
    assert "dlmkit._inside" not in found
    assert set(modules) - {"dlmkit._inside"} <= set(found)


def test_a_module_name_that_is_not_an_identifier_is_not_recorded(
    monkeypatch: pytest.MonkeyPatch, tracked: None, tmp_path: Path
) -> None:
    check = gate.modules_not_of_the_repository
    name = f"dlmkit.{tmp_path / 'elsewhere'}"
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    _passing(monkeypatch)
    monkeypatch.setattr(gate, "modules_not_of_the_repository", check)
    result = _registered(DREAM)
    assert "<unnamed module>" in result["imports"]["other_modules"]
    assert result["authoritative"] is False
    assert str(tmp_path) not in json.dumps(result)


@pytest.mark.parametrize("copied", [False, True])
def test_a_process_that_imports_a_copy_of_the_library_is_recognised(
    tmp_path: Path, copied: bool
) -> None:
    """A fresh process with the entrance's imports: the repository's own
    modules hold, an identical copy of ``dlmkit`` earlier on the path does
    not."""
    paths = [str(published_gate.ROOT)]
    if copied:
        source = published_gate.ROOT / "src" / "dlmkit"
        ignored = shutil.ignore_patterns("__pycache__")
        shutil.copytree(source, tmp_path / "dlmkit", ignore=ignored)
        paths.insert(0, str(tmp_path))
    code = (
        "import json\n"
        "from tests.models.ports import published_gate_families as gate\n"
        "print(json.dumps(gate.modules_not_of_the_repository()))\n"
    )
    done = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    found = json.loads(done.stdout)
    if copied:
        assert {"dlmkit", "dlmkit.methods.presets"} <= set(found)
        assert all(name.split(".")[0] == "dlmkit" for name in found)
    else:
        assert found == []


def test_only_a_pass_is_qualified() -> None:
    for verdict in ("fail", "inconclusive", "not_run"):
        assert gate.qualified([{"verdict": verdict}], ["a reason"]) == verdict
    assert gate.qualified([{"verdict": "pass"}], []) == "pass"
    assert gate.qualified([{"verdict": "pass"}], ["a reason"]) == PASSED


# --- the generation set's reporting -------------------------------------------------


def _generation_items(endings: dict[str, str], strict: str = "pass") -> list[Any]:
    items = []
    for name, ending in endings.items():
        key = ("publisher_named", "generation", name, "cached")
        items.append(gate._item(key, "pass", ending=ending))
        items.append(gate._item(("publisher_named", "strict", name, "cached"), strict))
    return items


def _recorded_endings() -> dict[str, str]:
    path = published_gate.REFERENCES / f"{NEMOTRON}.generation-comparison.cpu-2.json"
    return {run["name"]: run["ending"] for run in json.loads(path.read_text())["runs"]}


def test_each_required_case_is_reported_with_the_runs_it_arose_in() -> None:
    found = gate.required_case_reports(_generation_items(_recorded_endings()))
    assert set(found) == {"publisher_named"}
    for report in found.values():
        assert list(report) == list(cases.REQUIRED_CPU_2)
        assert {case["status"] for case in report.values()} == {"observed"}
        assert report["eos_seed_block_length_above_1"]["runs"] == ["ocean-seed2-64"]
        assert report["reaches_last_block"]["runs"] == [
            f"evens-{setting}-64" for setting in ("seed1", "card", "eval", "count")
        ]
        for name, case in report.items():
            assert case["definition"] == cases.REQUIRED_CPU_2[name]


def test_a_required_case_that_does_not_arise_is_reported_as_not_run() -> None:
    """By the registered rule it is reported, and the runs decide the set's
    verdict."""
    endings = {**_recorded_endings(), "ocean-seed2-64": "eos_reveal"}
    items = _generation_items(endings)
    for report in gate.required_case_reports(items).values():
        assert report["eos_seed_block_length_above_1"]["status"] == "not run"
        assert report["eos_seed_block_length_above_1"]["runs"] == []
        assert report["ends_by_eos"]["status"] == "observed"
    assert gate.set_verdicts(items, []) == {"publisher_named": "pass"}


def test_a_run_whose_strict_check_did_not_run_shows_no_case() -> None:
    items = _generation_items(_recorded_endings(), strict="not_run")
    for report in gate.required_case_reports(items).values():
        assert {case["status"] for case in report.values()} == {"not run"}
    for report in gate.required_case_reports([]).values():
        assert {case["status"] for case in report.values()} == {"not run"}


def test_the_first_sets_fail_stays_beside_the_second_sets_result(
    nemotron: Path,
) -> None:
    reported = _run(NEMOTRON, nemotron)["generation_set"]
    first = reported["first_set"]
    assert (first["set"], first["verdict"]) == ("cpu", "fail")
    assert first["runs"] == len(cases.SETS["cpu"].runs)
    assert first["runs_not_passed"] == ["capital-seed1-64", "colors-seed1-64"]
    assert first["run_here"] is False
    # The small set has no run that ends at an EOS seed of a larger block
    # unless it arises by chance; whatever arises, each case has a status.
    for report in reported["required_cases"].values():
        assert list(report) == list(cases.REQUIRED_CPU_2)
        assert {case["status"] for case in report.values()} <= {"observed", "not run"}
        for case in report.values():
            assert bool(case["runs"]) == (case["status"] == "observed")


def test_the_strict_check_is_labelled_as_an_equivalent_of_the_registered_rule() -> None:
    text = gate.CRITERIA["strict"]
    assert text.startswith(gate.STRICT_CHECK)
    assert "not a rerun" in gate.STRICT_CHECK
    assert cases.CPU_STRICT_CRITERION in text


# --- a set of results ---------------------------------------------------------------


def _results(**changed: Any) -> list[dict[str, Any]]:
    results = [
        {
            "model": name,
            "verdict": "pass",
            "authoritative": True,
            "code": {"commit": "0" * 40, "clean": True},
        }
        for name in gate.CHECKPOINTS
    ]
    results[0].update(changed)
    return results


def test_a_set_of_results_covers_every_checkpoint_once_with_a_pass() -> None:
    assert gate.result_set_problems(_results()) == []
    assert gate.result_set_problems(_results()[1:]) == [f"{DREAM}: 0 results"]
    twice = [*_results(), _results()[0]]
    assert gate.result_set_problems(twice) == [f"{DREAM}: 2 results"]
    assert gate.result_set_problems(_results(verdict=PASSED)) == [
        f"{DREAM}: verdict is {PASSED}"
    ]
    other = _results(code={"commit": "1" * 40, "clean": True})
    assert gate.result_set_problems(other) == ["the results are of 2 commits"]


@pytest.mark.parametrize("value", [False, None, "absent"])
def test_a_set_of_results_needs_each_to_be_authoritative(value: object) -> None:
    results = _results(authoritative=value)
    if value == "absent":
        del results[0]["authoritative"]
    assert gate.result_set_problems(results) == [f"{DREAM}: not authoritative"]


@pytest.mark.parametrize(
    "code",
    [
        {"commit": "0" * 40, "clean": False},
        {"commit": None, "clean": True},
        {"commit": "", "clean": True},
        {"commit": 1, "clean": True},
        {"commit": True, "clean": True},
        {"commit": ["0" * 40], "clean": True},
        None,
    ],
)
def test_a_set_of_results_needs_a_clean_commit(code: object) -> None:
    results = _results()
    for result in results:
        result["code"] = code
    assert gate.result_set_problems(results) == [
        f"{name}: no clean commit" for name in sorted(gate.CHECKPOINTS)
    ]


def test_a_set_of_results_holds_no_other_model() -> None:
    extra = [*_results(), {**_results()[0], "model": "another"}]
    assert gate.result_set_problems(extra) == [
        "1 results of no checkpoint of the two families"
    ]


def test_the_set_of_results_follows_the_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A checkpoint added later is required."""
    results = _results()
    monkeypatch.setitem(gate.CHECKPOINTS, "later", gate.DREAM)
    assert gate.result_set_problems(results) == ["later: 0 results"]


def test_the_command_checks_a_set_of_results(tmp_path: Path) -> None:
    paths = []
    for result in _results():
        path = tmp_path / f"{result['model']}.json"
        path.write_text(json.dumps(result))
        paths.append(str(path))
    assert gate.main(["--check-results", *paths]) == 0
    assert gate.main(["--check-results", *paths[1:]]) == 1


# --- computations that do not finish ------------------------------------------------


@pytest.mark.parametrize("workers", [1, 2])
def test_a_generate_that_raises_is_not_run_and_its_message_is_not_kept(
    nemotron: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    monkeypatch.setattr(
        NemotronLabsDiffusionModel, "generate", _raising(RuntimeError(SECRET))
    )
    result = _run(NEMOTRON, nemotron, workers=workers)
    assert _verdicts(result, kind="generate") == {"not_run"}
    assert {found[1] for found in _not_passed(result)} == {"generate"}
    assert result["verdict"] == "not_run"
    assert SECRET not in json.dumps(result)


def test_a_worker_that_dies_leaves_its_comparisons_not_run(
    nemotron: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        NemotronLabsDiffusionModel,
        "generate",
        lambda *_, **__: os.kill(os.getpid(), signal.SIGKILL),
    )
    result = _run(NEMOTRON, nemotron, workers=2)
    assert _verdicts(result, kind="generate") == {"not_run"}
    # The others completed before it or are not run; none fails.
    assert _verdicts(result, kind="loading") == {"pass"}
    assert _verdicts(result) == {"pass", "not_run"}
    assert result["verdict"] == "not_run"


# --- what an interrupted comparison keeps ---------------------------------------------


def _recorded(path: Path) -> dict[str, dict[str, Any]]:
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    return {line["name"]: line["item"] for line in lines if line["event"] == "item"}


def _count_tasks(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, str]]:
    computed: list[tuple[int, str]] = []
    task = gate._generation_task

    def counting(asked: tuple[int, str]) -> Any:
        computed.append(asked)
        return task(asked)

    monkeypatch.setattr(gate, "_generation_task", counting)
    return computed


def test_an_interrupted_comparison_keeps_what_it_judged(
    nemotron: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted in the third generation task, and started again."""
    kept = tmp_path / "progress.jsonl"
    whole = _run(NEMOTRON, nemotron)
    generated = gate._generated

    def otherwise(*args: Any) -> dict[str, Any]:
        return {**generated(*args), "verdict": "fail"}

    with monkeypatch.context() as patch:
        task = gate._generation_task
        tasks = gate._generation_tasks()
        # One comparison fails before the interruption.
        order = [task for task in tasks if task[1] == "generate"]
        order += [task for task in tasks if task[1] != "generate"]
        patch.setattr(gate, "_generated", otherwise)
        patch.setattr(gate, "_generation_tasks", lambda: order)
        begun = []

        def interrupted(asked: tuple[int, str]) -> Any:
            begun.append(asked)
            if len(begun) == 3:
                raise KeyboardInterrupt
            return task(asked)

        patch.setattr(gate, "_generation_task", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _run(NEMOTRON, nemotron, progress_file=kept)
    before = _recorded(kept)
    failed = {name for name, item in before.items() if item["verdict"] == "fail"}
    done = {gate._name(gate._task_keys("", _task_run(t), t[1])[0]) for t in begun[:2]}
    assert failed and failed <= done <= set(before)
    assert "loading/checkpoint" in before and "tokenizer/chat" in before

    computed = _count_tasks(monkeypatch)
    result = _run(NEMOTRON, nemotron, progress_file=kept)
    assert sorted(computed) == sorted(set(tasks) - set(begun[:2]))
    assert (result["starts"], result["verdict"]) == (2, "fail")
    for item, other in zip(result["comparisons"], whole["comparisons"], strict=True):
        name = gate._name(published_gate._key(item))
        # A recorded failure stays, though the computation now passes.
        assert item == before.get(name, other), name
    assert len(_recorded(kept)) == len(result["comparisons"])

    # With everything judged, nothing is loaded or computed again.
    monkeypatch.setattr(gate, "_load_publisher_named", _raising(AssertionError()))
    again = _run(NEMOTRON, nemotron, progress_file=kept)
    assert again["comparisons"] == result["comparisons"]
    assert (again["starts"], again["verdict"]) == (3, "fail")


def _task_run(task: tuple[int, str]) -> str:
    return gate.runs_of_the_set()[task[0]].name


def test_a_killed_comparison_with_workers_keeps_what_it_judged(
    nemotron: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = tmp_path / "progress.jsonl"
    record = gate.Progress.record

    def killing(self: Any, name: str, item: dict[str, Any]) -> None:
        record(self, name, item)
        if name.startswith(("generation/", "teacher_forced/", "generate/")):
            os.kill(os.getpid(), signal.SIGKILL)

    with monkeypatch.context() as patch:
        patch.setattr(gate.Progress, "record", killing)
        process = multiprocessing.get_context("fork").Process(
            target=_run,
            args=(NEMOTRON, nemotron),
            kwargs={"workers": 2, "progress_file": kept},
        )
        process.start()
        process.join()
    assert process.exitcode == -signal.SIGKILL
    before = _recorded(kept)
    assert len(before) < len(gate.planned_comparisons(gate.NEMOTRON))
    # The workers end with it, and then nothing holds the file.
    deadline = time.monotonic() + 60
    while True:
        try:
            result = _run(NEMOTRON, nemotron, workers=2, progress_file=kept)
            break
        except SystemExit:
            assert time.monotonic() < deadline
            time.sleep(0.1)
    assert _not_passed(result) == []
    assert before.items() <= _recorded(kept).items()


def test_a_raised_error_is_final_and_a_lack_of_memory_is_not(
    nemotron: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error, memory = tmp_path / "error.jsonl", tmp_path / "memory.jsonl"
    for path, raised in (
        (error, RuntimeError(SECRET)),
        (memory, torch.OutOfMemoryError(SECRET)),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(NemotronLabsDiffusionModel, "generate", _raising(raised))
            result = _run(NEMOTRON, nemotron, progress_file=path)
        assert _verdicts(result, kind="generate") == {"not_run"}
        assert SECRET not in path.read_text()
    result = _run(NEMOTRON, nemotron, progress_file=error)
    assert _verdicts(result, kind="generate") == {"not_run"}
    assert _not_passed(_run(NEMOTRON, nemotron, progress_file=memory)) == []


def test_an_error_after_the_loading_is_final_and_one_of_the_loading_is_reported(
    nemotron: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = tmp_path / "progress.jsonl"
    with monkeypatch.context() as patch:
        patch.setattr(gate, "_load_publisher_named", _raising(RuntimeError(SECRET)))
        assert _verdicts(_run(NEMOTRON, nemotron, progress_file=kept)) == {"not_run"}
    assert _recorded(kept) == {} and '"failed"' in kept.read_text()
    with monkeypatch.context() as patch:
        patch.setattr(gate, "compare_tokenizer", _raising(RuntimeError(SECRET)))
        first = _run(NEMOTRON, nemotron, progress_file=kept)
    assert _verdicts(first, kind="logits") == {"pass"}
    second = _run(NEMOTRON, nemotron, progress_file=kept)
    assert second["comparisons"] == first["comparisons"]
    assert second["verdict"] == "not_run"
    assert SECRET not in kept.read_text()


def test_progress_is_kept_for_nemotron_on_the_cpu_only(
    dream: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="no progress is kept"):
        _run(DREAM, dream, progress_file=tmp_path / "progress.jsonl")


def test_the_command_keeps_the_progress_and_does_not_overwrite_a_judged_result(
    nemotron: Path, tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = {}

    def run_gate(*_: Any, **options: Any) -> dict[str, Any]:
        given.update(options)
        return {"comparisons": [], "verdict": "fail"}

    monkeypatch.setattr(gate, "run_gate", run_gate)
    output = tmp_path / "result.json"
    command = _command(nemotron, output, "--overwrite", name=NEMOTRON)
    assert gate.main(command) == 1
    kept = tmp_path / "result.json.progress.jsonl"
    assert given["progress_file"] == kept
    kept.write_text("")
    with pytest.raises(SystemExit, match="move the result aside"):
        gate.main(command)
    assert output.exists()


def test_a_model_that_does_not_load_is_not_run(
    dream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        gate.AutoModel, "from_pretrained", _raising(RuntimeError(SECRET))
    )
    result = _run(DREAM, dream)
    assert _verdicts(result) == {"not_run"}
    assert SECRET not in json.dumps(result)


# --- what is refused before loading -------------------------------------------------


def _edited(root: Path, tmp_path: Path, name: str, suffix: str, edit: Any) -> Path:
    copy = _copy(root, tmp_path)
    path = copy / "references" / f"{name}.{suffix}.json"
    reference = json.loads(path.read_text())
    edit(reference)
    path.write_text(json.dumps(reference))
    return copy


@pytest.mark.parametrize(
    ("suffix", "edit"),
    [
        ("cpu", lambda r: r["inputs"].pop("causal_s16")),
        ("cpu", lambda r: r["logits"].pop("block_short")),
        ("cpu", lambda r: r["inputs"]["s16"].update(attention="causal")),
        ("cpu", lambda r: r.pop("chat")),
        ("generation.cpu-2", lambda r: r["runs"].pop()),
        ("generation.cpu-2", lambda r: r["runs"][0].update(nfe=99)),
        ("generation.cpu-2", lambda r: r["runs"][0]["input_ids"].append(5)),
        ("generation.cpu-2", lambda r: r.update(set_digest="0")),
        ("generation-comparison.cpu-2", lambda r: r["runs"].reverse()),
        ("generation-comparison.cpu-2", lambda r: r.update(set_digest="0")),
        ("generation-comparison.cpu-2", lambda r: r.update(weights_sha256={})),
    ],
)
def test_references_unlike_the_registered_ones_load_nothing(
    nemotron: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
    edit: Callable[[dict[str, Any]], Any],
) -> None:
    root = _edited(nemotron, tmp_path, NEMOTRON, suffix, edit)
    monkeypatch.setattr(gate, "_run", _raising(AssertionError("loaded")))
    result = _run(NEMOTRON, root)
    assert result["skipped"]["reason"] == "reference_invalid"
    assert result["reference_errors"]
    assert _verdicts(result) == {"not_run"}


def test_a_dream_reference_without_a_case_loads_nothing(
    dream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _edited(dream, tmp_path, DREAM, "cpu", lambda r: r["inputs"].pop("pad"))
    monkeypatch.setattr(gate, "_run", _raising(AssertionError("loaded")))
    assert _run(DREAM, root)["skipped"]["reason"] == "reference_invalid"


@pytest.mark.parametrize("case", ["asked", "listed"])
def test_another_revision_loads_nothing(
    dream: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    monkeypatch.setattr(gate, "_run", _raising(AssertionError("loaded")))
    options: dict[str, Any] = {"revision": "0" * 40}
    if case == "listed":
        listed = _listed(DREAM, dream / "weights")
        options = {"listed": {**listed, "revision": "0" * 40}}
    result = _run(DREAM, dream, **options)
    assert result["skipped"]["reason"] == "revision"


@pytest.mark.parametrize("field", ["torch", "cpu_capability", "threads"])
def test_an_environment_unlike_the_references_loads_nothing(
    nemotron: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    root = _edited(
        nemotron,
        tmp_path,
        NEMOTRON,
        "cpu",
        lambda r: r["environment"].update({field: "other"}),
    )
    monkeypatch.setattr(gate, "_run", _raising(AssertionError("loaded")))
    result = _run(NEMOTRON, root)
    assert result["skipped"]["reason"] == "conditions"
    assert set(result["conditions"]["differences"]) == {field}


def test_other_versions_than_the_generation_sets_load_nothing(
    nemotron: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate.guard, "python_version", lambda: "3.1.0")
    monkeypatch.setattr(gate, "_run", _raising(AssertionError("loaded")))
    result = _run(NEMOTRON, nemotron)
    assert set(result["conditions"]["differences"]) == {"registered_versions"}


# --- the command --------------------------------------------------------------------


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(published_gate, "hub_offline", lambda: True)


def _command(root: Path, output: Path, *extra: str, name: str = DREAM) -> list[str]:
    return [
        "--checkpoint",
        name,
        "--model",
        str(root / "weights"),
        "--revision",
        published_gate.KNOWN[name]["revision"],
        "--output",
        str(output),
        *extra,
    ]


def test_the_command_writes_the_result_without_paths(
    dream: Path, tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = {DREAM: _listed(DREAM, dream / "weights")}
    run_gate = gate.run_gate

    def with_the_tiny_references(*args: Any, **options: Any) -> dict[str, Any]:
        return run_gate(*args, **options, references=dream / "references")

    monkeypatch.setattr(gate, "published_files", lambda: listed)
    monkeypatch.setattr(gate, "run_gate", with_the_tiny_references)
    output = tmp_path / "result.json"
    # Every comparison passes, and the command does not succeed.
    assert gate.main(_command(dream, output)) == 1
    text = output.read_text()
    result = json.loads(text)
    assert _not_passed(result) == []
    assert (result["verdict"], result["authoritative"]) == (PASSED, False)
    for path in (str(dream), str(tmp_path), str(Path.home())):
        assert path not in text
    with pytest.raises(SystemExit, match="exists"):
        gate.main(_command(dream, output))


def test_the_command_takes_no_other_references(dream: Path, tmp_path: Path) -> None:
    command = _command(dream, tmp_path / "result.json")
    with pytest.raises(SystemExit):
        gate.main([*command, "--references", str(dream / "references")])


def test_the_command_does_not_pass_on_files_that_are_not_the_published_ones(
    dream: Path, tmp_path: Path, offline: None
) -> None:
    """The tiny checkpoint is not the published one: its files are absent or
    differ from the repository's listing."""
    output = tmp_path / "result.json"
    assert gate.main(_command(dream, output)) == 1
    result = json.loads(output.read_text())
    assert result["verdict"] == "not_run"
    assert result["skipped"]["reason"] == "weights_unavailable"


@pytest.mark.parametrize("workers", ["0", "25"])
def test_the_command_bounds_the_workers(
    dream: Path, tmp_path: Path, workers: str
) -> None:
    with pytest.raises(SystemExit):
        gate.main(_command(dream, tmp_path / "result.json", "--workers", workers))


def test_the_command_refuses_to_run_online(
    dream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(published_gate, "hub_offline", lambda: False)
    with pytest.raises(SystemExit, match="HF_HUB_OFFLINE"):
        gate.main(_command(dream, tmp_path / "result.json"))
