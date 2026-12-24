"""The real-checkpoint entrance of the publisher-named Dream and
Nemotron-Labs-Diffusion (``plain_gate_families.py``) and its check of the
files (``published_files.py``), proven on the CPU with tiny checkpoints.

Each tiny checkpoint has the published layout (names, configuration,
tokenizer files) with random weights. Its references are recorded here, in
the registered references' format, with the composed model; the routine's
runs of the generation set come from the reference of the routine in
``tests/support/nemotron_routine.py`` over a small set of runs put in the
place of the registered one, with the names of its fields and its settings.

What this establishes: every validated checkpoint and every registered
comparison is planned; the registered references and the published files are
the ones the entrance expects; it passes when the plain model reproduces
the references, and does not when a file, a revision, a reference, a
setting of the environment or one of the plain model's computations is
wrong, when the composed entrance does not reproduce a reference
(inconclusive), or when a computation raises or its process dies (not run).
What it does not: anything about the real checkpoints' numbers.
"""

import dataclasses
import json
import os
import shutil
import signal
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from torch import Tensor
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen2 import Qwen2Tokenizer

from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from tests.models.ports import plain_gate, weights_identity
from tests.models.ports import plain_gate_families as gate
from tests.models.ports import test_nemotron_diffusion as nemotron_ports
from tests.models.ports import test_ports as dream_ports
from tests.models.ports.generate_references import environment, summarise
from tests.models.ports.published_files import (
    FILE_PATTERNS,
    check_published_files,
    published_files,
)
from tests.support import nemotron_routine as routine
from tests.support.published import checkpoints, from_directory

Register = Callable[[Callable[[], object]], None]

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
    known = checkpoints()[name]
    return {
        "repository": known.repository,
        "revision": known.revision,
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


def _header(name: str) -> dict[str, Any]:
    known = checkpoints()[name]
    return {
        "model": name,
        "repository": known.repository,
        "revision": known.revision,
        "dtype": "float32",
        "environment": _environment(),
    }


def _write(root: Path, name: str, suffix: str, value: Any) -> None:
    (root / "references").mkdir(exist_ok=True)
    (root / "references" / f"{name}.{suffix}.json").write_text(json.dumps(value))


def _dream_reference(weights: Path) -> dict[str, Any]:
    network: Any = from_directory(DREAM, weights, dtype=torch.float32).network
    network.config.shift_logits = False
    generator = torch.Generator().manual_seed(5)
    inputs, logits = {}, {}
    for case in gate.CPU_CASES:
        batch = 2 if case == "pad" else 1
        ids = torch.randint(0, dream_ports.MASK, (batch, 16), generator=generator)
        mask = None
        if case != "s16":
            ids[:, 3::4] = dream_ports.MASK
        if case == "pad":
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
    return {**_header(DREAM), "chat": chat, "inputs": inputs, "logits": logits}


def _nemotron_reference(weights: Path) -> dict[str, Any]:
    network: Any = from_directory(NEMOTRON, weights, dtype=torch.float32).network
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


def _use_small_set(monkeypatch: pytest.MonkeyPatch, weights: Path) -> None:
    """Put :data:`RUNS` in the place of the registered set's runs, their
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
        cases.SETS, gate.SET, dataclasses.replace(cases.SETS[gate.SET], runs=RUNS)
    )
    digest = weights_identity._digests(weights / "model.safetensors", "sha256")[1]
    monkeypatch.setattr(cases, "WEIGHTS_SHA256", {"model.safetensors": digest})
    versions = {
        "python": ".".join(gate.guard.python_version().split(".")[:2]),
        "torch": plain_gate._version("torch"),
        "transformers": plain_gate._version("transformers"),
    }
    monkeypatch.setattr(cases, "DLMKIT_ENVIRONMENT", versions)


def _generation_references(weights: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The routine's record of the small set, and the comparison of the
    composed model with it."""
    model = from_directory(NEMOTRON, weights, dtype=torch.float32)
    network: Any = model.network
    recorded_runs, compared_runs = [], []
    for run in RUNS:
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
                "dtype": "float32",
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
            {**compared, "publisher_run_sha256": gate.guard.digest_of(recorded)}
        )
    header: dict[str, Any] = {
        **_header(NEMOTRON),
        "set": gate.SET,
        "set_digest": gate.guard.set_digest(gate.SET),
        "weights_sha256": cases.WEIGHTS_SHA256,
    }
    # The publisher's environment had a build of torch with a tag.
    published = dict(header["environment"])
    published["torch"] = published["torch"].split("+")[0] + "+cpu"
    record = {
        **header,
        "environment": published,
        "dlmkit_commit": cases.pinned_commit(gate.SET),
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
    dream_ports._write_published(root / "weights", "dream")
    _dream_tokenizer(root / "weights")
    _write(root, DREAM, "cpu", _dream_reference(root / "weights"))
    return root


@pytest.fixture(scope="module")
def nemotron_files(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("nemotron")
    weights = root / "weights"
    nemotron_ports._write_published(weights, torch_dtype="float32", eos_token_id=11)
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
def dream(dream_files: Path, plain_auto: Register) -> Path:
    plain_auto(register_plain_models)
    return dream_files


@pytest.fixture
def nemotron(
    nemotron_files: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> Path:
    plain_auto(register_plain_models)
    _use_small_set(monkeypatch, nemotron_files / "weights")
    return nemotron_files


def _copy(root: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(root, tmp_path / "copy"))


def _run(name: str, root: Path, **options: Any) -> dict[str, Any]:
    weights = options.pop("weights", root / "weights")
    arguments: dict[str, Any] = {
        "revision": checkpoints()[name].revision,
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
        (*plain_gate._key(item), item["verdict"])
        for item in result["comparisons"]
        if item["verdict"] != "pass"
    ]


# --- what is planned ----------------------------------------------------------------


def test_every_validated_checkpoint_of_the_two_families_has_an_entrance() -> None:
    validated = {
        name
        for name, known in checkpoints().items()
        if known.validated and known.format in ("dream", "nemotron_diffusion")
    }
    assert set(gate.CHECKPOINTS) == validated == set(published_files())


def test_the_planned_comparisons_are_complete() -> None:
    """The registered runs, inputs and forms are read from the modules that
    register them."""
    planned = gate.planned_comparisons(gate.DREAM)
    for entrance in ("composed", "plain"):
        for kind in ("logits", "shift"):
            assert [k[2] for k in planned if k[:2] == (entrance, kind)] == [
                "s16",
                "m16",
                "pad",
            ]
        assert (entrance, "tokenizer", "chat", None) in planned
    assert len(planned) == len(set(planned)) == 2 * (3 + 3 + 1) + 1 + 3 + 3
    planned = gate.planned_comparisons(gate.NEMOTRON)
    runs = [run.name for run in cases.SETS["cpu-2"].runs]
    assert len(runs) == 16
    for entrance in ("composed", "plain"):
        found = [k for k in planned if k[0] == entrance]
        assert [k[2] for k in found if k[1] == "logits"] == ["s16", "m16", "causal_s16"]
        assert (entrance, "block_cached", "block_short", None) in found
        assert (entrance, "block_one_pass", "block_short", None) in found
        assert [k[2] for k in found if k[1] == "tokenizer"] == ["chat", "prompts"]
        assert [k[2:] for k in found if k[1] == "generation"] == [
            (run, form) for run in runs for form in ("cached", "uncached")
        ]
        for kind in ("strict", "teacher_forced"):
            assert [k[2] for k in found if k[1] == kind] == runs
    assert [k[:3] for k in planned if k[1] == "generate"] == [
        ("plain", "generate", run) for run in runs
    ]
    shared = 3 + 2 + 2 + 4 * 16
    assert len(planned) == len(set(planned)) == 2 * shared + 1 + 16 + 2 + 3
    assert {k[1] for k in planned} <= set(gate.CRITERIA)


def test_the_registered_references_and_published_files_are_the_expected_ones() -> None:
    """The repository's own files: what the entrance checks before it loads
    anything holds for them."""
    for name, family in gate.CHECKPOINTS.items():
        references = {}
        for kind, suffix in family.references.items():
            path = plain_gate.REFERENCES / f"{name}.{suffix}.json"
            reference, problems, _ = plain_gate.read_reference(kind, path)
            assert not problems and reference is not None
            references[kind] = reference
        assert gate.validate(family, references) == []
        listed, known = published_files()[name], checkpoints()[name]
        assert (listed["repository"], listed["revision"]) == (
            known.repository,
            known.revision,
        )
        weights = [f for f in listed["files"] if f.endswith(".safetensors")]
        assert len(weights) == (4 if family is gate.DREAM else 1)
        assert all(listed["files"][f]["algorithm"] == "sha256" for f in weights)
    model = published_files()[NEMOTRON]["files"]["model.safetensors"]
    assert {"model.safetensors": model["digest"]} == cases.WEIGHTS_SHA256


# --- the entrance on the tiny checkpoints -------------------------------------------


def test_it_passes_when_the_plain_dream_reproduces_the_references(dream: Path) -> None:
    result = _run(DREAM, dream)
    assert _not_passed(result) == []
    assert [plain_gate._key(item) for item in result["comparisons"]] == (
        gate.planned_comparisons(gate.DREAM)
    )
    assert (result["verdict"], result["composed_verdict"]) == ("pass", "pass")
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


def test_it_passes_when_the_plain_nemotron_reproduces_the_references(
    nemotron: Path,
) -> None:
    result = _run(NEMOTRON, nemotron)
    assert _not_passed(result) == []
    assert [plain_gate._key(item) for item in result["comparisons"]] == (
        gate.planned_comparisons(gate.NEMOTRON)
    )
    assert result["generation_set"]["verdict"] == {"composed": "pass", "plain": "pass"}
    observed = result["observations"]["auto_tokenizer"]
    assert observed["auto_reads"] and observed["backend_equal"]


def test_workers_give_the_comparisons_of_one_process(nemotron: Path) -> None:
    alone, shared = _run(NEMOTRON, nemotron), _run(NEMOTRON, nemotron, workers=2)
    assert shared["comparisons"] == alone["comparisons"]


def test_a_snapshot_of_a_hub_cache_is_checked_as_one(
    dream: Path, tmp_path: Path
) -> None:
    known = checkpoints()[DREAM]
    folder = tmp_path / weights_identity.cache_folder(known.repository)
    snapshot = folder / "snapshots" / known.revision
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
    assert integrity.reason == "config.json is not the published file of the revision"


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


def test_other_files_of_the_repository_may_be_present(
    dream: Path, tmp_path: Path
) -> None:
    listed = _listed(DREAM, dream / "weights")
    weights = _copy(dream, tmp_path) / "weights"
    (weights / "modeling_dream.py").write_text("raise SystemExit")
    (weights / "README.md").write_text("x")
    assert check_published_files(weights, listed["files"]).intact
    assert "modeling_dream.py" not in FILE_PATTERNS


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


def test_a_plain_dream_that_computes_otherwise_fails(
    dream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _perturb(monkeypatch, DreamModel)
    result = _run(DREAM, dream)
    assert result["composed_verdict"] == "pass"
    assert result["verdict"] == "fail"
    for kind in ("logits", "prediction"):
        assert _verdicts(result, entrance="plain", kind=kind) == {"fail"}
    assert _verdicts(result, entrance="plain", kind="tokenizer") == {"pass"}


def test_a_plain_dream_that_does_not_shift_fails_the_shift(
    dream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = gate._load_plain

    def unshifted(*args: Any) -> Any:
        network, item = load(*args)
        network.config.shift_logits = False
        return network, item

    monkeypatch.setattr(gate, "_load_plain", unshifted)
    result = _run(DREAM, dream)
    assert _verdicts(result, entrance="plain", kind="logits") == {"pass"}
    assert _verdicts(result, entrance="plain", kind="shift") == {"fail"}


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


def test_a_plain_nemotron_that_computes_otherwise_fails_the_strict_criterion(
    nemotron: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _perturb(monkeypatch, NemotronLabsDiffusionModel)
    result = _run(NEMOTRON, nemotron)
    assert result["generation_set"]["verdict"] == {"composed": "pass", "plain": "fail"}
    for kind in ("logits", "strict", "teacher_forced", "prediction"):
        assert _verdicts(result, entrance="plain", kind=kind) == {"fail"}
    # Within the registered bound of the one-pass block.
    assert _verdicts(result, entrance="plain", kind="block_one_pass") == {"pass"}


@pytest.mark.parametrize("wrong", ["count", "ids"])
def test_a_generate_with_another_count_or_ids_fails_alone(
    nemotron: Path, monkeypatch: pytest.MonkeyPatch, wrong: str
) -> None:
    generate = NemotronLabsDiffusionModel.generate

    def other(self: Any, *args: Any, **kwargs: Any) -> tuple[Tensor, int]:
        ids, nfe = generate(self, *args, **kwargs)
        return (ids, nfe + 1) if wrong == "count" else (ids[:, :-1], nfe)

    monkeypatch.setattr(NemotronLabsDiffusionModel, "generate", other)
    result = _run(NEMOTRON, nemotron)
    assert {found[1] for found in _not_passed(result)} == {"generate"}
    assert _verdicts(result, kind="generate") == {"fail"}


# --- the composed counterpart -------------------------------------------------------


def _records(
    family: gate.Family, composed: str, plain: str
) -> dict[str, dict[str, Any]]:
    """Records in which every comparison of each entrance has one verdict."""
    records = {entrance: plain_gate._new_record() for entrance in ("composed", "plain")}
    for key in gate.planned_comparisons(family):
        if key[1] in ("prediction", "loss"):
            continue
        verdict = composed if key[0] == "composed" else plain
        records[key[0]]["items"].append(gate._item(key, verdict))
    return records


@pytest.mark.parametrize("family", [gate.DREAM, gate.NEMOTRON], ids=lambda f: f.name)
@pytest.mark.parametrize("composed", ["fail", "not_run"])
@pytest.mark.parametrize("plain", ["pass", "fail"])
def test_a_plain_result_is_inconclusive_when_the_composed_did_not_reproduce(
    family: gate.Family, composed: str, plain: str
) -> None:
    items = gate.judge(family, _records(family, composed, plain), None)
    kinds = set()
    for item in items:
        if item["entrance"] == "composed":
            assert item["verdict"] == composed
        elif item["kind"] in ("prediction", "loss"):
            assert item["verdict"] == "not_run"
        elif item["kind"] == "loading":
            assert item["verdict"] == plain
        else:
            kinds.add(item["kind"])
            assert item["verdict"] == "inconclusive"
            assert item["details"]["outcome"] == plain
    assert "generate" in kinds or family is gate.DREAM
    if family is gate.NEMOTRON:
        assert gate.set_verdicts(items)["plain"] == "inconclusive"


def test_generate_is_judged_beside_the_composed_cached_run() -> None:
    records = _records(gate.NEMOTRON, "pass", "pass")
    name = gate.runs_of_the_set()[3].name
    for item in records["composed"]["items"]:
        if plain_gate._key(item) == ("composed", "generation", name, "cached"):
            item["verdict"] = "fail"
    found = [
        plain_gate._key(item)
        for item in gate.judge(gate.NEMOTRON, records, None)
        if item["verdict"] == "inconclusive"
    ]
    assert found == [
        ("plain", "generation", name, "cached"),
        ("plain", "generate", name, None),
    ]


def test_a_reference_the_composed_model_does_not_reproduce_is_inconclusive(
    dream: Path, tmp_path: Path
) -> None:
    root = _copy(dream, tmp_path)
    path = root / "references" / f"{DREAM}.cpu.json"
    reference = json.loads(path.read_text())
    reference["logits"]["m16"]["sha256"] = "0" * 64
    path.write_text(json.dumps(reference))
    result = _run(DREAM, root)
    assert _not_passed(result) == [
        ("composed", "logits", "m16", None, "fail"),
        ("plain", "logits", "m16", None, "inconclusive"),
    ]
    assert result["verdict"] == "inconclusive"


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
    assert result["composed_verdict"] == "pass"
    assert result["verdict"] == "not_run"


def test_a_plain_entrance_that_does_not_load_is_not_run(
    dream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        gate.AutoModel, "from_pretrained", _raising(RuntimeError(SECRET))
    )
    result = _run(DREAM, dream)
    assert _verdicts(result, entrance="plain") == {"not_run"}
    assert result["composed_verdict"] == "pass"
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
    monkeypatch.setattr(plain_gate, "hub_offline", lambda: True)


def _command(root: Path, output: Path, *extra: str) -> list[str]:
    return [
        "--checkpoint",
        DREAM,
        "--model",
        str(root / "weights"),
        "--revision",
        checkpoints()[DREAM].revision,
        "--references",
        str(root / "references"),
        "--output",
        str(output),
        *extra,
    ]


def test_the_command_writes_the_result_without_paths(
    dream: Path, tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = {DREAM: _listed(DREAM, dream / "weights")}
    monkeypatch.setattr(gate, "published_files", lambda: listed)
    output = tmp_path / "result.json"
    assert gate.main(_command(dream, output)) == 0
    text = output.read_text()
    assert json.loads(text)["verdict"] == "pass"
    for path in (str(dream), str(tmp_path), str(Path.home())):
        assert path not in text
    with pytest.raises(SystemExit, match="exists"):
        gate.main(_command(dream, output))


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
    monkeypatch.setattr(plain_gate, "hub_offline", lambda: False)
    with pytest.raises(SystemExit, match="HF_HUB_OFFLINE"):
        gate.main(_command(dream, tmp_path / "result.json"))
