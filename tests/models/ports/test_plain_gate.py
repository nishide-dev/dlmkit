"""The harness of the real-checkpoint gate of the publisher-named LLaDA
(``plain_gate.py``) and its identity check (``weights_identity.py``), proven
on the CPU with a tiny checkpoint in the published layout.

The checkpoint is written into a Hub cache laid out as transformers' cache is
(blobs named by their content's digest, a snapshot directory of symbolic
links named by the revision), split into two safetensors files with an
index, with a tokenizer and a chat template. Its references are recorded in
the test with the composed model (today's port, as the registered references
were reproduced by it), in the format of the registered references:
the logits summaries of ``generate_references.summarise``, the chat ids, the
generation runs and the environment of ``generate_references.environment``.

What this establishes: the harness loads, checks and compares as the gate
requires, passes when the publisher-named model reproduces the references,
and does not pass (exit status non-zero) when a weight, a key, a file, the
revision, a reference, the environment or the plain model's computation is
wrong, when the composed entrance does not reproduce the references
(inconclusive), or when an entrance raises (not run, with a redacted
diagnostic). What it does not establish: anything about the real
checkpoint's numbers, the GPU environment and its determinism, the six-shard
loading of the real files, the real tokenizer files, or memory.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import huggingface_hub
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from torch import Tensor
from transformers import PreTrainedTokenizerFast

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit.models import LLaDAModel
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.samplers import StepSampler
from tests.models.ports import plain_gate, weights_identity
from tests.models.ports.generate_references import environment, summarise
from tests.models.ports.test_ports import MASK, VOCAB, _write_published
from tests.models.ports.test_published_generation import LLADA_RUNS
from tests.models.ports.test_published_ports import CPU_CASES, GPU_CASES
from tests.support.published import checkpoints, from_directory

Register = Callable[[Callable[[], object]], None]

NAME = "llada-8b-instruct"
REPOSITORY = checkpoints()[NAME].repository
REVISION = checkpoints()[NAME].revision
PAD = 0
WORDS = [f"w{i}" for i in range(VOCAB - 6)]
SPECIAL = ["[UNK]", "<|user|>", "<|assistant|>", "<|eot|>", "<|pad|>"]
TEMPLATE = (
    "{% for message in messages %}<|user|> {{ message['content'] }} <|eot|> "
    "{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
)
MESSAGES = [
    [{"role": "user", "content": "w1 w2 w3"}],
    [{"role": "user", "content": "w4 w5 w6 w7 w8 w9"}],
]
# Small runs under the recorded names; ``defaults`` keeps the routine's
# defaults (the preset sampler, 128 steps).
RUN_OPTIONS: dict[str, dict[str, Any]] = {
    "defaults": {},
    "t0": {"steps": 8, "gen_length": 8, "block_length": 8},
    "t0_blocks": {"steps": 8, "gen_length": 8, "block_length": 4},
    "t0_padded": {"steps": 4, "gen_length": 8, "block_length": 8},
    "t07": {"steps": 8, "gen_length": 8, "block_length": 8, "temperature": 0.7},
    "t05_padded": {
        "steps": 8,
        "gen_length": 8,
        "block_length": 4,
        "temperature": 0.5,
    },
    "random": {"steps": 8, "gen_length": 8, "block_length": 8, "remasking": "random"},
    "cfg": {"steps": 4, "gen_length": 8, "block_length": 8, "cfg_scale": 1.5},
}
PADDED_RUNS = ("t0_padded", "t05_padded")
SDP_IN_CALL = {
    "flash_sdp": True,
    "mem_efficient_sdp": False,
    "math_sdp": True,
    "cudnn_sdp": True,
}


# --- the tiny checkpoint in a Hub cache -------------------------------------------


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _tokenizer(directory: Path) -> None:
    vocab = {token: i for i, token in enumerate(WORDS + SPECIAL)}
    vocab["<|mdm_mask|>"] = MASK
    assert sorted(vocab.values()) == list(range(VOCAB))
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="<|pad|>",
        mask_token="<|mdm_mask|>",
        chat_template=TEMPLATE,
    )
    tokenizer.save_pretrained(directory)
    # As the published file states them.
    path = directory / "tokenizer_config.json"
    config = json.loads(path.read_text())
    config.update(tokenizer_class="PreTrainedTokenizerFast", trust_remote_code=True)
    path.write_text(json.dumps(config))


def _shard(directory: Path) -> None:
    """Split ``model.safetensors`` into two files with an index, as the
    published checkpoint is split."""
    state = load_file(directory / "model.safetensors")
    names = sorted(state)
    halves = [names[: len(names) // 2], names[len(names) // 2 :]]
    weight_map = {}
    for index, part in enumerate(halves, start=1):
        file = f"model-{index:05d}-of-00002.safetensors"
        save_file({name: state[name] for name in part}, directory / file)
        weight_map.update(dict.fromkeys(part, file))
    (directory / "model.safetensors").unlink()
    total = sum(value.numel() * value.element_size() for value in state.values())
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map})
    )


def _cache(staging: Path, hub: Path, revision: str = REVISION) -> Path:
    """The files of ``staging`` as the snapshot ``revision`` of the Hub cache
    under ``hub``: blobs named by the SHA-256 (safetensors, stored with LFS)
    or the git blob SHA-1 (the other files), linked from the snapshot."""
    repository = hub / f"models--{REPOSITORY.replace('/', '--')}"
    snapshot = repository / "snapshots" / revision
    (repository / "blobs").mkdir(parents=True, exist_ok=True)
    snapshot.mkdir(parents=True)
    for file in sorted(staging.iterdir()):
        data = file.read_bytes()
        if file.suffix == ".safetensors":
            digest = hashlib.sha256(data).hexdigest()
        else:
            digest = _git_blob_sha1(data)
        blob = repository / "blobs" / digest
        blob.write_bytes(data)
        (snapshot / file.name).symlink_to(Path("..") / ".." / "blobs" / digest)
    return snapshot


def _staging(directory: Path) -> Path:
    _write_published(directory, "llada")
    # Room for the routine's default run: a prompt and 128 tokens.
    config = json.loads((directory / "config.json").read_text())
    config["max_sequence_length"] = 256
    (directory / "config.json").write_text(json.dumps(config))
    _shard(directory)
    _tokenizer(directory)
    return directory


# --- references recorded with the composed model ---------------------------------


def _inputs(case: str, generator: torch.Generator) -> dict[str, Any]:
    batch = 2 if case in ("m512b2", "pad", "chatpad") else 1
    length = {"s16": 16, "m16": 16, "m128": 24, "m512b2": 20}.get(case, 18)
    ids = torch.randint(0, VOCAB - 6, (batch, length), generator=generator)
    if case != "s16":
        ids[torch.rand(batch, length, generator=generator) < 0.4] = MASK
    mask = None
    if case in ("pad", "chatpad"):
        mask = torch.ones(batch, length, dtype=torch.long)
        mask[1, :5] = 0
        ids[1, :5] = PAD
    return {
        "input_ids": ids.tolist(),
        "attention_mask": None if mask is None else mask.tolist(),
    }


def _chat(tokenizer: PreTrainedTokenizerFast) -> dict[str, Any]:
    ids = []
    for messages in MESSAGES:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        ids.append(tokenizer(text, add_special_tokens=False)["input_ids"])
    return {"messages": MESSAGES, "input_ids": ids}


def _environment() -> dict[str, Any]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return {**environment("cpu"), **SDP_IN_CALL}
    finally:
        torch.set_num_threads(threads)


def _logits_reference(
    snapshot: Path, mode: str, cases: tuple[str, ...]
) -> dict[str, Any]:
    model = from_directory(NAME, snapshot, dtype=torch.float32)
    generator = torch.Generator().manual_seed(5)
    inputs = {case: _inputs(case, generator) for case in cases}
    logits = {}
    with torch.no_grad():
        for case, values in inputs.items():
            ids = torch.tensor(values["input_ids"])
            mask = values["attention_mask"]
            mask = None if mask is None else torch.tensor(mask)
            out = model.network(input_ids=ids, attention_mask=mask).logits
            logits[case] = summarise(out, mask)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(snapshot)
    return {
        "model": NAME,
        "repository": REPOSITORY,
        "revision": REVISION,
        "publisher_class": "LLaDAModelLM",
        "mode": mode,
        "dtype": "float32",
        "environment": _environment(),
        "chat": _chat(tokenizer),
        "inputs": inputs,
        "logits": logits,
    }


def _generation_reference(snapshot: Path, chat: dict[str, Any]) -> dict[str, Any]:
    model = from_directory(NAME, snapshot, dtype=torch.float32)
    runs = []
    for name in LLADA_RUNS:
        options = RUN_OPTIONS[name]
        if name in PADDED_RUNS:
            longest = max(len(ids) for ids in chat["input_ids"])
            rows = [[PAD] * (longest - len(ids)) + ids for ids in chat["input_ids"]]
            masks = [
                [0] * (longest - len(ids)) + [1] * len(ids) for ids in chat["input_ids"]
            ]
            prompts = [0, 1]
        else:
            rows, masks, prompts = [chat["input_ids"][0]], None, [0]
            masks = [[1] * len(rows[0])]
        seed = None if name == "defaults" else 7
        sampler, gen_length = plain_gate.sampler_of(options)
        prompt = torch.tensor(rows)
        out = sampler.sample(
            model,
            prompt_ids=prompt,
            attention_mask=torch.tensor(masks),
            seq_len=prompt.shape[1] + gen_length,
            generator=torch.Generator().manual_seed(seed or 0),
        )
        runs.append(
            {
                "name": name,
                "prompts": prompts,
                "seed": seed,
                "options": options,
                "input_ids": rows,
                "attention_mask": masks,
                "output_ids": out.tokens.tolist(),
            }
        )
    return {
        "model": NAME,
        "repository": REPOSITORY,
        "revision": REVISION,
        "routine": "the composed model of this test",
        "dtype": "float32",
        "environment": _environment(),
        "prompts": [messages[0]["content"] for messages in MESSAGES],
        "runs": runs,
    }


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value))


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The tiny checkpoint's staging files, its Hub cache, and the references
    of both modes, recorded once for the module (a directory with
    ``staging``, ``hub`` and ``references``)."""
    root = tmp_path_factory.mktemp("plain-gate")
    staging = _staging(root / "staging")
    snapshot = _cache(staging, root / "hub")
    references = root / "references"
    references.mkdir()
    cpu = _logits_reference(snapshot, "cpu", CPU_CASES)
    gpu = _logits_reference(snapshot, "gpu", GPU_CASES)
    _write(references / f"{NAME}.cpu.json", cpu)
    _write(references / f"{NAME}.gpu.json", gpu)
    _write(
        references / f"{NAME}.generation.json",
        _generation_reference(snapshot, gpu["chat"]),
    )
    yield root


def _copy(checkpoint: Path, tmp_path: Path) -> Path:
    """A copy of the module's checkpoint directory (the cache's links are
    relative, so they stay valid), for a test that changes it."""
    target = tmp_path / "copy"
    shutil.copytree(checkpoint, target, symlinks=True)
    return target


def _snapshot(root: Path, revision: str = REVISION) -> Path:
    return (
        root
        / "hub"
        / f"models--{REPOSITORY.replace('/', '--')}"
        / "snapshots"
        / revision
    )


def _gate(root: Path, mode: str = "cpu", **options: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "name": NAME,
        "revision": REVISION,
        "device": "cpu",
        "dtype": torch.float32,
        "references": root / "references",
        "mode": mode,
    }
    if mode == "gpu":
        # The GPU's conditions cannot hold on the CPU: the conditions of the
        # CPU mode stand in for them, so that the comparisons of the GPU mode
        # (more cases, the generation runs) are proven here.
        arguments["conditions"] = plain_gate.CPU_CONDITIONS
    arguments.update(options)
    weights = arguments.pop("weights", _snapshot(root))
    return plain_gate.run_gate(weights, **arguments)


def _verdicts(result: dict[str, Any], **match: Any) -> list[str]:
    return [
        item["verdict"]
        for item in result["comparisons"]
        if all(item.get(key) == value for key, value in match.items())
    ]


# --- the integrity of the cache ----------------------------------------------------


def test_a_snapshot_of_the_cache_is_checked_file_by_file(checkpoint: Path) -> None:
    integrity = weights_identity.check_cache_integrity(
        _snapshot(checkpoint), REPOSITORY, REVISION
    )
    assert integrity.intact, integrity.reason
    names = {file.name for file in (checkpoint / "staging").iterdir()}
    assert set(integrity.files) == names
    shards = {name for name in names if name.endswith(".safetensors")}
    assert len(shards) == 2
    for name, entry in integrity.files.items():
        data = (checkpoint / "staging" / name).read_bytes()
        algorithm = "sha256" if name in shards else "git-blob-sha1"
        blob = (
            hashlib.sha256(data).hexdigest() if name in shards else _git_blob_sha1(data)
        )
        assert entry == {
            "blob": blob,
            "blob_algorithm": algorithm,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }


def test_a_link_to_the_snapshot_is_followed(checkpoint: Path, tmp_path: Path) -> None:
    link = tmp_path / NAME
    link.symlink_to(_snapshot(checkpoint), target_is_directory=True)
    assert weights_identity.check_cache_integrity(link, REPOSITORY, REVISION).intact


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("shard_content", "differs from its blob name"),
        ("config_content", "differs from its blob name"),
        ("missing_shard", "1 file of the index is not in the snapshot"),
        ("plain_file", "is not a link into the cache's blobs"),
    ],
)
def test_a_changed_file_breaks_the_integrity(
    checkpoint: Path, tmp_path: Path, change: str, reason: str
) -> None:
    root = _copy(checkpoint, tmp_path)
    snapshot = _snapshot(root)
    if change == "shard_content":
        blob = (snapshot / "model-00001-of-00002.safetensors").resolve()
        data = bytearray(blob.read_bytes())
        data[-1] ^= 1
        blob.write_bytes(bytes(data))
    elif change == "config_content":
        blob = (snapshot / "config.json").resolve()
        blob.write_text(blob.read_text().replace('"n_layers": 2', '"n_layers": 3'))
    elif change == "missing_shard":
        (snapshot / "model-00002-of-00002.safetensors").unlink()
    else:
        target = (snapshot / "config.json").resolve()
        (snapshot / "config.json").unlink()
        shutil.copyfile(target, snapshot / "config.json")
    integrity = weights_identity.check_cache_integrity(snapshot, REPOSITORY, REVISION)
    assert not integrity.intact
    assert integrity.reason is not None and reason in integrity.reason


@pytest.mark.parametrize(
    ("repository", "revision"),
    [
        ("GSAI-ML/LLaDA-8B-Base", REVISION),
        (REPOSITORY, "0" * 40),
    ],
)
def test_another_repository_or_revision_is_not_the_layout(
    checkpoint: Path, repository: str, revision: str
) -> None:
    integrity = weights_identity.check_cache_integrity(
        _snapshot(checkpoint), repository, revision
    )
    assert not integrity.intact
    assert integrity.reason is not None and "laid out" in integrity.reason


def test_a_reason_names_no_path_from_the_index_or_the_snapshot(
    checkpoint: Path, tmp_path: Path
) -> None:
    """A name the index gives (a path to elsewhere) is counted, not named;
    an entry of the snapshot in a subdirectory is named by its final
    component only."""
    root = _copy(checkpoint, tmp_path)
    snapshot = _snapshot(root)
    index = (snapshot / "model.safetensors.index.json").resolve()
    original = index.read_text()
    content = json.loads(original)
    content["weight_map"]["extra"] = "../../private/dir/model.safetensors"
    index.write_text(json.dumps(content))
    integrity = weights_identity.check_cache_integrity(snapshot, REPOSITORY, REVISION)
    assert integrity.reason is not None and "private" not in integrity.reason
    assert "1 file of the index" in integrity.reason
    index.write_text(original)
    (snapshot / "private" / "dir").mkdir(parents=True)
    (snapshot / "private" / "dir" / "extra.txt").write_text("x")
    integrity = weights_identity.check_cache_integrity(snapshot, REPOSITORY, REVISION)
    assert integrity.reason is not None and "private" not in integrity.reason
    assert "extra.txt" in integrity.reason


def test_a_directory_outside_a_cache_is_not_the_layout(checkpoint: Path) -> None:
    integrity = weights_identity.check_cache_integrity(
        checkpoint / "staging", REPOSITORY, REVISION
    )
    assert not integrity.intact


# --- the planned comparisons --------------------------------------------------------


def test_the_gate_selection_is_complete() -> None:
    """Both entrances have every recorded case of the mode: the seven GPU
    cases, the tokenizer and the eight generation runs in both forms on the
    GPU, the three CPU cases and the tokenizer on the CPU; the plain entrance
    adds its loading check, every case's prediction and the loss of the chat
    prompts, compared with the composed entrance's."""
    gpu = plain_gate.planned_comparisons("gpu")
    cpu = plain_gate.planned_comparisons("cpu")
    for entrance in ("composed", "plain"):
        assert [k[2] for k in gpu if k[:2] == (entrance, "logits")] == list(GPU_CASES)
        assert [k[2] for k in cpu if k[:2] == (entrance, "logits")] == list(CPU_CASES)
        for planned in (gpu, cpu):
            assert [k for k in planned if k[:2] == (entrance, "tokenizer")] == [
                (entrance, "tokenizer", "chat", None)
            ]
        assert [k[2:] for k in gpu if k[:2] == (entrance, "generation")] == [
            (run, form) for run in LLADA_RUNS for form in ("loop", "step")
        ]
        assert not [k for k in cpu if k[1] == "generation"]
    for planned, cases in ((gpu, GPU_CASES), (cpu, CPU_CASES)):
        assert [k for k in planned if k[1] == "loading"] == [
            ("plain", "loading", "checkpoint", None)
        ]
        assert [k for k in planned if k[1] == "prediction"] == [
            ("plain", "prediction", case, None) for case in cases
        ]
        assert [k for k in planned if k[1] == "loss"] == [
            ("plain", "loss", case, None)
            for case in ("chat_0", "chat_1", "chat_padded")
        ]
    assert len(gpu) == len(set(gpu)) == 2 * (7 + 1 + 16) + 1 + 7 + 3
    assert len(cpu) == len(set(cpu)) == 2 * (3 + 1) + 1 + 3 + 3


# --- the gate on the tiny checkpoint ------------------------------------------------


@pytest.mark.parametrize("mode", ["cpu", "gpu"])
def test_the_gate_passes_when_the_plain_model_reproduces_the_references(
    checkpoint: Path, plain_auto: Register, mode: str
) -> None:
    plain_auto(register_plain_models)
    result = _gate(checkpoint, mode)
    assert result["verdict"] == "pass", [
        item for item in result["comparisons"] if item["verdict"] != "pass"
    ]
    keys = [
        (item["entrance"], item["kind"], item["case"], item["form"])
        for item in result["comparisons"]
    ]
    assert keys == plain_gate.planned_comparisons(mode)
    for item in result["comparisons"]:
        assert item["criterion"]
    assert result["cache_integrity"]["intact"]
    assert result["reproduction"]["references_reproduced"] is True
    assert "evidence" in result["reproduction"]["meaning"]
    assert result["reference_errors"] == []
    assert result["execution_errors"] == {"composed": None, "plain": None}
    assert result["loading"]["class"] == LLaDAModelLM.__name__
    for kind in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        assert result["loading"][kind] == []
    # Only the count of the error messages, whose text is not recorded.
    assert result["loading"]["error_msgs"] == 0
    # The references read: hashed, and not the repository's tracked files.
    for kind, entry in result["references"].items():
        data = (checkpoint / "references" / entry["file"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(data).hexdigest(), kind
        assert entry["tracked_at_commit"] is False, kind
    assert result["conditions"]["differences"] == {}
    assert result["mode"] == mode
    assert result["repository"] == REPOSITORY
    assert result["revision"] == REVISION
    # The SHA-256 of every file read, the shards included.
    staging = checkpoint / "staging"
    for file in staging.iterdir():
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        assert result["cache_integrity"]["files"][file.name]["sha256"] == digest


def test_the_relations_state_their_criterion_and_repeat_each_call(
    checkpoint: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    result = _gate(checkpoint)
    for kind in ("prediction", "loss"):
        for item in result["comparisons"]:
            if item["kind"] != kind:
                continue
            assert "bitwise" in item["criterion"]
            assert "same process" in item["criterion"]
            assert item["details"]["deterministic_algorithms"] is False
            for entrance in ("plain", "composed"):
                assert item["details"][entrance]["repeat_equal"] is True


def test_a_mismatch_whose_repeat_is_unstable_is_inconclusive(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain_auto(register_plain_models)
    predict = BoundMethod.predict

    def unstable(self: BoundMethod, *args: Any, **kwargs: Any) -> Any:
        out = predict(self, *args, **kwargs)
        assert out.logits is not None
        out.logits = out.logits + torch.rand_like(out.logits)
        return out

    monkeypatch.setattr(BoundMethod, "predict", unstable)
    result = _gate(checkpoint)
    items = [item for item in result["comparisons"] if item["kind"] == "prediction"]
    assert {item["verdict"] for item in items} == {"inconclusive"}
    for item in items:
        assert item["details"]["plain"]["repeat_equal"] is False
    assert result["verdict"] == "inconclusive"


def _relation_records(
    agree: bool, plain_stable: bool, composed_stable: bool
) -> dict[str, dict[str, Any]]:
    """Prediction summaries of every CPU case for both entrances, with the
    first results agreeing or not and each entrance's repeat stable or
    not."""
    records = {entrance: plain_gate._new_record() for entrance in ("composed", "plain")}
    for case in CPU_CASES:
        for entrance, stable in (
            ("plain", plain_stable),
            ("composed", composed_stable),
        ):
            digest = "a" if agree or entrance == "composed" else "b"
            records[entrance]["prediction"][case] = {
                "summary": {"logits": {"shape": [1], "dtype": "x", "sha256": digest}},
                "repeat_equal": stable,
            }
    return records


@pytest.mark.parametrize(
    ("agree", "plain_stable", "composed_stable", "expected"),
    [
        (True, True, True, "pass"),
        (False, True, True, "fail"),
        (True, False, True, "inconclusive"),
        (True, True, False, "inconclusive"),
        (True, False, False, "inconclusive"),
        (False, False, True, "inconclusive"),
        (False, True, False, "inconclusive"),
    ],
)
def test_a_relation_passes_only_when_both_repeats_are_stable_and_the_entrances_agree(
    agree: bool, plain_stable: bool, composed_stable: bool, expected: str
) -> None:
    records = _relation_records(agree, plain_stable, composed_stable)
    items = [
        item
        for item in plain_gate.relations(records, "cpu")
        if item["kind"] == "prediction"
    ]
    assert [item["verdict"] for item in items] == [expected] * len(CPU_CASES)
    for item in items:
        assert "unstable" in item["criterion"]
        if expected == "inconclusive":
            assert "repeat" in item["details"]["reason"]


def _command(
    root: Path,
    output: Path,
    *extra: str,
    references: Path | None = None,
    model: str | None = None,
) -> list[str]:
    return [
        "--model",
        model or str(_snapshot(root)),
        "--revision",
        REVISION,
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--references",
        str(references or root / "references"),
        "--output",
        str(output),
        *extra,
    ]


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # The command sets HF_HUB_OFFLINE before importing the Hub's library;
    # imported by the tests, the library read the test process's value.
    monkeypatch.setattr(plain_gate, "hub_offline", lambda: True)


def test_the_command_writes_the_result_and_exits_with_zero_on_a_pass(
    checkpoint: Path, plain_auto: Register, tmp_path: Path, offline: None
) -> None:
    plain_auto(register_plain_models)
    output = tmp_path / "result.json"
    status = plain_gate.main(_command(checkpoint, output))
    result = json.loads(output.read_text())
    assert status == 0
    assert result["verdict"] == "pass"
    assert not output.with_name(output.name + ".partial").exists()
    # Nothing about the machine beyond what the references record: no path.
    text = output.read_text()
    for path in (str(checkpoint), str(tmp_path), str(Path.home())):
        assert path not in text
    reference = json.loads((checkpoint / "references" / f"{NAME}.cpu.json").read_text())
    assert set(reference["environment"]) <= set(result["environment"])
    assert result["model_argument"] == "directory"


def test_the_command_refuses_an_existing_output(
    checkpoint: Path, tmp_path: Path, offline: None
) -> None:
    output = tmp_path / "result.json"
    output.write_text("earlier")
    with pytest.raises(SystemExit):
        plain_gate.main(_command(checkpoint, output))
    assert output.read_text() == "earlier"


def test_overwriting_removes_the_earlier_result_before_the_run(
    checkpoint: Path, tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "result.json"
    output.write_text("earlier")

    def crash(*_: Any, **__: Any) -> Any:
        assert not output.exists()
        raise RuntimeError("crashed")

    monkeypatch.setattr(plain_gate, "run_gate", crash)
    with pytest.raises(RuntimeError):
        plain_gate.main(_command(checkpoint, output, "--overwrite"))
    assert not output.exists()


@pytest.mark.parametrize("where", ["run", "write"])
def test_an_interrupted_run_leaves_no_result_and_no_partial_file(
    checkpoint: Path,
    plain_auto: Register,
    tmp_path: Path,
    offline: None,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
) -> None:
    plain_auto(register_plain_models)
    output = tmp_path / "out" / "result.json"

    def interrupt(*_: Any, **__: Any) -> Any:
        raise KeyboardInterrupt

    if where == "run":
        monkeypatch.setattr(plain_gate, "run_gate", interrupt)
    else:
        monkeypatch.setattr(plain_gate.os, "replace", interrupt)
    status = plain_gate.main(_command(checkpoint, output))
    assert status not in (0, 1)
    assert not output.exists()
    assert not output.with_name(output.name + ".partial").exists()


def _link(path: Path, target: Path, live: bool) -> None:
    if live:
        target.write_text("outside")
    path.symlink_to(target)


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("live", [False, True], ids=["dangling", "live"])
@pytest.mark.parametrize("which", ["output", "partial"])
def test_the_command_refuses_a_link_at_the_output_or_its_partial_file(
    checkpoint: Path,
    tmp_path: Path,
    offline: None,
    monkeypatch: pytest.MonkeyPatch,
    which: str,
    live: bool,
    overwrite: bool,
) -> None:
    """A symbolic link at either path is refused, ``--overwrite`` or not,
    before the run: neither the link nor its target is touched."""
    output = tmp_path / "out" / "result.json"
    output.parent.mkdir()
    path = output if which == "output" else plain_gate.partial_path(output)
    target = tmp_path / "elsewhere" / "target.json"
    target.parent.mkdir()
    _link(path, target, live)
    monkeypatch.setattr(plain_gate, "run_gate", _raising(AssertionError("ran")))
    extra = ("--overwrite",) if overwrite else ()
    with pytest.raises(SystemExit, match="link"):
        plain_gate.main(_command(checkpoint, output, *extra))
    assert path.is_symlink()
    if live:
        assert target.read_text() == "outside"
    else:
        assert not target.exists()


@pytest.mark.parametrize("live", [False, True], ids=["dangling", "live"])
def test_writing_never_follows_a_link_at_the_partial_file(
    tmp_path: Path, live: bool
) -> None:
    """A link made at the partial file after the command's check: the
    partial file is created exclusively, without following a link, so the
    writing fails and leaves the link and its target as they were."""
    output = tmp_path / "result.json"
    target = tmp_path / "elsewhere.json"
    _link(plain_gate.partial_path(output), target, live)
    with pytest.raises(OSError):
        plain_gate.write_json(output, {"verdict": "pass"})
    assert plain_gate.partial_path(output).is_symlink()
    assert not output.exists()
    if live:
        assert target.read_text() == "outside"
    else:
        assert not target.exists()


def test_writing_replaces_a_link_at_the_output_not_its_target(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    target = tmp_path / "elsewhere.json"
    _link(output, target, live=True)
    plain_gate.write_json(output, {"verdict": "pass"})
    assert not output.is_symlink()
    assert json.loads(output.read_text()) == {"verdict": "pass"}
    assert target.read_text() == "outside"


def test_a_repository_id_is_read_from_the_cache(checkpoint: Path) -> None:
    weights = plain_gate.resolve_weights(REPOSITORY, REVISION, cache=checkpoint / "hub")
    assert weights.resolve() == _snapshot(checkpoint).resolve()


# Files of the published repository that the gate never reads.
UNUSED = (".gitattributes", "README.md", "generation_config.json", "modeling_llada.py")


def _tree(root: Path, names: list[str]) -> None:
    """The cached tree listing of the revision, as the Hub's library writes
    it after a download, listing ``names``."""
    folder = root / "hub" / f"models--{REPOSITORY.replace('/', '--')}" / "trees"
    folder.mkdir(parents=True, exist_ok=True)
    files = {name: {"size": 1, "blob_id": "0" * 40} for name in names}
    (folder / f"{REVISION}.json").write_text(
        json.dumps({"format_version": 1, "files": files})
    )


def _listed(root: Path) -> list[str]:
    return sorted(path.name for path in _snapshot(root).iterdir())


@pytest.mark.parametrize(
    ("case", "resolves"),
    [
        ("complete", True),
        ("unused_missing", True),
        ("shard_missing", False),
        ("tokenizer_missing", False),
        ("tokenizer_missing_unlisted", False),
    ],
)
def test_a_repository_id_needs_only_the_files_the_gate_reads(
    checkpoint: Path, tmp_path: Path, case: str, resolves: bool
) -> None:
    """With the tree listing the library caches, a file the gate never
    reads may be absent; a file it reads may not (also when no listing is
    cached)."""
    root = _copy(checkpoint, tmp_path)
    snapshot = _snapshot(root)
    names = _listed(root)
    if case == "unused_missing":
        names += list(UNUSED)
    if case != "tokenizer_missing_unlisted":
        _tree(root, names)
    if case == "shard_missing":
        (snapshot / "model-00002-of-00002.safetensors").unlink()
    elif case.startswith("tokenizer_missing"):
        (snapshot / "tokenizer.json").unlink()
    if resolves:
        weights = plain_gate.resolve_weights(REPOSITORY, REVISION, cache=root / "hub")
        assert weights.resolve() == snapshot.resolve()
    else:
        with pytest.raises(plain_gate.WeightsUnavailable):
            plain_gate.resolve_weights(REPOSITORY, REVISION, cache=root / "hub")


def test_the_gate_reads_files_its_patterns_cover(checkpoint: Path) -> None:
    """The patterns of the lookup cover every file of the tiny checkpoint
    (which the gate passes with), the files the cache check requires, and
    the published single-file name; the unused published files are not
    covered."""
    from huggingface_hub.utils import filter_repo_objects

    covered = set(
        filter_repo_objects(
            [*_listed(checkpoint), "model.safetensors", *UNUSED],
            allow_patterns=list(plain_gate.GATE_FILES),
        )
    )
    assert set(_listed(checkpoint)) | {"model.safetensors"} == covered
    for name in plain_gate.REQUIRED_FILES:
        assert name in covered


def test_the_command_reads_a_repository_id_whose_unused_files_are_missing(
    checkpoint: Path,
    plain_auto: Register,
    tmp_path: Path,
    offline: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    _tree(root, _listed(root) + list(UNUSED))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(root / "hub"))
    output = tmp_path / "result.json"
    status = plain_gate.main(_command(root, output, model=REPOSITORY))
    result = json.loads(output.read_text())
    assert status == 0
    assert result["verdict"] == "pass"
    assert result["model_argument"] == "repository_id"


@pytest.mark.parametrize("case", ["not_cached", "shard_missing"])
def test_weights_that_cannot_be_resolved_give_a_result_of_comparisons_not_run(
    checkpoint: Path,
    plain_auto: Register,
    tmp_path: Path,
    offline: None,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    if case == "not_cached":
        cache = tmp_path / "empty-hub"
        cache.mkdir()
    else:
        _tree(root, _listed(root))
        (_snapshot(root) / "model-00002-of-00002.safetensors").unlink()
        cache = root / "hub"
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(cache))
    output = tmp_path / "result.json"
    status = plain_gate.main(_command(root, output, model=REPOSITORY))
    result = json.loads(output.read_text())
    assert status == 1
    assert result["verdict"] == "not_run"
    assert result["model_argument"] == "repository_id"
    assert result["skipped"]["reason"] == "weights_unavailable"
    assert {item["details"]["reason"] for item in result["comparisons"]} == {
        "weights_unavailable"
    }
    text = output.read_text()
    for part in (str(tmp_path), "model-00002", "IncompleteSnapshot", "LocalEntry"):
        assert part not in text


def _replace_tensor(root: Path, change: Callable[[dict[str, Tensor]], None]) -> None:
    """Rewrite the first shard with ``change`` applied, keeping the cache
    consistent (a new blob named by its digest; the index follows the
    names)."""
    snapshot = _snapshot(root)
    staging = root / "staging"
    shard = "model-00001-of-00002.safetensors"
    state = load_file(staging / shard)
    change(state)
    save_file(state, staging / shard)
    index = json.loads((staging / "model.safetensors.index.json").read_text())
    index["weight_map"] = {
        name: file for name, file in index["weight_map"].items() if file != shard
    } | dict.fromkeys(state, shard)
    (staging / "model.safetensors.index.json").write_text(json.dumps(index))
    shutil.rmtree(snapshot)
    _cache(staging, root / "hub")


def test_a_substituted_consistent_snapshot_keeps_its_integrity_but_does_not_pass(
    checkpoint: Path, plain_auto: Register, tmp_path: Path
) -> None:
    """Other weights stored as a consistent cache under the pinned revision:
    the cache is intact, and only the composed entrance's references reveal
    the substitution, so the plain entrance is inconclusive."""
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)

    def change(state: dict[str, Tensor]) -> None:
        name = sorted(state)[0]
        state[name] = state[name] + 1e-3

    _replace_tensor(root, change)
    result = _gate(root)
    assert result["cache_integrity"]["intact"]
    assert result["reproduction"]["references_reproduced"] is False
    assert set(_verdicts(result, entrance="composed", kind="logits")) == {"fail"}
    assert set(_verdicts(result, entrance="plain", kind="logits")) == {"inconclusive"}
    assert result["verdict"] == "inconclusive"


def test_an_extra_published_key_fails_the_loading(
    checkpoint: Path, plain_auto: Register, tmp_path: Path
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)

    def change(state: dict[str, Tensor]) -> None:
        state["model.transformer.blocks.0.extra.weight"] = torch.zeros(2)

    _replace_tensor(root, change)
    result = _gate(root)
    assert _verdicts(result, kind="loading") == ["fail"]
    assert result["loading"]["unexpected_keys"] == [
        "model.transformer.blocks.0.extra.weight"
    ]
    assert result["verdict"] == "fail"


def test_a_renamed_published_key_fails_the_loading(
    checkpoint: Path, plain_auto: Register, tmp_path: Path
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)

    def change(state: dict[str, Tensor]) -> None:
        name = next(name for name in sorted(state) if ".q_proj." in name)
        state[name.replace("q_proj", "query")] = state.pop(name)

    _replace_tensor(root, change)
    result = _gate(root)
    assert _verdicts(result, kind="loading") == ["fail"]
    assert result["loading"]["missing_keys"]
    assert result["verdict"] == "fail"


def test_an_absent_loading_info_list_is_not_taken_as_empty(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain_auto(register_plain_models)
    loader = plain_gate.AutoModel.from_pretrained

    def without_errors(*args: Any, **kwargs: Any) -> Any:
        model, info = loader(*args, **kwargs)
        del info["error_msgs"]
        return model, info

    monkeypatch.setattr(plain_gate.AutoModel, "from_pretrained", without_errors)
    result = _gate(checkpoint)
    assert _verdicts(result, kind="loading") == ["fail"]
    assert result["loading"]["error_msgs"] is None
    assert result["verdict"] == "fail"


def test_the_loading_records_key_names_and_only_a_count_of_error_messages(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain_auto(register_plain_models)
    loader = plain_gate.AutoModel.from_pretrained

    def with_errors(*args: Any, **kwargs: Any) -> Any:
        model, info = loader(*args, **kwargs)
        info["error_msgs"] = [f"cannot load: {SECRET}", "another"]
        info["mismatched_keys"] = {("model.lm_head.weight", (2, 3), (4, 3))}
        return model, info

    monkeypatch.setattr(plain_gate.AutoModel, "from_pretrained", with_errors)
    result = _gate(checkpoint)
    assert _verdicts(result, kind="loading") == ["fail"]
    assert result["loading"]["error_msgs"] == 2
    assert result["loading"]["mismatched_keys"] == ["model.lm_head.weight"]
    text = json.dumps(result)
    for part in ("4242", "/home/someone", "cannot load"):
        assert part not in text


def test_a_difference_of_the_plain_model_alone_fails(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain_auto(register_plain_models)
    forward = LLaDAModelLM.forward

    def scaled(self: LLaDAModelLM, *args: Any, **kwargs: Any) -> Any:
        out = forward(self, *args, **kwargs)
        assert out.logits is not None
        # Not a constant shift, which the log-softmax of the loss removes.
        out.logits = out.logits * (1 + 1e-3)
        return out

    monkeypatch.setattr(LLaDAModelLM, "forward", scaled)
    result = _gate(checkpoint, "gpu")
    assert set(_verdicts(result, entrance="composed")) == {"pass"}
    for kind in ("logits", "prediction", "loss"):
        assert set(_verdicts(result, entrance="plain", kind=kind)) == {"fail"}, kind
    assert _verdicts(result, kind="loading") == ["pass"]
    assert result["verdict"] == "fail"


def test_a_generation_of_the_plain_model_alone_that_differs_fails(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain_auto(register_plain_models)
    original = StepSampler.sample
    calls = {"plain": 0}

    def sample(self: StepSampler, model: Any, **kwargs: Any) -> Any:
        out = original(self, model, **kwargs)
        if isinstance(model, BoundMethod):
            calls["plain"] += 1
            out.tokens[0, -1] = (out.tokens[0, -1] + 1) % VOCAB
        return out

    monkeypatch.setattr(StepSampler, "sample", sample)
    result = _gate(checkpoint, "gpu")
    assert calls["plain"] == len(LLADA_RUNS)
    assert set(_verdicts(result, entrance="plain", kind="generation", form="step")) == {
        "fail"
    }
    assert set(_verdicts(result, entrance="plain", kind="generation", form="loop")) == {
        "pass"
    }
    assert set(_verdicts(result, entrance="composed")) == {"pass"}
    assert result["verdict"] == "fail"


# --- execution errors ---------------------------------------------------------------


SECRET = "GPU 0; 3.2 GiB held by process 4242; /home/someone/private/path"


def _raising(error: BaseException) -> Callable[..., Any]:
    def raising(*_: Any, **__: Any) -> Any:
        raise error

    return raising


def _assert_execution_error(item: dict[str, Any], kind: str) -> None:
    assert item["verdict"] == "not_run", item
    assert item["details"]["reason"] == "execution_error"
    assert set(item["details"]["error"]) == {"entrance", "type", "description"}
    assert item["details"]["error"]["type"].endswith(kind)


def test_running_out_of_memory_in_the_plain_entrance_is_not_a_failure(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain_auto(register_plain_models)
    monkeypatch.setattr(
        LLaDAModelLM, "forward", _raising(torch.OutOfMemoryError(SECRET))
    )
    result = _gate(checkpoint)
    assert set(_verdicts(result, entrance="composed")) == {"pass"}
    assert _verdicts(result, kind="loading") == ["pass"]
    for item in result["comparisons"]:
        if item["entrance"] == "plain" and item["kind"] != "loading":
            _assert_execution_error(item, "OutOfMemoryError")
    assert (
        result["execution_errors"]["plain"]["description"]
        == (plain_gate.ERROR_DESCRIPTIONS["out_of_memory"])
    )
    assert result["verdict"] == "not_run"
    text = json.dumps(result)
    for part in ("GPU 0", "4242", "/home/someone"):
        assert part not in text


def test_running_out_of_memory_in_the_composed_entrance_leaves_the_plain_inconclusive(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain_auto(register_plain_models)
    monkeypatch.setattr(LLaDAModel, "forward", _raising(torch.OutOfMemoryError(SECRET)))
    result = _gate(checkpoint)
    for item in result["comparisons"]:
        if item["entrance"] == "composed":
            _assert_execution_error(item, "OutOfMemoryError")
    assert set(_verdicts(result, entrance="plain", kind="logits")) == {"inconclusive"}
    for kind in ("prediction", "loss"):
        for item in result["comparisons"]:
            if item["kind"] == kind:
                _assert_execution_error(item, "OutOfMemoryError")
                assert item["details"]["error"]["entrance"] == "composed"
    assert result["verdict"] == "inconclusive"
    assert SECRET not in json.dumps(result)


def test_an_error_message_with_a_path_is_not_recorded(
    checkpoint: Path,
    plain_auto: Register,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plain_auto(register_plain_models)
    message = f"cannot read {tmp_path / 'private' / 'file.bin'}"
    monkeypatch.setattr(LLaDAModelLM, "forward", _raising(RuntimeError(message)))
    result = _gate(checkpoint)
    assert result["execution_errors"]["plain"] == {
        "entrance": "plain",
        "type": "builtins.RuntimeError",
        "description": plain_gate.ERROR_DESCRIPTIONS["exception"],
    }
    text = json.dumps(result)
    assert str(tmp_path) not in text
    assert "cannot read" not in text


def test_completed_cases_are_judged_when_a_later_call_raises(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plain loss raises from its third call (the first of the second
    case, each case being computed twice): every prediction and the first
    loss are judged, the other losses are execution errors."""
    plain_auto(register_plain_models)
    loss = DiffusionMethod.loss
    calls = {"count": 0}

    def failing(self: DiffusionMethod, *args: Any, **kwargs: Any) -> Any:
        calls["count"] += 1
        if calls["count"] >= 3:
            raise torch.OutOfMemoryError(SECRET)
        return loss(self, *args, **kwargs)

    monkeypatch.setattr(DiffusionMethod, "loss", failing)
    result = _gate(checkpoint)
    assert set(_verdicts(result, kind="prediction")) == {"pass"}
    assert _verdicts(result, kind="loss", case="chat_0") == ["pass"]
    for case in ("chat_1", "chat_padded"):
        (item,) = [
            item
            for item in result["comparisons"]
            if item["kind"] == "loss" and item["case"] == case
        ]
        _assert_execution_error(item, "OutOfMemoryError")
    assert result["verdict"] == "not_run"


def test_a_failed_first_entrance_releases_its_model_before_the_second_loads(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain_auto(register_plain_models)
    composed: list[weakref.ref[Any]] = []
    released: list[bool] = []
    load = plain_gate.from_directory
    load_plain = plain_gate._load_plain

    def loading(*args: Any, **kwargs: Any) -> Any:
        model = load(*args, **kwargs)
        composed.append(weakref.ref(model))
        return model

    def loading_plain(*args: Any, **kwargs: Any) -> Any:
        released.append(composed[0]() is None)
        return load_plain(*args, **kwargs)

    monkeypatch.setattr(plain_gate, "from_directory", loading)
    monkeypatch.setattr(plain_gate, "_load_plain", loading_plain)
    monkeypatch.setattr(LLaDAModel, "forward", _raising(torch.OutOfMemoryError(SECRET)))
    _gate(checkpoint)
    assert released == [True]


def test_the_attention_probe_restores_the_attention_function_when_the_call_raises(
    checkpoint: Path,
) -> None:
    original = F.scaled_dot_product_attention
    reference = json.loads((checkpoint / "references" / f"{NAME}.cpu.json").read_text())

    def forward(ids: Tensor, mask: Tensor | None) -> Tensor:
        query = torch.zeros(1, 1, 2, 4)
        F.scaled_dot_product_attention(query, query, query)
        raise RuntimeError("inside the call")

    with pytest.raises(RuntimeError):
        plain_gate.check_attention_flags(
            forward,
            [reference],
            reference["inputs"]["s16"],
            "cpu",
            plain_gate.CPU_CONDITIONS,
        )
    assert F.scaled_dot_product_attention is original


# --- what skips the comparisons ----------------------------------------------------


def test_a_changed_file_skips_every_comparison(
    checkpoint: Path, plain_auto: Register, tmp_path: Path
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    blob = (_snapshot(root) / "tokenizer.json").resolve()
    blob.write_text(blob.read_text() + " ")
    result = _gate(root)
    assert not result["cache_integrity"]["intact"]
    assert set(_verdicts(result)) == {"not_run"}
    assert {item["details"]["reason"] for item in result["comparisons"]} == {
        "cache_integrity"
    }
    assert result["verdict"] == "not_run"
    assert result["loading"] is None


def test_another_revision_skips_every_comparison(
    checkpoint: Path, plain_auto: Register, tmp_path: Path
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    other = "1" * 40
    _cache(root / "staging", root / "hub", revision=other)
    result = _gate(root, weights=_snapshot(root, other), revision=other)
    assert set(_verdicts(result)) == {"not_run"}
    assert {item["details"]["reason"] for item in result["comparisons"]} == {"revision"}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cpu_capability", "NONE"),
        ("threads", 2),
        ("mem_efficient_sdp", True),
        # The same value of another type is another setting.
        ("deterministic_algorithms", 0),
        ("threads", 1.0),
    ],
)
def test_an_environment_unlike_the_references_skips_the_comparisons(
    checkpoint: Path, plain_auto: Register, tmp_path: Path, field: str, value: Any
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    path = root / "references" / f"{NAME}.cpu.json"
    reference = json.loads(path.read_text())
    reference["environment"][field] = value
    path.write_text(json.dumps(reference))
    result = _gate(root)
    assert field in result["conditions"]["differences"]
    # The attention backends are read inside the call, after loading, so the
    # loading check has run then.
    verdicts = [
        item["verdict"] for item in result["comparisons"] if item["kind"] != "loading"
    ]
    assert set(verdicts) == {"not_run"}
    assert result["verdict"] == "not_run"


def test_a_dtype_unlike_the_references_skips_the_comparisons(
    checkpoint: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    result = _gate(checkpoint, dtype=torch.bfloat16)
    assert "dtype" in result["conditions"]["differences"]
    assert set(_verdicts(result)) == {"not_run"}


def _edit_reference(
    root: Path, kind: str, edit: Callable[[dict[str, Any]], Any]
) -> None:
    path = root / "references" / f"{NAME}.{kind}.json"
    reference = json.loads(path.read_text())
    edit(reference)
    path.write_text(json.dumps(reference))


def _reordered(mapping: dict[str, Any]) -> dict[str, Any]:
    names = list(mapping)
    return {name: mapping[name] for name in [names[1], names[0], *names[2:]]}


REFERENCE_EDITS: dict[str, tuple[str, Callable[[dict[str, Any]], Any]]] = {
    "missing_case": ("cpu", lambda r: r["logits"].pop("pad")),
    "extra_case": (
        "cpu",
        lambda r: (
            r["inputs"].update(extra=r["inputs"]["s16"]),
            r["logits"].update(extra=r["logits"]["s16"]),
        ),
    ),
    "reordered_cases": (
        "cpu",
        lambda r: (
            r.update(inputs=_reordered(r["inputs"])),
            r.update(logits=_reordered(r["logits"])),
        ),
    ),
    "short_chat": ("cpu", lambda r: r["chat"]["input_ids"].pop()),
    "missing_run": ("generation", lambda r: r["runs"].pop()),
    "extra_run": (
        "generation",
        lambda r: r["runs"].append(dict(r["runs"][0], name="x")),
    ),
    "duplicate_run": ("generation", lambda r: r["runs"].append(r["runs"][-1])),
    "reordered_runs": (
        "generation",
        lambda r: r.update(runs=[r["runs"][1], r["runs"][0], *r["runs"][2:]]),
    ),
}


@pytest.mark.parametrize("edit", list(REFERENCE_EDITS))
def test_a_reference_unlike_the_recorded_lists_is_refused_before_any_comparison(
    checkpoint: Path,
    plain_auto: Register,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edit: str,
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    kind, change = REFERENCE_EDITS[edit]
    mode = "cpu" if kind == "cpu" else "gpu"
    _edit_reference(root, kind, change)
    monkeypatch.setattr(
        plain_gate, "from_directory", _raising(AssertionError("loaded"))
    )
    result = _gate(root, mode)
    assert result["reference_errors"]
    assert set(_verdicts(result)) == {"not_run"}
    assert {item["details"]["reason"] for item in result["comparisons"]} == {
        "reference_invalid"
    }
    assert result["verdict"] == "not_run"


def test_a_reference_with_a_duplicate_key_is_refused(
    checkpoint: Path, plain_auto: Register, tmp_path: Path
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    path = root / "references" / f"{NAME}.cpu.json"
    text = path.read_text()
    # A second "s16" entry in the logits, which a plain JSON reading would
    # merge silently.
    first = text.index('"s16"', text.index('"logits"'))
    end = text.index('"m16"', first)
    path.write_text(text[:end] + text[first:end] + text[end:])
    result = _gate(root)
    assert any("duplicate" in error for error in result["reference_errors"])
    assert set(_verdicts(result)) == {"not_run"}


def _duplicate_secret(root: Path) -> None:
    path = root / "references" / f"{NAME}.cpu.json"
    text = path.read_text()
    key = json.dumps(SECRET)
    path.write_text(text[:-1] + f", {key}: 1, {key}: 2}}")


UNPLANNED_TEXT: dict[str, tuple[str, Callable[[Path], None]]] = {
    "unplanned_case": (
        "cpu",
        lambda root: _edit_reference(
            root,
            "cpu",
            lambda r: (
                r["inputs"].update({SECRET: r["inputs"]["s16"]}),
                r["logits"].update({SECRET: {}}),
            ),
        ),
    ),
    "unplanned_run": (
        "gpu",
        lambda root: _edit_reference(
            root, "generation", lambda r: r["runs"].append({"name": SECRET})
        ),
    ),
    "duplicate_key": ("cpu", _duplicate_secret),
    "repository": (
        "cpu",
        lambda root: _edit_reference(
            root, "cpu", lambda r: r.update(repository=SECRET)
        ),
    ),
}


@pytest.mark.parametrize("edit", list(UNPLANNED_TEXT))
def test_text_of_a_reference_is_not_recorded_unless_it_is_a_planned_name(
    checkpoint: Path, plain_auto: Register, tmp_path: Path, edit: str
) -> None:
    """The reference's errors and the skip are fixed descriptions, naming a
    case or a run only when it is one of the plan (an unplanned one is
    counted)."""
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    mode, change = UNPLANNED_TEXT[edit]
    change(root)
    result = _gate(root, mode)
    assert result["verdict"] == "not_run"
    assert result["repository"] == REPOSITORY
    text = json.dumps(result)
    for part in ("4242", "/home/someone", "GPU 0"):
        assert part not in text
    if edit.startswith("unplanned"):
        assert any("1 not planned" in error for error in result["reference_errors"])


@pytest.mark.parametrize("problem", ["missing", "directory", "not_json"])
def test_an_unreadable_reference_gives_a_result_of_comparisons_not_run(
    checkpoint: Path,
    plain_auto: Register,
    tmp_path: Path,
    offline: None,
    problem: str,
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    path = root / "references" / f"{NAME}.cpu.json"
    path.unlink()
    if problem == "directory":
        path.mkdir()
    elif problem == "not_json":
        path.write_text("{")
    output = tmp_path / "result.json"
    status = plain_gate.main(_command(root, output))
    result = json.loads(output.read_text())
    assert status == 1
    assert result["skipped"]["reason"] == "reference_invalid"
    assert {item["details"]["reason"] for item in result["comparisons"]} == {
        "reference_invalid"
    }
    expected = hashlib.sha256(b"{").hexdigest() if problem == "not_json" else None
    assert result["references"]["cpu"]["sha256"] == expected
    assert result["references"]["cpu"]["tracked_at_commit"] is False


@pytest.mark.parametrize("content", ["null", "[]", "3", '"text"'])
def test_a_reference_that_is_not_an_object_gives_a_result_of_comparisons_not_run(
    checkpoint: Path,
    plain_auto: Register,
    tmp_path: Path,
    offline: None,
    content: str,
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    (root / "references" / f"{NAME}.cpu.json").write_text(content)
    output = tmp_path / "result.json"
    status = plain_gate.main(_command(root, output))
    result = json.loads(output.read_text())
    assert status == 1
    assert result["skipped"]["reason"] == "reference_invalid"
    assert {item["details"]["reason"] for item in result["comparisons"]} == {
        "reference_invalid"
    }


def test_git_is_run_without_optional_locks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``git status`` would otherwise refresh and write the index."""
    seen: list[dict[str, str] | None] = []
    run = subprocess.run

    def recording(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("env"))
        return run(*args, **kwargs)

    monkeypatch.setattr(plain_gate.subprocess, "run", recording)
    plain_gate.code_state()
    path = plain_gate.REFERENCES / f"{NAME}.cpu.json"
    plain_gate.tracked_at_commit(path, path.read_bytes())
    assert len(seen) == 3
    for env in seen:
        assert env is not None and env["GIT_OPTIONAL_LOCKS"] == "0"


def test_the_registered_references_are_the_tracked_files_at_the_commit(
    tmp_path: Path,
) -> None:
    path = plain_gate.REFERENCES / f"{NAME}.cpu.json"
    data = path.read_bytes()
    assert plain_gate.tracked_at_commit(path, data) is True
    assert plain_gate.tracked_at_commit(path, data + b"\n") is False
    copy = tmp_path / path.name
    copy.write_bytes(data)
    assert plain_gate.tracked_at_commit(copy, data) is False


@pytest.mark.parametrize(
    "verdicts",
    [
        (["pass", "fail", "not_run", "inconclusive"], "fail"),
        (["pass", "not_run", "inconclusive"], "inconclusive"),
        (["pass", "not_run"], "not_run"),
        (["pass", "pass"], "pass"),
        ([], "not_run"),
    ],
)
def test_the_overall_verdict_follows_the_order_of_the_plan(
    verdicts: tuple[list[str], str],
) -> None:
    items, expected = verdicts
    assert plain_gate.overall([{"verdict": v} for v in items]) == expected


def test_the_command_exits_non_zero_unless_everything_passes(
    checkpoint: Path, plain_auto: Register, tmp_path: Path, offline: None
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    _edit_reference(root, "cpu", lambda r: r["environment"].update(threads=2))
    output = tmp_path / "result.json"
    status = plain_gate.main(_command(root, output))
    assert status == 1
    assert json.loads(output.read_text())["verdict"] == "not_run"


def test_the_command_refuses_to_run_online(checkpoint: Path, tmp_path: Path) -> None:
    """In a process whose environment asks the Hub's library to go online,
    the command refuses before reading anything and writes no result."""
    output = tmp_path / "result.json"
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in ("HF_HUB_OFFLINE", "PYTHONPATH")
    }
    environment.update(HF_HUB_OFFLINE="0", CUDA_VISIBLE_DEVICES="")
    process = subprocess.run(
        [sys.executable, str(Path(plain_gate.__file__)), *_command(checkpoint, output)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 1, process.stderr
    assert "HF_HUB_OFFLINE" in process.stderr
    assert not output.exists()


def test_every_loading_is_local_and_never_trusts_remote_code(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every ``from_pretrained`` of the harness, the composed entrance's
    included, is given ``trust_remote_code=False`` and
    ``local_files_only=True``."""
    plain_auto(register_plain_models)
    seen: list[dict[str, Any]] = []
    real = plain_gate.from_pretrained_options

    def recording(**options: Any) -> dict[str, Any]:
        values = real(**options)
        seen.append(values)
        return values

    monkeypatch.setattr(plain_gate, "from_pretrained_options", recording)
    assert _gate(checkpoint)["verdict"] == "pass"
    # The composed model and tokenizer, the plain model and tokenizer.
    assert len(seen) == 4
    for options in seen:
        assert options["trust_remote_code"] is False
        assert options["local_files_only"] is True
