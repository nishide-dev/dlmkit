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
and fails (exit status non-zero) when a weight, a key, a file, the revision,
the environment or the plain model's computation is wrong, or when the
composed entrance does not reproduce the references (inconclusive). What it
does not establish: anything about the real checkpoint's numbers, the GPU
environment, the six-shard loading of the real files, or memory.
"""

import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from torch import Tensor
from transformers import PreTrainedTokenizerFast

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


# --- the identity of the files ------------------------------------------------------


def test_a_snapshot_of_the_cache_is_verified_file_by_file(checkpoint: Path) -> None:
    identity = weights_identity.verify_snapshot(
        _snapshot(checkpoint), REPOSITORY, REVISION
    )
    assert identity.verified, identity.reason
    names = {file.name for file in (checkpoint / "staging").iterdir()}
    assert set(identity.files) == names
    shards = {name for name in names if name.endswith(".safetensors")}
    assert len(shards) == 2
    for name, entry in identity.files.items():
        algorithm = "sha256" if name in shards else "git-blob-sha1"
        assert entry["algorithm"] == algorithm
        data = (checkpoint / "staging" / name).read_bytes()
        expected = (
            hashlib.sha256(data).hexdigest() if name in shards else _git_blob_sha1(data)
        )
        assert entry["digest"] == expected
        assert entry["size"] == len(data)


def test_a_link_to_the_snapshot_is_followed(checkpoint: Path, tmp_path: Path) -> None:
    link = tmp_path / NAME
    link.symlink_to(_snapshot(checkpoint), target_is_directory=True)
    assert weights_identity.verify_snapshot(link, REPOSITORY, REVISION).verified


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("shard_content", "differs from its blob name"),
        ("config_content", "differs from its blob name"),
        ("missing_shard", "model-00002-of-00002.safetensors"),
        ("plain_file", "is not a link into the cache's blobs"),
    ],
)
def test_a_changed_file_is_not_verified(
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
    identity = weights_identity.verify_snapshot(snapshot, REPOSITORY, REVISION)
    assert not identity.verified
    assert identity.reason is not None and reason in identity.reason


@pytest.mark.parametrize(
    ("repository", "revision"),
    [
        ("GSAI-ML/LLaDA-8B-Base", REVISION),
        (REPOSITORY, "0" * 40),
    ],
)
def test_another_repository_or_revision_is_not_verified(
    checkpoint: Path, repository: str, revision: str
) -> None:
    identity = weights_identity.verify_snapshot(
        _snapshot(checkpoint), repository, revision
    )
    assert not identity.verified
    assert identity.reason is not None and "snapshot" in identity.reason


def test_a_directory_outside_a_cache_is_not_verified(checkpoint: Path) -> None:
    identity = weights_identity.verify_snapshot(
        checkpoint / "staging", REPOSITORY, REVISION
    )
    assert not identity.verified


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
    assert result["identity"]["verified"]
    assert result["loading"]["class"] == LLaDAModelLM.__name__
    for kind in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert result["loading"][kind] == []
    assert result["conditions"]["differences"] == {}
    assert result["mode"] == mode
    assert result["repository"] == REPOSITORY
    assert result["revision"] == REVISION


def test_the_command_writes_the_result_and_exits_with_zero_on_a_pass(
    checkpoint: Path,
    plain_auto: Register,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain_auto(register_plain_models)
    # The command sets HF_HUB_OFFLINE before importing the Hub's library;
    # imported by the tests, the library read the test process's value.
    monkeypatch.setattr(plain_gate, "hub_offline", lambda: True)
    output = tmp_path / "result.json"
    status = plain_gate.main(
        [
            "--model",
            str(_snapshot(checkpoint)),
            "--revision",
            REVISION,
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--references",
            str(checkpoint / "references"),
            "--output",
            str(output),
        ]
    )
    result = json.loads(output.read_text())
    assert status == 0
    assert result["verdict"] == "pass"
    # Nothing about the machine beyond what the references record: no path.
    text = output.read_text()
    for path in (str(checkpoint), str(tmp_path), str(Path.home())):
        assert path not in text
    reference = json.loads((checkpoint / "references" / f"{NAME}.cpu.json").read_text())
    assert set(reference["environment"]) <= set(result["environment"])


def test_a_repository_id_is_read_from_the_cache(checkpoint: Path) -> None:
    weights = plain_gate.resolve_weights(REPOSITORY, REVISION, cache=checkpoint / "hub")
    assert weights.resolve() == _snapshot(checkpoint).resolve()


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


def test_a_wrong_weight_fails_both_entrances_and_the_plain_one_is_inconclusive(
    checkpoint: Path, plain_auto: Register, tmp_path: Path
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)

    def change(state: dict[str, Tensor]) -> None:
        name = sorted(state)[0]
        state[name] = state[name] + 1e-3

    _replace_tensor(root, change)
    result = _gate(root)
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


def test_a_difference_of_the_plain_model_alone_fails(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain_auto(register_plain_models)
    forward = LLaDAModelLM.forward

    def shifted(self: LLaDAModelLM, *args: Any, **kwargs: Any) -> Any:
        out = forward(self, *args, **kwargs)
        assert out.logits is not None
        # Not a constant shift, which the log-softmax of the loss removes.
        out.logits = out.logits * (1 + 1e-3)
        return out

    monkeypatch.setattr(LLaDAModelLM, "forward", shifted)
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
        if not hasattr(model, "network") or isinstance(model.network, LLaDAModelLM):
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


def test_a_changed_file_skips_every_comparison(
    checkpoint: Path, plain_auto: Register, tmp_path: Path
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    blob = (_snapshot(root) / "tokenizer.json").resolve()
    blob.write_text(blob.read_text() + " ")
    result = _gate(root)
    assert not result["identity"]["verified"]
    assert set(_verdicts(result)) == {"not_run"}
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
    assert not result["identity"]["verified"]
    assert set(_verdicts(result)) == {"not_run"}


@pytest.mark.parametrize(
    ("field", "value"),
    [("cpu_capability", "NONE"), ("threads", 2), ("mem_efficient_sdp", True)],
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


def test_a_reference_without_a_recorded_case_fails(
    checkpoint: Path, plain_auto: Register, tmp_path: Path
) -> None:
    plain_auto(register_plain_models)
    root = _copy(checkpoint, tmp_path)
    path = root / "references" / f"{NAME}.cpu.json"
    reference = json.loads(path.read_text())
    del reference["logits"]["pad"]
    path.write_text(json.dumps(reference))
    result = _gate(root)
    assert result["verdict"] != "pass"
    assert _verdicts(result, entrance="plain", kind="logits", case="pad") != ["pass"]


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
    checkpoint: Path,
    plain_auto: Register,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain_auto(register_plain_models)
    # The command sets HF_HUB_OFFLINE before importing the Hub's library;
    # imported by the tests, the library read the test process's value.
    monkeypatch.setattr(plain_gate, "hub_offline", lambda: True)
    root = _copy(checkpoint, tmp_path)
    path = root / "references" / f"{NAME}.cpu.json"
    reference = json.loads(path.read_text())
    reference["environment"]["threads"] = 2
    path.write_text(json.dumps(reference))
    output = tmp_path / "result.json"
    status = plain_gate.main(
        [
            "--model",
            str(_snapshot(root)),
            "--revision",
            REVISION,
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--references",
            str(root / "references"),
            "--output",
            str(output),
        ]
    )
    assert status != 0
    assert json.loads(output.read_text())["verdict"] == "not_run"


def test_the_command_refuses_to_run_online(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plain_gate, "hub_offline", lambda: False)
    with pytest.raises(SystemExit):
        plain_gate.main(
            [
                "--model",
                REPOSITORY,
                "--revision",
                REVISION,
                "--device",
                "cpu",
                "--dtype",
                "float32",
                "--output",
                os.devnull,
            ]
        )


def test_the_loading_never_trusts_remote_code(
    checkpoint: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every ``from_pretrained`` of the harness is given
    ``trust_remote_code=False`` and ``local_files_only=True``."""
    plain_auto(register_plain_models)
    seen: list[dict[str, Any]] = []
    real = plain_gate.from_pretrained_options

    def recording(**options: Any) -> dict[str, Any]:
        values = real(**options)
        seen.append(values)
        return values

    monkeypatch.setattr(plain_gate, "from_pretrained_options", recording)
    assert _gate(checkpoint)["verdict"] == "pass"
    assert len(seen) >= 3
    for options in seen:
        assert options["trust_remote_code"] is False
        assert options["local_files_only"] is True
