"""``plain_gate_diffusion_gemma.py`` proven on the CPU with a tiny random
checkpoint in the publisher's layout: every registered comparison is planned
and made, a wrapper that computes otherwise fails, what raises is not run,
and what is refused before loading. Nothing here uses a GPU or the published
files, and the CPU stands for both devices, so the split over two devices is
only checked by the device map."""

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import GemmaTokenizer

from dlmkit.models.diffusion_gemma._plain_modeling import DiffusionGemmaWrapper
from tests.models.ports import compare_diffusion_gemma as compare
from tests.models.ports import diffusion_gemma_validation as v
from tests.models.ports import generate_diffusion_gemma_references as ref
from tests.models.ports import plain_gate
from tests.models.ports import plain_gate_diffusion_gemma as entry
from tests.models.ports import plain_gate_families as gate
from tests.models.ports.test_diffusion_gemma import C
from tests.support.published import checkpoints

SECRET = "/a/path/that/must/not/be/written"
TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}<turn>{{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}<turn>{% endif %}"
)


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("gemma")
    ref.write_tiny(root)
    letters = sorted(
        {c for t in (*v.QUESTIONS.values(), *v.PASSAGES.values()) for c in t}
    )
    names = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<turn>", "▁", *letters]
    vocab = {name: i for i, name in enumerate(dict.fromkeys(names))}
    tokenizer = GemmaTokenizer(vocab=vocab, merges=[])
    tokenizer.chat_template = TEMPLATE
    tokenizer.save_pretrained(root)
    yield root


@pytest.fixture
def run(
    weights: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[], dict[str, Any]]]:
    config = json.loads((weights / "generation_config.json").read_text())
    record = {"generation_config": config, "canvas_length": C}
    # The preset has the published settings; the tiny checkpoint, others.
    monkeypatch.setattr(
        entry, "diffusion_gemma_sampler", lambda: compare.sampler_for(record, 1, True)
    )
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield lambda: entry.run_gate(
        weights,
        revision=v.REVISION,
        placed=["cpu", "cpu"],
        scratch=tmp_path,
        tiny=True,
        first_layers=2,
    )
    torch.set_num_threads(threads)


def _verdicts(result: dict[str, Any], **fields: str) -> set[str]:
    return {
        item["verdict"]
        for item in result["comparisons"]
        if all(item[name] == value for name, value in fields.items())
    }


def test_the_registered_comparisons_are_planned() -> None:
    planned = entry.planned_comparisons()
    counts = Counter(kind for _, kind, _, _ in planned)
    assert counts == {
        "loading": 1,
        "tokenizer": 1,
        "sampler": 1,
        "logits": 240,
        "generation": 12,
    }
    assert len(planned) == len(set(planned))
    assert set(counts) == set(entry.CRITERIA)


def test_the_checkpoint_is_the_known_one() -> None:
    known = checkpoints()[v.NAME]
    assert (known.repository, known.revision) == (v.REPOSITORY, v.REVISION)
    assert known.format == gate.DIFFUSION_GEMMA


def test_the_wrapper_passes_and_leaves_nothing(
    run: Callable[[], dict[str, Any]], tmp_path: Path
) -> None:
    result = run()
    assert result["execution_errors"] == {}
    bad = [i for i in result["comparisons"] if i["verdict"] != "pass"]
    assert bad == []
    assert [plain_gate._key(i) for i in result["comparisons"]] == (
        entry.planned_comparisons()
    )
    assert result["verdict"] == gate.NOT_AUTHORITATIVE
    assert len(result["not_judged"]) == 24 + 2
    assert {item["form"] for item in result["not_judged"]} == {"uncached"}
    probes = result["observations"]["determinism"]
    assert len(probes["upstream"]) == 2 and len(probes["plain"]) == 1
    assert set(result["placement"]["device_map"].values()) == {"first", "second"}
    assert list(tmp_path.iterdir()) == []
    assert str(tmp_path) not in json.dumps(result)


def test_a_wrapper_that_computes_otherwise_fails(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    forward = DiffusionGemmaWrapper.forward

    def moved(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = forward(self, *args, **kwargs)
        assert out.logits is not None
        out.logits[..., 3] += 1.0
        return out

    monkeypatch.setattr(DiffusionGemmaWrapper, "forward", moved)
    result = run()
    assert _verdicts(result, kind="logits") == {"fail"}
    assert _verdicts(result, kind="loading") == {"pass"}
    assert result["verdict"] == "fail"


def test_a_case_that_raises_is_not_run_and_its_message_not_written(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    compare_case = compare.compare_case
    broken = v.LOGITS_CASES[1].name

    def raising(model: Any, case: Any, *args: Any) -> Any:
        if case["name"] == broken:
            raise SystemExit(SECRET)
        return compare_case(model, case, *args)

    monkeypatch.setattr(compare, "compare_case", raising)
    result = run()
    for item in result["comparisons"]:
        of_the_case = item["case"].split("/")[0] == broken and item["kind"] == "logits"
        assert item["verdict"] == ("not_run" if of_the_case else "pass")
    assert list(result["execution_errors"]) == [f"logits/{broken}"]
    assert result["verdict"] == "not_run"
    assert SECRET not in json.dumps(result)
    assert list(tmp_path.iterdir()) == []


def test_a_probe_that_raises_leaves_no_pass(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def raising(*_: Any) -> Any:
        raise RuntimeError(SECRET)

    monkeypatch.setattr(ref, "determinism", raising)
    result = run()
    assert {i["verdict"] for i in result["comparisons"]} == {"pass"}
    assert result["verdict"] == "not_run"


def test_a_misplaced_model_is_not_compared(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(entry, "placement_problems", lambda *_: ["tensor x"])
    result = run()
    assert _verdicts(result, kind="loading") == {"fail"}
    for kind in ("logits", "generation"):
        assert _verdicts(result, kind=kind) == {"not_run"}
    assert result["verdict"] == "fail"


def test_a_tensor_a_map_entry_or_a_hook_off_the_gpus_is_a_problem() -> None:
    placed = [0, 1]
    model: Any = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
    assert entry.placement_problems(model, placed) == ["tensor 0.weight"]
    assert entry.placement_problems(model, ["cpu"]) == []
    with torch.device("meta"):
        meta = torch.nn.Linear(2, 2, bias=False)
    assert entry.placement_problems(meta, ["cpu"]) == ["tensor weight"]
    model.hf_device_map = {"0": "disk", "1": "cpu", "2": 1}
    assert entry.placement_problems(model, ["cpu"]) == ["device map 0", "device map 2"]
    del model.hf_device_map

    class Hook:
        offload = True

    class Several:
        hooks = (object(), Hook())

    model[0]._hf_hook = Several()
    assert entry.placement_problems(model, ["cpu"]) == ["offloaded 0"]


def _snapshot(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A Hub cache's snapshot with one small weight file, pinned as the
    checkpoint's."""
    folder = root / "models--google--diffusiongemma-26B-A4B-it"
    snapshot = folder / "snapshots" / v.REVISION
    snapshot.mkdir(parents=True)
    (folder / "blobs").mkdir()
    for name, data in (("model.safetensors", b"weights"), ("config.json", b"{}")):
        digest = (
            hashlib.sha256(data).hexdigest()
            if name.endswith(".safetensors")
            else hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        )
        (folder / "blobs" / digest).write_bytes(data)
        (snapshot / name).symlink_to(folder / "blobs" / digest)
    pinned = {"model.safetensors": (hashlib.sha256(b"weights").hexdigest(), 7)}
    monkeypatch.setattr(v, "WEIGHT_FILES", pinned)
    return snapshot


def test_the_weights_are_the_pinned_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _snapshot(tmp_path, monkeypatch)
    assert entry.check_files(snapshot).intact
    monkeypatch.setattr(v, "WEIGHT_FILES", {"model.safetensors": ("0" * 64, 7)})
    found = entry.check_files(snapshot)
    assert (found.intact, found.reason) == (
        False,
        "the safetensors files are not the pinned ones",
    )
    assert not entry.check_files(tmp_path).intact


@pytest.mark.parametrize(
    ("revision", "reason"), [("0" * 40, "revision"), (v.REVISION, "cache_integrity")]
)
def test_other_files_load_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, revision: str, reason: str
) -> None:
    def raising(*_: Any) -> Any:
        raise AssertionError("loaded")

    monkeypatch.setattr(ref, "load_publisher", raising)
    result = entry.run_gate(
        tmp_path, revision=revision, placed=["cpu", "cpu"], scratch=tmp_path
    )
    assert result["skipped"]["reason"] == reason
    assert _verdicts(result) == {"not_run"}
    assert result["verdict"] == "not_run"


@pytest.mark.parametrize("visible", [0, 1, 3])
def test_the_command_needs_two_gpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, visible: int
) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    command = ["--model", "x", "--revision", v.REVISION]
    with pytest.raises(SystemExit, match="exactly 2"):
        entry.main([*command, "--output", str(tmp_path / "result.json")])


def test_a_lost_device_leaves_a_result_and_ends_the_comparisons(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """After some CUDA errors every later call raises, the release of the
    cached memory too: what was found is kept and the rest is not run."""
    compare_case = compare.compare_case
    lost: list[str] = []

    def failing(model: Any, case: Any, *args: Any) -> Any:
        if case["name"] == v.LOGITS_CASES[1].name:
            lost.append(case["name"])
            raise RuntimeError(SECRET)
        return compare_case(model, case, *args)

    def empty_cache() -> None:
        if lost:
            raise RuntimeError(SECRET)

    monkeypatch.setattr(compare, "compare_case", failing)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    result = run()
    first = v.LOGITS_CASES[0].name
    for item in result["comparisons"]:
        found = item["case"].split("/")[0] == first or item["kind"] in (
            "loading",
            "tokenizer",
            "sampler",
        )
        assert item["verdict"] == ("pass" if found else "not_run")
    assert result["verdict"] == "not_run"
    assert lost == [v.LOGITS_CASES[1].name]
    assert result["device_lost"] is True
    assert SECRET not in json.dumps(result)


@pytest.mark.parametrize("value", [None, "0", "1"])
def test_synchronous_launches_are_recorded_and_not_authoritative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    """The registered comparison was not recorded to run with them, and they
    can hide an error of the default launches."""
    if value is None:
        monkeypatch.delenv("CUDA_LAUNCH_BLOCKING", raising=False)
    else:
        monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", value)
    result = entry.run_gate(
        None, revision=v.REVISION, placed=["cpu", "cpu"], scratch=tmp_path
    )
    assert result["torch_settings"]["cuda_launch_blocking"] == value
    reason = "CUDA_LAUNCH_BLOCKING is set"
    assert (reason in result["not_authoritative_because"]) == (value == "1")
