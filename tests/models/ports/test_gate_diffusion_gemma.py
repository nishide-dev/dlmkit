"""``published_gate_diffusion_gemma.py`` proven on the CPU with a tiny random
checkpoint in the publisher's layout: every registered comparison is planned
and made, a class that computes otherwise fails, what raises is not run,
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

from dlmkit.models import DiffusionGemmaForBlockDiffusion as OwnDiffusionGemma
from tests.models.ports import compare_diffusion_gemma as compare
from tests.models.ports import diffusion_gemma_validation as v
from tests.models.ports import generate_diffusion_gemma_references as ref
from tests.models.ports import published_gate
from tests.models.ports import published_gate_diffusion_gemma as entry
from tests.models.ports import published_gate_families as gate
from tests.models.ports.test_diffusion_gemma import C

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
    known = published_gate.KNOWN[v.NAME]
    assert (known["repository"], known["revision"]) == (v.REPOSITORY, v.REVISION)
    assert v.NAME == gate.DIFFUSION_GEMMA


def test_the_class_passes_and_leaves_nothing(
    run: Callable[[], dict[str, Any]], tmp_path: Path
) -> None:
    result = run()
    assert result["execution_errors"] == {}
    bad = [i for i in result["comparisons"] if i["verdict"] != "pass"]
    assert bad == []
    assert [published_gate._key(i) for i in result["comparisons"]] == (
        entry.planned_comparisons()
    )
    assert result["verdict"] == gate.NOT_AUTHORITATIVE
    assert len(result["not_judged"]) == 24 + 2
    assert {item["form"] for item in result["not_judged"]} == {"uncached"}
    probes = result["observations"]["determinism"]
    assert len(probes["upstream"]) == 2 and len(probes["publisher_named"]) == 1
    assert set(result["placement"]["device_map"].values()) == set(entry.ROLES)
    assert list(tmp_path.iterdir()) == []
    assert str(tmp_path) not in json.dumps(result)


def test_a_class_that_computes_otherwise_fails(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    forward = OwnDiffusionGemma.forward

    def moved(self: Any, *args: Any, **kwargs: Any) -> Any:
        out: Any = forward(self, *args, **kwargs)
        # Only DLMKit's call: the reference is transformers' own.
        if kwargs.get("timestep") is not None:
            assert out.logits is not None
            out.logits[..., 3] += 1.0
        return out

    monkeypatch.setattr(OwnDiffusionGemma, "forward", moved)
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


@pytest.mark.parametrize("earlier", ["pass", "fail"])
@pytest.mark.parametrize("lost", [False, True])
def test_what_a_case_compared_before_it_raised_is_kept(
    run: Callable[[], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    earlier: str,
    lost: bool,
) -> None:
    """The third call of a case raises after two were compared: their
    verdicts stay, a failure among them included, and only the others of the
    case are not run. A failure decides the overall verdict."""
    broken = v.LOGITS_CASES[1].name
    predict = compare.predict_to_cpu
    current: list[str] = []
    calls: list[str] = []
    raised: list[bool] = []
    run_case = ref.run_case

    def noted(model: Any, case: Any, *args: Any) -> Any:
        current[:] = [case.name]
        return run_case(model, case, *args)

    def predicted(*args: Any) -> Any:
        if current != [broken]:
            return predict(*args)
        calls.append(broken)
        # Two forms of each call.
        if len(calls) == 5:
            raised.append(True)
            raise RuntimeError(SECRET)
        found = predict(*args)
        if earlier == "fail" and len(calls) == 1:
            found["noise-1.0.canvas"] = found["noise-1.0.canvas"] + 1.0
        return found

    def empty_cache() -> None:
        if raised and lost:
            raise RuntimeError(SECRET)

    monkeypatch.setattr(ref, "run_case", noted)
    monkeypatch.setattr(compare, "predict_to_cpu", predicted)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    result = run()
    of_the_case = {
        (item["case"].split("/")[1], item["form"]): item["verdict"]
        for item in result["comparisons"]
        if item["kind"] == "logits" and item["case"].split("/")[0] == broken
    }
    for (output, form), verdict in of_the_case.items():
        if output.startswith("noise-"):
            failed = (output, form) == ("noise-1.0.canvas", "cached")
            assert verdict == (earlier if failed else "pass")
        else:
            assert verdict == "not_run"
    assert next(iter(result["execution_errors"])) == f"logits/{broken}"
    assert result["device_lost"] is lost
    assert result["verdict"] == ("fail" if earlier == "fail" else "not_run")
    # Transformers' outputs beside the kept comparisons are kept too.
    assert broken in result["upstream"]["logits"]
    assert SECRET not in json.dumps(result)
    assert list(tmp_path.iterdir()) == []


def test_a_generation_form_compared_before_the_other_raised_is_kept(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    sampler_for = compare.sampler_for
    name = v.GENERATION_CASES[0].name
    generation: list[str] = []
    run_generation = ref.run_generation

    def noted(model: Any, case: Any, *args: Any) -> Any:
        generation[:] = [case.name]
        return run_generation(model, case, *args)

    def built(record: Any, canvases: int, use_cache: bool) -> Any:
        if generation == [name] and not use_cache:
            raise RuntimeError(SECRET)
        return sampler_for(record, canvases, use_cache)

    monkeypatch.setattr(ref, "run_generation", noted)
    monkeypatch.setattr(compare, "sampler_for", built)
    result = run()
    found = {
        item["form"]: item["verdict"]
        for item in result["comparisons"]
        if (item["kind"], item["case"]) == ("generation", name)
    }
    assert found == {"cached": "pass", "uncached": "not_run"}
    assert result["verdict"] == "not_run"


# --- the split ----------------------------------------------------------------------

MIB = 2**20


def test_the_split_leaves_the_most_room_on_the_tighter_device() -> None:
    """Every split's room is counted from the measured occupancy; the rule
    takes the largest smaller one, and gives nothing under the stated room."""
    whole = [48000 * MIB, 48000 * MIB]
    even = entry.choose_split(whole)
    assert even is not None
    rooms = {
        layers: min(
            free - used
            for free, used in zip(whole, entry.occupancy(layers), strict=True)
        )
        for layers in range(1, entry.LAYERS)
    }
    assert rooms[even] == max(rooms.values())
    # Less room on the other device: fewer layers go there.
    tighter = entry.choose_split([48000 * MIB, 34000 * MIB])
    assert tighter is not None and tighter > even
    assert entry.choose_split([30000 * MIB, 30000 * MIB]) is None


def test_the_occupancy_is_the_measured_one_at_the_measured_splits() -> None:
    """The prediction is not below the measured allocation and release at
    either measured split."""
    for layers, embeddings, other in ((15, 46906, 25094), (13, 45394, 28202)):
        found = entry.occupancy(layers)
        assert found[0] >= embeddings * MIB and found[1] >= other * MIB


def test_a_result_names_the_devices_by_role(run: Callable[[], dict[str, Any]]) -> None:
    result = run()
    text = json.dumps(
        {key: result[key] for key in ("environment", "placement", "memory")}
    )
    for ordinal in ("first", "cuda:", "device-"):
        assert ordinal not in text
    assert '"second"' not in text
    split = result["placement"]["layers_of_each_stack"]
    assert set(split) == set(entry.ROLES)
    assert result["placement"]["rule"] == entry.SPLIT_RULE


def test_nothing_is_loaded_without_a_split_that_leaves_the_room(
    weights: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _: (30000 * MIB, 48000 * MIB)
    )
    monkeypatch.setattr(ref, "load_publisher", lambda *_: pytest.fail("loaded"))
    result = entry.run_gate(
        weights,
        revision=v.REVISION,
        placed=["cpu", "cpu"],
        scratch=tmp_path,
        tiny=True,
    )
    assert result["verdict"] == "not_run"
    assert list(result["execution_errors"]) == ["split"]
