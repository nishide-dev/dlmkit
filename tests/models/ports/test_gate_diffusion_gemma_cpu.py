"""``published_gate_diffusion_gemma_cpu.py`` proven with a tiny random checkpoint in
the publisher's layout: every planned comparison is made and passes, a class
that computes or generates otherwise fails, a loading that is not exact is
refused, and what raises is not run. Nothing here reads the published files."""

import json
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from dlmkit.models import DiffusionGemmaForBlockDiffusion as OwnDiffusionGemma
from tests.models.ports import compare_diffusion_gemma as compare
from tests.models.ports import generate_diffusion_gemma_references as ref
from tests.models.ports import published_gate as base
from tests.models.ports import published_gate_diffusion_gemma as two
from tests.models.ports import published_gate_diffusion_gemma_cpu as entry
from tests.models.ports import published_gate_families as gate
from tests.models.ports.test_diffusion_gemma import C

SECRET = "/a/path/that/must/not/be/written"


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("gemma-cpu")
    ref.write_tiny(root)
    return root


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
    monkeypatch.setattr(entry, "THREADS", 1)
    yield lambda: entry.run_gate(weights, tmp_path, tiny=True)
    assert list(tmp_path.iterdir()) == []


def _verdicts(result: dict[str, Any], *kinds: str) -> set[str]:
    return {i["verdict"] for i in result["comparisons"] if i["kind"] in kinds}


def test_the_planned_comparisons() -> None:
    planned = entry.planned_comparisons()
    counts = Counter(kind for _, kind, _, _ in planned)
    assert counts == {
        "loading": 1,
        "sampler": 1,
        "logits": 40,
        "generation": 2,
        "generate": 1,
    }
    assert set(counts) == set(entry.CRITERIA)
    assert len(planned) == len(set(planned)) == 45
    lengths = {case.name: case.length for case in entry.logits_cases()}
    # One inside the published window of 1024 positions, one beyond it.
    assert lengths == {"chat": None, "p1025": 1025}
    assert entry.generation_case().canvases == entry.generation_case().batch == 1


def test_the_class_passes(run: Callable[[], dict[str, Any]], tmp_path: Path) -> None:
    result = run()
    assert result["execution_errors"] == {}
    assert [i for i in result["comparisons"] if i["verdict"] != "pass"] == []
    keys = [base._key(item) for item in result["comparisons"]]
    assert keys == entry.planned_comparisons()
    assert result["verdict"] == gate.NOT_AUTHORITATIVE
    assert result["transformers"]["class"].startswith("transformers.")
    loading = result["comparisons"][0]
    assert loading["details"]["class_name"].startswith("dlmkit.models.")
    assert {item["form"] for item in result["not_judged"]} == {"uncached"}
    assert str(tmp_path) not in json.dumps(result)


def test_a_changed_logit_fails(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    forward = OwnDiffusionGemma.forward

    def moved(self: Any, *args: Any, **kwargs: Any) -> Any:
        out: Any = forward(self, *args, **kwargs)
        out.logits.view(-1)[0] += 1.0
        return out

    monkeypatch.setattr(OwnDiffusionGemma, "forward", moved)
    result = run()
    assert "fail" in _verdicts(result, "logits")
    assert _verdicts(result, "loading", "sampler") == {"pass"}
    assert result["verdict"] == "fail"


def test_a_changed_token_of_generate_fails_that_item_only(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    generate = OwnDiffusionGemma.generate

    def changed(self: Any, *args: Any, **kwargs: Any) -> Any:
        out: Any = generate(self, *args, **kwargs)
        out.sequences[0, -1] ^= 1
        return out

    monkeypatch.setattr(OwnDiffusionGemma, "generate", changed)
    result = run()
    assert _verdicts(result, "generate") == {"fail"}
    assert _verdicts(result, "loading", "sampler", "logits", "generation") == {"pass"}
    assert result["verdict"] == "fail"


def test_a_generate_of_another_length_only_fails(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The token that is left out is the padding token, so the two outputs are
    equal once they are padded to one width."""
    upstream = ref.DiffusionGemmaForBlockDiffusion.generate
    own = OwnDiffusionGemma.generate

    def ending_in_padding(self: Any, *args: Any, **kwargs: Any) -> Any:
        out: Any = upstream(self, *args, **kwargs)
        out.sequences[0, -1] = self.generation_config.pad_token_id or 0
        return out

    def shorter(self: Any, *args: Any, **kwargs: Any) -> Any:
        out: Any = own(self, *args, **kwargs)
        out.sequences[0, -1] = self.generation_config.pad_token_id or 0
        out.sequences = out.sequences[:, :-1]
        return out

    monkeypatch.setattr(
        ref.DiffusionGemmaForBlockDiffusion, "generate", ending_in_padding
    )
    monkeypatch.setattr(OwnDiffusionGemma, "generate", shorter)
    result = run()
    (item,) = [i for i in result["comparisons"] if i["kind"] == "generate"]
    assert item["details"]["tokens_equal"] and item["details"]["nfe_equal"]
    assert item["verdict"] == "fail"
    width = item["details"]["generated_width"]
    assert width["port"] == width["reference"] - 1


@pytest.mark.parametrize("kind", ["missing_keys", "unexpected_keys", "absent"])
def test_a_loading_that_is_not_exact_is_not_compared(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    load = ref.load_publisher

    # As the tool calls it: the report is the sixth argument, the class the last.
    def reported(*args: Any) -> Any:
        made = load(*args)
        if args[6] is OwnDiffusionGemma:
            if kind == "absent":
                del args[5]["missing_keys"]
            else:
                args[5][kind] = {"a.name"}
        return made

    monkeypatch.setattr(ref, "load_publisher", reported)
    result = run()
    assert _verdicts(result, "loading") == {"fail"}
    assert _verdicts(result, "logits", "generation", "generate") == {"not_run"}
    assert result["verdict"] == "fail"


def test_what_raises_is_not_run(
    run: Callable[[], dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def raising(*_: Any, **__: Any) -> Any:
        raise RuntimeError(SECRET)

    with monkeypatch.context() as patched:
        patched.setattr(OwnDiffusionGemma, "generate", raising)
        result = run()
    assert _verdicts(result, "generate") == {"not_run"}
    assert _verdicts(result, "logits", "generation") == {"pass"}
    assert result["verdict"] == "not_run"
    assert SECRET not in json.dumps(result)

    monkeypatch.setattr(entry, "make_reference", raising)
    result = run()
    assert {item["verdict"] for item in result["comparisons"]} == {"not_run"}
    assert result["verdict"] == "not_run"


def test_an_interrupted_comparison_is_final_with_what_it_judged(
    weights: Path, run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted in the second logits case, after failed items of the first."""
    del run  # for its settings
    kept = tmp_path / "progress.jsonl"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    compare_case = compare.compare_case
    cases: list[str] = []

    def case_of(model: Any, case: Any, *args: Any) -> Any:
        cases.append(case["name"])
        if len(cases) == 2:
            raise KeyboardInterrupt
        return compare_case(model, case, *args)

    forward = OwnDiffusionGemma.forward

    def moved(self: Any, *args: Any, **kwargs: Any) -> Any:
        out: Any = forward(self, *args, **kwargs)
        out.logits.view(-1)[0] += 1.0
        return out

    monkeypatch.setattr(compare, "compare_case", case_of)
    monkeypatch.setattr(OwnDiffusionGemma, "forward", moved)
    with pytest.raises(KeyboardInterrupt):
        entry.run_gate(weights, scratch, tiny=True, progress_file=kept)
    lines = [json.loads(line) for line in kept.read_text().splitlines()]
    judged = {e["name"]: e["item"] for e in lines if e["event"] == "item"}
    assert len(judged) == 22
    assert "fail" in {item["verdict"] for item in judged.values()}

    def never(*_: Any, **__: Any) -> None:
        raise AssertionError("loaded")

    monkeypatch.setattr(entry, "_loaded", never)
    # The weights are not needed for the report.
    result = entry.run_gate(None, scratch, tiny=True, progress_file=kept)
    assert len(result["items"]) == 45
    for item in result["items"]:
        expected = judged.get(item["name"], {"verdict": "not_run"})
        assert item["verdict"] == expected["verdict"]
    assert result["verdict"] == "fail"
    assert any("transformers" in section for section in result["missing"])
    _clear(tmp_path)


def _clear(directory: Path) -> None:
    for path in directory.iterdir():
        path.rmdir() if path.is_dir() else path.unlink()


def test_a_start_that_judged_nothing_is_an_attempt(
    weights: Path, run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del run
    kept = tmp_path / "progress.jsonl"
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    def missing(*_: Any, **__: Any) -> None:
        raise FileNotFoundError(SECRET)

    def gate_of(weights: Path | None, cause: str | None = None) -> dict[str, Any]:
        return entry.run_gate(
            weights, scratch, tiny=True, progress_file=kept, external_failure=cause
        )

    assert gate_of(None)["skipped"]["reason"] == "weights_unavailable"
    with monkeypatch.context() as patched:
        patched.setattr(entry, "make_reference", missing)
        assert gate_of(weights)["verdict"] == "not_run"
    assert "raised an error" in gate_of(weights)["interrupted"]
    result = gate_of(weights, "a lost mount")
    assert {item["verdict"] for item in result["comparisons"]} == {"pass"}
    causes = [a["named_external_by_the_operator"] for a in result["attempts"]]
    assert causes == [[], ["a lost mount"]]
    assert SECRET not in json.dumps(result)
    _clear(tmp_path)


def test_nothing_is_loaded_without_the_pinned_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def loading(*_: Any) -> Any:
        raise AssertionError("loaded")

    monkeypatch.setattr(ref, "load_publisher", loading)
    for weights, reason in (
        (None, "weights_unavailable"),
        (tmp_path, "cache_integrity"),
    ):
        result = entry.run_gate(weights, tmp_path)
        assert result["skipped"]["reason"] == reason
        assert result["verdict"] == "not_run"
    monkeypatch.setattr(two, "_versions", lambda: {"torch": {}})
    result = entry.run_gate(tmp_path, tmp_path)
    assert result["skipped"]["reason"] == "conditions"


def test_the_command_refuses_a_gpu_and_an_output_that_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "result.json"
    monkeypatch.setattr(base, "hub_offline", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(SystemExit, match="without a GPU"):
        entry.main(["--output", str(output)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output.write_text("{}")
    with pytest.raises(SystemExit, match="made once"):
        entry.main(["--output", str(output)])
    assert output.read_text() == "{}"
