"""The SEDD zero-shot experiment: how it cuts the WikiText lines into rows,
its Monte Carlo error, the data control and the rules fixed before its runs.
Synthetic lines and numbers, CPU only."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import huggingface_hub
import pytest
import torch

from tests.support.ddit_layouts import sedd

SCRIPT = (
    Path(__file__).resolve().parents[1] / "experiments" / "sedd_zero_shot" / "run.py"
)
EOS = 7


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sedd_zero_shot_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _encode(texts: list[str]) -> list[list[int]]:
    return [[100 + len(word) for word in text.split()] for text in texts]


def test_shards_are_contiguous_and_the_first_ones_longer(run: ModuleType) -> None:
    assert run.shard_bounds(10, 4) == [(0, 3), (3, 6), (6, 8), (8, 10)]
    assert run.shard_bounds(4358, 8)[0] == (0, 545)
    assert run.shard_bounds(4358, 8)[-1] == (3814, 4358)
    assert run.shard_bounds(2, 4) == [(0, 1), (1, 2), (2, 2), (2, 2)]


def test_rows_have_no_bos_and_drop_each_batchs_remainder(run: ModuleType) -> None:
    # Two shards of two lines; batches of one line within each shard.
    # Line "a bb ccc" gives [101, 102, 103, EOS]: one row of 3, one dropped.
    lines = ["a bb ccc", "", "dd e", "f"]
    rows, counts = run.build_rows(
        lines, _encode, eos=EOS, length=3, shards=2, lines_per_batch=1
    )
    assert rows.tolist() == [[101, 102, 103], [102, 101, EOS]]
    # The empty line gives EOS alone, which a batch of one cannot fill.
    assert counts == {
        "lines": 4,
        "batches": 4,
        "stream_tokens": 4 + 1 + 3 + 2,
        "dropped_tokens": 1 + 1 + 0 + 2,
        "rows": 2,
    }


def test_a_batch_never_spans_two_shards(run: ModuleType) -> None:
    lines = ["a b", "c d", "e f"]
    # Shards (0, 2) and (2, 3): the third line is grouped alone even though
    # a batch could hold all three.
    rows, counts = run.build_rows(
        lines, _encode, eos=EOS, length=3, shards=2, lines_per_batch=1000
    )
    assert counts["batches"] == 2
    assert rows.tolist() == [[101, 101, EOS], [101, 101, EOS], [101, 101, EOS]]


def test_the_monte_carlo_error_is_the_rows_spread_over_replicates(
    run: ModuleType,
) -> None:
    # Two rows of different lengths, three replicate runs; values per token.
    values = [[3.0, 4.0], [3.2, 4.0], [3.4, 4.0]]
    tokens = [100, 300]
    result = run.monte_carlo_estimate(values, tokens, time_scale=1.0, target=50.0)
    estimate = (100 * 3.2 + 300 * 4.0) / 400
    assert result["estimate"] == pytest.approx(estimate)
    # Row 0's variance over the replicates is 0.04, row 1's is 0.
    error = math.sqrt(100**2 * 0.04 / (3 * 400**2))
    assert result["standard_error"] == pytest.approx(error)
    assert result["replicate_estimates"] == pytest.approx(
        [(100 * v + 300 * 4.0) / 400 for v in (3.0, 3.2, 3.4)]
    )
    # One row carries all the variance: (R - 1) degrees of freedom.
    assert result["effective_degrees_of_freedom"] == pytest.approx(2.0)
    assert result["perplexity"] == pytest.approx(math.exp(estimate))
    assert result["interval"] == pytest.approx(
        [
            math.exp(estimate - 2 * error) / 50 - 1,
            math.exp(estimate + 2 * error) / 50 - 1,
        ]
    )
    scaled = run.monte_carlo_estimate(values, tokens, time_scale=0.999, target=50.0)
    assert scaled["perplexity"] == pytest.approx(math.exp(estimate / 0.999))
    assert scaled["relative_standard_error"] == pytest.approx(error / 0.999)
    with pytest.raises(ValueError):
        run.monte_carlo_estimate([[3.0]], [1], time_scale=1.0, target=1.0)


def test_the_control_is_described(run: ModuleType) -> None:
    described = run.control_description([math.log(41.6 * 1.25)] * 3, target=41.6)
    assert described["ratio"] == pytest.approx(1.25)
    assert "passed" not in described


REGISTERED_ROWS = "06d065e7b5c4e8f2484ccedcfce53e68641605ec2d62ebeac70516ad4e082f8f"


CONFIG_SHA256 = hashlib.sha256(SCRIPT.with_name("config.json").read_bytes()).hexdigest()
CHECKPOINT = "4a93557e3508c3e1ce7a179f5b5d361a822f038751806027246484ba9b4d01ee"
GPT2 = {
    "repository": "openai-community/gpt2",
    "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
}


def _provenance(commit: str = "c0ffee") -> dict[str, Any]:
    return {
        "code": {"commit": commit, "dirty": False},
        "config_sha256": CONFIG_SHA256,
        "data": {"rows_sha256": REGISTERED_ROWS},
    }


def _scoring(
    values_by_seed: list[list[float]],
    *,
    calls: list[str],
    tokens: list[int] | None = None,
) -> dict[str, Any]:
    return {
        **_provenance(),
        "checkpoint": {"model_sha256": CHECKPOINT},
        "rows_sha256": "rows",
        "settings": {"t_min": 0.001, "num_time_samples": 2, "seeds": [0]},
        "precision": {"name": "bf16"},
        "runs": [
            {
                "seed": seed,
                "row_values": values,
                "row_tokens": tokens or [1024] * len(values),
                "network_call_sha256": calls,
            }
            for seed, values in enumerate(values_by_seed)
        ],
    }


def test_decide_and_summarize_from_raw_records(run: ModuleType, tmp_path: Path) -> None:
    records = tmp_path / run.RECORDS.name
    run._write(records / "pair-fp32.json", _scoring([[3.7, 3.8]], calls=["a"]))
    run._write(records / "pair-bf16.json", _scoring([[3.7001, 3.8003]], calls=["a"]))
    # Rows of unequal lengths: the per-token values are weighted by tokens.
    tokens = [1024, 512]
    runs = [[3.70, 3.90], [3.72, 3.90], [3.70, 3.92], [3.74, 3.94]]
    run._write(records / "primary.json", _scoring(runs, calls=["a"], tokens=tokens))
    run._write(
        records / "objective.json",
        {
            **_provenance(),
            "checkpoint": {"model_sha256": CHECKPOINT},
            "objective_runs": [[3.6, 3.8], [3.62, 3.81]],
            "row_tokens": tokens,
        },
    )
    run._write(
        records / "control-gpt2.json",
        {
            **_provenance(),
            "control": {"model": GPT2, "row_values": [math.log(41.6)] * 2},
        },
    )
    args = argparse.Namespace(output=str(tmp_path), dry_run=False)
    run.decide_command(args)
    decision = json.loads((tmp_path / "decision.json").read_text())
    assert decision["precision"] == "bf16" and decision["pairing_verified"]
    assert decision["largest_row_difference"] == pytest.approx(0.0003)
    run.summarize_command(args)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["control"]["ratio"] == pytest.approx(1.0)
    means = [_mean_of(runs, 0), _mean_of(runs, 1)]
    estimate = (1024 * means[0] + 512 * means[1]) / 1536
    conditioned = summary["conditioned"]
    assert conditioned["estimate"] == pytest.approx(estimate)
    assert conditioned["perplexity"] == pytest.approx(math.exp(estimate / 0.999))
    assert "verdict" not in conditioned
    objective = summary["objective"]
    assert objective["perplexity"] == pytest.approx(
        math.exp((1024 * 3.61 + 512 * 3.805) / 1536)
    )
    for command in (run.decide_command, run.summarize_command):
        with pytest.raises(FileExistsError, match="never overwritten"):
            command(args)


def _mean_of(runs: list[list[float]], row: int) -> float:
    return sum(run[row] for run in runs) / len(runs)


def test_unpaired_or_non_finite_runs_fall_back(run: ModuleType, tmp_path: Path) -> None:
    records = tmp_path / run.RECORDS.name
    run._write(records / "pair-fp32.json", _scoring([[3.7, 3.8]], calls=["a"]))
    run._write(records / "pair-bf16.json", _scoring([[3.7, 3.8]], calls=["b"]))
    primary = _scoring([[3.7, math.inf], [3.7, 3.8]], calls=["a"])
    # The main run follows the decision's fallback to fp32.
    primary["precision"] = {"name": "fp32"}
    run._write(records / "primary.json", primary)
    args = argparse.Namespace(output=str(tmp_path), dry_run=False)
    run.decide_command(args)
    decision = json.loads((tmp_path / "decision.json").read_text())
    assert decision["precision"] == "fp32" and not decision["pairing_verified"]
    run.summarize_command(args)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["conditioned"] == {"available": False, "non_finite_rows": 1}
    assert summary["objective"] == {"available": False, "failures": []}
    assert summary["control"] == {"available": False, "failures": []}
    primary = json.loads((records / "primary.json").read_text())
    assert primary["runs"][0]["row_values"][1] == "inf"


@pytest.fixture(scope="module")
def detokenize() -> Any:
    path = SCRIPT.with_name("detokenize.py")
    spec = importlib.util.spec_from_file_location("sedd_zero_shot_detokenize", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.wikitext_detokenize


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("a 3 @-@ year deal", "a 3-year deal"),
        ("1 @,@ 000 men", "1,000 men"),
        ("3 @.@ 5 km", "3.5 km"),
        ("end . Next , then : so ; yes ! no ? ok", "end. Next, then: so; yes! no? ok"),
        ("the ( big ) [ red ] { box }", "the (big) [red] {box}"),
        ('he said " hello there " to', 'he said "hello there" to'),
        ("the dogs ' bones", "the dogs' bones"),
        ("John 's car", "John's car"),
        (" = = = = Deep = = = = \n", " ==== Deep ====\n"),
        (" = = Heading = = \n", " == Heading ==\n"),
        ("it was 20 ° C", "it was 20°C"),
        ("in N cases", "in 1 cases"),
        ("", ""),
    ],
)
def test_the_wikitext_rules(detokenize: Any, line: str, expected: str) -> None:
    assert detokenize(line) == expected


def test_the_rules_apply_in_order(detokenize: Any) -> None:
    # "= = = =" must be joined before "= =", or it would become "== ==".
    assert detokenize("= = = =") == "===="
    # "s '" becomes "s'" first; the quote rule then pairs that apostrophe
    # with the next one and removes the spaces inside the pair.
    assert detokenize("its ' x ' y") == "its'x' y"


def test_the_registered_detokenizer_is_the_wikitext_rules(run: ModuleType) -> None:
    assert run.CONFIG["data"]["detokenizer"] == "wikitext"
    assert run.DETOKENIZERS["wikitext"](" @-@ ") == "-"


def test_the_precision_subset_is_fixed_by_its_seed(run: ModuleType) -> None:
    first = run.subset_indices(264, 64, seed=101)
    assert first == run.subset_indices(264, 64, seed=101)
    assert first == sorted(set(first)) and len(first) == 64
    assert run.subset_indices(5, None, seed=1) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        run.subset_indices(5, 6, seed=1)


def test_registered_runs_need_the_registered_rows(run: ModuleType) -> None:
    rows = torch.zeros(264, 1024, dtype=torch.int32)
    with pytest.raises(run.RegistrationError, match="not the registered"):
        run.check_registered_rows({"detokenizer": "wikitext"}, rows)
    assert run.CONFIG["registered"]["rows_sha256"] == REGISTERED_ROWS
    assert run.CONFIG["registered"]["rows"] == 264


def test_registered_runs_need_a_clean_commit(run: ModuleType) -> None:
    with pytest.raises(run.RegistrationError, match="clean working tree"):
        run.check_clean_commit({"commit": "c0ffee", "dirty": True})
    run.check_clean_commit({"commit": "c0ffee", "dirty": False})


def _pair_records(run: ModuleType, records: Path, *, commit: str = "c0ffee") -> None:
    run._write(records / "pair-fp32.json", _scoring([[3.7, 3.8]], calls=["a"]))
    bf16 = _scoring([[3.7, 3.8]], calls=["a"])
    bf16["code"]["commit"] = commit
    run._write(records / "pair-bf16.json", bf16)


def test_decide_refuses_records_of_other_commits(
    run: ModuleType, tmp_path: Path
) -> None:
    _pair_records(run, tmp_path / run.RECORDS.name, commit="other")
    args = argparse.Namespace(output=str(tmp_path), dry_run=False)
    with pytest.raises(run.RegistrationError, match="do not belong together"):
        run.decide_command(args)
    assert not (tmp_path / "decision.json").exists()


@pytest.mark.parametrize(
    "change",
    [
        "config",
        "rows",
        "checkpoint",
        "no checkpoint",
        "decision rows",
        "decision config",
        "no pair",
        "precision",
    ],
)
def test_summarize_refuses_records_that_do_not_belong(
    run: ModuleType, tmp_path: Path, change: str
) -> None:
    records = tmp_path / run.RECORDS.name
    _pair_records(run, records)
    args = argparse.Namespace(output=str(tmp_path), dry_run=False)
    run.decide_command(args)
    primary = _scoring([[3.7, 3.8], [3.71, 3.8]], calls=["a"])
    objective: dict[str, Any] = {
        **_provenance(),
        "checkpoint": {"model_sha256": CHECKPOINT},
        "objective_runs": [[3.6, 3.8], [3.62, 3.81]],
        "row_tokens": [1024, 1024],
    }
    if change == "config":
        objective["config_sha256"] = "another"
    elif change == "rows":
        primary["data"] = {"rows_sha256": "another"}
        objective["data"] = {"rows_sha256": "another"}
    elif change == "checkpoint":
        objective["checkpoint"] = {"model_sha256": "another"}
    elif change == "no checkpoint":
        del objective["checkpoint"]
    elif change == "decision rows":
        decision = json.loads((tmp_path / "decision.json").read_text())
        decision["rows_sha256"] = "another"
        (tmp_path / "decision.json").write_text(json.dumps(decision))
    elif change == "decision config":
        decision = json.loads((tmp_path / "decision.json").read_text())
        decision["config_sha256"] = "another"
        (tmp_path / "decision.json").write_text(json.dumps(decision))
    elif change == "no pair":
        (records / "pair-bf16.json").unlink()
    else:
        primary["precision"] = {"name": "fp32"}
    run._write(records / "primary.json", primary)
    run._write(records / "objective.json", objective)
    with pytest.raises(run.RegistrationError):
        run.summarize_command(args)
    assert not (tmp_path / "summary.json").exists()


def test_a_plan_that_raises_leaves_a_failure_record(
    run: ModuleType, tmp_path: Path
) -> None:
    def body() -> None:
        raise ValueError("the score is NaN where it is read")

    with pytest.raises(ValueError, match="NaN"):
        run.run_plan(tmp_path, "dry-objective", body)
    folder = tmp_path / run.RECORDS.name / "failures"
    (failure,) = folder.glob("dry-objective-*.json")
    record = json.loads(failure.read_text())
    assert record["plan"] == "dry-objective" and record["exception"] == "ValueError"
    assert "NaN" in record["message"] and "commit" in record["code"]
    # A second failure is a second record; the first is kept as it was.
    with pytest.raises(ValueError):
        run.run_plan(tmp_path, "dry-objective", body)
    assert len(list(folder.glob("dry-objective-*.json"))) == 2
    assert json.loads(failure.read_text()) == record
    # The summary reports the quantity as unavailable, with the causes.
    run._write(
        tmp_path / run.RECORDS.name / "dry-primary.json",
        _scoring([[3.7, 3.8], [3.71, 3.8]], calls=["a"]),
    )
    run.summarize_command(argparse.Namespace(output=str(tmp_path), dry_run=True))
    summary = json.loads((tmp_path / "dry-summary.json").read_text())
    assert summary["objective"]["available"] is False
    assert [f["exception"] for f in summary["objective"]["failures"]] == [
        "ValueError",
        "ValueError",
    ]
    assert summary["control"] == {"available": False, "failures": []}
    assert "estimate" in summary["conditioned"]


def test_records_of_another_config_or_gpt2_are_refused(run: ModuleType) -> None:
    sedd = _scoring([[3.7]], calls=["a"])
    control = {**_provenance(), "control": {"model": GPT2, "row_values": [3.6]}}
    run.check_consistent({"primary": sedd, "control-gpt2": control})
    stale = {**sedd, "config_sha256": "another"}
    with pytest.raises(run.RegistrationError):
        run.check_consistent(
            {"primary": stale, "control-gpt2": {**control, "config_sha256": "another"}}
        )
    other = {
        **control,
        "control": {"model": {**GPT2, "revision": "x"}, "row_values": [3.6]},
    }
    with pytest.raises(run.RegistrationError, match="GPT-2"):
        run.check_consistent({"primary": sedd, "control-gpt2": other})
    with pytest.raises(run.RegistrationError, match="not a registered plan"):
        run.check_consistent({"another": sedd})


def _args(tmp_path: Path, plan: str) -> argparse.Namespace:
    return argparse.Namespace(
        output=str(tmp_path), plan=plan, limit=None, precision=None
    )


def test_a_failure_while_loading_the_rows_is_recorded(
    run: ModuleType, tmp_path: Path
) -> None:
    # No rows were built: loading them raises inside the plan.
    with pytest.raises(FileNotFoundError):
        run.evaluate_command(_args(tmp_path, "primary"))
    (failure,) = run.failure_records(tmp_path, "primary")
    assert json.loads(failure.read_text())["exception"] == "FileNotFoundError"
    # The plan is refused afterwards, and the record is kept.
    with pytest.raises(run.RegistrationError, match="keep the record"):
        run.evaluate_command(_args(tmp_path, "primary"))
    assert run.failure_records(tmp_path, "primary") == [failure]


def test_a_registration_refusal_is_not_a_failure(
    run: ModuleType, tmp_path: Path
) -> None:
    rows = torch.zeros(3, 1024, dtype=torch.int32)
    (tmp_path / "data").mkdir()
    torch.save(rows, tmp_path / "data" / "rows.pt")
    digest = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
    (tmp_path / "data" / "rows.json").write_text(
        json.dumps({"rows_sha256": digest, "detokenizer": "wikitext"})
    )
    with pytest.raises(run.RegistrationError, match="not the registered"):
        run.evaluate_command(_args(tmp_path, "primary"))
    assert run.failure_records(tmp_path, "primary") == []


def test_an_interrupt_leaves_a_failure_record(run: ModuleType, tmp_path: Path) -> None:
    def body() -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run.run_plan(tmp_path, "objective", body)
    (failure,) = run.failure_records(tmp_path, "objective")
    assert json.loads(failure.read_text())["exception"] == "KeyboardInterrupt"


def test_a_failure_record_overrides_a_completed_record(
    run: ModuleType, tmp_path: Path
) -> None:
    records = tmp_path / run.RECORDS.name
    run._write(
        records / "dry-primary.json", _scoring([[3.7, 3.8], [3.71, 3.8]], calls=["a"])
    )
    run._write(
        records / "dry-objective.json",
        {**_provenance(), "objective_runs": [[3.6], [3.61]], "row_tokens": [1024]},
    )
    with pytest.raises(ValueError):
        run.run_plan(
            tmp_path, "dry-objective", lambda: (_ for _ in ()).throw(ValueError("x"))
        )
    run.summarize_command(argparse.Namespace(output=str(tmp_path), dry_run=True))
    summary = json.loads((tmp_path / "dry-summary.json").read_text())
    assert summary["objective"]["available"] is False
    assert summary["objective"]["failures"][0]["message"] == "x"
    assert summary["conditioned"]["rows"] == 2


def test_a_completed_plan_is_not_run_again(run: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / run.RECORDS.name / "primary.json"
    run._write(path, _scoring([[3.7]], calls=["a"]))
    before = path.read_bytes()
    with pytest.raises(run.RegistrationError, match="completed record"):
        run.evaluate_command(_args(tmp_path, "primary"))
    assert run.failure_records(tmp_path, "primary") == []
    assert path.read_bytes() == before


def test_a_failed_precision_pair_makes_the_main_quantity_unavailable(
    run: ModuleType, tmp_path: Path
) -> None:
    records = tmp_path / run.RECORDS.name
    run._write(records / "pair-fp32.json", _scoring([[3.7, 3.8]], calls=["a"]))
    run._write(
        records / "primary.json", _scoring([[3.7, 3.8], [3.71, 3.8]], calls=["a"])
    )

    def body() -> None:
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        run.run_plan(tmp_path, "pair-bf16", body)
    run.summarize_command(argparse.Namespace(output=str(tmp_path), dry_run=False))
    summary = json.loads((tmp_path / "summary.json").read_text())
    conditioned = summary["conditioned"]
    assert conditioned["available"] is False
    assert conditioned["failures"][0]["plan"] == "pair-bf16"


# --- the checkpoint -------------------------------------------------------------------


def test_the_network_has_the_files_weights_and_the_records_frequencies(
    run: ModuleType, tmp_path: Path
) -> None:
    _, written = sedd.write_small(tmp_path)
    network = run._network(tmp_path)
    assert network.config.rotary_frequencies == "negative_power"
    assert network.reads_time
    read, expected = network.state_dict(), written.state_dict()
    assert read.keys() == expected.keys()
    assert all(torch.equal(read[name], expected[name]) for name in expected)


def test_another_config_is_refused(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sedd.write_small(tmp_path)
    digest = run._sha256_file(tmp_path / "pytorch_model.bin")
    entry = run.CONFIG["checkpoint"] | {"model_sha256": digest}
    monkeypatch.setitem(run.CONFIG, "checkpoint", entry)
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repository, file, revision: str(tmp_path / file),
    )
    with pytest.raises(ValueError, match=r"another config\.json"):
        run._model()
