"""The MDLM OpenWebText bound experiment: how it builds the validation rows,
draws its subsets, and applies the rules fixed before its runs. Synthetic
documents and numbers, CPU only."""

import argparse
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1] / "experiments" / "mdlm_owt_bound" / "run.py"
)


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mdlm_owt_bound_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _encode(texts: list[str]) -> list[list[int]]:
    # A document "a b c" becomes the ids of its words' lengths plus 100.
    return [[100 + len(word) for word in text.split()] for text in texts]


EOS = 7


def test_rows_frame_each_piece_and_drop_each_groups_remainder(run: ModuleType) -> None:
    # Group 1: documents of 3 and 2 tokens; with EOS after each, a stream
    # of 7 tokens; pieces of 6 - 2 = 4, so one piece and 3 dropped.
    # Group 2: one document of 5 tokens; a stream of 6; one piece, 2 dropped.
    documents = ["a bb ccc", "dddd e", "f g h i j"]
    rows, counts = run.build_rows(
        documents, _encode, eos=EOS, length=6, documents_per_group=2
    )
    assert rows.tolist() == [
        [EOS, 101, 102, 103, EOS, EOS],
        [EOS, 101, 101, 101, 101, EOS],
    ]
    assert counts == {
        "groups": 2,
        "documents": 3,
        "stream_tokens": 13,
        "dropped_tokens": 5,
        "rows": 2,
    }


def test_the_remainder_is_not_carried_into_the_next_group(run: ModuleType) -> None:
    documents = ["a bb ccc", "dddd e", "f g h i j"]
    one_group, _ = run.build_rows(
        documents, _encode, eos=EOS, length=6, documents_per_group=3
    )
    # One stream of 13 tokens: three pieces of 4, one token dropped.
    assert one_group.shape == (3, 6)
    assert one_group[1].tolist() == [EOS, 104, 101, EOS, 101, EOS]


def test_a_group_shorter_than_a_piece_gives_no_row(run: ModuleType) -> None:
    rows, counts = run.build_rows(
        ["a", "b"], _encode, eos=EOS, length=6, documents_per_group=1
    )
    assert rows.shape == (0, 6)
    assert counts["rows"] == 0 and counts["dropped_tokens"] == 4


def test_subsets_are_fixed_by_their_seed(run: ModuleType) -> None:
    first = run.subset_indices(1000, 100, seed=5)
    assert first == run.subset_indices(1000, 100, seed=5)
    assert first != run.subset_indices(1000, 100, seed=6)
    assert first == sorted(set(first)) and len(first) == 100
    assert first[0] >= 0 and first[-1] < 1000
    assert run.subset_indices(10, None, seed=5) == list(range(10))
    with pytest.raises(ValueError):
        run.subset_indices(10, 11, seed=5)


@pytest.mark.parametrize(
    ("fp32", "bf16", "chosen"),
    [
        (3.1700, 3.1700, "bf16"),
        # exp(0.0029) - 1 is just under the switch threshold of 0.3%.
        (3.1700, 3.1729, "bf16"),
        (3.1700, 3.1671, "bf16"),
        (3.1700, 3.1731, "fp32"),
        (3.1700, 3.1669, "fp32"),
    ],
)
def test_the_precision_switch(
    run: ModuleType, fp32: float, bf16: float, chosen: str
) -> None:
    decision = run.precision_decision(fp32, bf16, t_min=0.0, threshold=0.003)
    assert decision["precision"] == chosen
    assert decision["relative_difference"] == pytest.approx(math.exp(bf16 - fp32) - 1)


@pytest.mark.parametrize(
    ("relative", "error", "verdict"),
    [
        (0.0, 0.004, "consistent"),
        (-0.01, 0.004, "consistent"),
        (0.0101, 0.004, "inconclusive"),
        (-0.03, 0.004, "inconclusive"),
        (0.0301, 0.004, "not reproduced"),
        (0.0, 0.0051, "no verdict"),
    ],
)
def test_the_verdict(
    run: ModuleType, relative: float, error: float, verdict: str
) -> None:
    assert run.verdict(relative, error, run.CONFIG["rules"]) == verdict


def test_the_comparison_rescales_the_truncated_value(run: ModuleType) -> None:
    # Every row holds the same number of target tokens, so the estimate is
    # the mean of the rows' values; the paper's time draw on [t_min, 1]
    # divides it by 1 - t_min.
    summary = run.compare([3.0, 3.2, 3.4, 3.2], t_min=1e-3, target=22.98)
    value = 3.2 / (1 - 1e-3)
    assert summary["truncated_nelbo"] == pytest.approx(3.2)
    assert summary["perplexity"] == pytest.approx(math.exp(value))
    assert summary["relative_difference"] == pytest.approx(math.exp(value) / 22.98 - 1)
    spread = math.sqrt(sum((v - 3.2) ** 2 for v in [3.0, 3.2, 3.4, 3.2]) / 3)
    assert summary["relative_standard_error"] == pytest.approx(spread / 2 / (1 - 1e-3))


def test_an_uncertain_precision_difference_keeps_fp32(run: ModuleType) -> None:
    # |D| = 0.1% is under the threshold, but |D| + 2 SE_D = 0.35% is not.
    fp32, bf16 = 3.17, 3.17 + math.log1p(0.001)
    assert (
        run.precision_decision(fp32, bf16, t_min=0.0, threshold=0.003, error=0.00124)[
            "precision"
        ]
        == "fp32"
    )
    assert (
        run.precision_decision(fp32, bf16, t_min=0.0, threshold=0.003, error=0.00099)[
            "precision"
        ]
        == "bf16"
    )
    assert (
        run.precision_decision(fp32, math.nan, t_min=0.0, threshold=0.003)["precision"]
        == "fp32"
    )


def test_a_non_finite_comparison_gets_no_verdict(run: ModuleType) -> None:
    assert run.verdict(math.inf, 0.001, run.CONFIG["rules"]) == "no verdict"
    assert run.verdict(0.0, math.nan, run.CONFIG["rules"]) == "no verdict"


def test_results_are_never_overwritten(run: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "records" / "primary.json"
    run._write(path, {"value": 1.0})
    with pytest.raises(FileExistsError, match="never overwritten"):
        run._write(path, {"value": 2.0})
    assert json.loads(path.read_text()) == {"value": 1.0}


def test_non_finite_values_are_written_as_strings(
    run: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "r.json"
    run._write(
        path, {"rows": [1.5, math.inf, -math.inf, math.nan], "n": {"x": math.nan}}
    )
    assert json.loads(path.read_text()) == {
        "rows": [1.5, "inf", "-inf", "nan"],
        "n": {"x": "nan"},
    }


def _evaluation_record(values: list[float], *, seed: int = 11) -> dict[str, Any]:
    return {
        "row_indices_sha256": "rows",
        "settings": {"t_min": 0.001, "seed": seed},
        "network_calls": 2,
        "network_call_sha256": ["a", "b"],
        "precision": {"name": "bf16"},
        "row_values": values,
        "non_finite_rows": sum(1 for v in values if not math.isfinite(v)),
    }


def test_non_finite_rows_reach_the_registered_fallbacks(
    run: ModuleType, tmp_path: Path
) -> None:
    records = tmp_path / run.RECORDS.name
    finite = [3.0, 3.2, 3.1, 3.3]
    run._write(records / "pair-fp32.json", _evaluation_record(finite))
    run._write(
        records / "pair-bf16.json", _evaluation_record([3.0, math.inf, 3.1, 3.3])
    )
    run._write(records / "primary.json", _evaluation_record([3.0, math.nan, 3.1, 3.3]))
    run._write(
        records / "descriptive-t0.json", _evaluation_record([math.inf, 3.2, 3.1, 3.3])
    )
    run._write(records / "descriptive-t1e-3.json", _evaluation_record(finite))
    args = argparse.Namespace(output=str(tmp_path), dry_run=False)

    run.decide_command(args)
    decision = json.loads((tmp_path / "decision.json").read_text())
    assert decision["precision"] == "fp32"
    assert decision["non_finite_differences"] == 1
    assert decision["differences"][1] == "inf"
    with pytest.raises(FileExistsError):
        run.decide_command(args)

    run.summarize_command(args)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["primary"] == {"verdict": "no verdict", "non_finite_rows": 1}
    assert summary["secondary"] == {"verdict": "no verdict", "non_finite_rows": 1}
    assert summary["descriptive"]["nelbo_t0"] == "inf"
    with pytest.raises(FileExistsError):
        run.summarize_command(args)
