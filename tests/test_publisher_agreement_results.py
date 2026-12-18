"""The committed records of the agreement checks with the publishers' code
(experiments/publisher_agreement/results/) and the figures the documents
take from them.

The records of the GPU sampling check (G3): the summary of each row is the
one recomputed from the committed per-sample records with the script's own
summary; the per-sample records cover the chunks whose token records are
hashed (the token records are not committed, as for the registered run, so
nothing here checks the token ids); the publisher's own scoring of the same
samples agrees with them; and the effect of the publisher's decoding is
recomputed from its per-sample values. The documents: the follow-up table of
the benchmarks page and the figures of the agreement checks quoted on the
UDLM and Duo page are the values of the records, rounded as displayed.
CPU only; no network."""

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "publisher_agreement"
RESULTS = EXPERIMENT / "results"
GPU = RESULTS / "gpu"
JUDGEMENT = ROOT / "experiments" / "remdm" / "registered" / "results" / "judgement.json"
BENCHMARKS = ROOT / "docs" / "concepts" / "evaluation" / "benchmarks.md"
UDLM_DUO = ROOT / "docs" / "models" / "udlm-and-duo.md"
VARIANTS = (
    "published",
    "fp64-nucleus",
    "fp64-nucleus-inclusive",
    "fp64-nucleus-fp32-network",
)
# The variant the others are paired against (same seeds, same uniforms).
BASELINE = "fp64-nucleus"
# The variants the publisher's own scoring was run on.
PUBLISHER_SCORED = ("published", "fp64-nucleus")
# The labels of the variants in the follow-up table.
LABELS = {
    "published": "Publisher's code, as published",
    "fp64-nucleus": "Publisher's code, nucleus in float64",
    "fp64-nucleus-inclusive": "Same, with DLMKit's nucleus rule",
    "fp64-nucleus-fp32-network": "Same, with the network in float32",
}
# Per row of ReMDM's Table 1: the directory of its per-sample records, its
# summary, the publisher's scoring of it and its label in the documents.
ROWS = {
    "mdlm": ("g3-samples", "g3_score.json", "g3_pub_score.json", "MDLM†"),
    "remdm": (
        "g3-samples-remdm",
        "g3_score-remdm.json",
        "g3_pub_score-remdm.json",
        "ReMDM†",
    ),
}
FOLLOW_UP = "### Follow-up: the publisher's code at the pinned revision"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _summary_module() -> ModuleType:
    path = EXPERIMENT / "gpu" / "g3_summary.py"
    spec = importlib.util.spec_from_file_location("g3_summary", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _chunk(path: Path) -> int:
    return int(path.name.split(".")[0].removeprefix("chunk-"))


def _per_sample(row: str) -> dict[str, dict[int, Any]]:
    directory = GPU / ROWS[row][0]
    return {
        variant: {
            _chunk(path): _json(path)
            for path in sorted(
                (directory / variant).glob("chunk-*.dlmkit.json"), key=_chunk
            )
        }
        for variant in VARIANTS
    }


@pytest.mark.parametrize("row", ROWS)
def test_the_summary_is_recomputed_from_the_per_sample_records(row: str) -> None:
    committed = _json(GPU / ROWS[row][1])
    recomputed = _summary_module().summarise(_per_sample(row))
    assert set(recomputed) == {*VARIANTS, "paired"}
    assert recomputed["paired"]["baseline"] == BASELINE
    assert set(recomputed["paired"]) == {"baseline", *VARIANTS} - {BASELINE}
    for key, value in recomputed.items():
        assert committed[key] == value, key


@pytest.mark.parametrize("row", ROWS)
def test_the_per_sample_records_cover_the_hashed_token_records(row: str) -> None:
    per_sample = _per_sample(row)
    for variant in VARIANTS:
        hashes = _json(GPU / ROWS[row][0] / variant / "chunk-records-sha256.json")
        assert sorted(hashes) == sorted(f"chunk-{k}.json" for k in per_sample[variant])
        assert sorted(per_sample[variant]) == list(range(len(hashes)))
        assert all(len(digest) == 64 for digest in hashes.values())
        samples = sum(len(v["nll_sum"]) for v in per_sample[variant].values())
        assert samples == _json(GPU / ROWS[row][1])[variant]["samples"]


@pytest.mark.parametrize("row", ROWS)
def test_the_publishers_scoring_agrees_with_the_records(row: str) -> None:
    ours = _json(GPU / ROWS[row][1])
    theirs = _json(GPU / ROWS[row][2])
    assert set(PUBLISHER_SCORED) <= set(theirs)
    for variant in PUBLISHER_SCORED:
        assert theirs[variant]["samples"] == ours[variant]["samples"]
        # The publisher's decoding and scorer differ from the registered
        # scoring by a few hundredths of a percent.
        assert theirs[variant]["gen_ppl"] == pytest.approx(
            ours[variant]["gen_ppl"], rel=1e-3
        )
        # The publisher's per-sample entropies (float32) against the
        # records' (float64).
        assert theirs[variant]["entropy_mean"] == pytest.approx(
            ours[variant]["entropy"]["mean"], rel=1e-6
        )


def test_the_decoding_effect_is_recomputed_from_its_per_sample_values() -> None:
    effect = _json(RESULTS / "scoring" / "decode_effect_g3.json")
    per_sample = _per_sample("mdlm")
    summary = _json(GPU / ROWS["mdlm"][1])
    for variant in PUBLISHER_SCORED:
        entry = effect[variant]
        values = per_sample[variant]
        nll = sum(x for v in values.values() for x in v["nll_sum"])
        count = sum(x for v in values.values() for x in v["scored_tokens"])
        for sample in entry["per_sample"]:
            chunk = values[sample["chunk"]]
            assert sample["nll_raw"] == chunk["nll_sum"][sample["row"]]
            assert sample["tokens_raw"] == chunk["scored_tokens"][sample["row"]]
            nll += sample["nll_publisher"] - sample["nll_raw"]
            count += sample["tokens_publisher"] - sample["tokens_raw"]
        assert entry["differing"] == len(entry["per_sample"])
        assert entry["gen_ppl_raw_decode"] == summary[variant]["gen_ppl"]
        assert entry["gen_ppl_publisher_decode"] == pytest.approx(
            math.exp(nll / count), rel=1e-12
        )


def _section(page: Path, heading: str) -> str:
    text = page.read_text(encoding="utf-8")
    assert text.count(heading) == 1, heading
    return text.split(heading, 1)[1].split("\n### ", 1)[0]


def _table(section: str) -> dict[tuple[str, str], tuple[str, ...]]:
    rows = {}
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("| ") and cells[0] in {r[3] for r in ROWS.values()}:
            rows[cells[0], cells[1]] = tuple(cells[2:])
    return rows


def test_the_follow_up_table_holds_the_records_values() -> None:
    table = _table(_section(BENCHMARKS, FOLLOW_UP))
    judgement = _json(JUDGEMENT)["runs"]
    expected = {}
    for row, (_, score, _, label) in ROWS.items():
        summary = _json(GPU / score)
        registered = judgement[row]["metrics"]
        expected |= {
            (label, "Published (Table 1)"): (
                f"{summary['targets']['gen_ppl']}",
                f"{summary['targets']['entropy']}",
                "5,000",
            ),
        }
        for variant, name in LABELS.items():
            values = summary[variant]
            expected[label, name] = (
                f"{values['gen_ppl']:.2f}",
                f"{values['relative_se']:.1%}",
                f"{values['entropy']['mean']:.3f}",
                f"{values['entropy']['se']:.3f}",
                f"{values['samples']:,}",
            )
        expected |= {
            (label, "DLMKit, registered run"): (
                f"{registered['gen_ppl']['value']:.2f}",
                f"{registered['gen_ppl']['relative_standard_error']:.1%}",
                f"{registered['entropy']['value']:.3f}",
                f"{registered['entropy']['standard_error']:.3f}",
                f"{registered['gen_ppl']['samples']:,}",
            ),
        }
    # The published row has no standard errors.
    shown = {
        key: tuple(cell for cell in cells if cell not in {"", "—"})
        for key, cells in table.items()
    }
    assert shown == expected


def test_the_follow_up_quotes_the_paired_comparisons() -> None:
    section = _section(BENCHMARKS, FOLLOW_UP)
    for _, score, _, label in ROWS.values():
        paired = _json(GPU / score)["paired"]
        for variant in set(VARIANTS) - {BASELINE}:
            comparison = paired[variant]
            difference = comparison["entropy_difference"]
            for figure in (
                f"{comparison['gen_ppl_ratio']:.3f}",
                f"({comparison['log_ratio_se']:.3f})",
                f"{difference['mean']:+.3f} ± {difference['se']:.3f}",
            ):
                assert figure in section, (label, variant, figure)


def _sci(value: float) -> str:
    """Two significant digits times a power of ten, as the documents write
    them (``1.2``, the multiplication sign, ``10`` and a superscript exponent)."""
    exponent = math.floor(math.log10(abs(value)))
    superscript = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{value / 10**exponent:.1f} \u00d7 10{superscript}"


def test_the_udlm_and_duo_page_quotes_the_agreement_records() -> None:
    page = UDLM_DUO.read_text(encoding="utf-8")
    for name in ("duo", "udlm"):
        network = _json(RESULTS / "network" / f"{name}_network.json")
        trace = _json(RESULTS / "chain" / f"{name}_chain_trace.json")
        dist = _json(RESULTS / "chain" / f"{name}_chain_dist.json")
        assert network["argmax_agreement"] == 1.0
        steps = trace["ancestral"] if name == "duo" else trace
        for figure in (
            _sci(network["max_abs_logit_difference"]),
            _sci(steps["max_abs_step_probability_difference"]),
            f"p = {dist['p_value']:.2f}",
            f"{dist['samples_each']:,}",
        ):
            assert figure in page, (name, figure)
