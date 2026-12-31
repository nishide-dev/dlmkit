"""The records of the agreement checks with the publishers' code
(experiments/publisher_agreement/results/) and the figures the documents
take from them.

The repository keeps each check's single-file records and summaries, and
the manifest of the moved per-sample records of the GPU sampling check (G3),
which lists, for each row and variant, the per-sample record of every chunk
and the file that holds the hashes of the chunks' token records (the token
records themselves were never committed). From the kept files: the publisher's
own scoring of the same samples agrees with the summaries, and the effect of
the publisher's decoding agrees with the summary of its row. The
documents: the follow-up table of the benchmarks page and the figures of the
agreement checks quoted on the UDLM and Duo page are the values of these
files, rounded as displayed.

With the records (marker ``experiment_records``): the summary of each row is
the one recomputed from the per-sample records with the script's own
summary, and the per-sample records cover the chunks whose token records are
hashed (the token records were never committed, so nothing here checks the
token ids); and the effect of the publisher's decoding is recomputed from
its per-sample values. CPU only; no network."""

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from experiment_records import manifest, records

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "publisher_agreement"
RESULTS = EXPERIMENT / "results"
GPU = RESULTS / "gpu"
RESULTS_PATH = "results"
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


def _stored_gpu() -> Path:
    """The G3 records' directory in the records."""
    return records(EXPERIMENT, RESULTS_PATH) / RESULTS_PATH / "gpu"


def _per_sample(row: str) -> dict[str, dict[int, Any]]:
    directory = _stored_gpu() / ROWS[row][0]
    return {
        variant: {
            _chunk(path): _json(path)
            for path in sorted(
                (directory / variant).glob("chunk-*.dlmkit.json"), key=_chunk
            )
        }
        for variant in VARIANTS
    }


def test_the_manifest_lists_the_per_sample_records_of_each_row() -> None:
    listed = sorted(e["path"] for e in manifest(EXPERIMENT, RESULTS_PATH)["files"])
    expected = []
    for directory, summary, _, _ in ROWS.values():
        for variant in VARIANTS:
            samples = _json(GPU / summary)[variant]["samples"]
            # Chunks of 8 samples.
            chunks = math.ceil(samples / 8)
            prefix = f"{RESULTS_PATH}/gpu/{directory}/{variant}"
            expected.append(f"{prefix}/chunk-records-sha256.json")
            expected += [f"{prefix}/chunk-{k}.dlmkit.json" for k in range(chunks)]
    assert listed == sorted(expected)
    kept = sorted(
        str(path.relative_to(RESULTS)) for path in RESULTS.rglob("*") if path.is_file()
    )
    assert not any(path.startswith("gpu/g3-samples") for path in kept)


@pytest.mark.experiment_records
@pytest.mark.parametrize("row", ROWS)
def test_the_summary_is_recomputed_from_the_per_sample_records(row: str) -> None:
    committed = _json(GPU / ROWS[row][1])
    recomputed = _summary_module().summarise(_per_sample(row))
    assert set(recomputed) == {*VARIANTS, "paired"}
    assert recomputed["paired"]["baseline"] == BASELINE
    assert set(recomputed["paired"]) == {"baseline", *VARIANTS} - {BASELINE}
    for key, value in recomputed.items():
        assert committed[key] == value, key


@pytest.mark.experiment_records
@pytest.mark.parametrize("row", ROWS)
def test_the_per_sample_records_cover_the_hashed_token_records(row: str) -> None:
    per_sample = _per_sample(row)
    for variant in VARIANTS:
        directory = _stored_gpu() / ROWS[row][0] / variant
        hashes = _json(directory / "chunk-records-sha256.json")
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


def test_the_follow_up_quotes_the_agreement_of_the_publishers_scoring() -> None:
    section = _section(BENCHMARKS, FOLLOW_UP)
    largest = max(
        abs(
            _json(GPU / pub)[variant]["gen_ppl"] / _json(GPU / ours)[variant]["gen_ppl"]
            - 1
        )
        for _, ours, pub, _ in ROWS.values()
        for variant in PUBLISHER_SCORED
    )
    shown = math.ceil(largest * 1e4) / 1e4
    assert f"the same Gen PPL within {shown:.2%} for" in section


def test_the_decoding_effect_follows_from_the_summary() -> None:
    effect = _json(RESULTS / "scoring" / "decode_effect_g3.json")
    summary = _json(GPU / ROWS["mdlm"][1])
    for variant in PUBLISHER_SCORED:
        entry = effect[variant]
        assert entry["differing"] == len(entry["per_sample"])
        assert entry["gen_ppl_raw_decode"] == summary[variant]["gen_ppl"]
        assert entry["relative_effect"] == pytest.approx(
            entry["gen_ppl_publisher_decode"] / entry["gen_ppl_raw_decode"] - 1,
            rel=1e-9,
        )


@pytest.mark.experiment_records
def test_the_decoding_effect_is_recomputed_from_its_per_sample_values() -> None:
    effect = _json(RESULTS / "scoring" / "decode_effect_g3.json")
    per_sample = _per_sample("mdlm")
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
    section = _section(BENCHMARKS, FOLLOW_UP)
    header = "| Row | Values from | Gen PPL | Relative SE | Entropy | SE | Samples |"
    assert section.count(header) == 1
    table = _table(section)
    judgement = _json(JUDGEMENT)["runs"]
    expected = {}
    for row, (_, score, _, label) in ROWS.items():
        summary = _json(GPU / score)
        registered = judgement[row]["metrics"]
        expected |= {
            # The published row has no standard errors.
            (label, "Published (Table 1)"): (
                f"{summary['targets']['gen_ppl']}",
                "—",
                f"{summary['targets']['entropy']}",
                "—",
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
    assert table == expected


def _paired_table(section: str) -> dict[str, tuple[str, ...]]:
    """The rows of the paired-comparison table, keyed by the variant."""
    rows = {}
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("| `") and cells[0].strip("`") in VARIANTS:
            rows[cells[0].strip("`")] = tuple(cells[1:])
    return rows


def test_the_follow_up_table_of_paired_comparisons_holds_the_records() -> None:
    section = _section(BENCHMARKS, FOLLOW_UP)
    header = (
        f"| Variant over `{BASELINE}` | MDLM† Gen PPL ratio | MDLM† entropy "
        "difference | ReMDM† Gen PPL ratio | ReMDM† entropy difference |"
    )
    assert header in section
    expected: dict[str, tuple[str, ...]] = {}
    for variant in set(VARIANTS) - {BASELINE}:
        cells: list[str] = []
        for row in ("mdlm", "remdm"):
            comparison = _json(GPU / ROWS[row][1])["paired"][variant]
            difference = comparison["entropy_difference"]
            cells += [
                f"{comparison['gen_ppl_ratio']:.3f} ({comparison['log_ratio_se']:.3f})",
                f"{difference['mean']:+.3f} ± {difference['se']:.3f}",
            ]
        expected[variant] = tuple(cells)
    assert _paired_table(section) == expected


def _bullet(section: str, start: str) -> str:
    """The bullet of ``section`` that starts with ``start`` (one line)."""
    lines = [line for line in section.splitlines() if line.startswith(f"- {start}")]
    assert len(lines) == 1, start
    return lines[0]


def _percent(value: float) -> str:
    return f"{abs(value):.1%}"


def test_the_follow_up_conclusions_quote_the_records() -> None:
    """The figures of the bullets after the tables, in their order (MDLM†,
    then ReMDM†): the paired ratios, the values close to the paper's rows
    and to the registered runs, and the distances of the variants from the
    registered runs with their multiples of the combined standard error."""
    section = _section(BENCHMARKS, FOLLOW_UP)
    judgement = _json(JUDGEMENT)["runs"]
    rows = ("mdlm", "remdm")
    summaries = {row: _json(GPU / ROWS[row][1]) for row in rows}
    registered = {row: judgement[row]["metrics"] for row in rows}

    def both(figure) -> tuple[str, str]:
        first, second = (figure(row) for row in rows)
        return first, second

    def pair(values: dict[str, Any]) -> tuple[str, str]:
        return f"{values['gen_ppl']:.2f}", f"{values['entropy']['mean']:.3f}"

    def distance(row: str, variant: str) -> tuple[str, str]:
        values = summaries[row][variant]
        reference = registered[row]["gen_ppl"]
        ratio = values["gen_ppl"] / reference["value"]
        combined = math.hypot(
            values["relative_se"], reference["relative_standard_error"]
        )
        return _percent(ratio - 1), f"{abs(math.log(ratio)) / combined:.1f}"

    ratios = both(
        lambda r: f"{summaries[r]['paired']['published']['gen_ppl_ratio']:.3f}"
    )
    assert f"paired ratios {ratios[0]} (MDLM†) and {ratios[1]} (ReMDM†)" in _bullet(
        section, "What was measured"
    )
    close = _bullet(section, "What lies close to what")
    published = both(
        lambda r: "{} and entropy {}".format(*pair(summaries[r]["published"]))
    )
    fp64 = both(lambda r: "{} and {}".format(*pair(summaries[r][BASELINE])))
    paper = both(
        lambda r: (
            f"{summaries[r]['targets']['gen_ppl']} and "
            f"{summaries[r]['targets']['entropy']}"
        )
    )
    runs = both(
        lambda r: (
            f"{registered[r]['gen_ppl']['value']:.2f} and "
            f"{registered[r]['entropy']['value']:.3f}"
        )
    )
    published_short = (published[0], published[1].replace("entropy ", ""))
    assert (
        f"gives Gen PPL {published[0]} for MDLM† and {published_short[1]} for ReMDM†"
        in close
    )
    assert f"({paper[0]}, {paper[1]})" in close
    assert f"gives {fp64[0]}, and {fp64[1]}" in close
    assert f"({runs[0]}, {runs[1]})" in close
    rule = _bullet(section, "The nucleus rule")
    (p0, z0), (p1, z1) = (distance(r, BASELINE) for r in rows)
    assert (
        f"{p0} below the registered run for MDLM† (about {z0} combined standard "
        f"errors) and {p1} below for ReMDM† (about {z1})" in rule
    )
    inclusive = both(
        lambda r: f"{summaries[r]['fp64-nucleus-inclusive']['gen_ppl']:.2f}"
    )
    assert f"gives {inclusive[0]} and {inclusive[1]}, slightly above" in rule
    (q0, y0), (q1, y1) = (distance(r, "fp64-nucleus-inclusive") for r in rows)
    assert f"(by {q0} and {q1}, about {y0} and {y1} combined standard errors)" in rule
    entropies = both(
        lambda r: f"{summaries[r]['fp64-nucleus-inclusive']['entropy']['mean']:.3f}"
    )
    reference = both(lambda r: f"{registered[r]['entropy']['value']:.3f}")
    assert (
        f"entropies {entropies[0]} and {entropies[1]} against the registered "
        f"{reference[0]} and {reference[1]}" in rule
    )
    remdm = summaries["remdm"]["fp64-nucleus-inclusive"]["entropy"]
    entropy = registered["remdm"]["entropy"]
    gap = remdm["mean"] - entropy["value"]
    combined = math.hypot(remdm["se"], entropy["standard_error"])
    assert f"{gap:.3f} higher, about {gap / combined:.1f} combined" in rule
    fp32 = "fp64-nucleus-fp32-network"
    changes = both(
        lambda r: f"{summaries[r]['paired'][fp32]['gen_ppl_ratio'] - 1:+.1%}"
    )
    network = _bullet(section, "The network's precision")
    # The documents write a negative change with the minus sign.
    shown = [change.replace("-", "\u2212") for change in changes]
    assert f"by {shown[0]} and {shown[1]}" in network
    largest = max(
        abs(math.log(summaries[r]["paired"][fp32]["gen_ppl_ratio"]))
        / summaries[r]["paired"][fp32]["log_ratio_se"]
        for r in rows
    )
    assert f"within about {largest:.1f} standard errors" in network


def test_the_follow_up_checks_quote_the_records() -> None:
    """The figures of the cumulative-sum check, the one-step check and the
    effect of the publisher's decoding."""
    section = _section(BENCHMARKS, FOLLOW_UP)
    cumsum = _bullet(section, "The cumulative sum")
    step = _bullet(section, "One step of the publisher's sampler")
    g1 = _json(GPU / "g1_cumsum.json")["states"]
    assert len(g1) == 10 and all(s["gpu_bf16_equals_emulation"] for s in g1)
    first = [s for s in g1 if s["t"] == 1.0]
    for state in first:
        assert f"{state['gpu_bf16']['row_final_sum']['max']}" in cumsum
        sizes = state["gpu_bf16"]["nucleus_size_masked_rows"]["mean"]
        assert f"{sizes:,.0f}" in cumsum
        assert f"{state['gpu_fp64']['nucleus_size_masked_rows']['mean']:,.0f}" in cumsum
    g2 = _json(GPU / "g2_step.json")["states"]
    largest = max(s["publisher_prob_sum_minus_one_max_abs"] for s in g2)
    assert f"within {math.ceil(largest * 1000) / 1000}" in step
    by_t: dict[float, list[dict[str, Any]]] = {}
    for state in g2:
        by_t.setdefault(state["t"], []).append(state)
    start = by_t[1.0][0]
    assert f"({start['publisher']['nucleus_size_mean']:,.0f})" in step
    assert f"{start['publisher']['entropy_mean']:.3f} nats" in step
    assert f"against {start['reference_fp64']['entropy_mean']:.3f}" in step
    for t in (0.8, 0.2):
        ours = " and ".join(
            f"{s['publisher']['nucleus_size_mean']:,.0f}" for s in by_t[t]
        )
        theirs = " and ".join(
            f"{s['reference_fp64']['nucleus_size_mean']:,.0f}" for s in by_t[t]
        )
        joined = {0.8: f"{ours} tokens (the two samples) against {theirs}"}
        assert joined.get(t, f"means of {ours} against {theirs}") in step, t
    effect = _json(RESULTS / "scoring" / "decode_effect_g3.json")
    decode = section.split("The publisher's own scoring", 1)[1].split("\n\n", 1)[0]
    published, fp64 = effect["published"], effect[BASELINE]
    assert (
        f"changes {published['differing']} and {fp64['differing']} of the 500" in decode
    )
    assert (
        f"by {published['relative_effect']:.3%} and {fp64['relative_effect']:.3%}"
        in decode
    )


def _sci(value: float, *, bound: bool = False) -> str:
    """Two significant digits times a power of ten, as the documents write
    them (``1.2``, the multiplication sign, ``10`` and a superscript exponent):
    the nearest, or, for a ``bound`` ("within"), rounded up."""
    exponent = math.floor(math.log10(abs(value)))
    superscript = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    digits = value / 10**exponent
    if bound:
        digits = math.ceil(digits * 10) / 10
    return f"{digits:.1f} \u00d7 10{superscript}"


def test_the_udlm_and_duo_page_quotes_the_agreement_records() -> None:
    section = _section(UDLM_DUO, "## Agreement with the publishers' code")
    networks = _bullet(section, "**Networks.**")
    chains = _bullet(section, "**Sampling chains.**")
    labels = {"duo": "Duo", "udlm": "UDLM"}
    for name, label in labels.items():
        network = _json(RESULTS / "network" / f"{name}_network.json")
        trace = _json(RESULTS / "chain" / f"{name}_chain_trace.json")
        dist = _json(RESULTS / "chain" / f"{name}_chain_dist.json")
        assert network["argmax_agreement"] == 1.0
        steps = trace["ancestral"] if name == "duo" else trace
        assert f"{_sci(network['max_abs_logit_difference'])} for {label}" in networks
        step = _sci(steps["max_abs_step_probability_difference"], bound=True)
        assert f"{step} ({label}" in chains, name
        time = _sci(steps["max_abs_time_input_difference"], bound=True)
        assert f"within {time}" in chains
        assert f"p = {dist['p_value']:.2f} ({label})" in chains
        assert f"{dist['samples_each']:,} samples on each side" in chains
    assert _json(RESULTS / "chain" / "duo_chain_trace.json")["greedy"][
        "greedy_tokens_equal_on_publisher_state"
    ]
