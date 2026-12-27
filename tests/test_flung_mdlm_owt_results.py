"""The result of the FLUNG / MDLM comparison on OpenWebText.

The repository keeps the registration (the experiment's README, config.json
and rule.py), the judgement and the manifest of the records, which were
never committed. From these alone: the judgement's verdicts and reading are
those the registered rule gives for its values and intervals, it was made
under the registered configuration at the registered commit, the manifest
lists the expected records, and every figure of the result on the
documentation pages is the judgement's.

With the records (marker ``experiment_records``): the rows made again at the
run's commit from a clean tree have the run's record but for the commit,
each arm was trained from the recorded rows under the registered
configuration at that commit, every sample chunk names its arm's model and
the registered sampling settings, every score chunk names its ids and the
registered scoring settings, the committed judgement is the one recomputed
from the score chunks, the environment the pages state is the one the
training records hold, and the figures of the unregistered look are those of
its output. The networks are not run again. The script that made the records
is not in the tree any more; the hashes it wrote are recomputed here in its
way. CPU only; no network."""

import hashlib
import importlib.util
import json
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from experiment_records import manifest, records

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "flung_mdlm_owt"
RESULTS = EXPERIMENT / "results"
RESULTS_PATH = "results"
README = EXPERIMENT / "README.md"
CONFIG = json.loads((EXPERIMENT / "config.json").read_text())
VALIDATION = ROOT / "docs" / "validation" / "by-use.md"
RELEASE_NOTE = ROOT / "docs" / "releases" / "unreleased.md"
RUN_COMMIT = "6d50f8ae2b58fabd4bee1991791b076f3d0d4bd3"
DATA_COMMIT = "a9785562e3c31acd606d9c9039c1d8bd473afc26"
ARMS = ("flung", "mdlm")
CHUNKS = 20
ENVIRONMENT = {
    "python": "3.11.17",
    "torch": "2.15.0",
    "transformers": "5.26.0",
    "tokenizers": "0.23.3",
}
GPU = "NVIDIA RTX 6000 Ada Generation"
OTHER_RECORDS = [
    "outputs/data/data.json",
    "outputs/data/reference.pt",
    "outputs/logs/judge.log",
    "outputs/logs/sample-flung.log",
    "outputs/logs/sample-mdlm.log",
    "outputs/logs/score.log",
    "outputs/logs/train-mdlm.log",
    "outputs/probe/flung.json",
    "outputs/probe/mdlm.json",
    "outputs/probe/suggestion.json",
    "recheck/data/data.json",
    "unregistered/sample_look.json",
    "unregistered/sample_look.py",
]


@pytest.fixture(scope="module")
def rule() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "flung_mdlm_owt_results_rule", EXPERIMENT / "rule.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def judgement() -> dict[str, Any]:
    return json.loads((RESULTS / "judgement.json").read_text())


def _config_sha256(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def _minus(text: str) -> str:
    return text.replace("-", "\N{MINUS SIGN}")


def _rows(judgement: dict[str, Any]) -> list[str]:
    """The two table rows the pages give for the registered verdicts."""
    arms, intervals = judgement["arms"], judgement["intervals"]
    low, high = intervals["gen_ppl_ratio"]
    entropy_low, entropy_high = intervals["entropy_difference"]
    verdicts = judgement["verdicts"]
    return [
        "| Generative perplexity (GPT-2 Large) | "
        f"{arms['flung']['gen_ppl']:.2f} | {arms['mdlm']['gen_ppl']:.2f} | "
        f"ratio {judgement['gen_ppl_ratio']:.4f} | [{low:.4f}, {high:.4f}] | "
        f"[1/1.1, 1.1] | `{verdicts['gen_ppl']}` |",
        "| Unigram entropy (nats) | "
        f"{arms['flung']['entropy']:.3f} | {arms['mdlm']['entropy']:.3f} | "
        + _minus(
            f"difference {judgement['entropy_difference']:.3f} | "
            f"[{entropy_low:.3f}, {entropy_high:.3f}] | [-0.05, 0.05] | "
        )
        + f"`{verdicts['entropy']}` |",
    ]


def test_the_verdicts_and_the_reading_follow_from_the_rule(
    rule: ModuleType, judgement: dict[str, Any]
) -> None:
    settings = CONFIG["rule"]
    arms = judgement["arms"]
    assert judgement["gen_ppl_ratio"] == pytest.approx(
        arms["flung"]["gen_ppl"] / arms["mdlm"]["gen_ppl"], rel=1e-12
    )
    assert judgement["entropy_difference"] == pytest.approx(
        arms["flung"]["entropy"] - arms["mdlm"]["entropy"], rel=1e-12
    )
    verdicts = {
        "gen_ppl": rule.gen_ppl_verdict(
            judgement["intervals"]["gen_ppl_ratio"], settings["gen_ppl_band"]
        ),
        "entropy": rule.entropy_verdict(
            judgement["intervals"]["entropy_difference"], settings["entropy_band"]
        ),
    }
    assert (
        verdicts
        == judgement["verdicts"]
        == {
            "gen_ppl": "inconclusive",
            "entropy": "flung_lower",
        }
    )
    assert judgement["reading"] == rule.reading(
        verdicts["gen_ppl"], verdicts["entropy"]
    )
    assert judgement["reading"].startswith("no reading")
    assert all(arm["samples"] == 1000 for arm in arms.values())
    assert judgement["dropped_tokens"] == {"flung": 0.0, "mdlm": 0.0}


def test_the_judgement_was_made_under_the_registration_at_its_commit(
    judgement: dict[str, Any],
) -> None:
    assert judgement["config_sha256"] == _config_sha256(CONFIG)
    code = judgement["code"]
    clean_run = {"commit": RUN_COMMIT, "clean": True}
    assert code["train"] == {arm: clean_run for arm in ARMS}
    assert code["samples"] == {arm: [clean_run] for arm in ARMS}
    assert code["scores"] == [clean_run] and code["judge"] == clean_run
    # The rows were written earlier, with uncommitted changes in the guarded
    # paths; their data settings are bound to the registration's by hash.
    assert code["data"] == {"commit": DATA_COMMIT, "clean": False}


def test_the_repository_keeps_the_judgement_and_the_manifest() -> None:
    names = sorted(path.name for path in RESULTS.iterdir())
    assert names == ["judgement.json", "records-manifest.json"]


def test_the_manifest_lists_the_expected_records() -> None:
    expected = list(OTHER_RECORDS)
    for arm in ARMS:
        expected += [
            f"outputs/{arm}/final/config.json",
            f"outputs/{arm}/log.jsonl",
            f"outputs/{arm}/train.json",
        ]
        expected += [f"outputs/{arm}/samples/chunk-{i}.pt" for i in range(CHUNKS)]
        expected += [f"outputs/{arm}/scores/chunk-{i}.json" for i in range(CHUNKS)]
    expected += [f"outputs/reference/scores/chunk-{i}.json" for i in range(CHUNKS)]
    record = manifest(EXPERIMENT, RESULTS_PATH)
    assert sorted(entry["path"] for entry in record["files"]) == sorted(expected)
    assert record["code_commit"] == RUN_COMMIT


def _passage(page: Path, start: str, end: str | None = None) -> str:
    """The text of ``page`` from ``start``, which occurs once, up to the next
    ``end`` (to the end of the page without one)."""
    text = page.read_text()
    assert text.count(start) == 1, start
    begin = text.index(start)
    return text[begin : None if end is None else text.index(end, begin)]


def _readme(start: str, end: str) -> str:
    result = _passage(README, "## Result of the registered run")
    begin = result.index(start)
    return result[begin : result.index(end, begin)]


def _validation(start: str, end: str) -> str:
    section = _passage(
        VALIDATION, "## FLUNG against MDLM on OpenWebText", "## Other recorded runs"
    )
    begin = section.index(start)
    return section[begin : section.index(end, begin)]


def _verdict_passages() -> list[str]:
    return [
        _readme("**The registered verdicts.**", "**The reference rows"),
        _validation("**Results.**", "**What this shows.**"),
    ]


def _reference_passages() -> list[str]:
    return [
        _readme("**The reference rows", "**Observations outside"),
        _validation("The 1,000 held-out reference rows", "The judgement is committed"),
    ]


def _outside_passages() -> list[str]:
    return [
        _readme("**Observations outside the registered rule.**", "**Limits.**"),
        _validation("**Outside the registered rule.**", "Not verified for this"),
    ]


def test_the_passages_state_the_verdicts(judgement: dict[str, Any]) -> None:
    for passage in _verdict_passages():
        for row in _rows(judgement):
            assert row in passage
        assert f'"{judgement["reading"]}"' in passage


def test_the_passages_state_the_reference_rows(judgement: dict[str, Any]) -> None:
    reference = judgement["reference"]
    for passage in _reference_passages():
        assert f"{reference['samples']:,}" in passage
        assert f"{reference['gen_ppl']:.2f}" in passage
        assert f"{reference['entropy']:.3f}" in passage


def test_the_run_passage_states_the_counts_of_the_judgement(
    judgement: dict[str, Any],
) -> None:
    passage = _readme("**The run.**", "**The registered verdicts.**")
    arms, reference = judgement["arms"], judgement["reference"]
    assert (
        f"{arms['flung']['scored_tokens']:,.0f} scored ids over FLUNG's "
        f"{arms['flung']['samples']:,} samples, "
        f"{arms['mdlm']['scored_tokens']:,.0f} over MDLM's and "
        f"{reference['scored_tokens']:,.0f} over the {reference['samples']:,} "
        "reference rows"
    ) in passage
    assert set(judgement["dropped_tokens"].values()) == {0.0}
    assert "dropped no id in either arm" in passage


def test_the_pages_state_the_differences_from_the_reference_rows(
    judgement: dict[str, Any],
) -> None:
    arms, reference = judgement["arms"], judgement["reference"]
    below = f"{reference['entropy'] - arms['flung']['entropy']:.3f} nats below"
    above = f"{arms['mdlm']['entropy'] - reference['entropy']:.3f} above"
    for passage in _outside_passages():
        assert below in passage and above in passage
    ratio = min(arm["gen_ppl"] for arm in arms.values()) / reference["gen_ppl"]
    assert ratio > 10
    assert "more than ten times the reference rows'" in _outside_passages()[0]


def test_the_release_note_states_the_judgement(judgement: dict[str, Any]) -> None:
    text = RELEASE_NOTE.read_text()
    start = text.index("**The registered comparison of FLUNG with MDLM")
    item = text[start : text.index("\n", start)]
    arms, intervals = judgement["arms"], judgement["intervals"]
    low, high = intervals["gen_ppl_ratio"]
    entropy_low, entropy_high = intervals["entropy_difference"]
    assert (
        f"FLUNG {arms['flung']['gen_ppl']:.2f}, MDLM {arms['mdlm']['gen_ppl']:.2f}, "
        f"ratio {judgement['gen_ppl_ratio']:.4f}, interval [{low:.4f}, {high:.4f}]"
    ) in item
    assert (
        f"FLUNG {arms['flung']['entropy']:.3f}, MDLM {arms['mdlm']['entropy']:.3f}, "
        + _minus(
            f"difference {judgement['entropy_difference']:.3f}, "
            f"interval [{entropy_low:.3f}, {entropy_high:.3f}]"
        )
    ) in item
    assert "`inconclusive`" in item and "`flung_lower`" in item


# With the records.


def _stored() -> Path:
    return records(EXPERIMENT, RESULTS_PATH)


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def _train_sha256(arm: str, rows_sha256: str) -> str:
    """What an arm's training was made from: its rows, the data, the arm's
    model and the training settings."""
    settings = CONFIG["arms"][arm]
    return _config_sha256(
        {
            "rows_sha256": rows_sha256,
            "data": CONFIG["data"],
            "arm": {"preset": settings["preset"], "options": settings["options"]},
            "training": CONFIG["training"],
        }
    )


def _sample_sha256(arm: str, model_sha256: str) -> str:
    """What an arm's samples were made from: its model and the sampling
    settings."""
    return _config_sha256(
        {
            "model_sha256": model_sha256,
            "sampler": CONFIG["arms"][arm]["sampler"],
            "sampling": CONFIG["sampling"],
            "sequence_length": CONFIG["data"]["sequence_length"],
        }
    )


def _tokens_sha256(tokens: torch.Tensor) -> str:
    """The SHA-256 of the ids as int64 bytes, row by row."""
    return hashlib.sha256(tokens.to(torch.int64).numpy().tobytes()).hexdigest()


def _scores(directory: Path) -> dict[str, list[float]]:
    """The per-sample values of the score chunks, in chunk order."""
    values: dict[str, list[float]] = {}
    for index in range(CHUNKS):
        record = _json(directory / f"chunk-{index}.json")
        for name in ("nll_sum", "scored_tokens", "dropped_tokens", "entropy"):
            values.setdefault(name, []).extend(record[name])
    return values


@pytest.mark.experiment_records
def test_each_arm_was_trained_from_the_rows_under_the_registration() -> None:
    outputs = _stored() / "outputs"
    data = _json(outputs / "data" / "data.json")
    assert data["data_sha256"] == _config_sha256(CONFIG["data"])
    assert data["code"] == {"commit": DATA_COMMIT, "clean": False}
    for arm in ARMS:
        trained = _json(outputs / arm / "train.json")
        assert trained["train_sha256"] == _train_sha256(arm, data["train_sha256"])
        assert trained["steps"] == CONFIG["training"]["max_steps"] == 17000
        assert trained["train_rows"] == data["train_rows"]
        assert trained["code"] == {"commit": RUN_COMMIT, "clean": True}
        environment = trained["environment"]
        assert environment["gpu"] == GPU and environment["device"] == "cuda"
        versions = environment["versions"]
        assert {key: versions[key] for key in ENVIRONMENT} == ENVIRONMENT
        lines = (outputs / arm / "log.jsonl").read_text().splitlines()
        log = [json.loads(line) for line in lines]
        assert [line["step"] for line in log] == list(range(100, 17001, 100))


@pytest.mark.experiment_records
def test_the_rows_made_again_from_a_clean_tree_are_the_runs() -> None:
    run_record = _json(_stored() / "outputs" / "data" / "data.json")
    again = _json(_stored() / "recheck" / "data" / "data.json")
    assert {key: value for key, value in again.items() if key != "code"} == {
        key: value for key, value in run_record.items() if key != "code"
    }
    assert again["code"] == {"commit": RUN_COMMIT, "clean": True}
    passage = _readme("**The run.**", "**The registered verdicts.**")
    assert f"the same {again['train_rows']:,} training rows" in passage
    assert f"{again['held_out_rows']:,} held-out rows" in passage


@pytest.mark.experiment_records
def test_every_chunk_names_what_it_was_made_from() -> None:
    outputs = _stored() / "outputs"
    scoring = {"scoring": CONFIG["scoring"]}
    vocab = CONFIG["data"]["vocab_size"]

    def score_key(tokens: torch.Tensor) -> str:
        return _config_sha256(
            {**scoring, "vocab_size": vocab, "tokens_sha256": _tokens_sha256(tokens)}
        )

    for arm in ARMS:
        model = _json(outputs / arm / "train.json")["model_sha256"]
        key = _sample_sha256(arm, model)
        for index in range(CHUNKS):
            chunk = torch.load(outputs / arm / "samples" / f"chunk-{index}.pt")
            assert chunk["sample_sha256"] == key
            assert chunk["tokens"].shape == (50, 256)
            score = _json(outputs / arm / "scores" / f"chunk-{index}.json")
            assert score["score_sha256"] == score_key(chunk["tokens"])
    reference = torch.load(outputs / "data" / "reference.pt")
    data = _json(outputs / "data" / "data.json")
    assert _tokens_sha256(reference) == data["reference_sha256"]
    for index in range(CHUNKS):
        rows = reference[index * 50 : (index + 1) * 50].to(torch.int64)
        score = _json(outputs / "reference" / "scores" / f"chunk-{index}.json")
        assert score["score_sha256"] == score_key(rows)


@pytest.mark.experiment_records
def test_the_judgement_is_the_one_recomputed_from_the_records(
    rule: ModuleType, judgement: dict[str, Any]
) -> None:
    outputs = _stored() / "outputs"
    scores = {arm: _scores(outputs / arm / "scores") for arm in ARMS}
    found = rule.judge(scores, CONFIG["rule"], num_samples=1000)
    reference = rule.summarize(_scores(outputs / "reference" / "scores"))
    assert {**found, "reference": reference} == {
        key: judgement[key] for key in [*found, "reference"]
    }
    assert _json(_stored() / RESULTS_PATH / "judgement.json") == judgement


@pytest.mark.experiment_records
def test_the_figures_of_the_unregistered_look_are_its_outputs() -> None:
    look = _json(_stored() / "unregistered" / "sample_look.json")
    text = README.read_text()
    validation = VALIDATION.read_text()
    for name in ("flung", "mdlm", "reference"):
        figure = f"{look[name]['distinct_ids_mean']:.1f}"
        assert figure in text and figure in validation
    top = look["flung"]["most_frequent"][0]
    assert f'"{top["text"]}" ({top["count"]:,} of 256,000 ids)' in text
