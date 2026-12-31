"""The comparison of the sampling chains with the publishers' recorded loops
(experiments/publisher_agreement/chain/dlmkit_chain.py): that its rule can
fail, and that the committed judgement and the page that quotes it follow from
the measured values.

The recorded files are not in the repository. For the first, a record of the
same shape is made with DLMKit's own sampler, so those tests say nothing about
the publishers; they change one part of the record at a time and require the
verdict on that part to fail. With the recorded files (marker
``experiment_records``), the traces are compared again."""

import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from experiment_records import ROOT, VARIABLE

CHAIN = ROOT / "experiments" / "publisher_agreement" / "chain"
REGISTRATION = json.loads((CHAIN / "registration.json").read_text(encoding="utf-8"))
JUDGEMENT = json.loads(
    (CHAIN / "results" / "judgement.json").read_text(encoding="utf-8")
)
CASES = ("duo_ancestral", "duo_greedy", "udlm")


@pytest.fixture
def chain(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(CHAIN))
    return importlib.import_module("dlmkit_chain")


def _record(chain: ModuleType, case: str, monkeypatch) -> dict[str, Any]:
    """A run of the sampler with its own draws, in the publisher's format."""
    settings = REGISTRATION["trace"]
    network, method, sampler = chain._setup(
        case, settings["vocab_size"], settings["num_steps"]
    )
    drawn: list[torch.Tensor] = []
    with monkeypatch.context() as patched:
        for name in ("sample_categorical", "sample_exponential_race"):
            original = getattr(chain.interpolating, name)

            def draw(log_probs, *, generator=None, _original=original):
                drawn.append(log_probs.exp())
                return _original(log_probs, generator=generator)

            patched.setattr(chain.interpolating, name, draw)
        tokens = sampler.sample(
            network,
            method=method,
            batch_size=settings["batch_size"],
            seq_len=settings["seq_len"],
            generator=torch.Generator().manual_seed(3),
        ).tokens
    return {"calls": list(network.calls), "q": drawn, "tokens": tokens}


def _verdicts(chain: ModuleType, case: str, record: dict[str, Any]) -> dict[str, bool]:
    settings = REGISTRATION["trace"]
    return chain.judge_trace(chain.compare_trace(case, record, settings), settings)


@pytest.mark.parametrize("case", CASES)
def test_a_trace_passes_against_itself_and_each_change_fails(
    chain: ModuleType, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _record(chain, case, monkeypatch)
    verdicts = _verdicts(chain, case, record)
    assert all(verdicts.values())
    assert ("final_tokens" in verdicts) == (case == "duo_greedy")

    def failed(change) -> set[str]:
        changed = copy.deepcopy(record)
        change(changed)
        return {k for k, ok in _verdicts(chain, case, changed).items() if not ok}

    def later(r: dict[str, Any]) -> None:
        x, sigma = r["calls"][2]
        r["calls"][2] = (x, sigma + 1e-4)

    def other_probability(r: dict[str, Any]) -> None:
        r["q"][3][0, 0, 0] += 1e-5

    def not_a_number(r: dict[str, Any]) -> None:
        r["q"][3][0, 0, 0] = torch.nan

    def rescaled(r: dict[str, Any]) -> None:
        r["q"] = [2 * q for q in r["q"]]

    assert failed(later) == {"time_input"}
    assert failed(other_probability) == {"step_probability"}
    assert failed(not_a_number) == {"step_probability"}
    assert failed(rescaled) == set()
    assert "draws" in failed(lambda r: r["q"].pop())
    assert "network_calls" in failed(lambda r: r["calls"].append(r["calls"][-1]))
    if case == "duo_greedy":

        def other_token(r: dict[str, Any]) -> None:
            r["tokens"][0, 0] = (r["tokens"][0, 0] + 1) % 11

        assert failed(other_token) == {"final_tokens"}


@pytest.mark.parametrize("case", ["duo_ancestral", "udlm"])
def test_the_distribution_test_separates_another_distribution(
    chain: ModuleType, case: str
) -> None:
    settings = REGISTRATION["distribution"] | {"batches": 2}
    cells = settings["vocab_size"] ** settings["seq_len"]
    uniform = torch.full((cells,), 20_000 // cells)
    measured = chain.compare_distribution(case, uniform, settings)
    assert not chain.judge_distribution(measured, settings)["distribution"]


def test_another_file_is_refused(chain: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "pub_udlm_dist.pt").write_bytes(b"another file")
    with pytest.raises(ValueError, match="not the registered file"):
        chain.load(tmp_path, "pub_udlm_dist.pt", REGISTRATION)


def _judged(chain: ModuleType, name: str, measured: dict[str, Any]) -> dict[str, bool]:
    kind = name.split("/")[0]
    judge = {"trace": chain.judge_trace, "distribution": chain.judge_distribution}
    return judge[kind](measured, REGISTRATION[kind])


def test_the_judgement_follows_from_its_values_by_the_registered_rule(
    chain: ModuleType,
) -> None:
    content = (CHAIN / "registration.json").read_bytes()
    assert JUDGEMENT["registration_sha256"] == hashlib.sha256(content).hexdigest()
    assert set(JUDGEMENT["cases"]) == {
        *(f"trace/{case}" for case in CASES),
        "distribution/duo_ancestral",
        "distribution/udlm",
    }
    for name, entry in JUDGEMENT["cases"].items():
        assert entry["verdicts"] == _judged(chain, name, entry["measured"]), name
        assert entry["passed"] == all(entry["verdicts"].values()), name


def test_the_udlm_and_duo_page_quotes_the_judgement() -> None:
    page = (ROOT / "docs" / "models" / "udlm-and-duo.md").read_text(encoding="utf-8")
    start = "- **Sampling chains, with the current methods and samplers.**"
    lines = [line for line in page.splitlines() if line.startswith(start)]
    assert len(lines) == 1
    text = lines[0]
    cases = {name: entry["measured"] for name, entry in JUDGEMENT["cases"].items()}
    assert f"commit `{JUDGEMENT['commit'][:7]}`" in text
    assert all(entry["passed"] for entry in JUDGEMENT["cases"].values())
    assert "All five cases passed" in text
    labels = {
        "duo_ancestral": "Duo, ancestral ending",
        "duo_greedy": "Duo, greedy ending",
        "udlm": "UDLM",
    }

    # Bounds ("within"), so rounded up.
    def bound(value: float, exponent: int) -> str:
        return f"{math.ceil(value * 10 ** (exponent + 1)) / 10:.1f}"

    for case, label in labels.items():
        step = cases[f"trace/{case}"]["step_probability"]["max_abs"]
        assert f"{bound(step, 7)} \u00d7 10⁻⁷ ({label})" in text
    time = max(cases[f"trace/{case}"]["time_input"]["max_abs"] for case in CASES)
    assert f"time inputs within {bound(time, 5)} \u00d7 10⁻⁵" in text
    for case, label in (("duo_ancestral", "Duo"), ("udlm", "UDLM")):
        measured = cases[f"distribution/{case}"]
        assert f"p = {measured['p_value']:.2f} ({label})" in text
        assert f"{measured['samples_each']:,} new samples" in text


@pytest.mark.experiment_records
def test_the_recorded_traces_are_still_followed(chain: ModuleType) -> None:
    # The registration holds the files' hashes, which `load` checks.
    directory = Path(os.environ[VARIABLE]) / CHAIN.relative_to(ROOT) / "traces"
    names = ("pub_duo_trace.pt", "pub_udlm_trace.pt")
    if not any((directory / name).exists() for name in names):
        pytest.skip(f"{VARIABLE} holds no recorded traces of the publishers' loops")
    duo = chain.load(directory, "pub_duo_trace.pt", REGISTRATION)
    udlm = chain.load(directory, "pub_udlm_trace.pt", REGISTRATION)
    published = {
        "duo_ancestral": duo["ancestral"],
        "duo_greedy": duo["greedy"],
        "udlm": udlm,
    }
    for case, record in published.items():
        assert all(_verdicts(chain, case, record).values()), case
