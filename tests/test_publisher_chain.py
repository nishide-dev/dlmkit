"""The comparison of the sampling chains with the publishers' recorded loops
(experiments/publisher_agreement/chain/dlmkit_chain.py): that its rule can
fail.

The recorded files are not in the repository. Here a record of the same shape
is made with DLMKit's own sampler, so these tests say nothing about the
publishers; they change one part of the record at a time and require the
verdict on that part, and no other, to fail."""

import copy
import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
CHAIN = ROOT / "experiments" / "publisher_agreement" / "chain"
REGISTRATION = json.loads((CHAIN / "registration.json").read_text(encoding="utf-8"))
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
