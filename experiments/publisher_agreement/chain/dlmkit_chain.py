"""DLMKit's side of the comparison of the sampling chains: the samplers and
methods of ``dlmkit.methods`` on the stand-in network, against the outputs
recorded from the publishers' loops (``pub_duo.py``, ``pub_udlm.py``).

``registration.md`` fixes what is compared and by which rule, and
``registration.json`` the numbers and the SHA-256 of the recorded files. Each
sampler runs through its public entry, ``sampler.sample(model, method=...)``:

- traces: the prior and every draw are replaced by the publisher's recorded
  states, so that each network call and each draw's distribution can be
  compared on the state the publisher had there;
- distributions: nothing is replaced, and the counts of the sampled sequences
  are compared with the publisher's.

Usage: dlmkit_chain.py --traces DIRECTORY --output NEW_FILE.json
"""

import argparse
import hashlib
import json
import platform
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
import transformers
from dlmkit_net import StubConfig, StubNet

import dlmkit
import dlmkit.samplers.interpolating as interpolating
from dlmkit.methods import (
    DiffusionMethod,
    duo_distilled_sampler,
    duo_method,
    duo_sampler,
    udlm_method,
    udlm_sampler,
)
from dlmkit.processes import UniformDiffusion
from dlmkit.samplers import InterpolatingAncestralSampler
from dlmkit.schedules import LinearTimeGrid

HERE = Path(__file__).resolve().parent
REGISTRATION = HERE / "registration.json"

PRESETS = {
    "duo_ancestral": (duo_method, duo_sampler),
    "duo_greedy": (duo_method, duo_distilled_sampler),
    "udlm": (udlm_method, udlm_sampler),
}


def _setup(
    case: str, vocab_size: int, num_steps: int
) -> tuple[StubNet, DiffusionMethod, InterpolatingAncestralSampler]:
    """The stand-in network, the preset method and the preset sampler, whose
    number of steps alone is changed."""
    method, preset = PRESETS[case]
    sampler = preset()
    grid = sampler.time_grid
    assert isinstance(grid, LinearTimeGrid)
    short = InterpolatingAncestralSampler(
        LinearTimeGrid(num_steps, t_end=grid.t_end),
        sampling_dtype=sampler.sampling_dtype,
        final_step=sampler.final_step,
    )
    network = StubNet(StubConfig(vocab_size=vocab_size)).eval()
    return network, method(vocab_size=vocab_size), short


@contextmanager
def _replay(states: list[torch.Tensor]) -> Generator[list[torch.Tensor]]:
    """Give the sampler ``states`` in place of its prior and its draws; yields
    the list of the log-probabilities each draw was to be made from. Draws
    beyond ``states`` get the last one (the counts then differ)."""
    drawn: list[torch.Tensor] = []

    def prior(self, shape, *, device=None, generator=None) -> torch.Tensor:
        assert tuple(shape) == tuple(states[0].shape)
        return states[0].clone()

    def draw(log_probs: torch.Tensor, *, generator=None) -> torch.Tensor:
        drawn.append(log_probs.clone())
        return states[min(len(drawn), len(states) - 1)].clone()

    with (
        patch.object(UniformDiffusion, "sample_prior", prior),
        patch.object(interpolating, "sample_categorical", draw),
        patch.object(interpolating, "sample_exponential_race", draw),
    ):
        yield drawn


def _largest(ours: list[torch.Tensor], theirs: list[torch.Tensor]) -> dict[str, Any]:
    pairs = list(zip(ours, theirs, strict=False))
    steps = [(a - b).abs().max().item() for a, b in pairs]
    relative = [((a - b).abs() / b).max().item() for a, b in pairs]
    # torch's maximum of values with a NaN is NaN, which no bound accepts.
    return {
        "max_abs": torch.tensor(steps, dtype=torch.float64).max().item(),
        "max_rel": torch.tensor(relative, dtype=torch.float64).max().item(),
        "per_step_max_abs": steps,
    }


def compare_trace(
    case: str, published: dict[str, Any], settings: dict[str, Any]
) -> dict[str, Any]:
    """The sampler's network calls and draws on the publisher's states."""
    network, method, sampler = _setup(
        case, settings["vocab_size"], settings["num_steps"]
    )
    greedy = sampler.final_step == "greedy"
    states = [x for x, _ in published["calls"]]
    if not greedy:
        states.append(published["tokens"])
    with _replay(states) as drawn:
        output = sampler.sample(
            network,
            method=method,
            batch_size=settings["batch_size"],
            seq_len=settings["seq_len"],
            generator=torch.Generator().manual_seed(0),
        )
    times = [sigma.double().reshape(-1) for _, sigma in published["calls"]]
    # The publishers draw from weights that need not sum to one.
    weights = [q.double() for q in published["q"]]
    measured: dict[str, Any] = {
        "publisher_calls": len(published["calls"]),
        "dlmkit_calls": len(network.calls),
        "dlmkit_nfe": output.nfe,
        "publisher_draws": len(weights),
        "dlmkit_draws": len(drawn),
        "time_input": _largest(
            [sigma.double().reshape(-1) for _, sigma in network.calls], times
        ),
        "step_probability": _largest(
            [log_probs.double().exp() for log_probs in drawn],
            [q / q.sum(-1, keepdim=True) for q in weights],
        ),
    }
    if greedy:
        # The last step draws nothing: these are the sampler's own tokens.
        measured["final_tokens_equal"] = torch.equal(output.tokens, published["tokens"])
    return measured


def judge_trace(measured: dict[str, Any], settings: dict[str, Any]) -> dict[str, bool]:
    calls = measured["publisher_calls"]
    verdicts = {
        "network_calls": measured["dlmkit_calls"] == calls
        and measured["dlmkit_nfe"] == calls,
        "draws": measured["dlmkit_draws"] == measured["publisher_draws"],
        "time_input": measured["time_input"]["max_abs"]
        <= settings["max_abs_time_input_difference"],
        "step_probability": measured["step_probability"]["max_abs"]
        <= settings["max_abs_step_probability_difference"],
    }
    if "final_tokens_equal" in measured:
        verdicts["final_tokens"] = measured["final_tokens_equal"]
    return verdicts


def compare_distribution(
    case: str, published: torch.Tensor, settings: dict[str, Any]
) -> dict[str, Any]:
    """A two-sample chi-square test of the counts of the sampled sequences."""
    v = settings["vocab_size"]
    network, method, sampler = _setup(case, v, settings["num_steps"])
    generator = torch.Generator().manual_seed(settings["seed"])
    place = v ** torch.arange(settings["seq_len"] - 1, -1, -1)
    cells = v ** settings["seq_len"]
    ours = torch.zeros(cells, dtype=torch.float64)
    for _ in range(settings["batches"]):
        network.calls.clear()
        tokens = sampler.sample(
            network,
            method=method,
            batch_size=settings["batch_size"],
            seq_len=settings["seq_len"],
            generator=generator,
        ).tokens
        ours += torch.bincount((tokens * place).sum(-1), minlength=cells).double()
    theirs = published.flatten().double()
    assert theirs.shape == ours.shape and theirs.sum() == ours.sum()
    total = ours + theirs
    keep = total > 0
    chi2 = ((ours - theirs) ** 2 / total)[keep].sum()
    dof = int(keep.sum().item()) - 1
    tail = torch.special.gammaincc(torch.tensor(dof / 2, dtype=torch.float64), chi2 / 2)
    return {
        "samples_each": int(ours.sum().item()),
        "cells": cells,
        "chi2": chi2.item(),
        "dof": dof,
        "p_value": tail.item(),
        "total_variation": 0.5 * ((ours - theirs).abs().sum() / ours.sum()).item(),
    }


def judge_distribution(
    measured: dict[str, Any], settings: dict[str, Any]
) -> dict[str, bool]:
    return {"distribution": measured["p_value"] >= settings["min_p_value"]}


def load(directory: Path, name: str, registration: dict[str, Any]) -> dict[str, Any]:
    """A recorded file, read only after its size and SHA-256 are checked."""
    path = directory / name
    content = path.read_bytes()
    entry = registration["traces"][name]
    if (len(content), hashlib.sha256(content).hexdigest()) != (
        entry["size"],
        entry["sha256"],
    ):
        raise ValueError(f"{name} is not the registered file")
    return torch.load(path, weights_only=True)


def compare(directory: Path, registration: dict[str, Any]) -> dict[str, Any]:
    """Every registered case: what was measured and its verdicts."""
    trace, distribution = registration["trace"], registration["distribution"]
    duo = load(directory, "pub_duo_trace.pt", registration)
    traces = {
        "duo_ancestral": duo["ancestral"],
        "duo_greedy": duo["greedy"],
        "udlm": load(directory, "pub_udlm_trace.pt", registration),
    }
    counts = {
        "duo_ancestral": load(directory, "pub_duo_dist.pt", registration)["counts"],
        "udlm": load(directory, "pub_udlm_dist.pt", registration)["counts"],
    }
    cases: dict[str, Any] = {}
    for case, published in traces.items():
        measured = compare_trace(case, published, trace)
        cases[f"trace/{case}"] = {
            "measured": measured,
            "verdicts": judge_trace(measured, trace),
        }
    for case, published in counts.items():
        measured = compare_distribution(case, published, distribution)
        cases[f"distribution/{case}"] = {
            "measured": measured,
            "verdicts": judge_distribution(measured, distribution),
        }
    for entry in cases.values():
        entry["passed"] = all(entry["verdicts"].values())
    return cases


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=HERE, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error("the output file exists; every attempt is kept")
    if _git("status", "--porcelain"):
        parser.error("the working tree is modified")
    torch.set_num_threads(1)
    content = REGISTRATION.read_bytes()
    report = {
        "commit": _git("rev-parse", "HEAD"),
        "registration_sha256": hashlib.sha256(content).hexdigest(),
        "environment": {
            "dlmkit": dlmkit.__version__,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "threads": torch.get_num_threads(),
        },
        "cases": compare(arguments.traces, json.loads(content)),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, indent=1) + "\n")
    for name, entry in report["cases"].items():
        print(name, "passed" if entry["passed"] else "failed", entry["verdicts"])


if __name__ == "__main__":
    main()
