"""DLMKit's side of the Duo chain comparison: duo_config's sampler on the
stand-in network, compared with the publisher's recorded loop
(pub_duo.py's output).

Usage: dlmkit_duo.py trace PUB_TRACE.pt | dlmkit_duo.py dist PUB_DIST.pt
"""

import json
import math
import sys
from collections.abc import Callable
from typing import Literal, TypeVar, cast

import torch
from dlmkit_net import StubConfig, StubNet

import dlmkit.samplers.interpolating as interpolating
from dlmkit.models import DiffusionLanguageModel, duo_config
from dlmkit.protocols import HasInterpolatingMarginal
from dlmkit.samplers import InterpolatingAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState

drawn: list[torch.Tensor] = []
_race = interpolating.sample_exponential_race
_categorical = interpolating.sample_categorical


FinalStep = Literal["to_zero", "stop", "denoise", "greedy"]


F = TypeVar("F", bound=Callable[..., torch.Tensor])


def _recording(function: F) -> F:
    def wrapped(log_probs: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        drawn.append(log_probs.clone())
        return function(log_probs, *args, **kwargs)

    return cast(F, wrapped)


def _calls(m: DiffusionLanguageModel) -> list[tuple[torch.Tensor, torch.Tensor]]:
    network = m.network
    assert isinstance(network, StubNet)
    return network.calls


def _process(m: DiffusionLanguageModel) -> HasInterpolatingMarginal:
    return cast(HasInterpolatingMarginal, m.process)


interpolating.sample_exponential_race = _recording(_race)
interpolating.sample_categorical = _recording(_categorical)


def model(vocab_size: int, final_step: FinalStep, steps: int) -> DiffusionLanguageModel:
    sampler = InterpolatingAncestralSampler(
        LinearTimeGrid(steps, t_end=1e-5),
        sampling_dtype="float64",
        final_step=final_step,
    )
    return DiffusionLanguageModel(
        duo_config(network=StubConfig(vocab_size=vocab_size), sampler=sampler)
    ).eval()


def trace(path: str) -> dict:
    published = torch.load(path)
    report = {}
    cases: tuple[tuple[str, FinalStep], ...] = (
        ("ancestral", "denoise"),
        ("greedy", "greedy"),
    )
    for removal, final_step in cases:
        pub = published[removal]
        m = model(11, final_step, 8)
        sampler = InterpolatingAncestralSampler(
            LinearTimeGrid(8, t_end=1e-5),
            sampling_dtype="float64",
            final_step=final_step,
        )
        # 1. The chain's own calls: count and the time input.
        _calls(m).clear()
        out = sampler.sample(
            m, batch_size=4, seq_len=6, generator=torch.Generator().manual_seed(0)
        )
        ours = [sigma for _, sigma in _calls(m)]
        theirs = [sigma for _, sigma in pub["calls"]]
        sigma_diff = max(
            (a.double() - b.double().reshape(-1)).abs().max().item()
            for a, b in zip(ours, theirs, strict=True)
        )
        sigma_rel = max(
            ((a.double() - b.double().reshape(-1)).abs() / b.double().reshape(-1))
            .max()
            .item()
            for a, b in zip(ours, theirs, strict=True)
        )
        # 2. Each step on the publisher's states (teacher forcing).
        times = interpolating._ancestral_schedule(
            _process(m),
            interpolating._ancestral_times(
                sampler.time_grid, final_step, torch.device("cpu")
            ),
            final_step,
        )
        model_times, alpha, one_minus_alpha = times
        step_diffs, step_rel = [], []
        log_pi = _process(m).prior_log_probs(
            11, dtype=torch.float64, device=torch.device("cpu")
        )
        n_draws = len(pub["q"])
        for i in range(n_draws):
            x, _ = pub["calls"][i]
            state = DiffusionState(x=x, t=model_times[i].expand(4))
            with torch.no_grad():
                log_probs = m.predict(state).log_probs
            assert log_probs is not None
            log_probs = interpolating._in_sampling_dtype(
                log_probs, x, _process(m), torch.float64
            )
            drawn.clear()
            values = interpolating._step_values(alpha, one_minus_alpha, i)
            interpolating._ancestral_draw(
                log_probs,
                x,
                values,
                log_pi,
                torch.float64,
                torch.Generator().manual_seed(i),
            )
            ours_p = drawn[0].exp()
            q = pub["q"][i].double()
            theirs_p = q / q.sum(-1, keepdim=True)
            step_diffs.append((ours_p - theirs_p).abs().max().item())
            step_rel.append(
                ((ours_p - theirs_p).abs() / theirs_p.clamp_min(1e-300)).max().item()
            )
        entry = {
            "publisher_calls": len(pub["calls"]),
            "dlmkit_nfe": out.nfe,
            "dlmkit_calls": len(ours),
            "publisher_draws": n_draws,
            "max_abs_time_input_difference": sigma_diff,
            "max_rel_time_input_difference": sigma_rel,
            "publisher_time_inputs_first_last": [
                theirs[0].reshape(-1)[0].item(),
                theirs[-1].reshape(-1)[0].item(),
            ],
            "dlmkit_time_inputs_first_last": [ours[0][0].item(), ours[-1][0].item()],
            "max_abs_step_probability_difference": max(step_diffs),
            "max_rel_step_probability_difference": max(step_rel),
            "per_step_max_abs": step_diffs,
        }
        if removal == "greedy":
            x_last, _sigma_last = pub["calls"][-1]
            state = DiffusionState(x=x_last, t=model_times[-1].expand(4))
            with torch.no_grad():
                logits = m.predict(state).logits
            assert logits is not None
            ours_tokens = interpolating._greedy(logits)
            entry["greedy_tokens_equal_on_publisher_state"] = bool(
                torch.equal(ours_tokens, pub["tokens"])
            )
        report[removal] = entry
    return report


def dist(path: str) -> dict:
    published = torch.load(path)["counts"].flatten().double()
    m = model(5, "denoise", 4)
    s = InterpolatingAncestralSampler(
        LinearTimeGrid(4, t_end=1e-5), sampling_dtype="float64", final_step="denoise"
    )
    counts = torch.zeros(125, dtype=torch.float64)
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        _calls(m).clear()
        drawn.clear()
        tokens = s.sample(m, batch_size=10_000, seq_len=3, generator=g).tokens
        index = tokens[:, 0] * 25 + tokens[:, 1] * 5 + tokens[:, 2]
        counts += torch.bincount(index, minlength=125).double()
    # Two-sample chi-square on the 125 cells (equal totals).
    total = counts + published
    keep = total > 0
    chi2 = (((counts - published) ** 2) / total)[keep].sum().item()
    dof = int(keep.sum().item()) - 1
    # Wilson-Hilferty normal approximation to the chi-square tail.
    z = ((chi2 / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))
    p = 0.5 * math.erfc(z / math.sqrt(2))
    tv = 0.5 * (counts / counts.sum() - published / published.sum()).abs().sum().item()
    return {
        "samples_each": int(counts.sum().item()),
        "cells": 125,
        "chi2": chi2,
        "dof": dof,
        "p_value": p,
        "total_variation": tv,
    }


if __name__ == "__main__":
    mode, path = sys.argv[1], sys.argv[2]
    result = trace(path) if mode == "trace" else dist(path)
    print(json.dumps(result, indent=1))
