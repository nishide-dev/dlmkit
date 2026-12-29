"""DLMKit's side of the UDLM chain comparison: UDLM's method and sampler
(128-step grid replaced by the same short grid) on the stand-in network,
against pub_udlm.py's output.

Usage: dlmkit_udlm.py trace PUB_TRACE.pt | dlmkit_udlm.py dist PUB_DIST.pt

Written for the API of DLMKit 0.4.0 (``sampler.sample`` takes the bound model
there); it does not run with later versions. Use the files of the tag
``v0.4.0``, this one and ``dlmkit_net.py``, with that version.
"""

import json
import math
import sys
from unittest.mock import patch

import torch
from dlmkit_net import StubConfig, StubNet

import dlmkit.samplers.interpolating as interpolating
from dlmkit.methods import udlm_method
from dlmkit.samplers import InterpolatingAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState

drawn: list[torch.Tensor] = []
_categorical = interpolating.sample_categorical


def _recording(
    log_probs: torch.Tensor, *, generator: torch.Generator | None = None
) -> torch.Tensor:
    drawn.append(log_probs.clone())
    return _categorical(log_probs, generator=generator)


patch.object(interpolating, "sample_categorical", _recording).start()


def setup(vocab_size: int, steps: int):
    sampler = InterpolatingAncestralSampler(
        LinearTimeGrid(steps, t_end=1e-5), final_step="stop"
    )
    network = StubNet(StubConfig(vocab_size=vocab_size))
    model = udlm_method(vocab_size=vocab_size).bind(network).eval()
    return model, sampler


def trace(path: str) -> dict:
    pub = torch.load(path)
    m, sampler = setup(11, 8)
    out = sampler.sample(
        m, batch_size=4, seq_len=6, generator=torch.Generator().manual_seed(0)
    )
    ours = [sigma.double() for _, sigma in m.network.calls]
    theirs = [sigma.double().reshape(-1) for _, sigma in pub["calls"]]
    model_times, alpha, one_minus_alpha = interpolating._ancestral_schedule(
        m.process,
        interpolating._ancestral_times(sampler.time_grid, "stop", torch.device("cpu")),
        "stop",
    )
    log_pi = m.process.prior_log_probs(
        11, dtype=torch.float32, device=torch.device("cpu")
    )
    diffs, rels = [], []
    for i, q in enumerate(pub["q"]):
        x, _ = pub["calls"][i]
        with torch.no_grad():
            log_probs = m.predict(
                DiffusionState(x=x, t=model_times[i].expand(4))
            ).log_probs
        drawn.clear()
        interpolating._ancestral_draw(
            log_probs,
            x,
            interpolating._step_values(alpha, one_minus_alpha, i),
            log_pi,
            None,
            torch.Generator().manual_seed(i),
        )
        ours_p = drawn[0].double().exp()
        theirs_p = q.double() / q.double().sum(-1, keepdim=True)
        diffs.append((ours_p - theirs_p).abs().max().item())
        rels.append(((ours_p - theirs_p).abs() / theirs_p).max().item())
    return {
        "publisher_calls": len(theirs),
        "dlmkit_calls": len(ours),
        "dlmkit_nfe": out.nfe,
        "publisher_draws": len(pub["q"]),
        "max_abs_time_input_difference": max(
            (a - b).abs().max().item() for a, b in zip(ours, theirs, strict=True)
        ),
        "max_rel_time_input_difference": max(
            ((a - b).abs() / b).max().item() for a, b in zip(ours, theirs, strict=True)
        ),
        "publisher_time_inputs_first_last": [theirs[0][0].item(), theirs[-1][0].item()],
        "dlmkit_time_inputs_first_last": [ours[0][0].item(), ours[-1][0].item()],
        "max_abs_step_probability_difference": max(diffs),
        "max_rel_step_probability_difference": max(rels),
        "per_step_max_abs": diffs,
    }


def dist(path: str) -> dict:
    published = torch.load(path)["counts"].double()
    m, sampler = setup(5, 4)
    counts = torch.zeros(125, dtype=torch.float64)
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        m.network.calls.clear()
        drawn.clear()
        tokens = sampler.sample(m, batch_size=10_000, seq_len=3, generator=g).tokens
        counts += torch.bincount(
            tokens[:, 0] * 25 + tokens[:, 1] * 5 + tokens[:, 2], minlength=125
        ).double()
    total = counts + published
    keep = total > 0
    chi2 = (((counts - published) ** 2) / total)[keep].sum().item()
    dof = int(keep.sum().item()) - 1
    z = ((chi2 / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))
    return {
        "samples_each": int(counts.sum().item()),
        "cells": 125,
        "chi2": chi2,
        "dof": dof,
        "p_value": 0.5 * math.erfc(z / math.sqrt(2)),
        "total_variation": 0.5
        * (counts / counts.sum() - published / published.sum()).abs().sum().item(),
    }


if __name__ == "__main__":
    mode, path = sys.argv[1], sys.argv[2]
    print(json.dumps(trace(path) if mode == "trace" else dist(path), indent=1))
