"""The rule of the FLUNG / MDLM comparison on OpenWebText, as pure
functions of the per-sample scores. The constants are in config.json under
``rule``; README.md states the rule in words.

Each arm's samples are scored independently. Per arm:

- the generative perplexity is token-weighted, ``exp(sum nll / sum tokens)``
  over the samples' scored tokens;
- the entropy is the mean over samples of each sample's unigram entropy (in
  nats).

The compared quantities are the ratio of the generative perplexities
(FLUNG / MDLM) and the difference of the mean entropies (FLUNG - MDLM). Their
confidence intervals are percentile bootstrap intervals: each resample draws
every arm's samples with replacement, independently, as many as it has, from
one seeded generator.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

ARMS = ("flung", "mdlm")


def gen_ppl(nll_sum: Sequence[float], scored_tokens: Sequence[float]) -> float:
    """``exp(sum nll / sum tokens)``.

    Raises:
        ValueError: If no token is scored.
    """
    tokens = sum(scored_tokens)
    if tokens <= 0:
        raise ValueError("no scored tokens")
    return math.exp(sum(nll_sum) / tokens)


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("no values")
    return sum(values) / len(values)


def summarize(scores: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """An arm's sample count, generative perplexity and mean entropy."""
    return {
        "samples": len(scores["entropy"]),
        "scored_tokens": sum(scores["scored_tokens"]),
        "gen_ppl": gen_ppl(scores["nll_sum"], scores["scored_tokens"]),
        "entropy": mean(scores["entropy"]),
    }


def _resampled(
    scores: Mapping[str, Sequence[float]], resamples: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """The arm's log generative perplexity and mean entropy in each
    resample, ``[resamples]`` each, in float64."""
    nll = torch.tensor(scores["nll_sum"], dtype=torch.float64)
    tokens = torch.tensor(scores["scored_tokens"], dtype=torch.float64)
    entropy = torch.tensor(scores["entropy"], dtype=torch.float64)
    count = len(entropy)
    index = torch.randint(0, count, (resamples, count), generator=generator)
    log_ppl = nll[index].sum(-1) / tokens[index].sum(-1)
    return log_ppl, entropy[index].mean(-1)


def _interval(values: torch.Tensor, confidence: float) -> tuple[float, float]:
    """The percentile interval (linear interpolation between order
    statistics, ``torch.quantile``)."""
    tail = (1 - confidence) / 2
    low, high = torch.quantile(
        values, torch.tensor([tail, 1 - tail], dtype=torch.float64)
    ).tolist()
    return low, high


def bootstrap(
    flung: Mapping[str, Sequence[float]],
    mdlm: Mapping[str, Sequence[float]],
    *,
    resamples: int,
    seed: int,
    confidence: float,
) -> dict[str, list[float]]:
    """The intervals of the ratio of generative perplexities (FLUNG / MDLM)
    and of the difference of mean entropies (FLUNG - MDLM). The FLUNG arm is
    resampled first, then the MDLM arm, from one generator seeded with
    ``seed``."""
    generator = torch.Generator().manual_seed(seed)
    flung_ppl, flung_entropy = _resampled(flung, resamples, generator)
    mdlm_ppl, mdlm_entropy = _resampled(mdlm, resamples, generator)
    low, high = _interval(flung_ppl - mdlm_ppl, confidence)
    return {
        "gen_ppl_ratio": [math.exp(low), math.exp(high)],
        "entropy_difference": list(_interval(flung_entropy - mdlm_entropy, confidence)),
    }


def gen_ppl_verdict(interval: Sequence[float], band: float) -> str:
    """``flung_lower`` when the whole interval of the ratio is below
    ``1 / (1 + band)``, ``mdlm_lower`` when it is above ``1 + band``,
    ``comparable`` when it lies inside ``[1 / (1 + band), 1 + band]``, and
    ``inconclusive`` otherwise."""
    low, high = interval
    lower, upper = 1 / (1 + band), 1 + band
    if high < lower:
        return "flung_lower"
    if low > upper:
        return "mdlm_lower"
    if lower <= low and high <= upper:
        return "comparable"
    return "inconclusive"


def entropy_verdict(interval: Sequence[float], band: float) -> str:
    """``flung_higher`` when the whole interval of the difference is above
    ``band``, ``flung_lower`` when it is below ``-band``, ``comparable`` when
    it lies inside ``[-band, band]``, and ``inconclusive`` otherwise."""
    low, high = interval
    if low > band:
        return "flung_higher"
    if high < -band:
        return "flung_lower"
    if -band <= low and high <= band:
        return "comparable"
    return "inconclusive"


_NOT_BETTER = "but also the lower entropy: not read as better samples"
READINGS = {
    ("flung_lower", "comparable"): (
        "FLUNG has the lower generative perplexity at a comparable entropy"
    ),
    ("flung_lower", "flung_higher"): (
        "FLUNG has the lower generative perplexity and the higher entropy"
    ),
    ("flung_lower", "flung_lower"): (
        f"FLUNG has the lower generative perplexity {_NOT_BETTER}"
    ),
    ("mdlm_lower", "comparable"): (
        "MDLM has the lower generative perplexity at a comparable entropy"
    ),
    ("mdlm_lower", "flung_lower"): (
        "MDLM has the lower generative perplexity and the higher entropy"
    ),
    ("mdlm_lower", "flung_higher"): (
        f"MDLM has the lower generative perplexity {_NOT_BETTER}"
    ),
    ("comparable", "comparable"): "comparable in generative perplexity and entropy",
}


def reading(gen_ppl: str, entropy: str) -> str:
    """The sentence each pair of verdicts is reported as; any pair with an
    inconclusive verdict, or not listed, is reported with the two verdicts
    and no reading."""
    return READINGS.get(
        (gen_ppl, entropy),
        f"no reading: generative perplexity {gen_ppl}, entropy {entropy}",
    )


def judge(
    scores: Mapping[str, Mapping[str, Sequence[float]]],
    rule: Mapping[str, Any],
    *,
    num_samples: int,
) -> dict[str, Any]:
    """The judgement of the two arms' scores.

    Raises:
        ValueError: If an arm does not have exactly ``num_samples`` samples.
    """
    for arm in ARMS:
        count = len(scores[arm]["entropy"])
        if count != num_samples:
            raise ValueError(f"{arm} has {count} samples, not {num_samples}")
    intervals = bootstrap(
        scores["flung"],
        scores["mdlm"],
        resamples=int(rule["bootstrap_resamples"]),
        seed=int(rule["bootstrap_seed"]),
        confidence=float(rule["confidence"]),
    )
    arms = {arm: summarize(scores[arm]) for arm in ARMS}
    verdicts = {
        "gen_ppl": gen_ppl_verdict(intervals["gen_ppl_ratio"], rule["gen_ppl_band"]),
        "entropy": entropy_verdict(
            intervals["entropy_difference"], rule["entropy_band"]
        ),
    }
    return {
        "arms": arms,
        "gen_ppl_ratio": arms["flung"]["gen_ppl"] / arms["mdlm"]["gen_ppl"],
        "entropy_difference": arms["flung"]["entropy"] - arms["mdlm"]["entropy"],
        "intervals": intervals,
        "verdicts": verdicts,
        "reading": reading(verdicts["gen_ppl"], verdicts["entropy"]),
    }
