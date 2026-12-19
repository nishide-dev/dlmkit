"""The comparison rule of the likelihood bound of the published UDLM LM1B
checkpoint with Table 1 of Schiff et al. (arXiv:2412.10193v3), as pure
functions. The constants are those of config.json (``rule``).

The rule is that of the Duo OpenWebText bound (``experiments/duo_owt_bound/
rule.py``), whose functions are used here unchanged: the registration from
the pilot record and config.json, the bands, the statuses, the checks of the
records and the judgement. Only the constants and the summary sentence are
this comparison's.

The compared quantity is ``P = exp(D / (1 - t_min))`` with ``D`` the
diffusion term of the truncated score-entropy bound in nats per scored
token, over every scored token of the LM1B test split (the publisher's
token-weighted mean). Each row's value is its diffusion term summed over its
scored positions, ``s_i``, times ``N / T`` (``N`` rows and ``T`` scored
tokens in the split, both fixed by the data), so that the mean of the values
over the ``N`` rows is ``sum_i s_i / T``, which the Duo rule's estimate takes.
"""

import importlib.util
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
RULE: dict[str, Any] = CONFIG["rule"]


def _load(name: str, path: Path) -> ModuleType:
    """A module run as a file (the experiments are not a package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load("udlm_lm1b_bound_duo_rule", HERE.parent / "duo_owt_bound" / "rule.py")

RUNS = base.RUNS
CONSISTENT = base.CONSISTENT
INCONCLUSIVE = base.INCONCLUSIVE
NOT_REPRODUCED = base.NOT_REPRODUCED
NO_VERDICT = base.NO_VERDICT
FAILED = base.FAILED
STATUSES = base.STATUSES
MISMATCH = base.MISMATCH

json_value = base.json_value
normalized = base.normalized
is_int = base.is_int
is_number = base.is_number
sha256_ints = base.sha256_ints
chunk_bounds = base.chunk_bounds
pair_chunk_indices = base.pair_chunk_indices
bound_estimate = base.bound_estimate
paired_difference = base.paired_difference
pilot_variances = base.pilot_variances
build_registration = base.build_registration
verdict = base.verdict
chunk_mismatches = base.chunk_mismatches
failure_mismatches = base.failure_mismatches


# The functions whose default constants would be the Duo comparison's take
# this comparison's here.


def main_seed(rule: Mapping[str, Any] = RULE) -> int:
    """``C + 100``: the seed of the registered run (both precisions)."""
    return base.main_seed(rule)


def pair_chunks_seed(rule: Mapping[str, Any] = RULE) -> int:
    """``C + 200``: the seed of the choice of the paired precision chunks."""
    return base.pair_chunks_seed(rule)


def pilot_rows_seed(rule: Mapping[str, Any] = RULE) -> int:
    """``C + 400``: the seed of the choice of the pilot's rows."""
    return base.pilot_rows_seed(rule)


def warmup_seed(rule: Mapping[str, Any] = RULE) -> int:
    """``C + 999``: the seed of the pilot's discarded warm-up batch."""
    return base.warmup_seed(rule)


def pilot_seed(
    num_time_samples: int, repeat: int, rule: Mapping[str, Any] = RULE
) -> int:
    """``C + 1000 + 10 i + p``: pass ``p`` of the pilot at the ``i``-th
    number of time samples of the menu."""
    return base.pilot_seed(num_time_samples, repeat, rule)


def chunk_seed(seed: int, index: int, rule: Mapping[str, Any] = RULE) -> int:
    """The seed of chunk ``index`` of a run seeded ``seed``."""
    return base.chunk_seed(seed, index, rule)


def category(d: float, bands: Mapping[str, Any], rule: Mapping[str, Any] = RULE) -> str:
    """The category of ``d = P / published - 1`` (inclusive boundaries)."""
    return base.category(d, bands, rule)


def summary(status: str) -> str:
    """The only permitted summary sentence."""
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    return (
        "The likelihood bound of the published UDLM checkpoint on the LM1B test "
        f"split, against Table 1 of arXiv:2412.10193v3: {status}."
    )


def judge(
    registration: Mapping[str, Any],
    registration_sha256: str,
    chunks: Mapping[str, Mapping[int, Mapping[str, Any]]],
    failures: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """The Duo rule's judgement of the stored records, with this
    comparison's summary sentence."""
    found = base.judge(registration, registration_sha256, chunks, failures)
    return {**found, "summary": summary(found["status"])}
