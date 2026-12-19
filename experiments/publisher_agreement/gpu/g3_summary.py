"""The summary of the G3 scores (no torch, no DLMKit): Gen PPL with its
delta-method relative standard error, the mean entropy with its standard
error, and the paired comparison of each variant with the baseline
(``fp64-nucleus``) on common chunks.
g3_score.py writes it; the repository's tests recompute it from the
per-sample records when they are given (they are kept outside the
repository)."""

import math


def corpus(nll: list, count: list) -> dict:
    n = len(nll)
    r = sum(nll) / sum(count)
    mean_count = sum(count) / n
    residual = [a - r * b for a, b in zip(nll, count, strict=True)]
    variance = sum(e * e for e in residual) / (n - 1) if n > 1 else float("nan")
    se_r = math.sqrt(variance / n) / mean_count if n > 1 else float("nan")
    return {"gen_ppl": math.exp(r), "relative_se": se_r, "samples": n}


def mean_se(values: list) -> dict:
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else float("nan")
    return {"mean": mean, "se": math.sqrt(var / n) if n > 1 else float("nan")}


BASELINE = "fp64-nucleus"


def paired(a: dict, b: dict) -> dict | None:
    """Variant ``a`` against variant ``b`` on their common chunks (same
    seeds): the ratio of Gen PPLs with the paired delta-method standard
    error of its logarithm, and the mean entropy difference ``a - b``."""
    common = sorted(set(a) & set(b))
    a_chunks = [a[c] for c in common]
    b_chunks = [b[c] for c in common]
    na = [x for v in a_chunks for x in v["nll_sum"]]
    ca = [x for v in a_chunks for x in v["scored_tokens"]]
    nb = [x for v in b_chunks for x in v["nll_sum"]]
    cb = [x for v in b_chunks for x in v["scored_tokens"]]
    n = len(na)
    if n != len(nb) or n < 2:
        return None
    ra, rb = sum(na) / sum(ca), sum(nb) / sum(cb)
    # Paired delta method for log(PPL_a / PPL_b) = ra - rb.
    d = [
        (x - ra * y) / (sum(ca) / n) - (u - rb * w) / (sum(cb) / n)
        for x, y, u, w in zip(na, ca, nb, cb, strict=True)
    ]
    md = sum(d) / n
    se = math.sqrt(sum((e - md) ** 2 for e in d) / (n - 1) / n)
    ea = [x for v in a_chunks for x in v["entropy"]]
    eb = [x for v in b_chunks for x in v["entropy"]]
    return {
        "common_chunks": len(common),
        "samples": n,
        "gen_ppl_ratio": math.exp(ra - rb),
        "log_ratio_se": se,
        "entropy_difference": mean_se([x - y for x, y in zip(ea, eb, strict=True)]),
    }


def summarise(per_variant: dict, baseline: str = BASELINE) -> dict:
    """The summary of each variant and, when the baseline is present, the
    paired comparison of every other variant against it (``paired``:
    ``{"baseline": name, variant: comparison}``), from the per-sample values
    of each chunk (``{variant: {chunk: values}}``)."""
    summary: dict = {}
    for variant, values in per_variant.items():
        nll = [x for v in values.values() for x in v["nll_sum"]]
        count = [x for v in values.values() for x in v["scored_tokens"]]
        entropy = [x for v in values.values() for x in v["entropy"]]
        summary[variant] = {
            **corpus(nll, count),
            "entropy": mean_se(entropy),
            "dropped_tokens": sum(
                x for v in values.values() for x in v["dropped_tokens"]
            ),
        }
    if baseline in per_variant and len(per_variant) > 1:
        comparisons: dict = {"baseline": baseline}
        for variant, values in per_variant.items():
            if variant != baseline:
                comparison = paired(values, per_variant[baseline])
                if comparison is not None:
                    comparisons[variant] = comparison
        summary["paired"] = comparisons
    return summary
