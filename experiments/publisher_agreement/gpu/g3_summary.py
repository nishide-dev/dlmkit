"""The summary of the G3 scores (no torch, no DLMKit): Gen PPL with its
delta-method relative standard error, the mean entropy with its standard
error, and the paired comparison of the two variants on common chunks.
g3_score.py writes it; the repository's tests recompute it from the
committed per-sample records."""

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


def summarise(per_variant: dict) -> dict:
    """The summary of each variant and, with both, their paired comparison,
    from the per-sample values of each chunk (``{variant: {chunk: values}}``)."""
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
    if len(per_variant) == 2:
        common = sorted(
            set(per_variant["published"]) & set(per_variant["fp64-nucleus"])
        )
        a = [per_variant["published"][c] for c in common]
        b = [per_variant["fp64-nucleus"][c] for c in common]
        na = [x for v in a for x in v["nll_sum"]]
        ca = [x for v in a for x in v["scored_tokens"]]
        nb = [x for v in b for x in v["nll_sum"]]
        cb = [x for v in b for x in v["scored_tokens"]]
        n = len(na)
        if n == len(nb) and n > 1:
            ra, rb = sum(na) / sum(ca), sum(nb) / sum(cb)
            # Paired delta method for log(PPL_a / PPL_b) = ra - rb.
            d = [
                (x - ra * y) / (sum(ca) / n) - (u - rb * w) / (sum(cb) / n)
                for x, y, u, w in zip(na, ca, nb, cb, strict=True)
            ]
            md = sum(d) / n
            se = math.sqrt(sum((e - md) ** 2 for e in d) / (n - 1) / n)
            ea = [x for v in a for x in v["entropy"]]
            eb = [x for v in b for x in v["entropy"]]
            summary["paired"] = {
                "common_chunks": len(common),
                "samples": n,
                "gen_ppl_ratio_published_over_fp64": math.exp(ra - rb),
                "log_ratio_se": se,
                "entropy_difference_published_minus_fp64": mean_se(
                    [x - y for x, y in zip(ea, eb, strict=True)]
                ),
            }
    return summary
