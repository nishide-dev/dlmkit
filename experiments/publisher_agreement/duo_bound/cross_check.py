"""The Duo likelihood bound: DLMKit's estimator beside the publisher's loss
code, on the CPU, on a few OpenWebText validation rows.

The publisher's code (``s-sahoo/duo``, branch ``ch-1`` at
``9604c0bbf4be87d2700f5165df973f4f987e7aca``) is not included and not
copied: the methods it needs (``LogLinear``, ``TrainerBase._loss`` and
``forward``, ``Diffusion._process_model_input``, ``_process_sigma``,
``_sample_t``, ``_sigma_from_alphat`` and ``nll``, ``UniformState.q_xt``,
``DUO_BASE._process_model_output`` and ``nll_per_token``) are compiled from
``trainer_base.py`` and ``algo.py`` as stored in the pinned revision's git
tree (read with ``git show``, so edits in the clone's working copy are not
used; the record keeps their blob ids) and called on a stub object. They need only
torch, so this script runs in this repository's environment. The network of
both sides is ``DUO`` with the published weights in float32 (its agreement
with the publisher's network is ``network/``).

The record also keeps the SHA-256 of the checkpoint file, and that of all
the rows and of the first 18 rows (the ones used) as int32 bytes, the form
in which ``experiments/duo_owt_bound/config.json`` names the rows.

Parts, each recorded with its settings, seeds and repetitions:

- ``time_input``: DLMKit's prediction against the network called directly
  with the publisher's time input ``-log(1 - 0.999 t)`` (2 rows of 64 tokens).
- ``identical_inputs``: DLMKit's ``score_entropy_nelbo`` on 2 rows of 1,024
  tokens (``K = 2``, ``t_min = 1e-3``, generator seed 1), every prediction
  recorded; the publisher's ``nll_per_token`` evaluated on the same ``x_0``,
  ``x_t``, ``t`` and logits, in float32 and float64, and again with the
  logits rounded to bfloat16.
- ``fixed_batch`` and ``shuffled_batch``: the publisher's whole validation
  loss on 8 rows of 128 tokens, its draws from torch's global generator
  (seeded 1 and 3), the batch fixed or permuted at every pass, beside
  DLMKit's estimate of the same quantity (``K = 4``, 64 replicates, seed 2).
  Each pass and replicate value is recorded; the mean is their mean and the
  standard error their sample standard deviation over the square root of
  their number.
- ``spread``: per-row values of DLMKit's estimate on 16 rows of 1,024 tokens
  at ``K`` = 1, 2 and 4 (seed ``100 + 1000 K + first row``), with their mean
  and sample standard deviation.

Usage, from the repository root, with ``DUO_CODE`` the publisher's clone:

    DUO_CODE=<clone> CUDA_VISIBLE_DEVICES="" uv run python \\
        experiments/publisher_agreement/duo_bound/cross_check.py \\
        <s-sahoo/duo model.safetensors> outputs/duo_owt_bound/data/rows.pt <out.json>

The rows file is the one ``experiments/duo_owt_bound/run.py data`` builds;
the first rows used here are those of the first group of validation
documents. The publisher's ``config.json`` is read from beside the weights.

Written for the API of DLMKit 0.4.0 (``score_entropy_nelbo`` takes the bound
model there); it does not run with later versions. Use the file of the tag
``v0.4.0`` with that version.
"""

import ast
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

import dlmkit
from dlmkit.evaluation import score_entropy_nelbo
from dlmkit.functional.interpolating import score_entropy_from_log_score
from dlmkit.functional.uniform import plug_in_log_score
from dlmkit.methods import BoundMethod, duo_method
from dlmkit.models import DUO
from dlmkit.types import DiffusionState

REVISION = "9604c0bbf4be87d2700f5165df973f4f987e7aca"
EPS = 1e-3
VOCAB = 50258


@dataclasses.dataclass
class Loss:
    """The record the publisher's ``_loss`` returns."""

    loss: Any
    nlls: Any
    prior_loss: Any
    num_tokens: Any


FILES = ("trainer_base.py", "algo.py")


def _git(code: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(code), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _sources(code: Path) -> dict[str, dict[str, str]]:
    """The publisher's files as stored in the pinned revision's tree, not as
    found in the working copy, with their git blob ids."""
    return {
        file: {
            "blob": _git(code, "rev-parse", f"{REVISION}:{file}").strip(),
            "text": _git(code, "show", f"{REVISION}:{file}"),
        }
        for file in FILES
    }


def _node(
    sources: dict[str, dict[str, str]], file: str, cls: str, name: str | None
) -> ast.stmt:
    for node in ast.parse(sources[file]["text"]).body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            if name is None:
                return node
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise KeyError(f"{file}: {cls}.{name}")


def _compile(
    sources: dict[str, dict[str, str]], file: str, cls: str, name: str | None
) -> Any:
    """A class or a method of the publisher's file, compiled from its source."""
    namespace: dict[str, Any] = {
        "torch": torch,
        "F": F,
        "utils": SimpleNamespace(print_nans=lambda tensor, name: None),
        "Loss": Loss,
    }
    node = _node(sources, file, cls, name)
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, f"{file}:{cls}.{name or ''}", "exec"), namespace)
    return namespace[name or cls]


def _publisher(sources: dict[str, dict[str, str]], network: Any) -> Any:
    """A stub carrying the publisher's evaluation settings (``duo_base``:
    antithetic draws, ``sampling_eps = 1e-3``, ``T = 0``, ``ignore_bos``
    off, time conditioning on) and its methods."""
    methods = {
        "_loss": ("trainer_base.py", "TrainerBase"),
        "forward": ("trainer_base.py", "TrainerBase"),
        "_process_model_input": ("trainer_base.py", "Diffusion"),
        "_process_sigma": ("trainer_base.py", "Diffusion"),
        "_sample_t": ("trainer_base.py", "Diffusion"),
        "_sigma_from_alphat": ("trainer_base.py", "Diffusion"),
        "nll": ("trainer_base.py", "Diffusion"),
        "q_xt": ("trainer_base.py", "UniformState"),
        "_process_model_output": ("algo.py", "DUO_BASE"),
        "nll_per_token": ("algo.py", "DUO_BASE"),
    }
    stub_type = type(
        "Publisher",
        (),
        {
            name: _compile(sources, file, cls, name)
            for name, (file, cls) in methods.items()
        },
    )
    stub = stub_type()
    settings = {
        "vocab_size": VOCAB,
        "ignore_bos": False,
        "antithetic_sampling": True,
        "sampling_eps": EPS,
        "time_conditioning": True,
        "T": 0,
        "loss_type": "elbo",
        "device": torch.device("cpu"),
        "noise": _compile(sources, "trainer_base.py", "LogLinear", None)(),
        "backbone": lambda xt, sigma: network(input_ids=xt, timestep=sigma).logits,
    }
    for key, value in settings.items():
        setattr(stub, key, value)
    return stub


def _mean_and_error(values: list[float]) -> dict[str, Any]:
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return {"mean": mean, "standard_error": sd / math.sqrt(n), "count": n}


def _environment(code: Path, sources: dict[str, dict[str, str]]) -> dict[str, Any]:
    head = _git(code, "rev-parse", "HEAD").strip()
    if head != REVISION:
        raise ValueError(f"the publisher's clone is at {head}, not {REVISION}")
    versions = {
        "python": platform.python_version(),
        "dlmkit": dlmkit.__version__,
        "torch": importlib.metadata.version("torch"),
    }
    return {
        "publisher_revision": head,
        "publisher_files": {file: entry["blob"] for file, entry in sources.items()},
        "versions": versions,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def time_input(model: Any, rows: torch.Tensor) -> dict[str, Any]:
    x = rows[:2, :64]
    t = torch.tensor([0.3, 0.8])
    with torch.no_grad():
        ours = model.predict(DiffusionState(x=x, t=t)).logits.float()
        sigma = -torch.log(1 - (1 - EPS) * t)
        direct = model.network(input_ids=x, timestep=sigma).logits.float()
    return {
        "rows": 2,
        "length": 64,
        "t": t.tolist(),
        "max_abs_logit_difference": (ours - direct).abs().max().item(),
    }


def identical_inputs(model: Any, rows: torch.Tensor, stub: Any) -> dict[str, Any]:
    x0 = rows[:2]
    calls: list[dict[str, torch.Tensor]] = []
    inner = model.predict

    def recording(state: Any) -> Any:
        prediction = inner(state)
        calls.append(
            {
                "xt": state.x.clone(),
                "t": state.t.clone(),
                "logits": prediction.logits.detach().float().clone(),
                "log_score": prediction.log_score.detach().clone(),
            }
        )
        return prediction

    setattr(model, "predict", recording)  # noqa: B010
    try:
        with torch.no_grad():
            bound = score_entropy_nelbo(
                model,
                x0,
                num_time_samples=2,
                num_replicates=1,
                generator=torch.Generator().manual_seed(1),
                t_min=EPS,
            )
    finally:
        delattr(model, "predict")
    schedule = model.process.schedule
    log_pi = torch.full((VOCAB,), -math.log(VOCAB), dtype=torch.float64)

    def ours(logits: torch.Tensor, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t64 = t.double()
        alpha, rest = schedule.alpha(t64), schedule.one_minus_alpha(t64)
        log_score = plug_in_log_score(logits.float().log_softmax(-1), xt, alpha, rest)
        return score_entropy_from_log_score(
            log_score.double(), x0, xt, alpha, rest, schedule.alpha_prime(t64), log_pi
        )

    def theirs(
        logits: torch.Tensor, xt: torch.Tensor, t: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        dalpha_t, alpha_t = stub.noise(t.to(dtype))
        loss = stub.nll_per_token(
            log_x_theta=logits.to(dtype).log_softmax(-1),
            xt=xt,
            x0=x0,
            alpha_t=alpha_t.unsqueeze(-1),
            dalpha_t=dalpha_t,
        )
        return loss.double().sum(-1)

    found = []
    total = torch.zeros(2, dtype=torch.float64)
    with torch.no_grad():
        for call in calls:
            xt, t, logits = call["xt"], call["t"], call["logits"]
            t64 = t.double()
            recorded = score_entropy_from_log_score(
                call["log_score"].double(),
                x0,
                xt,
                schedule.alpha(t64),
                schedule.one_minus_alpha(t64),
                schedule.alpha_prime(t64),
                log_pi,
            )
            rounded = logits.to(torch.bfloat16).float()
            total += recorded * (1 - EPS) / 2
            found.append(
                {
                    "t": t.tolist(),
                    "dlmkit_row_sum_nats": recorded.tolist(),
                    "dlmkit_recomputed_minus_recorded": (
                        ours(logits, xt, t) - recorded
                    ).tolist(),
                    "publisher_float32_minus_dlmkit": (
                        theirs(logits, xt, t, torch.float32) - recorded
                    ).tolist(),
                    "publisher_float64_minus_dlmkit": (
                        theirs(logits, xt, t, torch.float64) - recorded
                    ).tolist(),
                    "bfloat16_logits_dlmkit_minus_float32_logits": (
                        ours(rounded, xt, t) - recorded
                    ).tolist(),
                    "bfloat16_logits_publisher_float32_minus_float32_logits": (
                        theirs(rounded, xt, t, torch.float32) - recorded
                    ).tolist(),
                }
            )
    return {
        "rows": 2,
        "length": int(x0.shape[1]),
        "num_time_samples": 2,
        "t_min": EPS,
        "seed": 1,
        "calls": found,
        "strata_sum_minus_bound_diffusion": (total - bound.diffusion[0]).tolist(),
    }


def publisher_passes(
    stub: Any, x0: torch.Tensor, *, passes: int, seed: int, shuffle: bool
) -> list[float]:
    """Per-pass token-mean loss of the publisher's ``_loss`` (torch's global
    generator seeded ``seed``; with ``shuffle`` the batch is permuted first
    at every pass)."""
    torch.manual_seed(seed)
    values = []
    with torch.no_grad():
        for _ in range(passes):
            batch = x0[torch.randperm(x0.shape[0])] if shuffle else x0
            losses = stub._loss(batch, torch.ones_like(batch))
            values.append(float(losses.nlls) / float(losses.num_tokens))
    return values


def dlmkit_replicates(
    model: Any, x0: torch.Tensor, *, num_time_samples: int, replicates: int, seed: int
) -> list[float]:
    """Per-replicate token-mean of the diffusion term over ``1 - t_min``."""
    with torch.no_grad():
        bound = score_entropy_nelbo(
            model,
            x0,
            num_time_samples=num_time_samples,
            num_replicates=replicates,
            generator=torch.Generator().manual_seed(seed),
            t_min=EPS,
        )
    values = bound.diffusion.sum(-1) / bound.num_tokens / (1 - EPS)
    return values.tolist()


def batch_comparison(
    model: Any, rows: torch.Tensor, stub: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    x0 = rows[:8, :128]
    replicates = dlmkit_replicates(model, x0, num_time_samples=4, replicates=64, seed=2)
    ours: dict[str, Any] = {
        "num_time_samples": 4,
        "replicates": 64,
        "seed": 2,
        "values": replicates,
        **_mean_and_error(replicates),
    }
    found = []
    for passes, seed, shuffle in ((256, 1, False), (1024, 3, True)):
        values = publisher_passes(stub, x0, passes=passes, seed=seed, shuffle=shuffle)
        publisher: dict[str, Any] = {
            "passes": passes,
            "seed": seed,
            "shuffled": shuffle,
            "values": values,
            **_mean_and_error(values),
        }
        difference = ours["mean"] - publisher["mean"]
        error = math.hypot(ours["standard_error"], publisher["standard_error"])
        found.append(
            {
                "rows": 8,
                "length": 128,
                "publisher": publisher,
                "dlmkit": ours,
                "difference": difference,
                "z": difference / error,
            }
        )
    return found[0], found[1]


def spread(model: Any, rows: torch.Tensor) -> dict[str, Any]:
    x0 = rows[2:18]
    found: dict[str, Any] = {"rows": 16, "first_row": 2, "length": int(x0.shape[1])}
    for k in (1, 2, 4):
        values: list[float] = []
        with torch.no_grad():
            for start in range(0, 16, 2):
                bound = score_entropy_nelbo(
                    model,
                    x0[start : start + 2],
                    num_time_samples=k,
                    num_replicates=1,
                    generator=torch.Generator().manual_seed(100 + 1000 * k + start),
                    t_min=EPS,
                )
                values += (bound.diffusion[0] / x0.shape[1] / (1 - EPS)).tolist()
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
        found[str(k)] = {"values": values, "mean": mean, "sd": sd}
    return found


def _model(weights: Path) -> BoundMethod:
    """The published Duo network, from its weights file and the config.json
    beside it, bound to Duo's method.

    Raises:
        ValueError: If the file has another name, or its tensors are not
            exactly the network's.
    """
    if weights.name != "model.safetensors":
        raise ValueError(f"from_pretrained reads model.safetensors, not {weights.name}")
    network, found = DUO.from_pretrained(
        weights.parent, dtype=torch.float32, output_loading_info=True
    )
    if any(found.values()):
        raise ValueError(f"the checkpoint does not fit the network: {found}")
    return duo_method(vocab_size=VOCAB).bind(network).eval()


def main() -> None:
    weights, rows_path, out = (Path(a) for a in sys.argv[1:4])
    code = Path(os.environ["DUO_CODE"])
    sources = _sources(code)
    environment = _environment(code, sources)
    rows = torch.load(rows_path).long()
    model = _model(weights)
    stub = _publisher(sources, model.network)
    fixed, shuffled = batch_comparison(model, rows, stub)
    record = {
        "environment": environment,
        "checkpoint_sha256": _file_sha256(weights),
        "rows_sha256": hashlib.sha256(
            rows.to(torch.int32).numpy().tobytes()
        ).hexdigest(),
        "rows_head_sha256": hashlib.sha256(
            rows[:18].to(torch.int32).numpy().tobytes()
        ).hexdigest(),
        "time_input": time_input(model, rows),
        "identical_inputs": identical_inputs(model, rows, stub),
        "fixed_batch": fixed,
        "shuffled_batch": shuffled,
        "spread": spread(model, rows),
    }
    out.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
