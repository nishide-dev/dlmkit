"""DLMKit's ``UDLM`` and ``DUO``, bound to their methods, against the
publishers' networks on the published weights, by the rule of registration.md.

    export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
    uv run --locked --all-extras python \\
        experiments/publisher_agreement/network/dlmkit_networks.py \\
        --records <dir> --weights <dir> --output <report.json>

``--records`` holds ``<target>.inputs.safetensors`` (registered_inputs.py) and
``<target>.outputs.safetensors`` (pub_networks.py), and ``--weights`` the
checkpoints in the Hugging Face cache layout. Every file is checked against its
registered SHA-256. A tree with changes is refused, and so is an output file
that exists. No publisher's code is run or imported. The report holds no path,
host name or timing.
"""

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import transformers
from safetensors.torch import load_file
from torch import Tensor, nn

from dlmkit.methods import duo_method, udlm_method
from dlmkit.models import DUO, UDLM
from dlmkit.types import DiffusionState

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RULE_FILE = ROOT / "experiments" / "recorded_publisher_outputs" / "rule.py"
CLASSES: dict[str, tuple[Any, Any]] = {
    "udlm": (UDLM, udlm_method),
    "duo": (DUO, duo_method),
}


def _load_rule() -> ModuleType:
    spec = importlib.util.spec_from_file_location("publisher_output_rule", RULE_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rule = _load_rule()


def check(path: Path, expected: str) -> Path:
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"{path.name} is not the registered file")
    return path


def predict(bound: Any, ids: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """The logits of the bound network's prediction, and the time input that
    the network received."""
    seen: list[Tensor] = []
    handle = bound.network.backbone.sigma_map.register_forward_pre_hook(
        lambda _module, arguments: seen.append(arguments[0].detach().clone())
    )
    try:
        logits = bound.predict(DiffusionState(x=ids, t=t)).logits
    finally:
        handle.remove()
    (sigma,) = seen
    return logits, sigma


def swap_queries_and_keys(network: nn.Module) -> None:
    """Exchange the query and key rows of every fused projection."""
    changed = 0
    with torch.no_grad():
        for name, module in network.named_modules():
            if name.endswith("attn_qkv"):
                assert isinstance(module, nn.Linear)
                for value in (module.weight, module.bias):
                    if value is not None:
                        q, k, v = value.chunk(3)
                        value.copy_(torch.cat([k, q, v]))
                changed += 1
    if not changed:
        raise ValueError("no projection to change")


def compare(
    network: Any,
    method: Any,
    settings: Mapping[str, Any],
    inputs: Mapping[str, Tensor],
    outputs: Mapping[str, Tensor],
    constants: Mapping[str, float],
) -> dict[str, Any]:
    """Every case of one target, and the two altered computations that the
    comparison must tell apart."""
    bound = method.bind(network).eval()
    items, other, tokens = [], [], {}
    for case in settings["cases"]:
        ids, t, sigma = (inputs[f"{case}.{k}"] for k in ("ids", "t", "sigma"))
        theirs = outputs[f"{case}.logits"]
        ours, received = predict(bound, ids, t)
        if received.dtype != sigma.dtype or not torch.equal(received, sigma):
            other.append(case)
        for name, r, a in (
            ("logits", theirs, ours),
            ("log_x_theta", theirs.log_softmax(-1), ours.log_softmax(-1)),
        ):
            result = rule.compare(r, a, constants)
            difference = torch.stack([(a[i] - r[i]).abs().max() for i in range(len(r))])
            items.append(
                {
                    "case": case,
                    "boundary": name,
                    **result,
                    "max_abs_difference": float(difference.max()),
                    "max_abs_reference": float(r.abs().max()),
                }
            )
        differ = theirs.argmax(-1) != ours.argmax(-1)
        tokens[case] = {"tokens": differ.numel(), "differ": int(differ.sum())}
    case = settings["control_case"]
    ids, t = inputs[f"{case}.ids"], inputs[f"{case}.t"]
    theirs = outputs[f"{case}.logits"]
    times = rule.compare(theirs, predict(bound, ids, t.flip(0))[0], constants)
    swap_queries_and_keys(network)
    altered = rule.compare(theirs, predict(bound, ids, t)[0], constants)
    return {
        "items": items,
        "other_inputs": other,
        "control": altered,
        "control_times": times,
        "largest_logit": tokens,
    }


def judged(record: Mapping[str, Any], cases: list[str]) -> dict[str, Any]:
    """The verdict on one target, with what is reported beside it."""
    result = rule.verdict(record, cases)
    if record["control_times"]["outcome"] == "pass":
        result["problems"].append("the exchanged times were not told apart")
        result["verdict"] = "invalid"
    kept = ("control", "control_times", "largest_logit", "items")
    return result | {key: record[key] for key in kept}


def run(
    target: str, registration: Mapping[str, Any], records: Path, weights: Path
) -> dict[str, Any]:
    settings = registration["targets"][target]
    files = {
        kind: load_file(
            check(records / f"{target}.{kind}.safetensors", settings[f"{kind}_sha256"])
        )
        for kind in ("inputs", "outputs")
    }
    directory = weights / settings["weights"]["directory"]
    for name, digest in settings["weights"]["files"].items():
        check(directory / name, digest)
    network_class, method = CLASSES[settings["publisher"]]
    network, loading = network_class.from_pretrained(
        directory,
        dtype=torch.float32,
        local_files_only=True,
        output_loading_info=True,
    )
    if any(loading.values()):
        raise ValueError("the checkpoint and the network do not fit")
    record = compare(
        network,
        method(vocab_size=settings["vocab_size"]),
        settings,
        files["inputs"],
        files["outputs"],
        registration["rule"],
    )
    return judged(record, list(settings["cases"]))


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if _git("status", "--porcelain"):
        raise SystemExit("the tree has changes or untracked files")
    registration = json.loads((HERE / "registration.json").read_text())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report: dict[str, Any] = {
        "commit": _git("rev-parse", "HEAD"),
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "device": "cpu",
            "dtype": "float32",
            "threads": torch.get_num_threads(),
        },
        "targets": {},
    }
    with arguments.output.open("x") as file:
        try:
            with torch.inference_mode():
                for target in registration["targets"]:
                    report["targets"][target] = run(
                        target, registration, arguments.records, arguments.weights
                    )
        except BaseException as error:
            report["error"] = type(error).__name__
            raise
        finally:
            file.write(json.dumps(report, indent=1) + "\n")
    print({k: v["verdict"] for k, v in report["targets"].items()})


if __name__ == "__main__":
    main()
