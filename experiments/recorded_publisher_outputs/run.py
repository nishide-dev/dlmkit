"""The outputs of DLMKit's ``ELF``, ``SEDD`` and ``BD3LM`` on published
weights against outputs recorded from the publishers' networks, by the rule of
rule.py. README.md registers what is compared and how.

Run from the repository root, on the CPU:

    export CUDA_VISIBLE_DEVICES=""
    RUN="uv run --locked --all-extras python"
    RUN="$RUN experiments/recorded_publisher_outputs/run.py"
    $RUN compare elf-b --references <dir> --weights <dir>
    $RUN judge

``--references`` holds ``<target>/<file>`` for the recorded files, and
``--weights`` the local copies of the checkpoints, both as config.json names
them. Every file is checked against its registered SHA-256 before it is read,
and no publisher's code is run or imported.

``compare`` refuses a tree with changes or untracked files. It writes
``outputs/recorded_publisher_outputs/<target>-<n>.json`` with the next free
``n``, also when it fails, so that no attempt replaces another; ``judge``
reads the last attempt of each target and lists them all. The records hold no
path, host name or timing.
"""

import argparse
import hashlib
import importlib.util
import json
import platform
import struct
import subprocess
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import transformers
from safetensors.torch import load
from torch import Tensor, nn

from dlmkit.methods.presets import elf_method, sedd_method
from dlmkit.models import BD3LM, convert_checkpoint
from dlmkit.objectives import ELFState
from dlmkit.types import DiffusionState

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RECORDS = ROOT / "outputs" / "recorded_publisher_outputs"
CONFIG = json.loads((HERE / "config.json").read_text())


def _load(name: str, path: Path) -> ModuleType:
    """A module run as a file (the experiments are not a package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rule = _load("recorded_publisher_outputs_rule", HERE / "rule.py")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checked(directory: Path, files: Mapping[str, str]) -> Path:
    """The directory, once each file has its registered SHA-256."""
    for name, expected in files.items():
        if sha256(directory / name) != expected:
            raise ValueError(f"{name} is not the registered file")
    return directory


def swap_queries_and_keys(network: nn.Module) -> None:
    """Exchange the query and key rows of every fused projection, and the
    two norms' weights where there are any: the altered network that the
    comparison must tell apart."""
    changed = 0
    with torch.no_grad():
        for name, module in network.named_modules():
            if name.endswith(("attn_qkv", "attn.qkv")):
                assert isinstance(module, nn.Linear)
                for value in (module.weight, module.bias):
                    if value is not None:
                        q, k, v = value.chunk(3)
                        value.copy_(torch.cat([k, q, v]))
                changed += 1
            if name.endswith(".attn"):
                q_norm: Any = module.get_submodule("q_norm").weight
                k_norm: Any = module.get_submodule("k_norm").weight
                kept = q_norm.clone()
                q_norm.copy_(k_norm)
                k_norm.copy_(kept)
    if not changed:
        raise ValueError("no projection to change")


# --- ELF ----------------------------------------------------------------------


def _array(path: Path, *shape: int) -> Tensor:
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.float32).reshape(
        shape
    )


def elf_outputs(
    bound: Any, case: Mapping[str, Any], z: Tensor, random: Tensor
) -> Tensor:
    """The network's estimate of the clean states, or the logits of a decoding
    case. The publisher's time runs the other way: ``t = 1 - tau``."""
    rows = len(z)
    state = ELFState(
        x=z,
        t=torch.full((rows,), 1.0 - case["tau"]),
        self_condition=random
        if case["self_condition"] == "random"
        else torch.zeros_like(z),
        guidance_scale=torch.full((rows,), case["omega"]),
        decode=torch.full((rows,), case["mode"] == "decode"),
    )
    x0 = bound.predict(state).x0
    if case["boundary"] == "logits":
        return bound.representation.unembed_logits(x0)
    return x0


def compare_elf(settings: Mapping[str, Any], references: Path, weights: Path) -> dict:
    checked(references, settings["references"])
    encoder = checked(
        weights / settings["encoder"]["directory"], settings["encoder"]["files"]
    )
    directory = checked(
        weights / settings["weights"]["directory"], settings["weights"]["files"]
    )
    protocol = json.loads((references / "protocol.json").read_text())
    arrays = json.loads((references / "output-1" / "manifest.json").read_text())
    network = convert_checkpoint(
        "elf-b", directory, encoder=encoder, local_files_only=True
    )
    bound = elf_method().bind(network).eval()
    shape = [protocol["inputs"][key] for key in ("batch", "length", "width")]
    z = _array(references / "inputs" / "z.f32", *shape)
    random = _array(references / "inputs" / "self_condition_random.f32", *shape)
    cases = {case["name"]: case for case in protocol["cases"]}

    def reference(case: Mapping[str, Any]) -> Tensor:
        name = f"{case['name']}.{case['boundary']}"
        checked(references / "output-1", {f"{name}.f32": arrays[name]["sha256"]})
        path = references / "output-1" / f"{name}.f32"
        return _array(path, *arrays[name]["shape"])

    items, tokens = [], {}
    for name in settings["cases"]:
        case = cases[name]
        theirs, ours = reference(case), elf_outputs(bound, case, z, random)
        items.append(
            {
                "case": name,
                "boundary": case["boundary"],
                **rule.compare(theirs, ours, CONFIG["rule"]),
            }
        )
        if case["boundary"] == "logits":
            differ = theirs.argmax(-1) != ours.argmax(-1)
            tokens[name] = {"tokens": differ.numel(), "differ": int(differ.sum())}
    swap_queries_and_keys(network)
    case = cases[settings["control_case"]]
    control = rule.compare(
        reference(case), elf_outputs(bound, case, z, random), CONFIG["rule"]
    )
    return {
        "items": items,
        "other_inputs": [],
        "control": control,
        "reported": {"largest_logit": tokens},
    }


# --- SEDD ---------------------------------------------------------------------


def frames(path: Path) -> Iterator[bytes]:
    """The frames of a recorded output: a little-endian 64-bit length and as
    many bytes, the manifest first and then one safetensors file per case."""
    with path.open("rb") as file:
        while head := file.read(8):
            (length,) = struct.unpack("<Q", head)
            data = file.read(length)
            if len(data) != length:
                raise ValueError("a frame is cut short")
            yield data


def noisy(pair: Mapping[str, Any], mask_id: int) -> Tensor:
    x = torch.tensor(pair["rows"])
    for row, masked in enumerate(pair["masked"]):
        x[row, masked] = mask_id
    return x


def bits(value: Tensor) -> list[str]:
    return [f"0x{v & 0xFFFFFFFF:08x}" for v in value.view(torch.int32).tolist()]


def sedd_outputs(
    bound: Any, x: Tensor, t: float, positions: Tensor
) -> tuple[dict[str, Tensor], Tensor]:
    """Every boundary of one case, ``R`` and ``S`` at the recorded positions,
    and the total noise that the network received."""
    body = bound.network
    body = getattr(body, "backbone", body)
    seen: dict[str, Tensor] = {}

    def output(name: str) -> Callable[..., None]:
        return lambda _m, _a, out: seen.update({name: out.detach().clone()})

    modules = {"E": body.vocab_embed, "C": body.sigma_map}
    modules |= {f"B{i + 1}": block for i, block in enumerate(body.blocks)}
    handles = [m.register_forward_hook(output(n)) for n, m in modules.items()]
    handles.append(
        body.output_layer.linear.register_forward_pre_hook(
            lambda _m, args: seen.update(F=args[0].detach().clone())
        )
    )
    handles.append(
        body.output_layer.register_forward_hook(output("R")),
    )
    handles.append(
        body.sigma_map.register_forward_pre_hook(
            lambda _m, args: seen.update(sigma=args[0].detach().clone())
        )
    )
    try:
        state = DiffusionState(x=x, t=torch.full((len(x),), t))
        score = bound.predict(state).log_score
    finally:
        for handle in handles:
            handle.remove()
    rows = torch.arange(len(x))[:, None]
    seen["R"], seen["S"] = seen["R"][rows, positions], score[rows, positions]
    return seen, seen.pop("sigma")


def population(name: str, value: Tensor, masked: Tensor, mask_id: int) -> Tensor:
    """What is judged of a boundary: all of it, but for the scaled scores
    only the masked positions, without the mask's column."""
    return value[masked][:, :mask_id] if name == "S" else value


def compare_sedd(settings: Mapping[str, Any], references: Path, weights: Path) -> dict:
    checked(references, settings["references"])
    directory = checked(
        weights / settings["weights"]["directory"], settings["weights"]["files"]
    )
    protocol = json.loads((references / "protocol.json").read_text())
    mask_id = protocol["mask_id"]
    if protocol["target"] == "sedd-small":
        network: Any = convert_checkpoint("sedd-small", directory)
        time_range = None
    else:
        network, loading = BD3LM.from_pretrained(
            directory, local_files_only=True, output_loading_info=True
        )
        if any(loading.values()):
            raise ValueError("the checkpoint and the network do not fit")
        time_range = network.time_range()
    bound = sedd_method(mask_token_id=mask_id, time_range=time_range)
    bound = bound.bind(network).eval()
    (output,) = (n for n in settings["references"] if n.endswith(".bin"))
    recorded = frames(references / output)
    if json.loads(next(recorded))["pairs"] != settings["cases"]:
        raise ValueError("the recorded cases are not the registered ones")

    items, other, noise, control_inputs = [], [], {}, None
    for pair, frame in zip(protocol["pairs"], recorded, strict=True):
        theirs = load(frame)
        x = noisy(pair, mask_id)
        positions = torch.tensor(pair["positions"]["lists"])
        ours, sigma = sedd_outputs(bound, x, pair["t"], positions)
        if bits(sigma) != [pair["sigma_bits"]] * len(x):
            other.append(pair["name"])
        masked = x.gather(1, positions) == mask_id
        for name in settings["boundaries"]:
            r, a = (population(name, v[name], masked, mask_id) for v in (theirs, ours))
            if r.numel():
                result = rule.compare(r, a, CONFIG["rule"])
                items.append({"case": pair["name"], "boundary": name, **result})
        if "sigma" in theirs:
            noise[pair["name"]] = rule.noise_error(
                theirs["sigma"], sigma, CONFIG["rule"]["sigma_floor"]
            )
        if pair["name"] == settings["control_case"]:
            control_inputs = (x, pair["t"], positions, theirs["R"].clone())
    assert control_inputs is not None
    x, t, positions, reference = control_inputs
    swap_queries_and_keys(network)
    altered, _ = sedd_outputs(bound, x, t, positions)
    return {
        "items": items,
        "other_inputs": other,
        "control": rule.compare(reference, altered["R"], CONFIG["rule"]),
        "reported": {"noise_error": noise},
    }


# --- commands -----------------------------------------------------------------


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def next_record(directory: Path, target: str) -> Path:
    number = 1
    while (path := directory / f"{target}-{number}.json").exists():
        number += 1
    return path


def compare(target: str, references: Path, weights: Path) -> None:
    if _git("status", "--porcelain"):
        raise SystemExit("the tree has changes or untracked files")
    settings = CONFIG["targets"][target]
    torch.set_num_threads(settings["threads"])
    torch.use_deterministic_algorithms(True)
    # MKL's vector functions, once on one element before several threads use them.
    torch.ones(1, dtype=torch.float64).exp()
    torch.ones(1).exp()
    record = {
        "target": target,
        "commit": _git("rev-parse", "HEAD"),
        "config_sha256": sha256(HERE / "config.json"),
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "device": "cpu",
            "dtype": "float32",
            "threads": torch.get_num_threads(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        },
    }
    RECORDS.mkdir(parents=True, exist_ok=True)
    path = next_record(RECORDS, target)
    run = compare_elf if target == "elf-b" else compare_sedd
    try:
        with torch.inference_mode():
            record |= run(settings, references / target, weights)
    except BaseException as error:
        record["error"] = type(error).__name__
        raise
    finally:
        with path.open("x") as file:
            file.write(json.dumps(record, indent=1) + "\n")
    print(json.dumps(judged(target, record), indent=1))


def reported(target: str, record: Mapping[str, Any]) -> dict[str, Any]:
    """What the earlier rules give for this record; not part of the verdict."""
    constants = CONFIG["rule"]
    result: dict[str, Any] = {}
    if errors := record["reported"].get("noise_error"):
        limits = (constants["tau_sigma"], constants["tau_fail"])
        outcomes = {c: rule.limited(e, *limits) for c, e in errors.items()}
        result["noise"] = {
            "outcome": rule.combined(list(outcomes.values())),
            "not_passed": {c: errors[c] for c, o in outcomes.items() if o != "pass"},
            "largest": max(errors.values()),
        }
    if tau := CONFIG["targets"][target].get("earlier_limits"):
        outcomes = {
            f"{i['case']}/{i['boundary']}": (
                rule.limited(i["largest"], tau[i["boundary"]], constants["tau_fail"]),
                i["largest"],
            )
            for i in record["items"]
        }
        result["earlier_rule"] = {
            "outcome": rule.combined([o for o, _ in outcomes.values()]),
            "not_passed": {n: e for n, (o, e) in outcomes.items() if o != "pass"},
        }
    if tokens := record["reported"].get("largest_logit"):
        result["largest_logit"] = tokens
    return result


def judged(target: str, record: Mapping[str, Any]) -> dict[str, Any]:
    """The verdict on a complete record, with what is reported beside it."""
    return {
        **rule.verdict(record, CONFIG["targets"][target]["cases"]),
        "control": record["control"],
        "reported": reported(target, record),
    }


def judgement(directory: Path) -> dict[str, Any]:
    """The verdict on the last attempt of every target, and every attempt."""
    result = {}
    for target in CONFIG["targets"]:
        attempts = []
        while (path := directory / f"{target}-{len(attempts) + 1}.json").exists():
            attempts.append((path.name, json.loads(path.read_text())))
        if not attempts:
            result[target] = {"verdict": "not run", "attempts": []}
            continue
        name, record = attempts[-1]
        outcome = (
            {"verdict": "invalid", "problems": [record["error"]]}
            if "error" in record
            else judged(target, record)
        )
        result[target] = {
            **outcome,
            "record": name,
            "commit": record["commit"],
            "config_sha256": record["config_sha256"],
            "environment": record["environment"],
            "attempts": [
                {"record": n, "commit": r["commit"], "error": r.get("error")}
                for n, r in attempts
            ],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("compare")
    run.add_argument("target", choices=list(CONFIG["targets"]))
    run.add_argument("--references", type=Path, required=True)
    run.add_argument("--weights", type=Path, required=True)
    commands.add_parser("judge")
    arguments = parser.parse_args()
    if arguments.command == "compare":
        compare(arguments.target, arguments.references, arguments.weights)
        return
    text = json.dumps(judgement(RECORDS), indent=1) + "\n"
    (RECORDS / "judgement.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
