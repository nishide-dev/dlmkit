"""Compare DLMKit's Nemotron-Labs-Sigma port with the publisher's code on the
published weights of ``nvidia/Nemotron-Labs-Sigma-8B-instruct`` and
``nvidia/Nemotron-Labs-Sigma-distill-8B-nfe4``, from the record of
``generate_sigma_8b_references.py``. The cases, the registry, the judgement
and the guards are in ``sigma_validation.py``.

Not run by the test suite (its tests run the ``compare`` command in the tiny
mode). It runs in this repository's environment, from the repository root,
on one GPU, with the registered record of the publisher's side::

    CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_sigma_8b.py compare \\
        --reference <the record> \\
        --output outputs/nemotron-labs-sigma-8b/comparison

For each checkpoint in turn (the first freed before the second is loaded),
``compare`` hashes every weight shard of the pinned revision in the local Hub
cache whole, and the configuration and tokenizer files the port reads, and
refuses any that is not the pinned file; then it loads the port
(``NemotronLabsSigmaModel``, read with ``AutoModel.from_pretrained`` from
that snapshot, bound to ``nemotron_sigma_method()``, then
``.to(device).to(torch.bfloat16).eval()``) and the tokenizer
(``PreTrainedTokenizerFast`` with ``apply_chat_template``), and makes the
registered material with the port:
the network case through the port's sampler's own write and step
(``NemotronSigmaSampler``'s run), the generation runs with
the sampler's ``sample``. Every ``model.predict`` call is recorded with the values
at the publisher's observation points in the port's own modules (the
backbone's input and output, the output layer's output but at a write, the
cache after a write), and every step with its state, noise level,
self-conditioning estimate and what it returns. It refuses to run without
``HF_HUB_OFFLINE=1``, with ``HF_TOKEN`` or ``HUGGING_FACE_HUB_TOKEN`` set
(the commands read the local Hub cache only; this is not an isolation from
the network), with torch's default dtype other than float32, with more than
one visible GPU, on a reference of another schema or mode, in an environment
other than the reference's (library versions, the GPU's model, CUDA, cuDNN,
the CPU capability) or with other torch settings, on a reference whose size or
SHA-256 is not the committed manifest's (``registered_records.py``; the commit
it was made at does not matter), on a working tree that differs from its
commit, or into an output directory that is not new or empty, or that
git tracks. When the device runs out of memory, the material in which it
did is recorded as such (the items on it are then inconclusive) and the run
goes on.

It writes ``port.json`` (what the port computed, in the reference's form)
and ``comparison.json`` (every registered item, the observations and the
summary). The items come from the registry, not from the records: anything
missing, extra or malformed on either side fails its item, and the overall
verdict is ``pass`` only if every judged item passes and their number is the
registered total.

``smoke`` runs both commands in the tiny mode, each in its own process: the
reference with the throwaway environment's Python (``--python``) on the
publisher's code files of the two snapshots, then ``compare``. It needs the
publisher's files and that environment, which the test suite does not have,
so the suite runs ``compare --tiny`` on a committed tiny reference record
(``references/nemotron-labs-sigma-8b-validation.tiny.json``).
"""

import argparse
import contextlib
import functools
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from safetensors import safe_open
from torch import Tensor
from transformers import DynamicCache, PreTrainedTokenizerFast
from transformers.cache_utils import DynamicLayer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dlmkit.methods import (  # noqa: E402
    nemotron_sigma_distilled_sampler,
    nemotron_sigma_method,
    nemotron_sigma_sampler,
)
from dlmkit.methods.method import BoundMethod  # noqa: E402
from dlmkit.models import NemotronLabsSigmaModel  # noqa: E402
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import (  # noqa: E402
    NEMOTRON_SIGMA_IGNORED_KEYS,
)
from dlmkit.registry import to_config  # noqa: E402
from dlmkit.samplers import NemotronSigmaSampler  # noqa: E402
from dlmkit.samplers import nemotron_sigma as sigma_sampler  # noqa: E402
from dlmkit.samplers.base import Canvas  # noqa: E402
from dlmkit.types import DiffusionState  # noqa: E402
from tests.models.ports import sigma_validation as v  # noqa: E402
from tests.models.ports.compare_flung_8b import read_network  # noqa: E402
from tests.models.ports.registered_records import (  # noqa: E402
    check_registered_reference,
    identity_of,
)

TINY_REFERENCE = (
    Path(__file__).parent / "references" / "nemotron-labs-sigma-8b-validation.tiny.json"
)


# --- loading ----------------------------------------------------------------------


def cached(checkpoint: v.Checkpoint, name: str) -> Path:
    """A file of ``checkpoint``'s pinned revision in the local Hub cache.

    Raises:
        SystemExit: If it is not there.
    """
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(
        checkpoint.repository, name, revision=checkpoint.revision
    )
    if not isinstance(found, str):
        raise SystemExit(
            f"{name} of {checkpoint.repository}'s pinned revision is not in the Hub "
            "cache"
        )
    return Path(found)


def load_port(
    checkpoint: v.Checkpoint, source: str | Path, device: torch.device
) -> BoundMethod:
    """The port, whose files the caller has hashed, read from their snapshot
    and bound to its method, then ``.to(device).to(torch.bfloat16)``."""
    if isinstance(source, Path):
        files = [source / v.TINY_WEIGHT_FILE]
    else:
        files = [cached(checkpoint, name) for name in checkpoint.shards]
    network = read_network(files, NemotronLabsSigmaModel)
    model = nemotron_sigma_method().bind(network)
    model = model.to(device).to(torch.bfloat16).eval()
    v.check_placed(v.placement(model, device))
    return model


def port_name(published: str) -> str | None:
    """The name of a published tensor in the bound model (None for an ignored
    one): its own, under the bound object's child ``model``."""
    return None if published in NEMOTRON_SIGMA_IGNORED_KEYS else f"model.{published}"


def tensor_hashes(model: BoundMethod, names: Iterable[str]) -> dict[str, str]:
    """The SHA-256 of every tensor the port loaded, by its published name
    (``names``, the ignored ones left out).

    Raises:
        SystemExit: If a published tensor has no tensor in the port.
    """
    state = model.state_dict()
    found = {}
    for published in sorted(names):
        name = port_name(published)
        if name is None:
            continue
        if name not in state:
            raise SystemExit(f"the published tensor {published} is not in the port")
        found[published] = v.sha256(state[name])
    return found


def published_names(checkpoint: v.Checkpoint, tiny: bool, directory: Path) -> list[str]:
    """The tensor names of the checkpoint's files."""
    if tiny:
        with safe_open(str(directory / v.TINY_WEIGHT_FILE), framework="pt") as handle:
            return list(handle.keys())
    index = json.loads(cached(checkpoint, "model.safetensors.index.json").read_text())
    return list(index["weight_map"])


# --- recording ----------------------------------------------------------------------


def _network(model: BoundMethod) -> NemotronLabsSigmaModel:
    network = model.network
    assert isinstance(network, NemotronLabsSigmaModel)
    return network


def _layers(cache: DynamicCache) -> list[tuple[Tensor, Tensor]]:
    layers = []
    for layer in cache.layers:
        if not (
            isinstance(layer, DynamicLayer)
            and layer.keys is not None
            and layer.values is not None
        ):
            raise SystemExit("the cache holds a layer of another kind")
        layers.append((layer.keys, layer.values))
    return layers


class Recorder:
    """The values at the publisher's observation points in the port's
    calls inside the context, in order: every ``model.predict`` call (its
    kind from its arguments) and every step of the sampler's run."""

    def __init__(self, model: BoundMethod, attention: bool) -> None:
        self.model = model
        self.attention = attention
        self.calls: list[dict[str, Any]] = []
        self.steps: list[dict[str, Any]] = []

    @contextlib.contextmanager
    def observing(self) -> Generator[None]:
        """Record the model's ``predict`` calls and the sampler's estimates. Not
        safe for concurrent or nested use: both are replaced on their classes,
        for every thread."""
        model = self.model
        network = _network(model)
        # On the class: ``sampler.sample`` binds the model itself, so its calls
        # are not those of the object ``model``.
        predict = BoundMethod.predict
        estimates = sigma_sampler._Run._estimates
        calls, steps = self.calls, self.steps

        def recorded_predict(
            bound: BoundMethod,
            state: DiffusionState,
            *,
            cache: DynamicCache | None = None,
            commit_until: int | None = None,
        ) -> Any:
            if bound.network is not network:
                raise SystemExit("another model was called")
            total = int(state.x.shape[1])
            if cache is None:
                assert state.position_ids is not None
                first = int(state.position_ids[0, 0])
                call = v.new_call("unconditional", first, total, None, self.attention)
            else:
                start = cache.get_seq_length()
                kind = "conditional" if commit_until is None else "write"
                call = v.new_call(kind, start, total - start, start, self.attention)
                if kind == "write":
                    # The ids the network embeds at the written positions.
                    assert state.clean_tokens is not None
                    written = state.clean_tokens[0, start:total].tolist()
                    call["ids"] = v.ids_summary(written)
            calls.append(call)
            prediction = predict(bound, state, cache=cache, commit_until=commit_until)
            if call["kind"] == "write":
                assert cache is not None
                call["cache"] = v.describe_layers(_layers(cache))
            return prediction

        def recorded_estimates(
            run: Any, z: Tensor, now: Any, estimate: Tensor | None
        ) -> tuple[Tensor, Tensor, Tensor]:
            before = len(calls)
            logits, conditional, guided = estimates(run, z, now, estimate)
            steps.append(
                v.step_record(
                    z,
                    now.gamma,
                    estimate,
                    (logits, guided, conditional),
                    len(calls) - before,
                )
            )
            return logits, conditional, guided

        def backbone_input(_module: Any, _args: Any, kwargs: dict[str, Any]) -> None:
            calls[-1]["position_ids"] = v.observed_ids(kwargs["position_ids"])
            calls[-1]["backbone_input"] = v.describe(kwargs["inputs_embeds"])

        def backbone_output(_module: Any, _args: Any, output: Any) -> None:
            calls[-1]["backbone_output"] = v.describe(output.last_hidden_state)

        def head_output(_module: Any, _args: Any, output: Tensor) -> None:
            # The publisher computes no output at the positions it writes.
            if calls[-1]["kind"] != "write":
                calls[-1]["head_output"] = v.describe(output)

        handles = [
            network.encoder.register_forward_pre_hook(backbone_input, with_kwargs=True),
            network.encoder.register_forward_hook(backbone_output),
            network.diffusion_head.register_forward_hook(head_output),
        ]
        try:
            with (
                mock.patch.object(BoundMethod, "predict", recorded_predict),
                mock.patch.object(sigma_sampler._Run, "_estimates", recorded_estimates),
            ):
                yield
        finally:
            for handle in handles:
                handle.remove()


def settings(sampler: NemotronSigmaSampler) -> dict[str, Any]:
    """A sampler's settings, as the registry names them."""
    bounds = sampler.sampling_gamma_bounds
    return {
        "steps": sampler.steps,
        "method": sampler.method,
        "block_length": sampler.block_length,
        "score_temp": sampler.score_temp,
        "guidance_scale": sampler.guidance_scale,
        "sampling_gamma_bounds": None if bounds is None else list(bounds),
        "max_new_tokens": sampler.max_new_tokens,
    }


def network_case(
    model: BoundMethod,
    ids: list[int],
    answer: list[int],
    device: torch.device,
) -> dict[str, Any]:
    """The network case (see ``sigma_validation.NETWORK_STEPS``), made with
    the write and the step of the port's sampler's run, each step with a
    sampler of its guidance."""
    recorder = Recorder(model, attention=True)
    length = len(ids)
    total = length + 2 * v.BLOCK
    prompt = torch.tensor([ids], dtype=torch.long, device=device)
    canvas = Canvas(
        batch_size=1,
        seq_len=total,
        device=device,
        prompt_ids=torch.cat(
            [prompt, torch.zeros(1, 2 * v.BLOCK, dtype=torch.long, device=device)],
            dim=1,
        ),
        prompt_mask=(torch.arange(total, device=device) < length)[None],
    )
    with (
        torch.no_grad(),
        recorder.observing(),
        v.attention_layouts(recorder.calls),
    ):
        run = sigma_sampler._Run(NemotronSigmaSampler(), model, canvas, None)
        run._commit(prompt)

        def steps(chosen: tuple[v.NetworkStep, ...]) -> None:
            for step in chosen:
                run.sampler = NemotronSigmaSampler(guidance_scale=step.guidance)
                estimate = v.network_estimate(step)
                run._estimates(
                    v.network_state(step).to(device),
                    sigma_sampler._level(v.network_gamma(step).to(device)),
                    None if estimate is None else estimate.to(device),
                )

        steps(v.NETWORK_STEPS_BEFORE_WRITE)
        run._commit(torch.tensor([answer], dtype=torch.long, device=device))
        steps(v.NETWORK_STEPS_AFTER_WRITE)
    return {"calls": recorder.calls, "steps": recorder.steps}


def default_sampler(model: BoundMethod) -> NemotronSigmaSampler:
    """The preset sampler of the checkpoint: a distilled one's for the steps
    its configuration names."""
    steps = _network(model).config.native_nfe
    if steps is None:
        return nemotron_sigma_sampler()
    return nemotron_sigma_distilled_sampler(steps)


def sampler_for(
    model: BoundMethod, run: v.Run, new_tokens: int
) -> NemotronSigmaSampler:
    """The run's sampler: the set's settings for G1, the preset
    sampler with the run's number of new tokens otherwise (the publisher's
    ``generate`` is given no settings then)."""
    if run.set.arguments:
        return NemotronSigmaSampler(
            **{
                name: value
                for name, value in run.set.port_sampler(new_tokens).items()
                if name != "sampling_gamma_bounds"
            }
        )
    config = to_config(default_sampler(model))
    return NemotronSigmaSampler.from_config({**config, "max_new_tokens": new_tokens})


def generation_run(
    model: BoundMethod,
    run: v.Run,
    ids: list[int],
    device: torch.device,
    tiny: bool,
) -> dict[str, Any]:
    """One run of the port's sampler, observed."""
    new_tokens = v.max_new_tokens(tiny)
    sampler = sampler_for(model, run, new_tokens)
    recorder = Recorder(model, attention=False)
    prompt = torch.tensor([ids], dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(v.SEED)
    with recorder.observing():
        output = sampler.sample(
            model.network,
            method=model.method,
            prompt_ids=prompt,
            seq_len=len(ids) + new_tokens,
            generator=generator,
        )
    tokens = output.tokens
    if tokens.shape[0] != 1 or tokens[0, : len(ids)].tolist() != ids:
        raise SystemExit(f"{run.name}: the output does not start with the prompt")
    nfe = output.nfe
    if nfe is None:
        raise SystemExit(f"{run.name}: the sampler counted no calls")
    v.print_progress(run.name, len(recorder.calls), int(nfe))
    return {
        "prompt_ids": ids,
        "sampler": settings(sampler),
        "calls": recorder.calls,
        "steps": recorder.steps,
        "tokens": tokens[0, len(ids) :].tolist(),
        "nfe": int(nfe),
    }


def record_checkpoint(side: v.Side, checkpoint: v.Checkpoint, directory: Path) -> None:
    """Hash ``checkpoint``'s files, load the port and record what the side
    records of it; the model is freed after. In the tiny mode the tiny
    checkpoint is written into ``directory`` and read from there."""
    device = side.device
    if side.tiny:
        weights = v.write_tiny_checkpoint(directory, checkpoint)
        files: dict[str, str] = {}
        source: str | Path = directory
    else:
        resolve = functools.partial(cached, checkpoint)
        files = v.check_files(resolve, checkpoint, checkpoint.port_files)
        weights = v.check_shards(resolve, checkpoint)
        source = checkpoint.repository
    entry: dict[str, Any] = {"weights": weights, "files": files}
    side.record["checkpoints"][checkpoint.key] = entry
    model = side.measured(
        f"load/{checkpoint.key}",
        functools.partial(load_port, checkpoint, source, device),
    )
    if side.tiny:
        words: v.Words = v.tiny_words(checkpoint)
    else:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(
            checkpoint.repository, revision=checkpoint.revision
        )
        words = v.HubWords(tokenizer)
    side.prompts(checkpoint, words)
    if v.is_out_of_memory(model):
        entry["tensors"] = model
    else:
        network = _network(model)
        first, last = network.gamma_endpoints()
        names = published_names(checkpoint, side.tiny, directory)
        default = default_sampler(model)
        entry.update(
            {
                "placement": v.placement(model, device),
                "tensors": tensor_hashes(model, names),
                "table": v.describe(network.normalized_embedding_matrix()),
                "gamma_endpoints": [v.describe(first), v.describe(last)],
                "sampler_defaults": settings(default),
            }
        )
        del network
    side.material(checkpoint, model)
    del model
    v.release(device)


def shown(path: Path) -> str:
    """A record's path as the comparison records it: relative to the
    repository root, or its name alone outside it (no host path)."""
    resolved = path.resolve()
    if resolved.is_relative_to(ROOT):
        return str(resolved.relative_to(ROOT))
    return resolved.name


def check_against_reference(
    record: Mapping[str, Any], tiny: bool, device: torch.device
) -> None:
    """The same mode as the reference, and the same environment and torch
    settings.

    Raises:
        SystemExit: Otherwise.
    """
    if record["mode"] != ("tiny" if tiny else "published"):
        raise SystemExit(f"the reference was made in the {record['mode']} mode")
    v.check_environment(v.environment(device), record["environment"])
    v.check_torch_settings(v.torch_settings(), record["torch_settings"])


def run_port(tiny: bool, code: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Everything the port's side records."""
    side = v.Side(tiny, device, network_case, generation_run)
    with tempfile.TemporaryDirectory() as temporary:
        for checkpoint in v.CHECKPOINTS:
            record_checkpoint(side, checkpoint, Path(temporary) / checkpoint.key)
    return {
        "schema": v.SCHEMA,
        "kind": "port",
        "name": v.NAME,
        "mode": "tiny" if tiny else "published",
        "code": code,
        "environment": v.environment(device),
        "torch_settings": v.torch_settings(),
        "generator": v.generator_draw(device),
        **side.result(),
    }


def compare(args: argparse.Namespace) -> Path:
    v.check_offline()
    v.check_no_token()
    v.check_default_dtype()
    v.check_names()
    reference_path = (
        args.reference
        if args.reference.is_file()
        else args.reference / "reference.json"
    )
    reference = v.load_record(reference_path, "reference")
    code = v.check_clean(args.tiny)
    record = (
        identity_of(reference_path)
        if args.tiny
        else check_registered_reference(reference_path, v.NAME)
    )
    output = v.check_output(args.output)
    v.set_torch_settings()
    device = v.device_for(args.tiny)
    v.check_locked(v.environment(device))
    check_against_reference(reference, args.tiny, device)
    port = run_port(args.tiny, code, device)
    port_path = output / "port.json"
    v.write_json(port_path, port)
    judged = v.judge(reference, port, args.tiny, record)
    result = {
        "schema": v.SCHEMA,
        "kind": "comparison",
        "name": v.NAME,
        "mode": port["mode"],
        "code": code,
        "environment": port["environment"],
        "reference": {
            "path": shown(reference_path),
            **record,
            "code": reference["code"],
        },
        "port": {"path": shown(port_path), "sha256": v.file_sha256(port_path)},
        **judged,
        "observations": {
            "peak_memory": {
                "reference": reference.get("peak_memory"),
                "port": port["peak_memory"],
            },
        },
    }
    v.check_result(result)
    path = output / "comparison.json"
    v.write_json(path, result)
    for entry in judged["checks"] + judged["network"] + judged["generation"]:
        if entry["verdict"] in ("fail", "inconclusive"):
            v.print_progress(
                entry["verdict"], entry["item"], "; ".join(entry["reasons"])
            )
    if args.tiny:
        v.print_progress("tiny mode: a smoke run, not the registered comparison")
    v.print_progress(json.dumps(judged["summary"]["overall"]))
    return path


def _stage(
    command: Sequence[str], environment: Mapping[str, str] | None = None
) -> None:
    completed = subprocess.run(
        list(command), check=False, cwd=ROOT, env=dict(environment or os.environ)
    )
    if completed.returncode != 0:
        raise SystemExit(f"{command[-1]} failed with {completed.returncode}")


def smoke(args: argparse.Namespace) -> Path:
    """The ``smoke`` command: both commands in the tiny mode, each in its own
    process (the reference with ``--python``, the throwaway environment's)."""
    output = v.check_output(args.output)
    reference = output / "reference"
    with tempfile.TemporaryDirectory() as modules:
        environment = {**os.environ, "HF_MODULES_CACHE": modules, "HF_HUB_OFFLINE": "1"}
        _stage(
            [
                str(args.python),
                "-I",
                str(Path(__file__).parent / "generate_sigma_8b_references.py"),
                "--tiny",
                "--instruct",
                str(args.instruct),
                "--distilled",
                str(args.distilled),
                "--output",
                str(reference),
            ],
            environment,
        )
    comparison = output / "comparison"
    _stage(
        [
            sys.executable,
            str(Path(__file__)),
            "compare",
            "--tiny",
            "--reference",
            str(reference),
            "--output",
            str(comparison),
        ]
    )
    path = comparison / "comparison.json"
    verdict = json.loads(path.read_text())["summary"]["overall"]["verdict"]
    if verdict != "pass":
        raise SystemExit(f"the smoke comparison did not pass: {verdict}")
    v.print_progress("smoke: pass")
    return path


def parser() -> argparse.ArgumentParser:
    main_parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = main_parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("compare")
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--tiny", action="store_true")
    command.set_defaults(run=compare)
    smoke_command = commands.add_parser("smoke")
    smoke_command.add_argument("--instruct", type=Path, required=True)
    smoke_command.add_argument("--distilled", type=Path, required=True)
    smoke_command.add_argument("--python", type=Path, required=True)
    smoke_command.add_argument("--output", type=Path, required=True)
    smoke_command.set_defaults(run=smoke)
    return main_parser


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    run: Callable[[argparse.Namespace], object] = args.run
    run(args)


if __name__ == "__main__":
    main()
