"""Record the publisher's Nemotron-Labs-Sigma generation at small sizes with
DLMKit's seeded weights, for the bit-for-bit tests of
``NemotronSigmaSampler`` (``test_nemotron_sigma_generation.py``).

This script is not run by the test suite, and it does not run in this
repository's environment: it builds the publisher's network from the
publisher's own code (``modeling_nemotron_labs_sigma.py`` and
``configuration_nemotron_labs_sigma.py``, from the Hub repository
``nvidia/Nemotron-Labs-Sigma-8B`` at the revision in ``sigma_cases.py``),
which DLMKit never runs and does not contain. Run it in a throwaway
environment with the torch and transformers releases of this repository's
lock file, offline, without credentials in the environment, and with the
directory of the publisher's files as an argument::

    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= python -I \\
        tests/models/ports/generate_sigma_generation_references.py \\
        --publisher <directory of the publisher's files> \\
        --output tests/models/ports/references

For each run of ``sigma_cases.GENERATION_CASES``, twice (float32 weights and
bf16 weights), the script writes a checkpoint of the case's setting in the
published layout next to the publisher's code (as
``generate_sigma_references.py`` does, with the case's ``config.json``,
``sigma_cases.generation_config``, and for a distilled case the
autoregressive head the distilled checkpoints hold), reads it as the
publisher's model card reads the published checkpoints
(``AutoModel.from_pretrained(..., trust_remote_code=True)``, then
``.to(dtype)``) and calls its ``generate`` once on the CPU with one intra-op
thread: the case's prompt and settings and a CPU generator seeded with the
case's seed. A distilled case passes none of the settings its configuration
fixes, so that the publisher takes its distilled defaults.

The publisher's files are not changed and nothing in its computation is
replaced. The values are observed, in the order the run produces them:

- forward hooks on the backbone (``encoder``: its first argument and its
  output) and on the output layer (``diffusion_head``: its output), for
  every call;
- a wrapper of the model's ``_denoise_block`` (on the instance) that records
  the state ``z`` it is given before calling it;
- a wrapper of ``_denoise_block_core`` that records, after it returns, the
  conditional logits, the guided estimate and the conditional mean;
- a wrapper of ``_encode_clean`` that records, after it returns, the keys
  and values in the cache;
- the tokens and ``nfe`` that ``generate`` returns.

Values local to the publisher's methods (the unconditional logits with the
prior, its estimate, the update's intermediate values, the random draws) are
not observed.

The output is one small JSON file per run
(``nemotron-labs-sigma-generation.<run>.json``): the provenance (repository,
revision, SHA-256 of each publisher file read), the environment, the case,
the SHA-256 of every weight and of the prompt, and for each dtype the
SHA-256, shape and dtype of every observed value, with the generated tokens,
``nfe`` and the argmax of each step's logits. No tensor is written to it.
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_sigma_references as network_references
import sigma_cases as cases

PREFIX = "nemotron-labs-sigma-generation"
DTYPES = network_references.DTYPES
describe = network_references.describe
sha256 = network_references.sha256


def build(
    publisher: Path, case: cases.GenerationCase, dtype: torch.dtype, workdir: Path
) -> Any:
    """The publisher's network of the case, read as its model card reads the
    published checkpoints."""
    folder = workdir / f"{case.name}-{dtype}".replace("torch.", "")
    folder.mkdir()
    for name in network_references.CODE_FILES:
        shutil.copyfile(publisher / name, folder / name)
    config = cases.generation_config(case)
    config["torch_dtype"] = str(dtype).removeprefix("torch.")
    (folder / "config.json").write_text(json.dumps(config))
    state = cases.published_checkpoint(dtype, case.setting)
    if case.distilled:
        state[cases.AR_HEAD] = cases.ar_head(case.setting).to(dtype)
    save_file(state, folder / "model.safetensors", metadata={"format": "pt"})
    model, info = AutoModel.from_pretrained(
        folder, trust_remote_code=True, output_loading_info=True
    )
    if any(info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise RuntimeError(f"the checkpoint was not read whole: {info}")
    model = model.to(dtype).eval()
    for name, tensor in cases.weights(dtype, case.setting).items():
        held = model.get_parameter(cases.published_name(name))
        if held.dtype != dtype or not torch.equal(held, tensor):
            raise RuntimeError(f"{name} was not loaded as drawn")
    return model


def arguments(case: cases.GenerationCase) -> dict[str, Any]:
    """The keyword arguments of the publisher's ``generate`` for the case
    (besides the prompt and the generator)."""
    if case.distilled:
        # The configuration fixes the rest.
        return {"max_new_tokens": case.max_new_tokens}
    return {
        "max_new_tokens": case.max_new_tokens,
        "steps": case.steps,
        "block_length": case.block,
        "sampler": case.method,
        "score_temp": case.score_temp,
        "time_schedule": "log_snr",
        "sampling_gamma_bounds": case.sampling_gamma_bounds,
        "guidance_scale": case.guidance,
        "last_step_sampling": "argmax",
    }


def run(model: Any, case: cases.GenerationCase) -> dict[str, Any]:
    """The case's ``generate``, observed."""
    backbone: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    writes: list[list[dict[str, Any]]] = []

    def point(name: str, tensor: torch.Tensor) -> None:
        backbone.append({"point": name, **describe(tensor)})

    handles = [
        model.encoder.register_forward_pre_hook(
            lambda module, args: point("backbone_input", args[0])
        ),
        model.encoder.register_forward_hook(
            lambda module, args, output: point("backbone_output", output)
        ),
        model.diffusion_head.register_forward_hook(
            lambda module, args, output: point("head_output", output)
        ),
    ]
    denoise_block = model._denoise_block
    denoise_core = model._denoise_block_core
    encode_clean = model._encode_clean

    def observed_block(z: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        steps.append({"z": describe(z)})
        return denoise_block(z, *args, **kwargs)

    def observed_core(*args: Any, **kwargs: Any) -> Any:
        out = denoise_core(*args, **kwargs)
        logits, guided, mean = out[0], out[1], out[2]
        steps[-1].update(
            {
                "logits": describe(logits),
                "argmax": logits.argmax(-1)[0].tolist(),
                "guided": describe(guided),
                "mean": describe(mean),
                "calls": out[3],
            }
        )
        return out

    def observed_encode(*args: Any, **kwargs: Any) -> Any:
        out = encode_clean(*args, **kwargs)
        cache = args[4] if len(args) > 4 else kwargs["cache"]
        writes.append(
            [
                {"keys": describe(keys), "values": describe(values)}
                for keys, values in zip(cache.keys, cache.values, strict=True)
            ]
        )
        return out

    model._denoise_block = observed_block
    model._denoise_block_core = observed_core
    model._encode_clean = observed_encode
    prompt = cases.generation_prompt(case)
    generator = torch.Generator(device=cases.GENERATOR_DEVICE).manual_seed(case.seed)
    try:
        with torch.no_grad():
            ids, nfe = model.generate(prompt, generator=generator, **arguments(case))
    finally:
        for handle in handles:
            handle.remove()
        del model._denoise_block, model._denoise_block_core, model._encode_clean
    if not torch.equal(ids[:, : case.prompt_length], prompt):
        raise RuntimeError("the output does not start with the prompt")
    first, last = model.gamma_bounds()
    return {
        "generated": ids[0, case.prompt_length :].tolist(),
        "nfe": nfe,
        "backbone": backbone,
        "steps": steps,
        "writes": writes,
        "normalized_embedding_matrix": describe(model.replaid_embedding_matrix()),
        "gamma_endpoints": [describe(first), describe(last)],
    }


def case_record(case: cases.GenerationCase) -> dict[str, Any]:
    return {
        "setting": case.setting.name,
        "prompt_length": case.prompt_length,
        "max_new_tokens": case.max_new_tokens,
        "steps": case.steps,
        "block": case.block,
        "method": case.method,
        "guidance": case.guidance,
        "score_temp": case.score_temp,
        "seed": case.seed,
        "sampling_gamma_bounds": (
            None
            if case.sampling_gamma_bounds is None
            else list(case.sampling_gamma_bounds)
        ),
        "distilled": case.distilled,
        "config": cases.generation_config(case),
        "generate_arguments": arguments(case),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--publisher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", default=None)
    options = parser.parse_args()
    torch.set_num_threads(1)
    publisher = options.publisher.resolve()
    files = {
        name: network_references.file_sha256(publisher / name)
        for name in network_references.READ_FILES
    }
    chosen = [
        case
        for case in cases.GENERATION_CASES
        if options.case is None or case.name in options.case
    ]
    with tempfile.TemporaryDirectory() as temporary:
        workdir = Path(temporary)
        for case in chosen:
            if case.distilled and case.block != 32:
                raise RuntimeError("a distilled case takes the configuration's 32")
            runs = {}
            for name, dtype in DTYPES.items():
                model = build(publisher, case, dtype, workdir)
                runs[name] = {
                    "inputs": {
                        "weights": {
                            key: sha256(value)
                            for key, value in cases.weights(dtype, case.setting).items()
                        },
                        "prompt": describe(cases.generation_prompt(case)),
                    },
                    **run(model, case),
                }
                del model
            record = {
                "repository": cases.REPOSITORY,
                "revision": cases.REVISION,
                "publisher_files": files,
                "environment": network_references.environment(),
                "case": case.name,
                "run": case_record(case),
                "sizes": case.setting.sizes(),
                "runs": runs,
            }
            path = options.output / f"{PREFIX}.{case.name}.json"
            text = network_references.compact(json.dumps(record, indent=1))
            path.write_text(text + "\n")
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
