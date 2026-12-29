"""DLMKit's samplers on the ports reproduce the publishers' generation
routines token for token (the references in
``tests/models/ports/references/*.generation.json``, recorded with
``generate_generation_references.py``).

Marked ``published_ports`` (see ``test_published_ports.py`` for the weights
and the skips). The runs need a CUDA device: the references were recorded in
bfloat16 on a GPU, with the routines drawing from torch's global CUDA
generator seeded by ``torch.manual_seed``; the samplers draw the same numbers
from a CUDA generator seeded with the same seed.

The samplers are called as a user calls them: ``sampler.sample(model,
method=...)``, and for the step form ``StepSampler(sampler.scheduler(model,
method=...)).sample(model, method=...)``. ``test_compare_generate.py`` shows on
tiny models that ``differing_runs``, which compares, finds a difference.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from dlmkit.methods import DiffusionMethod
from dlmkit.samplers import DreamSampler, LLaDASampler, Sampler, StepSampler
from tests.models.ports.complete_loading import read_complete
from tests.models.ports.test_published_ports import _weights
from tests.support.published_checkpoints import method_of

pytestmark = pytest.mark.published_ports

REFERENCES = Path(__file__).parent / "references"
LLADA_RUNS = [
    "defaults",
    "t0",
    "t0_blocks",
    "t0_padded",
    "t07",
    "t05_padded",
    "random",
    "cfg",
]
DREAM_RUNS = [
    "defaults",
    "entropy_t0",
    "maskgit_plus_t0",
    "topk_margin_t0",
    "entropy_t0_padded",
    "entropy_t02_top_p",
    "origin_t02",
    "maskgit_plus_alg_temp",
]
# The recorded runs, so that a reference file without them fails rather than
# passing without a comparison.
RUNS = {
    "llada-8b-base": LLADA_RUNS,
    "llada-8b-instruct": LLADA_RUNS,
    "llada-1.5": LLADA_RUNS,
    "dream-v0-base-7b": DREAM_RUNS,
    "dream-v0-instruct-7b": DREAM_RUNS,
    "diffucoder-7b-cpgrpo": [
        "defaults",
        "card",
        "entropy_t0",
        "maskgit_plus_t0",
        "topk_margin_t0",
        "entropy_t0_padded",
        "entropy_t04_top_p_padded",
        "origin_t02",
        "maskgit_plus_alg_temp",
    ],
}
MODELS = tuple(RUNS)


def _reference(name: str) -> dict[str, Any]:
    return json.loads((REFERENCES / f"{name}.generation.json").read_text())


def llada_sampler(options: dict[str, Any]) -> tuple[Sampler, int]:
    """The sampler of a run of LLaDA's ``generate`` and its generated length;
    the routine's defaults are ``steps=128``, ``gen_length=128``,
    ``block_length=128``."""
    gen_length = options.get("gen_length", 128)
    block_length = options.get("block_length", 128)
    sampler = LLaDASampler(
        options.get("steps", 128),
        block_length=None if block_length == gen_length else block_length,
        temperature=options.get("temperature", 0.0),
        remasking=options.get("remasking", "low_confidence"),
        cfg_scale=options.get("cfg_scale", 0.0),
    )
    return sampler, gen_length


def dream_sampler(options: dict[str, Any]) -> tuple[Sampler, int]:
    """The sampler of a run of Dream's ``diffusion_generate``; options it is
    not given take the routine's effective defaults, which are the sampler's
    own."""
    names = {
        "steps": "num_steps",
        "alg": "algorithm",
        "alg_temp": "algorithm_temperature",
        "eps": "eps",
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
    }
    arguments = {names[key]: value for key, value in options.items() if key in names}
    steps = arguments.pop("num_steps", 512)
    return DreamSampler(steps, **arguments), options["max_new_tokens"]


def diffucoder_sampler(options: dict[str, Any]) -> tuple[Sampler, int]:
    """The sampler of a run of DiffuCoder's copy of ``diffusion_generate``,
    which ends its time grid at 1e-12 whatever eps it is given (as
    ``diffucoder_sampler`` of :mod:`dlmkit.methods`)."""
    return dream_sampler({**options, "eps": 1e-12})


def differing_runs(
    network: Any,
    method: DiffusionMethod,
    runs: list[dict[str, Any]],
    build: Callable[[dict[str, Any]], tuple[Sampler, int]],
    form: str,
    device: str,
) -> list[str]:
    """The recorded ``runs`` whose tokens the sampler of ``build`` does not
    give on ``network``, in the ``form`` ``"loop"`` or ``"step"``, each with the
    share of equal tokens."""
    failures = []
    for run in runs:
        sampler, gen_length = build(run["options"])
        prompt = torch.tensor(run["input_ids"], device=device)
        mask = torch.tensor(run["attention_mask"], device=device)
        generator = torch.Generator(device=device).manual_seed(run["seed"] or 0)
        runner = (
            sampler
            if form == "loop"
            else StepSampler(sampler.scheduler(network, method=method))
        )
        out = runner.sample(
            network,
            method=method,
            prompt_ids=prompt,
            attention_mask=mask,
            seq_len=prompt.shape[1] + gen_length,
            generator=generator,
        )
        tokens = out.tokens.cpu().tolist()
        assert out.num_masked is not None
        assert torch.equal(
            out.num_masked.cpu(),
            (out.tokens[:, prompt.shape[1] :] == network.config.mask_token_id)
            .sum(-1)
            .cpu(),
        )
        if tokens != run["output_ids"]:
            expected = torch.tensor(run["output_ids"])
            agree = (out.tokens.cpu() == expected).float().mean().item()
            failures.append(f"{run['name']}: tokens differ (agreement {agree:.4f})")
            # At once, for the log of a run that is interrupted later.
            print("mismatch:", form, failures[-1], flush=True)
    return failures


@pytest.fixture(scope="module", params=MODELS)
def published(request: pytest.FixtureRequest) -> Any:
    name = request.param
    weights = _weights(name)
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    network = read_complete(name, weights, dtype=torch.bfloat16).to("cuda")
    yield name, network
    del network
    torch.cuda.empty_cache()


@pytest.mark.parametrize("form", ["loop", "step"])
def test_the_samplers_give_the_routines_tokens(published: Any, form: str) -> None:
    name, network = published
    reference = _reference(name)
    build = {"llada": llada_sampler, "dream": dream_sampler}.get(
        name.split("-")[0], diffucoder_sampler
    )
    assert [run["name"] for run in reference["runs"]] == RUNS[name]
    failures = differing_runs(
        network, method_of(name, network), reference["runs"], build, form, "cuda"
    )
    assert not failures, "\n".join(failures)
