"""Record the tokens that the publishers' own generation routines produce with
their networks (LLaDA's ``generate``, Dream's ``diffusion_generate``), for the
exactness tests of DLMKit's samplers on the ports.

Like ``generate_references.py``, this script is not run by the test suite and
does not run in this repository's environment: it loads the publishers' code
(``trust_remote_code`` for the networks and Dream's routine, LLaDA's
``generate.py`` from its GitHub repository), which DLMKit itself never does.
Run it in a throwaway environment with the publisher's pinned transformers
(LLaDA 4.38.2, Dream 4.46.2, DiffuCoder the commit named in
``generate_references.py``) and the torch release of this repository's lock
file, after reading that code, offline, without credentials, on one GPU::

    python -I tests/models/ports/generate_generation_references.py \\
        llada-8b-instruct --weights <published files> \\
        --llada-generate <a copy of generate.py> \\
        --output tests/models/ports/references

Every run is written with its settings, its seed (``torch.manual_seed`` right
before the call, as the routines draw from torch's global generators), the
prompt's token ids and attention mask, and the output token ids. The network
runs in bfloat16 on the first visible GPU.
"""

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

LLADA_ROUTINE = (
    "generate.py of GitHub ML-GSAI/LLaDA at 9182493720ed723ef8031210d85959364e51cbe0"
)
WEIGHTS_ROUTINE = (
    "diffusion_generate of generation_utils.py in the weights' repository at the "
    "same revision"
)

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "A train travels 60 km in 1.5 hours. What is its average speed in km/h? "
    "Explain briefly.",
    "Write a haiku about the sea.",
]
# Plain text for the Base models, which are not instruction-tuned.
BASE_PROMPTS = [
    "The capital of France is",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    "Once upon a time, in a small village by the sea,",
]
# The prompt of DiffuCoder's model card (its Qwen-style template written by
# hand, with a newline before <|im_end|>), used as written.
DIFFUCODER_CARD_PROMPT = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nWrite a function to find the shared elements from the "
    "given two lists.\n<|im_end|>\n<|im_start|>assistant\n"
)

# (name, prompts used, seed or None, keyword arguments of the routine)
LLADA_RUNS: list[tuple[str, list[int], int | None, dict[str, Any]]] = [
    ("defaults", [0], None, {}),
    ("t0", [0], None, {"steps": 32, "gen_length": 32, "block_length": 32}),
    ("t0_blocks", [0], None, {"steps": 32, "gen_length": 64, "block_length": 16}),
    ("t0_padded", [0, 1, 2], None, {"steps": 32, "gen_length": 32, "block_length": 16}),
    (
        "t07",
        [0],
        0,
        {"steps": 16, "gen_length": 32, "block_length": 32, "temperature": 0.7},
    ),
    (
        "t05_padded",
        [0, 1, 2],
        2,
        {"steps": 16, "gen_length": 32, "block_length": 16, "temperature": 0.5},
    ),
    (
        "random",
        [0],
        1,
        {"steps": 16, "gen_length": 32, "block_length": 32, "remasking": "random"},
    ),
    (
        "cfg",
        [0, 1],
        None,
        {"steps": 16, "gen_length": 32, "block_length": 32, "cfg_scale": 1.0},
    ),
]
DREAM_RUNS: list[tuple[str, list[int], int | None, dict[str, Any]]] = [
    ("defaults", [0], 0, {"max_new_tokens": 64}),
    (
        "entropy_t0",
        [0],
        None,
        {"max_new_tokens": 32, "steps": 16, "alg": "entropy", "temperature": 0.0},
    ),
    (
        "maskgit_plus_t0",
        [0],
        None,
        {"max_new_tokens": 32, "steps": 16, "alg": "maskgit_plus", "temperature": 0.0},
    ),
    (
        "topk_margin_t0",
        [0],
        None,
        {"max_new_tokens": 32, "steps": 16, "alg": "topk_margin", "temperature": 0.0},
    ),
    (
        "entropy_t0_padded",
        [0, 1, 2],
        None,
        {"max_new_tokens": 32, "steps": 16, "alg": "entropy", "temperature": 0.0},
    ),
    (
        "entropy_t02_top_p",
        [0],
        0,
        {
            "max_new_tokens": 32,
            "steps": 16,
            "alg": "entropy",
            "temperature": 0.2,
            "top_p": 0.95,
            "alg_temp": 0.0,
        },
    ),
    (
        "origin_t02",
        [0, 1],
        1,
        {"max_new_tokens": 32, "steps": 16, "alg": "origin", "temperature": 0.2},
    ),
    (
        "maskgit_plus_alg_temp",
        [0, 1, 2],
        2,
        {
            "max_new_tokens": 32,
            "steps": 16,
            "alg": "maskgit_plus",
            "temperature": 0.5,
            "alg_temp": 0.5,
        },
    ),
]


DIFFUCODER_RUNS: list[tuple[str, list[int], int | None, dict[str, Any]]] = [
    ("defaults", [0], 0, {"max_new_tokens": 64}),
    (
        # The model card's settings (one token per step) and its prompt.
        "card",
        [3],
        0,
        {
            "max_new_tokens": 256,
            "steps": 256,
            "temperature": 0.4,
            "top_p": 0.95,
            "alg": "entropy",
            "alg_temp": 0.0,
        },
    ),
    (
        "entropy_t0",
        [0],
        None,
        {"max_new_tokens": 32, "steps": 16, "alg": "entropy", "temperature": 0.0},
    ),
    (
        "maskgit_plus_t0",
        [0],
        None,
        {"max_new_tokens": 32, "steps": 16, "alg": "maskgit_plus", "temperature": 0.0},
    ),
    (
        "topk_margin_t0",
        [0],
        None,
        {"max_new_tokens": 32, "steps": 16, "alg": "topk_margin", "temperature": 0.0},
    ),
    (
        "entropy_t0_padded",
        [0, 1, 2],
        None,
        {"max_new_tokens": 32, "steps": 16, "alg": "entropy", "temperature": 0.0},
    ),
    (
        # The card's sampling settings on a padded batch.
        "entropy_t04_top_p_padded",
        [0, 1, 2],
        1,
        {
            "max_new_tokens": 32,
            "steps": 32,
            "temperature": 0.4,
            "top_p": 0.95,
            "alg": "entropy",
            "alg_temp": 0.0,
        },
    ),
    (
        "origin_t02",
        [0, 1],
        1,
        {"max_new_tokens": 32, "steps": 16, "alg": "origin", "temperature": 0.2},
    ),
    (
        "maskgit_plus_alg_temp",
        [0, 1, 2],
        2,
        {
            "max_new_tokens": 32,
            "steps": 16,
            "alg": "maskgit_plus",
            "temperature": 0.5,
            "alg_temp": 0.5,
        },
    ),
]

# routine: "llada" (LLaDA's generate.py) or "dream" (diffusion_generate of the
# weights' repository); prompts: "chat" (PROMPTS through the chat template)
# or "base" (BASE_PROMPTS as plain text).
MODELS: dict[str, dict[str, Any]] = {
    "llada-8b-base": {
        "repository": "GSAI-ML/LLaDA-8B-Base",
        "revision": "0f2787f2d87eac5eed8a087d5ecd24277e6255b2",
        "routine": LLADA_ROUTINE,
        "family": "llada",
        "prompts": "base",
        "runs": LLADA_RUNS,
    },
    "llada-8b-instruct": {
        "repository": "GSAI-ML/LLaDA-8B-Instruct",
        "revision": "08b83a6feb34df1a6011b80c3c00c7563e963b07",
        "routine": LLADA_ROUTINE,
        "family": "llada",
        "prompts": "chat",
        "runs": LLADA_RUNS,
    },
    "llada-1.5": {
        "repository": "GSAI-ML/LLaDA-1.5",
        "revision": "84346fd91ba60252d260022201ad6fc5a3468fb2",
        # The model card points to LLaDA-8B-Instruct's generate.py.
        "routine": LLADA_ROUTINE,
        "family": "llada",
        "prompts": "chat",
        "runs": LLADA_RUNS,
    },
    "dream-v0-base-7b": {
        "repository": "Dream-org/Dream-v0-Base-7B",
        "revision": "6572adb5535263e4d1a337b56942ba48b6dee2a9",
        "routine": WEIGHTS_ROUTINE,
        "family": "dream",
        "prompts": "base",
        "runs": DREAM_RUNS,
    },
    "dream-v0-instruct-7b": {
        "repository": "Dream-org/Dream-v0-Instruct-7B",
        "revision": "05334cb9faaf763692dcf9d8737c642be2b2a6ae",
        "routine": WEIGHTS_ROUTINE,
        "family": "dream",
        "prompts": "chat",
        "runs": DREAM_RUNS,
    },
    "diffucoder-7b-cpgrpo": {
        "repository": "apple/DiffuCoder-7B-cpGRPO",
        "revision": "98bc42bfd871eeec92fd0a8439ab34f75b405204",
        "routine": WEIGHTS_ROUTINE,
        "family": "dream",
        "prompts": "chat",
        "runs": DIFFUCODER_RUNS,
    },
}


def environment() -> dict[str, Any]:
    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "safetensors", "tokenizers")
    }
    return {
        "python": platform.python_version(),
        **versions,
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math_sdp": torch.backends.cuda.math_sdp_enabled(),
        "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--llada-generate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = MODELS[args.model]
    llada = spec["family"] == "llada"
    chat = spec["prompts"] == "chat"

    tokenizer = AutoTokenizer.from_pretrained(args.weights, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if chat:
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )
            for prompt in PROMPTS
        ]
        prompts = PROMPTS
        if args.model.startswith("diffucoder"):
            texts.append(DIFFUCODER_CARD_PROMPT)
            prompts = [*PROMPTS, DIFFUCODER_CARD_PROMPT]
    else:
        texts = prompts = BASE_PROMPTS
    model = AutoModel.from_pretrained(
        args.weights,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    model = model.to("cuda").eval()
    if llada:
        assert args.llada_generate is not None
        loaded = importlib.util.spec_from_file_location(
            "llada_generate", args.llada_generate
        )
        assert loaded is not None and loaded.loader is not None
        routine = importlib.util.module_from_spec(loaded)
        loaded.loader.exec_module(routine)

    results = []
    for name, chosen, seed, options in spec["runs"]:
        # The chat template writes the special tokens itself; plain text
        # gets the tokenizer's own, as the model cards tokenize it.
        encoded = tokenizer(
            [texts[i] for i in chosen],
            add_special_tokens=not chat,
            padding=True,
            return_tensors="pt",
        )
        ids = encoded["input_ids"].to("cuda")
        mask = encoded["attention_mask"].to("cuda")
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad():
            if llada:
                out = routine.generate(model, ids, mask, **options)
            else:
                out = model.diffusion_generate(
                    ids, attention_mask=mask, return_dict_in_generate=True, **options
                ).sequences
        results.append(
            {
                "name": name,
                "prompts": chosen,
                "seed": seed,
                "options": options,
                "input_ids": ids.cpu().tolist(),
                "attention_mask": mask.cpu().tolist(),
                "output_ids": out.cpu().tolist(),
                "text": tokenizer.batch_decode(
                    out[:, ids.shape[1] :], skip_special_tokens=True
                ),
            }
        )
        print(name, results[-1]["text"], flush=True)

    record = {
        "model": args.model,
        "repository": spec["repository"],
        "revision": spec["revision"],
        "routine": spec["routine"],
        "dtype": "bfloat16",
        "environment": environment(),
        "prompts": prompts,
        "runs": results,
    }
    if not llada:
        defaults = model._prepare_generation_config(None)
        record["routine_defaults"] = {
            "note": "the configuration diffusion_generate uses without a "
            "generation_config (DreamGenerationConfig.from_model_config)",
            **{
                key: getattr(defaults, key, None)
                for key in ("temperature", "top_p", "top_k", "steps", "eps", "alg")
            },
            "alg_temp": defaults.alg_temp,
        }
        if args.model.startswith("diffucoder"):
            record["routine_defaults"]["eps_note"] = (
                "DiffuCoder's _sample ends its time grid at 1e-12 and does not read eps"
            )
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.model}.generation.json"
    text = json.dumps(record, indent=1)
    text = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: re.sub(r"\s+", "", m.group()), text)
    path.write_text(text + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
