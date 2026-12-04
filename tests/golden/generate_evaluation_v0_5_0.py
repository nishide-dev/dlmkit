"""Write the evaluation goldens of the earlier implementation, DLMKit v0.5.0.

This script is not run by the test suite, and it does not run in this
repository's environment: it imports the earlier implementation's evaluation
package (``dlmkit.eval``), its sample metrics (``dlmkit.core.metrics``) and the
packing functions of its recipes, which this repository does not contain. It
needs the earlier implementation at tag ``v0.5.0`` exported with ``git
archive`` into a directory of its own, and that export's environment (``uv sync
--all-packages --locked``); see ``generate_v0_5_0.py``. Run it from the root of
this repository, on the CPU::

    CUDA_VISIBLE_DEVICES="" uv run --project <export> --no-sync python \\
        tests/golden/generate_evaluation_v0_5_0.py tiny \\
        --export <export> --output tests/golden/evaluation
    CUDA_VISIBLE_DEVICES="" uv run --project <export> --no-sync python \\
        tests/golden/generate_evaluation_v0_5_0.py gpt2-large \\
        --export <export> --output tests/golden/evaluation \\
        --weights <directory with the pinned GPT-2 Large files>

``tiny`` builds a tiny GPT-2-shaped scorer with seeded weights and a byte-level
tokenizer (the form of the earlier implementation's own tests), writes its
three files into ``<output>/scorer``, loads them back with the earlier loader
and records what the earlier code computes on fixed inputs: the scores of fixed
texts, the perplexities, the entropies, the frequent-word share, the
seed-cluster intervals, the equivalence verdicts, Student's t quantiles, and
the sequences of the three packing rules of the recipes. ``gpt2-large`` reads
the pinned GPT-2 Large files that are already on disk (it never downloads) and
records the scores of a few fixed texts. Both write ``values.json`` (floats
written exactly, with ``float.hex``) and a safetensors file of tensors, and
update ``manifest.json`` with the environment and every file's SHA-256.

Everything runs in float32 on the CPU with one thread.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

TEXTS = [
    "hello world",
    "a<|endoftext|>b",
    "",
    "x",
    "<|endoftext|>abc<|endoftext|>de",
    "the quick brown fox jumps over the lazy dog",
    "café naïve",
    "<|endoftext|>",
    "ab<|endoftext|><|endoftext|>c",
]
"""Fixed texts for the tiny scorer: plain, with literal end-of-text tokens at
several places, empty, one character, longer than the scorer's 16 positions,
and non-ASCII."""

LARGE_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "In 1905, Albert Einstein published four papers.<|endoftext|>A new text",
    "<|endoftext|>Diffusion language models generate text by denoising.",
]
"""Fixed texts for the pinned GPT-2 Large."""


def _hex(value: float) -> str:
    return float(value).hex()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "tokenizers": importlib.metadata.version("tokenizers"),
        "safetensors": importlib.metadata.version("safetensors"),
        "earlier_implementation": "v0.5.0",
    }


def _tiny_scorer(directory: Path) -> None:
    # The tiny model and tokenizer of the earlier implementation's tests of
    # its evaluator: byte-level symbols, one id each, and the end-of-text
    # token as an added special token.
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel

    vocab = {
        symbol: i
        for i, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))
    }
    eos_id = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens([AddedToken("<|endoftext|>", special=True)])
    config = GPT2Config(
        vocab_size=eos_id + 1,
        n_positions=16,
        n_embd=8,
        n_layer=2,
        n_head=2,
        bos_token_id=eos_id,
        eos_token_id=eos_id,
    )
    model = GPT2LMHeadModel(config)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.5 * torch.randn(parameter.shape, generator=generator))
    directory.mkdir(parents=True, exist_ok=True)
    model.config.to_json_file(directory / "config.json")
    save_file(
        {k: v.contiguous() for k, v in model.transformer.state_dict().items()},
        directory / "model.safetensors",
    )
    (directory / "tokenizer.json").write_text(tokenizer.to_str(), "utf-8")


def _scores(prefix: str, scored: Any, tensors: dict[str, torch.Tensor]) -> None:
    for field in ("ids", "nll", "mask", "nll_sum", "count", "lengths", "truncated"):
        tensors[f"{prefix}/{field}"] = getattr(scored, field).contiguous()


def tiny(export: Path, output: Path) -> None:
    from dlmkit.core.metrics import (
        frequent_word_share,
        perplexity_from_nll,
        reference_word_counts,
        sequence_unigram_entropy,
        text_words,
        unigram_entropy,
    )
    from dlmkit.eval import (
        EvaluatorPin,
        equivalence_verdict,
        load_evaluator,
        score_texts,
        seed_cluster_interval,
    )
    from dlmkit.eval._student_t import student_t_quantile

    sys.path[:0] = [
        str(export / "recipes" / "common" / "src"),
        str(export / "recipes" / "mdlm_owt"),
        str(export / "recipes" / "sedd_owt"),
    ]
    from mdlm_owt_data import wrap_documents
    from sedd_owt_controls import cut_without_end_tokens
    from sedd_small_wikitext_data import cut_rows

    values: dict[str, Any] = {}
    tensors: dict[str, torch.Tensor] = {}

    # The tiny scorer and the scores of the fixed texts.
    scorer_dir = output / "scorer"
    _tiny_scorer(scorer_dir)
    names = ("config.json", "model.safetensors", "tokenizer.json")
    pin = EvaluatorPin(
        repository="test/tiny-gpt2",
        revision="0123456789abcdef0123456789abcdef01234567",
        files={
            n: ((scorer_dir / n).stat().st_size, _sha256(scorer_dir / n)) for n in names
        },
    )
    evaluator = load_evaluator(pin, scorer_dir)
    values["scorer_files"] = {
        n: [size, digest] for n, (size, digest) in pin.files.items()
    }
    values["texts"] = TEXTS
    for eos_targets in ("exclude", "first"):
        for max_length in (16, 6):
            key = f"score/{eos_targets}/{max_length}"
            scored = score_texts(
                evaluator, TEXTS, max_length=max_length, eos_targets=eos_targets
            )
            _scores(key, scored, tensors)
            for reduction in ("tokens", "samples"):
                rows = scored.count > 0
                ppl = perplexity_from_nll(
                    scored.nll[rows], scored.mask[rows], reduction
                )
                values[f"{key}/perplexity/{reduction}"] = _hex(ppl.item())

    # Perplexities of fixed negative log-likelihoods.
    generator = torch.Generator().manual_seed(1)
    nll = torch.rand(6, 10, generator=generator) * 6
    mask = torch.rand(6, 10, generator=generator) < 0.7
    mask[:, 0] = True
    tensors["perplexity/nll"] = nll
    tensors["perplexity/mask"] = mask
    for reduction in ("tokens", "samples"):
        values[f"perplexity/{reduction}"] = _hex(
            perplexity_from_nll(nll, mask, reduction).item()
        )

    # Entropies of fixed tokens.
    tokens = torch.randint(0, 12, (5, 20), generator=generator)
    tokens[1] = 3
    tensors["entropy/tokens"] = tokens
    tensors["entropy/unigram"] = unigram_entropy(tokens, 12)
    tensors["entropy/sequence"] = sequence_unigram_entropy(tokens)

    # The frequent-word share of fixed texts.
    reference = "the cat sat on the mat the cat ran the end on on on cat mat"
    samples = ["a the cat sat dog b", "x on mat the y", "z", "the cat the cat the"]
    values["words/reference"] = reference
    values["words/samples"] = samples
    for min_count, edges in ((2, True), (3, True), (2, False)):
        share = frequent_word_share(
            [text_words(s) for s in samples],
            reference_word_counts(reference),
            min_count=min_count,
            drop_edge_words=edges,
        )
        values[f"words/share/{min_count}/{edges}"] = _hex(share)

    # Seed-cluster intervals and verdicts.
    for name, shape in (("s12", (12, 25)), ("s3", (3, 4))):
        data = 50 + 3 * torch.randn(*shape, generator=generator, dtype=torch.float64)
        tensors[f"interval/{name}/values"] = data
        interval = seed_cluster_interval(data, bootstrap_seed=7)
        values[f"interval/{name}"] = {
            "estimate": _hex(interval.estimate),
            "t_interval": [_hex(v) for v in interval.t_interval],
            "bootstrap_interval": [_hex(v) for v in interval.bootstrap_interval],
            "num_seeds": interval.num_seeds,
            "samples_per_seed": interval.samples_per_seed,
        }
        for target, margin in ((50.0, 2.6), (60.0, 1.0), (50.5, 0.5)):
            verdict = equivalence_verdict(
                interval,
                target=target,
                margin=margin,
                conditions=["checkpoint identity assumed"],
            )
            values[f"verdict/{name}/{target}/{margin}"] = {
                "verdict": verdict.verdict,
                "label": verdict.label,
                "reasons": list(verdict.reasons),
            }
    verdict = equivalence_verdict(
        None,
        target=52.0,
        margin=2.6,
        conditions=["reduction inferred"],
        protocol_invalid=["a seed had no scored target"],
    )
    values["verdict/invalid"] = {"verdict": verdict.verdict, "label": verdict.label}
    values["student_t"] = {
        f"{p}/{df}": _hex(student_t_quantile(p, df))
        for p in (0.5, 0.9, 0.95, 0.975)
        for df in (1, 2, 5, 11, 30, 1000)
    }

    # The packing rules of the recipes, on fixed documents.
    documents = [
        [5, 6, 7],
        [],
        [8, 9, 10, 11, 12, 13, 14],
        [15],
        [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
    ]
    values["packing/documents"] = documents
    for block_size in (3, 4, 8):
        wrapped = wrap_documents(documents, block_size=block_size, bos=1, eos=2)
        tensors[f"packing/mdlm/{block_size}"] = wrapped.sequences
        values[f"packing/mdlm/{block_size}"] = [wrapped.tokens, wrapped.discarded]
        cut = cut_without_end_tokens(documents, block_size=block_size)
        tensors[f"packing/no_separator/{block_size}"] = cut.sequences
        values[f"packing/no_separator/{block_size}"] = [cut.tokens, cut.discarded]
        rows = cut_rows(documents, block_size=block_size, eos=2)
        tensors[f"packing/separator/{block_size}"] = rows.sequences
        values[f"packing/separator/{block_size}"] = [rows.tokens, rows.discarded]

    _write(output, "tiny", values, tensors)


def gpt2_large(output: Path, weights: Path) -> None:
    from dlmkit.eval import GPT2_LARGE, load_evaluator, score_texts

    evaluator = load_evaluator(GPT2_LARGE, weights)
    values: dict[str, Any] = {"texts": LARGE_TEXTS}
    tensors: dict[str, torch.Tensor] = {}
    for eos_targets in ("exclude", "first"):
        scored = score_texts(evaluator, LARGE_TEXTS, eos_targets=eos_targets)
        _scores(f"score/{eos_targets}", scored, tensors)
    _write(output, "gpt2_large", values, tensors)


def _write(
    output: Path, name: str, values: dict[str, Any], tensors: dict[str, torch.Tensor]
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}.json").write_text(json.dumps(values, indent=1) + "\n")
    save_file(
        {k: v.contiguous() for k, v in tensors.items()},
        output / f"{name}.safetensors",
    )
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[name] = {"environment": _environment()}
    files = sorted(
        str(p.relative_to(output))
        for p in output.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    )
    manifest["files"] = {f: _sha256(output / f) for f in files}
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family", choices=("tiny", "gpt2-large"))
    parser.add_argument("--export", type=Path, help="the v0.5.0 export (tiny)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="the pinned GPT-2 Large files")
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if arguments.family == "tiny":
        tiny(arguments.export, arguments.output)
    else:
        gpt2_large(arguments.output, arguments.weights)


if __name__ == "__main__":
    main()
