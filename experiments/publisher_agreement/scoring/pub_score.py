"""The publishers' Gen PPL and entropy code, called on given token ids, in
the publishers' environment (transformers 4.38.2, CPU, float32).

- ReMDM (kuleshov-group/remdm at f830d65), the code behind its Table 1:
  ``main.generate_samples`` decodes each row with the data tokenizer
  (``dataloader.get_tokenizer``, gpt2) by ``tokenizer.batch_decode(row[None])``
  and computes the entropy of each row; then
  ``Diffusion.compute_generative_perplexity`` re-tokenises all texts at once
  (padding to the longest, truncation to ``model.length`` = 1024) and scores
  them in batches of ``eval.perplexity_batch_size`` (1 in scripts/mdlm.sh).
  ``generate_samples`` also samples, so it cannot be called on given ids:
  its per-row decoding (the tokenizer's own ``batch_decode``) and entropy
  are done here as it describes them, not copied; the Gen PPL method is
  called unbound on a stand-in object holding the attributes it reads.
- Duo (s-sahoo/duo at 9604c0b): ``metrics.Metrics.record_entropy`` on the
  ids, ``tokenizer.batch_decode`` of all rows, then
  ``Metrics.record_generative_perplexity`` (batch 8, padding to the longest).

Usage: pub_score.py TOKENS.json[,TOKENS.json...] OUT.json MODE...
  MODE in remdm, remdm-raw-text, duo, decode-only
"""

import importlib
import json
import os
import pathlib
import sys
import types

import torch

SCORER = os.environ["SCORER_PATH"]  # the gpt2-large snapshot (32b71b1)
REMDM = os.environ["REMDM_CODE"]
DUO = os.environ["DUO_CODE"]


def load_tokens(spec: str) -> torch.Tensor:
    rows = []
    for path in spec.split(","):
        rows.extend(json.loads(pathlib.Path(path).read_text()))
    return torch.tensor(rows, dtype=torch.long)


def import_from(root: str, name: str, stubs: tuple[str, ...] = ()):
    """Import ``name`` from a publisher's tree, with empty modules standing
    in for imports its scoring code does not use."""
    for stub in stubs:
        sys.modules[stub] = types.ModuleType(stub)
    sys.path.insert(0, root)
    try:
        for cached in (
            "dataloader",
            "utils",
            "metrics",
            "diffusion",
            "noise_schedule",
            "models",
        ):
            if cached not in stubs:
                sys.modules.pop(cached, None)
        return importlib.import_module(name)
    finally:
        sys.path.remove(root)


def remdm_tokenizer():
    dataloader = import_from(REMDM, "dataloader")
    config = types.SimpleNamespace(
        data=types.SimpleNamespace(tokenizer_name_or_path="gpt2")
    )
    return dataloader.get_tokenizer(config)


def remdm_decode_and_entropy(tokens: torch.Tensor):
    tokenizer = remdm_tokenizer()
    samples, entropies = [], []
    # Mirrors main.generate_samples, which samples as well and so cannot be
    # called on given ids: each row is decoded on its own by the data
    # tokenizer's batch_decode, and its entropy is that of its unigram
    # frequencies in nats.
    for row in tokens:
        entropies.append(unigram_entropy(row))
        samples.append(tokenizer.batch_decode(row.unsqueeze(0))[0])
    return samples, entropies


def unigram_entropy(row: torch.Tensor) -> float:
    """The entropy of the sample's unigram frequencies in nats,
    ``-sum f log f`` over the distinct ids (float32 frequencies), the
    per-sample entropy that ``main.generate_samples`` reports."""
    _, counts = row.unique(return_counts=True)
    frequencies = counts.float() / counts.sum()
    return float(-(frequencies * frequencies.log()).sum())


def remdm_gen_ppl(texts: list[str], batch_size: int) -> float:
    diffusion = import_from(REMDM, "diffusion", stubs=("models",))
    import transformers

    class StandIn:
        eval_retokenize = diffusion.Diffusion.eval_retokenize
        compute_generative_perplexity = (
            diffusion.Diffusion.compute_generative_perplexity
        )

    self = StandIn()
    self.gen_ppl_eval_model_name_or_path = SCORER
    self.device = torch.device("cpu")
    self.config = types.SimpleNamespace(
        model=types.SimpleNamespace(length=1024),
        eval=types.SimpleNamespace(perplexity_batch_size=batch_size),
    )
    self.gen_ppl_metric = diffusion.Perplexity()
    self.eval_model_tokenizer = transformers.AutoTokenizer.from_pretrained(SCORER)
    # As Diffusion.__init__ sets up the scorer's tokenizer: GPT-2 has no
    # padding token, so its end-of-text token pads.
    if self.eval_model_tokenizer.pad_token_id is None:
        self.eval_model_tokenizer.pad_token_id = self.eval_model_tokenizer.eos_token_id
    self.compute_generative_perplexity(texts)
    return {
        "gen_ppl": self.gen_ppl_metric.compute().item(),
        "nll_sum": self.gen_ppl_metric.mean_value.item(),
        "scored_tokens": self.gen_ppl_metric.weight.item(),
    }


def duo(tokens: torch.Tensor, batch_size: int):
    stubs = ("flash_attn", "flash_attn.layers", "flash_attn.layers.rotary")
    metrics = import_from(DUO, "metrics", stubs=stubs)
    dataloader = import_from(DUO, "dataloader", stubs=stubs)
    config = types.SimpleNamespace(
        data=types.SimpleNamespace(tokenizer_name_or_path="gpt2")
    )
    tokenizer = dataloader.get_tokenizer(config)
    m = metrics.Metrics(
        gen_ppl_eval_model_name_or_path=SCORER, eval_ppl_batch_size=batch_size
    )
    m.record_entropy(tokens)  # trainer_base.on_validation_epoch_end / main
    texts = tokenizer.batch_decode(tokens)
    m.record_generative_perplexity(texts, 1024, device="cpu")
    return texts, {
        "gen_ppl": m.gen_ppl.compute().item(),
        "nll_sum": m.gen_ppl.mean_value.item(),
        "scored_tokens": m.gen_ppl.weight.item(),
        "mean_entropy": m.sample_entropy.compute().item(),
    }


def main() -> None:
    tokens = load_tokens(sys.argv[1])
    out = sys.argv[2]
    result = json.loads(pathlib.Path(out).read_text()) if os.path.exists(out) else {}
    for mode in sys.argv[3:]:
        if mode == "decode-only":
            texts, entropies = remdm_decode_and_entropy(tokens)
            result["remdm_texts"] = texts
            result["remdm_entropies"] = entropies
        elif mode == "remdm":
            texts, entropies = remdm_decode_and_entropy(tokens)
            result["remdm_texts"] = texts
            result["remdm_entropies"] = entropies
            result["remdm"] = remdm_gen_ppl(texts, batch_size=1)
        elif mode == "remdm-raw-text":
            # The same code on texts decoded without the clean-up of spaces.
            tokenizer = remdm_tokenizer()
            texts = [
                tokenizer.decode(row, clean_up_tokenization_spaces=False)
                for row in tokens
            ]
            result["remdm_raw_texts"] = texts
            result["remdm_on_raw_text"] = remdm_gen_ppl(texts, batch_size=1)
        elif mode == "duo":
            texts, values = duo(tokens, batch_size=8)
            result["duo_texts"] = texts
            result["duo"] = values
        pathlib.Path(out).write_text(json.dumps(result, indent=1))
        print(
            mode,
            {k: v for k, v in result.get(mode.replace("-", "_"), {}).items()}
            if isinstance(result.get(mode.replace("-", "_")), dict)
            else "",
            flush=True,
        )


if __name__ == "__main__":
    main()
