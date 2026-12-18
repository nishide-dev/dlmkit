"""G3 scoring with the publisher's own code (kuleshov-group/remdm at
f830d65), on the GPU: per variant, every sample decoded as
``main.generate_samples`` does (``tokenizer.batch_decode(row[None])`` with
the data tokenizer ``dataloader.get_tokenizer``, gpt2), then
``Diffusion.compute_generative_perplexity`` on all texts at once
(re-tokenised by gpt2-large with padding to the longest and truncation to
1024, ``eval.perplexity_batch_size`` 1 as scripts/mdlm.sh, the first-EOS and
non-EOS targets, the token-weighted ``Perplexity`` metric), called unbound
on a stand-in holding the attributes it reads; and the mean of the
publisher's per-sample entropies recorded by g3_sample.py.

Environment: the publishers' CUDA environment (README), with gpt2 and
gpt2-large in the Hugging Face cache (offline). GPU memory: about 5 GB.
Variants without samples are left out. Writes its result in
outputs/publisher_agreement/gpu/ (git-ignored).

Usage: python g3_pub_score.py [--row mdlm|remdm] [--out DIR]
(writes g3_pub_score.json for mdlm, g3_pub_score-remdm.json for remdm)
"""

import argparse
import json
import pathlib

import publisher_model
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "publisher_agreement" / "gpu"
DEVICE = torch.device("cuda")
VARIANTS = (
    "published",
    "fp64-nucleus",
    "fp64-nucleus-inclusive",
    "fp64-nucleus-fp32-network",
)
ROWS = {
    "mdlm": ("g3-samples", "g3_pub_score.json"),
    "remdm": ("g3-samples-remdm", "g3_pub_score-remdm.json"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--row", choices=tuple(ROWS), default="mdlm")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    default_out, result_name = ROWS[args.row]
    out = args.out or default_out
    dataloader, diffusion = publisher_model._import_publisher()
    import transformers

    config = publisher_model.compose_config()
    tokenizer = dataloader.get_tokenizer(config)
    results = {}
    for variant in VARIANTS:
        chunks = sorted(
            (OUT / out / variant).glob("chunk-*[0-9].json"),
            key=lambda p: int(p.stem.split("-")[1]),
        )
        if not chunks:
            continue
        texts, entropies = [], []
        for path in chunks:
            record = json.loads(path.read_text())
            for row, entropy in zip(
                record["tokens"], record["publisher_entropy"], strict=True
            ):
                texts.append(tokenizer.batch_decode(torch.tensor(row)[None])[0])
                entropies.append(entropy)

        class StandIn:
            eval_retokenize = diffusion.Diffusion.eval_retokenize
            compute_generative_perplexity = (
                diffusion.Diffusion.compute_generative_perplexity
            )

        self = StandIn()
        self.gen_ppl_eval_model_name_or_path = (
            config.eval.gen_ppl_eval_model_name_or_path
        )
        self.device = DEVICE
        self.config = config
        self.gen_ppl_metric = diffusion.Perplexity().to(DEVICE)
        self.eval_model_tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.gen_ppl_eval_model_name_or_path
        )
        # As Diffusion.__init__ sets up the scorer's tokenizer: GPT-2 has no
        # padding token, so its end-of-text token pads.
        if self.eval_model_tokenizer.pad_token_id is None:
            self.eval_model_tokenizer.pad_token_id = (
                self.eval_model_tokenizer.eos_token_id
            )
        self.compute_generative_perplexity(texts)
        results[variant] = {
            "samples": len(texts),
            "gen_ppl": self.gen_ppl_metric.compute().item(),
            "entropy_mean": sum(entropies) / len(entropies),
        }
        print(variant, results[variant], flush=True)
    results["row"] = args.row
    results["environment"] = publisher_model.environment(DEVICE)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / result_name).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
