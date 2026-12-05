"""How ELF's projections and heads computing in bf16 change the tokens that the
unembedding chooses.

With bf16 parameters, DLMKit's ELF network computes its input projections,
its prefix (time and guidance embeddings) and its two heads in bf16 and
upcasts the results to float32; the earlier implementation, which trained
float32 parameters under bf16 autocast, computed them in float32. This
script compares, on the decoding path (``decode=True`` at time 0, the input
``lambda x0 + (1 - lambda) 5 noise`` of the ELF objective's decoding rows,
and the clean ``x0``), the argmax tokens of the unembedding logits of:

- ``float32``: the model in float32 (the reference);
- ``bf16``: every parameter in bf16 (DLMKit's computation);
- ``bf16_float32_heads``: every parameter in bf16 except those of the input
  projections, the prefix and the heads, which stay float32 (the earlier
  implementation's computation of those parts).

It prints JSON: for a tiny random ELF, and for the published ELF-B weights
when ``--elf-b CHECKPOINT --t5 DIRECTORY`` give local copies (the
``checkpoint_95085`` file of ``embedded-language-flows/ELF-B-owt-torch`` and
a directory with T5-small's ``config.json`` and ``model.safetensors``;
``--tokenizer`` names the directory of its tokenizer if it is another).
Nothing is downloaded. Run on the CPU:

    uv run python experiments/elf_bf16_unembedding.py [--elf-b ... --t5 ...]
        [--tokenizer ...]
"""

import argparse
import copy
import json
from typing import Any

import torch
from torch import Tensor
from transformers.models.t5.configuration_t5 import T5Config

from dlmkit.models import (
    DiffusionLanguageModel,
    ELFRepresentation,
    convert_checkpoint,
    elf_config,
)

# The parts that the earlier implementation computed in float32.
FLOAT32_PARTS = (
    "network.self_cond_proj",
    "network.text_proj",
    "network.final_layer",
    "network.decode_proj",
    "network.backbone.time_embedder",
    "network.backbone.guidance_embedder",
)
FLOAT32_PARAMETERS = (
    "network.backbone.time_tokens",
    "network.backbone.guidance_tokens",
    "network.backbone.mode_tokens",
)


def variants(model: DiffusionLanguageModel) -> dict[str, DiffusionLanguageModel]:
    reference = model.float().eval()
    bf16 = copy.deepcopy(reference).to(torch.bfloat16)
    mixed = copy.deepcopy(bf16)
    for name in FLOAT32_PARTS:
        part = mixed.get_submodule(name)
        source = reference.get_submodule(name)
        part.float().load_state_dict(source.state_dict())
    for name in FLOAT32_PARAMETERS:
        owner, _, attribute = name.rpartition(".")
        value = reference.get_parameter(name).detach().clone()
        setattr(mixed.get_submodule(owner), attribute, torch.nn.Parameter(value))
    return {"float32": reference, "bf16": bf16, "bf16_float32_heads": mixed}


@torch.no_grad()
def tokens(model: DiffusionLanguageModel, x: Tensor, mask: Tensor) -> Tensor:
    batch = x.shape[0]
    out = model.network(
        latents=x,
        timestep=torch.zeros(batch),
        attention_mask=mask,
        self_condition=torch.zeros_like(x),
        guidance_scale=torch.ones(batch),
        decode=torch.ones(batch, dtype=torch.bool),
    ).logits
    representation = model.representation
    assert isinstance(representation, ELFRepresentation)
    logits = representation.unembed_logits(out)
    return logits.argmax(-1)


def compare(model: DiffusionLanguageModel, ids: Tensor, mask: Tensor) -> dict[str, Any]:
    models = variants(model)
    representation = models["float32"].representation
    assert isinstance(representation, ELFRepresentation)
    with torch.no_grad():
        x0 = representation.encode(ids, mask).float()
    generator = torch.Generator().manual_seed(0)
    signal = torch.sigmoid(0.8 + 0.8 * torch.randn(ids.shape, generator=generator))
    noise = torch.randn(x0.shape, generator=generator)
    inputs = {
        "clean": x0,
        "decoding_rows": signal[..., None] * x0 + (1 - signal[..., None]) * 5 * noise,
    }
    valid = mask.bool()
    result: dict[str, Any] = {"positions": int(valid.sum())}
    for name, x in inputs.items():
        chosen = {key: tokens(m, x, mask) for key, m in models.items()}

        def agreement(a: str, b: str, chosen: dict[str, Tensor] = chosen) -> float:
            same = (chosen[a] == chosen[b]) & valid
            return float(same.sum()) / float(valid.sum())

        result[name] = {
            "bf16_vs_bf16_float32_heads": agreement("bf16", "bf16_float32_heads"),
            "bf16_vs_float32": agreement("bf16", "float32"),
            "bf16_float32_heads_vs_float32": agreement("bf16_float32_heads", "float32"),
            "float32_vs_input_ids": float(((chosen["float32"] == ids) & valid).sum())
            / float(valid.sum()),
        }
    return result


def tiny() -> dict[str, Any]:
    torch.manual_seed(0)
    encoder = T5Config(
        vocab_size=64, d_model=16, d_kv=4, d_ff=32, num_layers=2, num_heads=4,
        dropout_rate=0.0,
    )  # fmt: skip
    model = DiffusionLanguageModel(
        elf_config(
            encoder=encoder,
            allow_random_encoder=True,
            vocab_size=60,
            max_position_embeddings=32,
            bottleneck_dim=4,
            hidden_size=32,
            num_layers=2,
            num_heads=2,
        )
    )
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))
    ids = torch.randint(0, 60, (8, 32), generator=generator)
    return compare(model, ids, torch.ones_like(ids))


# Sentences written for this measurement.
SENTENCES = [
    "The river rose after three days of rain, and the old bridge was closed "
    "to traffic until engineers could inspect its foundations.",
    "She opened the window, listened to the birds for a while, and then went "
    "back to the letter she had been trying to finish since morning.",
    "Researchers measured the temperature of the lake every hour for a year "
    "and found that the surface warmed faster than the deep water.",
    "The small shop on the corner sells bread, coffee and newspapers, and it "
    "has been run by the same family for more than forty years.",
]


def elf_b(checkpoint: str, t5: str, tokenizer_path: str) -> dict[str, Any]:
    from transformers import AutoTokenizer

    model = convert_checkpoint("elf-b", checkpoint, encoder=t5)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    assert tokenizer is not None
    batch = tokenizer(SENTENCES, padding=True, return_tensors="pt")
    return compare(model, batch["input_ids"], batch["attention_mask"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the unembedding's tokens of ELF in float32 and bf16."
    )
    parser.add_argument("--elf-b", help="local checkpoint_95085 of ELF-B")
    parser.add_argument("--t5", help="local directory of T5-small")
    parser.add_argument(
        "--tokenizer", help="local directory of T5-small's tokenizer (default: --t5)"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    results: dict[str, Any] = {
        "torch": torch.__version__,
        "tiny": tiny(),
    }
    if args.elf_b and args.t5:
        results["elf_b"] = elf_b(args.elf_b, args.t5, args.tokenizer or args.t5)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
