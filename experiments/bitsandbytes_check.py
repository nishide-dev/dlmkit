"""Load a small model with bitsandbytes (8-bit and 4-bit) on one GPU
and take a QLoRA step: a check by hand, not part of the tests (bitsandbytes
needs a GPU, which CI does not have).

Run with one GPU visible and bitsandbytes added to the environment:

    CUDA_VISIBLE_DEVICES=<gpu> uv run --all-extras --with bitsandbytes \\
        python experiments/bitsandbytes_check.py

It prints JSON: the versions, the loss of the float32 model and of each
quantized one (the same batch and generator), the class of a quantized layer,
and the loss of a LoRA on the 4-bit model with whether its gradients are
finite. Nothing is downloaded; the model has random weights.
"""

import json
import tempfile
from typing import Any

import torch
import transformers
from transformers import BitsAndBytesConfig

from dlmkit.methods import mdlm_method
from dlmkit.models import DDiTConfig, DDiTModel


def main() -> None:
    # bitsandbytes is not a dependency of the project environment.
    import bitsandbytes  # ty: ignore[import-not-found]
    import peft
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    out: dict[str, Any] = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "bitsandbytes": bitsandbytes.__version__,
        "peft": peft.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    torch.manual_seed(0)
    config = DDiTConfig(
        vocab_size=512, hidden_size=256, num_layers=4, num_heads=4, cond_dim=64,
        dropout=0.0,
    )  # fmt: skip
    model = DDiTModel(config)
    method = mdlm_method(mask_token_id=511)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator))
    directory = tempfile.mkdtemp()
    model.save_pretrained(directory)
    ids = torch.randint(0, 511, (8, 64), generator=torch.Generator().manual_seed(2))
    ids = ids.cuda()

    def loss(m: Any) -> float:
        with torch.no_grad():
            g = torch.Generator("cuda").manual_seed(3)
            return float(method.loss(m, {"input_ids": ids}, generator=g).loss)

    full = DDiTModel.from_pretrained(directory, device_map="cuda:0")
    out["loss_float32"] = loss(full)
    configs = {
        "8bit": BitsAndBytesConfig(load_in_8bit=True),
        "4bit_nf4": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    }
    for name, quantization in configs.items():
        try:
            quantized = DDiTModel.from_pretrained(
                directory, quantization_config=quantization, device_map="cuda:0"
            )
            layer = quantized.get_submodule("backbone.blocks.0.attn_qkv")
            out[f"{name}_layer"] = type(layer).__name__
            out[f"loss_{name}"] = loss(quantized)
            if name == "4bit_nf4":
                prepared = prepare_model_for_kbit_training(
                    quantized, use_gradient_checkpointing=False
                )
                lora = get_peft_model(
                    prepared, LoraConfig(r=8, target_modules=["attn_qkv", "attn_out"])
                )
                lora.train()
                g = torch.Generator("cuda").manual_seed(3)
                value = method.loss(lora, {"input_ids": ids}, generator=g).loss
                value.backward()
                grads = [p.grad for p in lora.parameters() if p.requires_grad]
                out["qlora_loss"] = float(value.detach())
                out["qlora_grads_finite"] = all(
                    grad is not None and bool(torch.isfinite(grad).all())
                    for grad in grads
                )
        except Exception as error:  # record the failure and go on
            out[f"{name}_error"] = f"{type(error).__name__}: {error}"[:500]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
