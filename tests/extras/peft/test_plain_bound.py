"""A PEFT ``PeftModel`` bound to a method: the declarations are read from the
base model, every network call goes through the ``PeftModel``, and the
gradients reach the adapters."""

from peft import LoraConfig, get_peft_model

from dlmkit._methods.method import unwrapped
from tests.support.bound_methods import check_routing, network


def test_a_peft_model_is_called_through_its_wrapper() -> None:
    inner = network(dropout=0.0)
    adapted = get_peft_model(
        inner, LoraConfig(r=4, lora_alpha=8, target_modules=["qkv", "attn_out"])
    )
    # get_peft_model keeps the model and injects the adapters into it.
    assert adapted.get_base_model() is inner
    assert unwrapped(adapted) is inner
    check_routing(adapted, inner)
    # The adapters (zero in B at the start) are trained: their gradients flow.
    assert all(
        p.grad is not None for n, p in adapted.named_parameters() if "lora_" in n
    )
