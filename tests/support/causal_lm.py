"""transformers' causal language model on the weights of a
Nemotron-Labs-Diffusion network, as the documentation builds it."""

from transformers import Ministral3Config, Ministral3ForCausalLM, PreTrainedModel


def ministral3_causal_lm(network: PreTrainedModel) -> Ministral3ForCausalLM:
    """``Ministral3ForCausalLM`` with the configuration of a
    ``NemotronDiffusionModel`` (causal, transformers' default) and its weights
    (the names are the same)."""
    fields = network.config.to_dict()
    for key in (
        "model_type",
        "architectures",
        "is_causal",
        "mask_token_id",
        "use_cache",
    ):
        del fields[key]
    parameter = next(network.parameters())
    causal = Ministral3ForCausalLM(Ministral3Config(**fields))
    causal = causal.to(device=parameter.device, dtype=parameter.dtype)
    causal.load_state_dict(network.state_dict(), strict=True)
    return causal.eval()
