"""Small random DDiT networks bound to a method, for the tests of the
samplers. The network is DLMKit's own ``DDiTModel`` with the settings of the
OpenWebText models where a test gives none; the mask token is the last id."""

from typing import Any

from dlmkit.methods import BoundMethod, bd3lm_method, mdlm_method
from dlmkit.models import DDiTConfig, DDiTModel


def ddit(vocab_size: int, **options: Any) -> DDiTModel:
    settings: dict[str, Any] = {
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
        "cond_dim": 128,
        "dropout": 0.1,
        "time_conditioning": False,
        **options,
    }
    return DDiTModel(DDiTConfig(vocab_size=vocab_size, **settings))


def mdlm(vocab_size: int, **options: Any) -> BoundMethod:
    """MDLM on :func:`ddit`, in training mode as a new network is."""
    network = ddit(vocab_size, **options)
    return mdlm_method(mask_token_id=vocab_size - 1).bind(network)


def bd3lm(vocab_size: int, block_size: int, **options: Any) -> BoundMethod:
    """Block diffusion on :func:`ddit`, in training mode as a new network is."""
    method = bd3lm_method(
        mask_token_id=vocab_size - 1, block_size=block_size, time_range=None
    )
    return method.bind(ddit(vocab_size, **options))


def swapped(bound: BoundMethod, **components: Any) -> BoundMethod:
    """The same network bound to the method with ``components`` replaced."""
    return bound.method.swap(**components).bind(bound.model)
