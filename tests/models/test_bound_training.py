"""The training loss of a model bound to its method, over the families that train: with
bf16 weights, without a generator, and with inputs that are not training
batches."""

import pytest
import torch
from torch import Tensor

from dlmkit.types import DiffusionState
from tests.support.bound_families import FAMILIES, bound

VOCAB, MASK = 32, 31


def _batch() -> dict[str, Tensor]:
    """Two sequences of 12 tokens, the second padded at its end."""
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(3, MASK, (2, 12), generator=generator)
    attention_mask = torch.ones(2, 12, dtype=torch.long)
    attention_mask[1, -4:] = 0
    return {"input_ids": input_ids, "attention_mask": attention_mask}


# The published settings of these three are for inference only.
TRAINED = sorted(FAMILIES.keys() - {"diffusion_gemma", "flung", "sigma"})


@pytest.mark.parametrize("name", TRAINED)
def test_a_training_step_with_bf16_parameters(name: str) -> None:
    model = bound(name, 1, dtype=torch.bfloat16).train()
    loss = model(**_batch(), generator=torch.Generator().manual_seed(1)).loss
    assert loss.dtype == torch.float32
    assert bool(loss.isfinite())
    loss.backward()
    parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    grads = {n: p.grad for n, p in parameters.items() if p.grad is not None}
    assert grads
    assert all(g.dtype == torch.bfloat16 for g in grads.values())
    assert all(bool(g.isfinite().all()) for g in grads.values())


def test_the_loss_without_a_generator_draws_from_the_default_one() -> None:
    model = bound("mdlm", 1).train()
    losses = []
    for _ in range(2):
        torch.manual_seed(7)
        losses.append(model(**_batch()).loss)
    assert torch.equal(losses[0], losses[1])


def test_the_loss_refuses_what_is_not_a_training_batch() -> None:
    model = bound("mdlm", 1).train()
    ids = _batch()["input_ids"]
    with pytest.raises(ValueError, match="clean sequences"):
        model()
    with pytest.raises(TypeError, match="does not take 'decode'"):
        model(input_ids=ids, decode=torch.zeros(2, dtype=torch.bool))
    with pytest.raises(TypeError, match="latents belong to a prediction"):
        model(input_ids=ids, latents=torch.zeros(2, 12, 8))


def test_predict_refuses_a_state_the_network_cannot_read() -> None:
    state = DiffusionState(x=torch.zeros(1, 4, 16), t=torch.ones(1))
    with pytest.raises(TypeError, match="ELFState"):
        bound("elf", 1).predict(state)
