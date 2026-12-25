"""Offloading the publisher-named Nemotron-Labs-Sigma model, on the CPU.

The network reads the weights of its ``replaid_*`` modules and of
``gamma_bounds`` outside those modules' calls, where Accelerate has not loaded
them; torch multiplies by a placeholder on the CPU without an error. So it
refuses to read one that is offloaded, and takes the other modules offloaded.
Placing modules on several devices is not covered here."""

import copy
from collections.abc import Collection
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from accelerate import cpu_offload
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models.nemotron_sigma._plain_modeling import NemotronLabsSigmaModel
from tests.models.ports.test_nemotron_sigma_published import write_published

CALLED = ("encoder.embed_tokens", "encoder.layers", "encoder.norm", "diffusion_head")
READ_BY_THE_CALL = (
    "replaid_input_linear",
    "replaid_selfcond_linear",
    "replaid_gamma_linear",
    "replaid_embedding_matrix",
)
NAMES = (*CALLED, "encoder.rotary_emb", *READ_BY_THE_CALL, "gamma_bounds")


def _whole(path: Path) -> NemotronLabsSigmaModel:
    """The model of a file with the published mix of dtypes, in memory."""
    write_published(path, torch.bfloat16)
    return NemotronLabsSigmaModel.from_pretrained(path).eval()


def _on_disk(path: Path, disk: Collection[str]) -> NemotronLabsSigmaModel:
    """The model of the same file with the modules ``disk`` on the disk and
    every other module on the CPU."""
    placed = {name: "disk" if name in disk else "cpu" for name in NAMES}
    model = NemotronLabsSigmaModel.from_pretrained(
        path, device_map=placed, offload_folder=str(path / "offload")
    )
    assert cast(Any, model).hf_device_map == placed
    return model.eval()


def _call(
    model: NemotronLabsSigmaModel, cache: DynamicCache | None = None
) -> torch.Tensor:
    """Two clean positions and three noisy ones with an estimate."""
    generator = torch.Generator().manual_seed(3)
    states, estimate = torch.randn(2, 1, 5, model.embedding_dim, generator=generator)
    with torch.no_grad():
        logits = model(
            latents=states,
            timestep=torch.tensor([[0.0, 0.0, 0.5, 0.5, 0.5]]),
            clean_tokens=torch.arange(1, 6)[None],
            log_snr=torch.zeros(1, 5),
            self_condition=estimate,
            cache=cache,
        ).logits
    assert logits is not None
    return logits


@pytest.mark.parametrize("name", READ_BY_THE_CALL)
def test_a_call_that_reads_an_offloaded_weight_directly_is_refused(
    tmp_path: Path, name: str
) -> None:
    """Before anything is written to the cache."""
    _whole(tmp_path)
    model = _on_disk(tmp_path, ("encoder.embed_tokens", name))
    cache = DynamicCache()
    match = f"NemotronLabsSigmaModel cannot read {name}.*offloaded"
    with pytest.raises(IncompatibleComponentsError, match=match):
        _call(model, cache)
    assert cache.get_seq_length() == 0


def test_the_table_and_the_ends_are_not_given_while_offloaded(tmp_path: Path) -> None:
    whole = _whole(tmp_path)
    model = _on_disk(tmp_path, ("replaid_embedding_matrix", "gamma_bounds"))
    with pytest.raises(IncompatibleComponentsError, match="replaid_embedding_matrix"):
        model.normalized_embedding_matrix()
    with pytest.raises(IncompatibleComponentsError, match="gamma_bounds"):
        model.gamma_endpoints()
    # The call does not read the ends.
    ends_only = _on_disk(tmp_path, ("gamma_bounds",))
    assert torch.equal(_call(ends_only), _call(whole))


def test_the_called_modules_can_be_offloaded(tmp_path: Path) -> None:
    whole = _whole(tmp_path)
    model = _on_disk(tmp_path, CALLED)
    assert model.device.type == "meta"
    assert torch.equal(_call(model), _call(whole))
    # The two tensors that a bf16 file holds in float32 are read so here too.
    assert torch.equal(
        model.normalized_embedding_matrix(), whole.normalized_embedding_matrix()
    )
    assert model.gamma_endpoints() == whole.gamma_endpoints()


def test_weights_that_a_hook_loads_for_the_whole_call_are_taken(tmp_path: Path) -> None:
    """Accelerate's ``preload_module_classes`` loads every weight before the
    network's call: a placeholder outside the call is there when it is read."""
    whole = _whole(tmp_path)
    model = copy.deepcopy(whole)
    cpu_offload(
        model,
        execution_device=torch.device("cpu"),
        preload_module_classes=["NemotronLabsSigmaModel"],
    )
    assert {p.device.type for p in model.parameters()} == {"meta"}
    assert torch.equal(_call(model), _call(whole))
