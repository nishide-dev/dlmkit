"""The published weights, read by ``load_published``, reproduce the earlier
implementation's outputs (tests/golden/published).

Marked ``golden_published``: these tests need the recorded outputs
(``DLMKIT_GOLDEN_PUBLISHED``) and the published weights themselves, which are
not distributed; ``DLMKIT_PUBLISHED_WEIGHTS`` names the directory that holds
them in the layout the goldens' generator reads (``pretrained/`` in the
Hugging Face cache layout, and the ELF files beside it). Without either, the
tests are skipped; with both set, a missing file fails.
"""

import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch

from dlmkit.models import DiffusionLMModel, ELFRepresentation, load_published
from dlmkit.types import DiffusionState, ELFState
from tests.golden import golden

pytestmark = pytest.mark.golden_published

WEIGHTS_VARIABLE = "DLMKIT_PUBLISHED_WEIGHTS"


def _snapshot(repository: str, revision: str) -> str:
    owner, name = repository.split("/")
    return f"pretrained/models--{owner}--{name}/snapshots/{revision}"


# Where the goldens' generator read each model's files, relative to the
# weights directory.
WEIGHTS = {
    "mdlm-owt": _snapshot(
        "kuleshov-group/mdlm-owt", "d0958fa851335ece6c15260ce0025f030673c0fb"
    ),
    "sedd-small": _snapshot(
        "louaaron/sedd-small", "bf0d9f70a1617e52b452d181f6734cd7ecffc20b"
    ),
    "sedd-noeos-owt": _snapshot(
        "kuleshov-group/sedd-noeos-owt", "96e01180f8b5eb37515bc052911f0c05dd7e54f4"
    ),
    "elf-b": "elf_weights_check/ELF-B-owt-torch-146f841/checkpoint_95085",
}
ELF_ENCODER = "elf_data_encoder_check/t5-small-df1b051"


def _weights(name: str) -> Path:
    directory = os.environ.get(WEIGHTS_VARIABLE, "")
    if not directory:
        pytest.skip(f"{WEIGHTS_VARIABLE} is not set (the published weights)")
    path = Path(directory).expanduser() / WEIGHTS[name]
    if not path.exists():
        # Configured but incomplete: a failure, not a run without comparisons.
        pytest.fail(f"{WEIGHTS[name]} is not in {WEIGHTS_VARIABLE} ({directory})")
    return path


def _load(name: str) -> DiffusionLMModel:
    path = _weights(name)
    if name != "elf-b":
        return load_published(name, path)
    encoder = path.parents[2] / ELF_ENCODER
    return load_published(name, path, encoder=encoder, local_files_only=True)


@pytest.mark.parametrize("name", list(WEIGHTS))
def test_published_weights_match(published_golden, name: str) -> None:
    recorded = published_golden(name)
    model = _load(name)
    assert not model.training
    seen: dict[str, Any] = {}

    def keep(key: str) -> Any:
        def hook(module: Any, args: tuple, kwargs: dict, output: Any) -> None:
            seen[key] = (args, kwargs, output)

        return hook

    handles = [
        model.network.get_submodule("backbone").register_forward_hook(
            keep("backbone"), with_kwargs=True
        ),
        model.network.register_forward_hook(keep("network"), with_kwargs=True),
    ]
    tensors = recorded.tensors
    for key in ("t0", "t1"):
        prefix = f"predict/{key}"
        fields = {
            field.removeprefix(f"{prefix}/state/"): value
            for field, value in tensors.items()
            if field.startswith(f"{prefix}/state/")
        }
        state_type = ELFState if name == "elf-b" else DiffusionState
        state = state_type(**fields)
        with torch.no_grad():
            prediction = model.predict(state)
        args, _, output = seen["backbone"]
        for i, value in enumerate(args):
            expected = tensors.get(f"{prefix}/backbone/input/{i}")
            if expected is None:
                assert value is None
            else:
                golden.assert_matches(
                    value, expected, what=f"{name} backbone input {i}"
                )
        golden.assert_matches(output, tensors[f"{prefix}/backbone/output"], what=name)
        _, kwargs, output = seen["network"]
        time = tensors.get(f"{prefix}/denoiser/input/total_noise")
        if time is None:
            time = tensors[f"{prefix}/denoiser/input/t"]
        golden.assert_matches(kwargs["timesteps"], time, what=f"{name} time input")
        golden.assert_matches(
            output.logits, tensors[f"{prefix}/denoiser/output"], what=f"{name} output"
        )
        for field in ("log_probs", "x0", "log_score"):
            expected = tensors.get(f"{prefix}/prediction/{field}")
            value = getattr(prediction, field)
            if expected is None:
                assert value is None
            else:
                golden.assert_matches(value, expected, what=f"{name} {field}")
        if name == "elf-b":
            representation = model.representation
            assert isinstance(representation, ELFRepresentation)
            assert prediction.x0 is not None
            with torch.no_grad():
                logits = representation.unembed_logits(prediction.x0)
            golden.assert_matches(
                logits, tensors[f"{prefix}/unembed_logits"], what="unembed_logits"
            )
    for handle in handles:
        handle.remove()
    if name == "elf-b":
        representation = model.representation
        assert isinstance(representation, ELFRepresentation)
        with torch.no_grad():
            encoded = representation.encode(
                tensors["representation/input_ids"],
                tensors["representation/attention_mask"],
            )
        golden.assert_matches(
            encoded, tensors["representation/encode_masked"], what="encode_masked"
        )


def test_a_converted_model_is_saved_under_dlmkit_names(tmp_path: Path) -> None:
    model = _load("sedd-noeos-owt")
    directory = tmp_path / "model"
    try:
        model.save_pretrained(directory)
        reloaded = DiffusionLMModel.from_pretrained(directory)
    finally:
        # About 680 MB.
        shutil.rmtree(directory, ignore_errors=True)
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
