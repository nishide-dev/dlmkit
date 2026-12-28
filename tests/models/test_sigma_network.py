"""The outputs of the Nemotron-Labs-Sigma network under the publisher's names,
at small sizes with seeded random weights, on the CPU.

The model is loaded from a file in the published layout, converted with
``.to(dtype)`` as the publisher's model card does, and given the calls of the
publisher's generation (``tests/models/ports/test_nemotron_sigma.py``
describes them): the writes of a prefix, the cached steps with and without an
estimate, and the calls of a block without a cache. The backbone's inputs and
outputs, the cache, the attention's layouts, the logits, the normalised table
and the noise level's ends must equal, bit for bit, the references recorded
from the publisher's own network, with one intra-op thread.

States with clean and noisy positions in one call, which the publisher never
makes, are in ``tests/models/ports/test_nemotron_sigma.py``.
"""

import importlib.metadata
import platform
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from dlmkit.methods import nemotron_sigma_method
from dlmkit.methods.method import BoundMethod
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    NemotronLabsSigmaConfig,
)
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import NemotronLabsSigmaModel
from tests.models.ports import sigma_cases as cases
from tests.models.ports import test_nemotron_sigma as port
from tests.models.ports.test_nemotron_sigma_published import write_published
from tests.support.state_fields import check_clean_tokens_rule, check_log_snr_rule

DTYPES = port.DTYPES
SETTINGS = port.SETTINGS


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    """One intra-op thread, as the references were recorded with."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _bound(directory: Path, dtype: torch.dtype = torch.float32) -> BoundMethod:
    model = NemotronLabsSigmaModel.from_pretrained(directory)
    return nemotron_sigma_method().bind(cast(Any, model).to(dtype).eval())


# --- the publisher's calls ----------------------------------------------------


def _environment() -> dict[str, Any]:
    """The items of the environment that the references record, here."""
    kernels = torch.backends.cuda
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "platform": platform.platform(terse=True),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "default_dtype": str(torch.get_default_dtype()).removeprefix("torch."),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "generator_device": cases.GENERATOR_DEVICE,
        "sdpa_backends_enabled": {
            "flash": kernels.flash_sdp_enabled(),
            "mem_efficient": kernels.mem_efficient_sdp_enabled(),
            "math": kernels.math_sdp_enabled(),
            "cudnn": kernels.cudnn_sdp_enabled(),
        },
    }


def _skip_in_another_environment(recorded: dict[str, Any]) -> None:
    """Skip the test, naming what differs, unless every recorded item is the
    same here."""
    here = _environment()
    differences = [
        f"{name}: recorded {recorded.get(name)!r}, here {here.get(name)!r}"
        for name in sorted(set(recorded) | set(here))
        if recorded.get(name) != here.get(name)
    ]
    if differences:
        pytest.skip(
            "not run: the environment differs from the recorded one ("
            + "; ".join(differences)
            + ")"
        )


@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_another_environment_skips_and_names_what_differs(setting: str) -> None:
    recorded = port._reference(SETTINGS[setting])["environment"]
    # Every recorded item is looked at.
    assert set(recorded) == set(_environment())
    _skip_in_another_environment(_environment())
    for name in recorded:
        other = {**_environment(), name: "another"}
        with pytest.raises(pytest.skip.Exception, match=f"{name}: recorded 'another'"):
            _skip_in_another_environment(other)


# Bit for bit, the references hold for the environment they were recorded in,
# not for every torch release that the package declares.
@pytest.mark.recorded_environment
@pytest.mark.parametrize("name", sorted(DTYPES))
@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_the_calls_give_the_publishers_values_and_layouts(
    tmp_path: Path, setting: str, name: str
) -> None:
    dtype, sizes = DTYPES[name], SETTINGS[setting]
    reference = port._reference(sizes)
    _skip_in_another_environment(reference["environment"])
    write_published(tmp_path, dtype, sizes)
    recorded = reference["runs"][name]
    actual = port._routine(_bound(tmp_path, dtype), sizes)
    assert list(actual["calls"]) == list(recorded["calls"])
    for call, entry in recorded["calls"].items():
        assert actual["calls"][call] == entry, call
    for part in ("normalized_embedding_matrix", "gamma_endpoints"):
        assert actual[part] == recorded[part], part


# --- the rules of the fields -----------------------------------------------------


def test_the_network_follows_the_rules_of_its_two_fields(tmp_path: Path) -> None:
    write_published(tmp_path)
    model = _bound(tmp_path)
    check_log_snr_rule(model, port._fields_state(), prefix=port.PREFIX, seed=11)
    check_clean_tokens_rule(
        model,
        port._fields_state(noisy_first=True),
        prefix=port.PREFIX,
        vocab_size=cases.BASE.vocab,
        seed=12,
    )


# --- the refusals ---------------------------------------------------------------


def test_the_errors_of_the_call_name_the_class() -> None:
    model = NemotronLabsSigmaModel(
        NemotronLabsSigmaConfig.from_dict(cases.published_config(cases.BASE))
    )
    x = torch.zeros(1, 4, cases.EMBED_DIM)
    name = "NemotronLabsSigmaModel"
    with pytest.raises(ValueError, match=f"{name} needs timestep"):
        model(latents=x)
    with pytest.raises(ValueError, match=f"{name} needs log_snr"):
        model(latents=x, timestep=torch.ones(1))
    with pytest.raises(ValueError, match=f"{name} needs clean_tokens"):
        model(latents=x, timestep=torch.zeros(1))
    with pytest.raises(ValueError, match=f"{name} reads continuous states"):
        model(input_ids=torch.zeros(1, 4, dtype=torch.long), timestep=torch.ones(1))
    # The original context of the rotary embedding, not the configuration's
    # max_position_embeddings.
    with pytest.raises(ValueError, match=rf"{name} encodes positions 0 \.\. 16383"):
        model(
            latents=x,
            timestep=torch.zeros(1),
            clean_tokens=torch.zeros(1, 4, dtype=torch.long),
            position_ids=torch.arange(16381, 16385)[None],
        )
