"""The outputs of the Nemotron-Labs-Sigma network under the publisher's names,
at small sizes with seeded random weights, on the CPU.

The model is loaded from a file in the published layout, converted with
``.to(dtype)`` as the publisher's model card does, and given the calls of the
publisher's generation (``tests/models/ports/test_nemotron_sigma.py``
describes them): the writes of a prefix, the cached steps with and without an
estimate, and the calls of a block without a cache. The backbone's inputs and
outputs, the cache, the attention's layouts, the logits, the normalised table
and the noise level's ends must equal, bit for bit,

- those of the composed port, loaded from the same file, in the same process,
  and
- the references recorded from the publisher's own network, with one intra-op
  thread.

States with clean and noisy positions in one call, which the publisher never
makes, are compared with the composed port only.
"""

import importlib.metadata
import platform
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from transformers import DynamicCache

from dlmkit.models import DiffusionLanguageModel
from dlmkit.models.nemotron_sigma._plain_configuration import NemotronLabsSigmaConfig
from dlmkit.models.nemotron_sigma._plain_modeling import NemotronLabsSigmaModel
from dlmkit.types import DiffusionState
from tests.models.ports import sigma_cases as cases
from tests.models.ports import test_nemotron_sigma as port
from tests.models.ports.composed_ports import sigma_view
from tests.models.ports.test_nemotron_sigma_published import write_published
from tests.support.bits import assert_same_bits
from tests.support.plain_sigma import bound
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


def _plain(
    directory: Path, dtype: torch.dtype = torch.float32
) -> NemotronLabsSigmaModel:
    model = NemotronLabsSigmaModel.from_pretrained(directory)
    return cast(NemotronLabsSigmaModel, cast(Any, model).to(dtype).eval())


# --- the publisher's calls ----------------------------------------------------


@pytest.mark.parametrize("name", sorted(DTYPES))
@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_the_calls_give_the_composed_models_values_and_layouts(
    tmp_path: Path, setting: str, name: str
) -> None:
    dtype, sizes = DTYPES[name], SETTINGS[setting]
    write_published(tmp_path, dtype, sizes)
    composed = DiffusionLanguageModel.from_pretrained(tmp_path).to(dtype)
    assert port._routine(bound(_plain(tmp_path, dtype)), sizes) == (
        port._routine(sigma_view(composed), sizes)
    )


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
    actual = port._routine(bound(_plain(tmp_path, dtype)), sizes)
    assert list(actual["calls"]) == list(recorded["calls"])
    for call, entry in recorded["calls"].items():
        assert actual["calls"][call] == entry, call
    for part in ("normalized_embedding_matrix", "gamma_endpoints"):
        assert actual[part] == recorded[part], part


# --- clean and noisy positions in one call --------------------------------------


def _prefix(state: DiffusionState) -> DiffusionState:
    assert state.attention_structure is not None
    assert state.position_ids is not None and state.self_condition is not None
    assert state.clean_tokens is not None and state.log_snr is not None
    end = port.PREFIX
    return DiffusionState(
        x=state.x[:, :end],
        t=state.t[:, :end],
        attention_structure=state.attention_structure[:, :, :end, :end],
        position_ids=state.position_ids[:, :end],
        self_condition=state.self_condition[:, :end],
        clean_tokens=state.clean_tokens[:, :end],
        log_snr=state.log_snr[:, :end],
    )


@pytest.mark.parametrize("name", sorted(DTYPES))
@pytest.mark.parametrize("noisy_prefix", [False, True])
def test_mixed_states_give_the_composed_models_bits(
    tmp_path: Path, name: str, noisy_prefix: bool
) -> None:
    """Two rows: without a cache, the write of the prefix and the read of it."""
    dtype = DTYPES[name]
    write_published(tmp_path, dtype)
    composed = DiffusionLanguageModel.from_pretrained(tmp_path).to(dtype)
    state = port._noisy_prefix_state() if noisy_prefix else port._fields_state()
    runs = []
    for side in (bound(_plain(tmp_path, dtype)), sigma_view(composed)):
        cache = DynamicCache()
        whole = port._logits(side, state)
        written = port._logits(
            side, _prefix(state), cache=cache, commit_until=port.PREFIX
        )
        read = port._logits(side, state, cache=cache)
        assert read.shape[1] == port.BLOCK
        held = [(layer.keys, layer.values) for layer in cast(Any, cache.layers)]
        runs.append([whole, written, read, *(part for pair in held for part in pair)])
    for index, (actual, expected) in enumerate(zip(*runs, strict=True)):
        assert_same_bits(actual, expected, str(index))


def test_the_network_follows_the_rules_of_its_two_fields(tmp_path: Path) -> None:
    write_published(tmp_path)
    model = bound(_plain(tmp_path))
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
