"""The outputs of the FLUNG 8B network under the publisher's names, at small
sizes with seeded random weights, on the CPU.

The model is loaded from a file in the published layout and called directly,
as the publisher's generation routine calls its network: each call continues
one cache, with no mask. The logits, the keys and values each call computes
and the memory layouts at the attention must equal, bit for bit, the
references recorded from the publisher's own network
(``tests/models/ports/test_flung.py`` describes them and how they were
recorded), with float32 weights without autocast and bf16 weights under the
bf16 autocast, one intra-op thread.

Further calls (a structured mask, a padding mask, a single time, no optional
input), which the references do not have, are compared with other calls of the
network that must give the same values.
"""

import itertools
import platform
from collections.abc import Iterator
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache

from dlmkit.models.flung._plain_configuration import FlungConfig
from dlmkit.models.flung._plain_modeling import FlungModel
from tests.models.ports import flung_cases as cases
from tests.models.ports.test_flung import (
    DTYPES,
    SETTINGS,
    _attention_layouts,
    _autocast,
    _chunk_structure,
    _described,
    _reference,
    _written,
)
from tests.models.ports.test_flung_published import published_config, write_published


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    """One intra-op thread, as the references were recorded with."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class _RecordedNames(nn.Module):
    """A view of a plain model that gives its output projections under the
    names ``_attention_layouts`` asks for."""

    def __init__(self, model: FlungModel) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.ModuleDict({"attention_out": block.get_submodule("attn.proj")})
            for block in model.blocks
        )


def _call(network: nn.Module, call: cases.Call, **options: Any) -> Tensor:
    with torch.no_grad():
        return network(
            latents=call.x,
            timestep=call.t,
            target_time=call.target_time,
            self_condition=call.self_condition,
            position_ids=call.positions,
            **options,
        ).logits


def _routine(
    network: FlungModel, dtype: torch.dtype, setting: cases.Setting
) -> dict[str, dict[str, Any]]:
    """The routine's calls with one cache, each as the references record it."""
    cache = DynamicCache()
    named = _RecordedNames(network)
    results: dict[str, dict[str, Any]] = {}
    with _autocast(dtype), _attention_layouts(named, setting.layers) as attention:
        for call in cases.calls(dtype, setting):
            start = cache.get_seq_length()
            attention.clear()
            logits = _call(network, call, cache=cache)
            results[call.name] = {
                "logits": {
                    **_described(logits),
                    "argmax": logits.argmax(-1)[0].tolist(),
                },
                "cache": [
                    {"keys": _described(keys), "values": _described(values)}
                    for keys, values in _written(cache, start)
                ],
                "attention": list(attention),
            }
            if not call.keep:
                cache.crop(start - cache.get_seq_length())
                assert cache.get_seq_length() == start
    return results


def _logits(recorded: dict[str, Any]) -> dict[str, Any]:
    """The recorded logits: their hash and argmax, without the few sampled
    values the reference also lists for a reader."""
    return {
        key: recorded["logits"][key] for key in ("shape", "dtype", "sha256", "argmax")
    }


def _rows(
    network: FlungModel, dtype: torch.dtype, setting: cases.Setting
) -> dict[str, Any]:
    """The whole-state call with one time per row, as the references record
    it."""
    named = _RecordedNames(network)
    with _autocast(dtype), _attention_layouts(named, setting.layers) as attention:
        logits = _call(network, cases.row_time_call(dtype, setting))
    return {
        "logits": {**_described(logits), "argmax": logits.argmax(-1).tolist()},
        "attention": list(attention),
    }


def _environment() -> dict[str, Any]:
    """The items of the environment that the references record, here."""
    return {
        "python": platform.python_version(),
        **{n: metadata.version(n) for n in ("torch", "transformers", "safetensors")},
        "threads": torch.get_num_threads(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "default_dtype": str(torch.get_default_dtype()).removeprefix("torch."),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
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
    recorded = _reference(SETTINGS[setting])["environment"]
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
    _skip_in_another_environment(_reference(sizes)["environment"])
    write_published(tmp_path, dtype, sizes)
    plain = FlungModel.from_pretrained(tmp_path).eval()
    recorded = _reference(sizes)["runs"][name]
    actual = _routine(plain, dtype, sizes)
    assert list(actual) == list(recorded["calls"])
    for call, result in actual.items():
        assert result["logits"] == _logits(recorded["calls"][call]), call
        for part in ("cache", "attention"):
            assert result[part] == recorded["calls"][call][part], (call, part)
    (expected,) = recorded["whole_state"].values()
    rows = _rows(plain, dtype, sizes)
    assert rows["logits"] == _logits(expected)
    assert rows["attention"] == expected["attention"]


@pytest.mark.parametrize("name", ["float64", *sorted(DTYPES)])
def test_the_other_forms_of_the_call_agree_with_equivalent_calls(
    tmp_path: Path, name: str
) -> None:
    dtype = getattr(torch, name)
    write_published(tmp_path)
    network = FlungModel.from_pretrained(tmp_path).to(dtype).eval()
    x = cases.row_time_call().x.to(dtype)
    batch, length = x.shape[:2]
    padding = torch.ones(batch, length, dtype=torch.bool)
    padding[1, -5:] = False
    time = torch.zeros(batch, length)
    time[:, 10:] = 0.4
    calls: dict[str, dict[str, Any]] = {
        "clean": {"timestep": torch.zeros(batch)},
        "one_time": {"timestep": torch.tensor(0.5), "target_time": torch.tensor(0.2)},
        "padding": {
            "timestep": torch.full((batch,), 0.5),
            "target_time": torch.full((batch,), 0.25),
            "attention_mask": padding,
        },
        "structure": {
            "timestep": time,
            "target_time": time / 2,
            "self_condition": x.flip(1),
            "attention_mask": _chunk_structure([10, length - 10]).expand(
                batch, 1, length, length
            ),
        },
    }
    with torch.no_grad():
        outputs = {
            form: network(latents=x, **options).logits
            for form, options in calls.items()
        }
        # A single time is one per row, at every row.
        assert torch.equal(
            outputs["one_time"],
            network(
                latents=x,
                timestep=torch.full((batch,), 0.5),
                target_time=torch.full((batch,), 0.2),
            ).logits,
        )
        # The rounding of a call depends on its shape: bfloat16's unit is
        # 2**-8, and a few such units accumulate over the layers.
        close = partial(torch.testing.assert_close, rtol=None, atol=None)
        if dtype == torch.bfloat16:
            close = partial(torch.testing.assert_close, rtol=0.0, atol=0.05)
        # Without a time, the call is that of the time 0 at every position.
        zeros = torch.zeros(batch, length)
        close(outputs["clean"], network(latents=x, timestep=zeros).logits)
        # The valid positions are those of the row alone, without its padding.
        alone = network(
            latents=x[1:2, :-5],
            timestep=torch.tensor([0.5]),
            target_time=torch.tensor([0.25]),
        ).logits
        close(outputs["padding"][1:2, :-5], alone)
        # The first chunk attends to itself only.
        first = network(
            latents=x[:, :10],
            timestep=time[:, :10],
            self_condition=x.flip(1)[:, :10],
        ).logits
        close(outputs["structure"][:, :10], first)
    assert {logits.dtype for logits in outputs.values()} == {dtype}
    # The forms are different computations.
    for one, two in itertools.combinations(outputs.values(), 2):
        assert not torch.equal(one, two)


def test_the_errors_of_the_call_name_the_class() -> None:
    model = FlungModel(FlungConfig.from_dict(published_config()))
    x = torch.zeros(1, 4, cases.HIDDEN)
    with pytest.raises(ValueError, match="FlungModel needs timestep"):
        model(latents=x)
    with pytest.raises(ValueError, match="FlungModel needs a target_time"):
        model(latents=x, timestep=torch.ones(1))
    with pytest.raises(ValueError, match="FlungModel reads continuous states"):
        model(input_ids=torch.zeros(1, 4, dtype=torch.long), timestep=torch.ones(1))


def test_the_output_does_not_read_the_embedding_table(tmp_path: Path) -> None:
    write_published(tmp_path)
    model = FlungModel.from_pretrained(tmp_path).eval()
    call = cases.row_time_call()
    before = _call(model, call)
    with torch.no_grad():
        model.embed_table.weight.fill_(torch.nan)
    assert torch.equal(_call(model, call), before)
