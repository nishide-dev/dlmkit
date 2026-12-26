"""The publisher-named models with a method outside them against the baseline
records whose initial weights need no composed model.

``tests/plain/baseline/weighted.py`` builds each case's model, runs the case
and records it; the manifest ``weighted.json`` names the pinned commit, the
record part with the SHA-256 of its files, the cases, and the order in which
each family's weights are drawn. A case is compared by bit patterns, and only
in the environment of the record (``record.environment``); elsewhere it is
skipped, which counts as not run. With ``DLMKIT_BASELINE_STRICT=1`` the root
``conftest.py`` requires every test of this file that the manifest implies,
beside those of ``tests/plain/test_baseline.py``.

While the records of the composed model (``baseline.json``) exist, the two
sets are also compared with each other. Together with the comparison of the
composed model with its own records, this ties three things: the
publisher-named model, the composed model, and what the composed model gave
at the earlier commit.
"""

import json
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from safetensors.torch import load_file
from torch import Tensor

from dlmkit.models import DiffusionLanguageModel
from tests.plain.baseline import manifest, record, weighted
from tests.support.bits import bit_differences, same_values

MANIFEST = manifest.load(record.HERE, weighted.MANIFEST)
CASES = manifest.required_cases(MANIFEST)


@cache
def _part(name: str) -> tuple[dict[str, Any], dict[str, Tensor]]:
    path = record.HERE / f"{name}.json"
    return json.loads(path.read_text()), load_file(path.with_suffix(".safetensors"))


def _recorded(source: dict[str, Any], case: str) -> tuple[record.Outputs, dict]:
    """The recorded outputs of the case, and the environment of its record."""
    (name,) = [part["name"] for part in source["parts"] if case in part["cases"]]
    content, tensors = _part(name)
    entry = content["cases"][case]
    outputs = record.Outputs(
        {key: tensors[f"{case}/{key}"] for key in entry["tensors"]}, entry["values"]
    )
    return outputs, content["provenance"]["environment"]


def test_the_weighted_records_match_their_manifest() -> None:
    assert manifest.part_problems(record.HERE, MANIFEST) == []
    assert manifest.retirement_problems(MANIFEST) == []


def test_every_case_has_a_weighted_record() -> None:
    assert sorted(CASES) == sorted(record.CASES)


@pytest.mark.recorded_environment
@pytest.mark.parametrize("case", CASES)
def test_the_outputs_match_the_weighted_baseline(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected, environment = _recorded(MANIFEST, case)
    with record.one_thread():
        here = record.environment()
    differences = [
        f"{name}: recorded {environment.get(name)!r}, here {here.get(name)!r}"
        for name in sorted(set(environment) | set(here))
        if environment.get(name) != here.get(name)
    ]
    if differences:
        pytest.skip(
            "not run: the environment differs from the recorded one ("
            + "; ".join(differences)
            + ")"
        )

    def refused(*_: Any, **__: Any) -> None:
        raise AssertionError("the case built a composed model")

    monkeypatch.setattr(DiffusionLanguageModel, "__init__", refused)
    outputs = weighted.run(case, tmp_path)
    assert sorted(outputs.tensors) == sorted(expected.tensors)
    unequal = {
        key: found
        for key, value in outputs.tensors.items()
        if (found := bit_differences(value, expected.tensors[key])) is not None
    }
    assert not unequal, f"tensors that differ from the record: {unequal}"
    assert same_values(outputs.values, expected.values)


# --- the two record sets ---------------------------------------------------------


def _split(outputs: record.Outputs) -> tuple[dict[str, Tensor], Counter]:
    """The tensors that are not named after a parameter, by name; and the
    others (gradients, weights, averages), as counts of what comes before the
    parameter's name, the dtype, the shape and the bytes."""
    named, others = {}, Counter()
    for key, value in outputs.tensors.items():
        head, found, _ = key.partition("/grad/")
        if not found:
            head, _, _ = key.partition("/")
        if found or head in ("weights", "ema"):
            data = value.contiguous().numpy().tobytes()
            others[head, str(value.dtype), tuple(value.shape), data] += 1
        else:
            named[key] = value
    return named, others


def _without_parameter_names(value: Any) -> Any:
    """The value with each list of parameter names (those without a gradient,
    those of an optimizer's group) replaced by its length."""
    if isinstance(value, dict):
        return {
            key: len(item)
            if key == "params" or key.endswith("without_gradient")
            else _without_parameter_names(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_without_parameter_names(item) for item in value]
    return value


@pytest.mark.parametrize("case", CASES)
def test_the_two_record_sets_hold_the_same_outputs(case: str) -> None:
    """The sets name parameters differently, so what is named after one is
    compared without its name; everything else is compared by name. An
    evaluation is compared by its results (``weighted.computed``)."""
    ours, _ = _recorded(MANIFEST, case)
    theirs, _ = _recorded(manifest.load(record.HERE), case)
    (named, others), (their_named, their_others) = _split(ours), _split(theirs)
    assert same_values(named, their_named)
    assert others == their_others
    assert same_values(
        _without_parameter_names(ours.values),
        _without_parameter_names(weighted.computed(theirs.values)),
    )
