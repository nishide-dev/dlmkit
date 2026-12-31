"""The registered comparison of ``UDLM`` and ``DUO`` with the publishers'
networks (experiments/publisher_agreement/network/dlmkit_networks.py): that its
verdict can fail, and that the committed judgement and the page that quotes it
follow from the measured values.

The publishers' outputs are not in the repository. Here a small network's own
outputs take their place, so these tests say nothing about the publishers.
CPU only; nothing published is read."""

import importlib
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from experiment_records import ROOT
from safetensors.torch import save_file
from torch import Tensor

from dlmkit.methods import duo_method, udlm_method
from dlmkit.models import DUO, UDLM, DUOConfig, UDLMConfig

NETWORK = ROOT / "experiments" / "publisher_agreement" / "network"
REGISTRATION = json.loads((NETWORK / "registration.json").read_text(encoding="utf-8"))
VOCAB = 64
SIZES: dict[str, Any] = {
    "vocab_size": VOCAB,
    "hidden_dim": 32,
    "n_blocks": 2,
    "n_heads": 4,
    "cond_dim": 16,
    "model_length": 128,
}
CASE = "text-0.25-0.75"
SETTINGS: dict[str, Any] = {
    "vocab_size": VOCAB,
    "control_case": CASE,
    "cases": {
        CASE: {"tokens": "text", "start": 3, "length": 8, "t": [0.25, 0.75]},
        "random": {"tokens": "random", "length": 6, "t": [0.001, 1.0]},
    },
}


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType]:
    monkeypatch.syspath_prepend(str(NETWORK))
    return (
        importlib.import_module("dlmkit_networks"),
        importlib.import_module("registered_inputs"),
    )


def _network(name: str) -> Any:
    torch.manual_seed(0)
    network: Any = (
        UDLM(UDLMConfig(**SIZES)) if name == "udlm" else DUO(DUOConfig(**SIZES))
    )
    # At initialization the modulation and the last layer are zero, and the
    # logits then depend neither on the tokens nor on the time.
    with torch.no_grad():
        for name_, value in network.named_parameters():
            if "adaLN" in name_ or "output_layer" in name_:
                value.normal_(std=0.5)
    return network.eval()


def _compare(
    scripts: tuple[ModuleType, ModuleType], name: str, change: Any = None
) -> dict[str, Any]:
    compare, make = scripts
    method = (udlm_method if name == "udlm" else duo_method)(vocab_size=VOCAB)
    network = _network(name)
    inputs = make.make(SETTINGS, list(range(30)), 0)
    with torch.inference_mode():
        outputs: dict[str, Tensor] = {
            f"{case}.logits": network(
                input_ids=inputs[f"{case}.ids"], timestep=inputs[f"{case}.sigma"]
            ).logits.clone()
            for case in SETTINGS["cases"]
        }
        if change is not None:
            change(inputs, outputs)
        record = compare.compare(
            network, method, SETTINGS, inputs, outputs, REGISTRATION["rule"]
        )
    return compare.judged(record, list(SETTINGS["cases"]))


@pytest.mark.parametrize("name", ["udlm", "duo"])
def test_a_network_passes_against_its_own_outputs(scripts, name: str) -> None:
    result = _compare(scripts, name)
    assert (result["verdict"], result["problems"]) == ("pass", [])
    assert result["judged"] == 4
    assert result["control"]["outcome"] == "fail"
    assert result["control_times"]["outcome"] != "pass"
    assert result["largest_logit"]["random"] == {"tokens": 12, "differ": 0}


def test_a_changed_logit_is_not_a_pass(scripts) -> None:
    def slightly(_inputs, outputs) -> None:
        value = outputs["random.logits"]
        value[1, 2, 3] += 0.01 * value.square().mean().sqrt() + 0.01 * value.abs().max()

    result = _compare(scripts, "duo", slightly)
    assert result["verdict"] == "inconclusive"
    assert "random/logits: inconclusive" in result["not_passed"]

    def much(_inputs, outputs) -> None:
        outputs["random.logits"][1, 2, 3] += outputs["random.logits"].abs().max()

    result = _compare(scripts, "duo", much)
    assert result["verdict"] == "fail"
    assert "random/logits: fail" in result["not_passed"]


def test_another_time_input_is_invalid_and_nan_an_error(scripts) -> None:
    def later(inputs, _outputs) -> None:
        inputs["random.sigma"][0] += 1e-5

    result = _compare(scripts, "udlm", later)
    assert result["verdict"] == "invalid"
    assert result["problems"] == ["other inputs than recorded: ['random']"]

    def nan(_inputs, outputs) -> None:
        outputs["random.logits"][0, 0, 0] = torch.nan

    with pytest.raises(ValueError, match="not finite"):
        _compare(scripts, "udlm", nan)


def test_a_file_that_is_not_registered_is_refused(scripts, tmp_path: Path) -> None:
    save_file({"a": torch.zeros(1)}, tmp_path / "duo.inputs.safetensors")
    with pytest.raises(ValueError, match="not the registered file"):
        scripts[0].run("duo", REGISTRATION, tmp_path, tmp_path)


def test_the_inputs_are_noised_at_their_times(scripts) -> None:
    settings = SETTINGS | {
        "vocab_size": 50_000,
        "cases": {
            "a": {"tokens": "text", "start": 0, "length": 5000, "t": [0.25, 1.0]}
        },
    }
    text = list(range(10_000))
    inputs = scripts[1].make(settings, text, 0)
    kept = (inputs["a.ids"] == torch.tensor(text).reshape(2, 5000)).double().mean(1)
    alpha = 1 - (1 - 1e-3) * inputs["a.t"].double()
    # Five standard errors, and the chance of drawing the same id.
    assert ((kept - alpha).abs() <= 5 * (alpha / 5000).sqrt() + 1e-4).all()
    assert torch.equal(inputs["a.sigma"], (-alpha.log()).float())


def _up(value: float) -> str:
    """Two significant digits, rounded up, as the page writes a bound."""
    exponent = math.floor(math.log10(value))
    digits = math.ceil(value / 10**exponent * 10) / 10
    superscript = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{digits:.1f} \u00d7 10{superscript}"


def test_the_judgement_follows_from_its_items_and_the_page_quotes_it(scripts) -> None:
    judgement = json.loads((NETWORK / "results" / "judgement.json").read_text())
    assert list(judgement["targets"]) == list(REGISTRATION["targets"])
    figures = []
    for target, entry in judgement["targets"].items():
        cases = list(REGISTRATION["targets"][target]["cases"])
        assert len(entry["items"]) == 2 * len(cases)
        again = scripts[0].judged({**entry, "other_inputs": []}, cases)
        assert again == entry
        assert entry["verdict"] == "pass"
        assert all(count["differ"] == 0 for count in entry["largest_logit"].values())
        largest = max(
            item["max_abs_difference"]
            for item in entry["items"]
            if item["boundary"] == "logits"
        )
        figures.append((_up(largest), target))
    page = (ROOT / "docs" / "models" / "udlm-and-duo.md").read_text(encoding="utf-8")
    start = "- **Networks, with the current classes.**"
    (text,) = (line for line in page.splitlines() if line.startswith(start))
    assert f"commit `{judgement['commit'][:7]}`" in text
    for figure, target in figures:
        assert f"{figure} (`{target}`)" in text
