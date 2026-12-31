"""The comparison with recorded publishers' outputs
(experiments/recorded_publisher_outputs/).

Its rule on literal values, and its script on tiny random files in the
published layouts, with the network's own outputs in the place of the recorded
ones: they pass, a changed value or another input does not, and a file with
another SHA-256 is refused. The committed judgement is of the registered
configuration, and the figures of the pages are its own. With the records
(marker ``experiment_records``) it is the one that the script gives for them.
CPU only; nothing published is read."""

import hashlib
import importlib.util
import json
import struct
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from experiment_records import manifest, records
from safetensors.torch import save
from torch import Tensor

from dlmkit.methods.presets import elf_method, sedd_method
from dlmkit.models import BD3LM, convert_checkpoint
from tests.support import elf_checkpoint
from tests.support.ddit_layouts import files, sedd

EXPERIMENT = (
    Path(__file__).resolve().parents[1] / "experiments" / "recorded_publisher_outputs"
)
CONFIG = json.loads((EXPERIMENT / "config.json").read_text())
RULE = CONFIG["rule"]
# The same computation made twice need not give the same bits on every CPU.
ROUNDING = 1e-5


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "recorded_publisher_outputs_run", EXPERIMENT / "run.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- the rule -------------------------------------------------------------------


def test_the_constants_are_the_stated_ones() -> None:
    assert RULE == {
        "alpha": 2**-10,
        "rho": 2**-10,
        "alpha_fail": 2**-4,
        "rho_fail": 2**-4,
        "scale_floor": 2**-10,
        "tau_sigma": 2**-20,
        "sigma_floor": 2**-30,
        "tau_fail": 2**-4,
    }


@pytest.mark.parametrize(
    ("value", "outcome"),
    [
        (1 + 2**-9, "pass"),  # the limit itself: 2^-10 s + 2^-10 |r|, s = 1
        (1 + 2**-9 + 2**-20, "inconclusive"),
        (1 + 2**-3, "inconclusive"),
        (1 + 2**-3 + 2**-20, "fail"),
    ],
)
def test_an_element_is_judged_at_the_limits(
    run: ModuleType, value: float, outcome: str
) -> None:
    reference = torch.ones(1000)
    actual = reference.clone()
    actual[7] = value
    result = run.rule.compare(reference, actual, RULE)
    assert (result["scale"], result["outcome"]) == (1.0, outcome)
    assert result["passed"] == 1000 - (outcome != "pass")
    assert result["failed"] == (outcome == "fail")
    assert result["largest"] == value - 1


def test_the_scale_has_a_floor_and_is_the_references(run: ModuleType) -> None:
    assert run.rule.scale(torch.zeros(3), RULE["scale_floor"]) == 2**-10
    values = torch.arange(200_000, dtype=torch.float32)
    expected = float(values.double().square().mean().sqrt())
    assert run.rule.scale(values, 0.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "actual",
    [
        torch.ones(2),
        torch.ones(3, dtype=torch.float64),
        torch.tensor([1.0, torch.nan, 1.0]),
    ],
)
def test_what_cannot_be_judged_is_refused(run: ModuleType, actual: Tensor) -> None:
    with pytest.raises(ValueError):
        run.rule.compare(torch.ones(3), actual, RULE)


def test_the_outcomes_are_combined(run: ModuleType) -> None:
    combined = run.rule.combined
    assert combined(["pass", "pass"]) == "pass"
    assert combined(["pass", "inconclusive"]) == "inconclusive"
    assert combined(["inconclusive", "fail"]) == "fail"
    with pytest.raises(ValueError):
        combined([])
    limits = (RULE["tau_sigma"], RULE["tau_fail"])
    errors = (2**-20, 2**-19, 2**-4, 0.07)
    assert [run.rule.limited(e, *limits) for e in errors] == [
        "pass",
        "inconclusive",
        "inconclusive",
        "fail",
    ]


# --- the script on small files ----------------------------------------------------


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _entry(root: Path, directory: str) -> dict[str, Any]:
    path = root / directory
    digests = {f.name: _digest(f) for f in path.iterdir() if f.is_file()}
    return {"directory": directory, "files": digests}


def _sedd(run: ModuleType, root: Path, target: str) -> dict[str, Any]:
    """A checkpoint, and a recorded output of two cases made with it."""
    weights = root / "weights" / target
    mask_id = files.VOCAB - 1
    if target == "sedd-small":
        sedd.write_small(weights)
        network: Any = convert_checkpoint("sedd-small", weights)
    else:
        sedd.write_noeos(weights)
        network = BD3LM.from_pretrained(weights)
    bound = sedd_method(mask_token_id=mask_id, time_range=None).bind(network).eval()
    boundaries = ["E", "C", *(f"B{i + 1}" for i in range(files.BLOCKS)), "F", "R"]
    if target == "sedd-small":
        boundaries.append("S")
    pairs, output = [], b""
    for name, t, masked in (("half", 0.5, [[0, 2], [1]]), ("clean", 0.1, [[], []])):
        positions = [[0, 1, 2], [0, 1, 3]]
        pair: dict[str, Any] = {
            "name": name,
            "rows": [[1, 2, 3, 4], [5, 6, 7, 8]],
            "t": t,
            "masked": masked,
            "positions": {"lists": positions},
        }
        seen, sigma = run.sedd_outputs(
            bound, run.noisy(pair, mask_id), t, torch.tensor(positions)
        )
        pair["sigma_bits"] = run.bits(sigma)[0]
        frame = {n: seen[n].contiguous() for n in boundaries}
        if target == "sedd-small":
            frame["sigma"] = sigma
        data = save(frame)
        output += struct.pack("<Q", len(data)) + data
        pairs.append(pair)
    names = [pair["name"] for pair in pairs]
    manifest = json.dumps({"pairs": names}).encode()
    references = root / "references" / target
    references.mkdir(parents=True)
    (references / "output.bin").write_bytes(
        struct.pack("<Q", len(manifest)) + manifest + output
    )
    protocol = {"target": target, "mask_id": mask_id, "pairs": pairs}
    (references / "protocol.json").write_text(json.dumps(protocol))
    return {
        "weights": _entry(root / "weights", target),
        "references": _entry(references, ".")["files"],
        "boundaries": boundaries,
        "control_case": "half",
        "cases": names,
    }


@pytest.mark.parametrize("target", ["sedd-small", "sedd-noeos-owt"])
def test_a_sedd_network_is_compared_with_the_recorded_file(
    run: ModuleType, tmp_path: Path, target: str
) -> None:
    settings = _sedd(run, tmp_path, target)
    references, weights = tmp_path / "references" / target, tmp_path / "weights"
    with torch.inference_mode():
        record = run.compare_sedd(settings, references, weights)
    assert record["control"]["outcome"] == "fail"
    judged = run.rule.verdict(record, settings["cases"])
    assert judged["verdict"] == "pass" and judged["problems"] == []
    # The scaled scores have no masked position in the case "clean".
    scaled = target == "sedd-small"
    assert judged["judged"] == 2 * len(settings["boundaries"]) - scaled
    assert all(item["largest"] <= ROUNDING for item in record["items"])
    noise = record["reported"]["noise_error"]
    assert noise == ({"half": 0.0, "clean": 0.0} if scaled else {})
    if scaled:
        (item,) = (i for i in record["items"] if i["boundary"] == "S")
        assert item["elements"] == 3 * (files.VOCAB - 1)

    # Another recorded value, another noise, and a file that is not registered.
    protocol = json.loads((references / "protocol.json").read_text())
    protocol["pairs"][0]["sigma_bits"] = "0x00000000"
    protocol["pairs"][1]["rows"][0][0] = 9
    (references / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="not the registered file"):
        run.compare_sedd(settings, references, weights)
    settings["references"] = _entry(references, ".")["files"]
    with torch.inference_mode():
        record = run.compare_sedd(settings, references, weights)
    judged = run.rule.verdict(record, settings["cases"])
    assert record["other_inputs"] == ["half"] and judged["verdict"] == "invalid"
    assert "clean/E: fail" in judged["not_passed"]
    assert not any(name.startswith("half") for name in judged["not_passed"])


def test_an_elf_is_compared_with_the_recorded_arrays(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights, references = tmp_path / "weights", tmp_path / "references"
    encoder = weights / "encoder"
    elf_checkpoint.save_encoder(encoder)
    elf_checkpoint.know_the_small_names(monkeypatch, encoder)
    elf_checkpoint.write(weights / "elf", elf_checkpoint.random_tensors(0))
    network = convert_checkpoint("elf-b", weights / "elf", encoder=encoder)
    bound = elf_method().bind(network).eval()
    shape = (2, 6, elf_checkpoint.WIDTH)
    generator = torch.Generator().manual_seed(5)
    z, random = torch.randn(2, *shape, generator=generator).unbind()
    cases = [
        {
            "name": f"{mode}-{condition}",
            "mode": mode,
            "tau": tau,
            "omega": 3.0,
            "self_condition": condition,
            "boundary": boundary,
        }
        for mode, tau, boundary in (("denoise", 0.25, "x0"), ("decode", 1.0, "logits"))
        for condition in ("zero", "random")
    ]
    arrays: dict[str, Any] = {}

    def write(path: Path, value: Tensor) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value.contiguous().numpy().tobytes())

    write(references / "inputs" / "z.f32", z)
    write(references / "inputs" / "self_condition_random.f32", random)
    for case in cases:
        with torch.no_grad():
            value = run.elf_outputs(bound, case, z, random)
        name = f"{case['name']}.{case['boundary']}"
        path = references / "output-1" / f"{name}.f32"
        write(path, value)
        arrays[name] = {"sha256": _digest(path), "shape": list(value.shape)}
    (references / "output-1" / "manifest.json").write_text(json.dumps(arrays))
    inputs = dict(zip(("batch", "length", "width"), shape, strict=True))
    (references / "protocol.json").write_text(
        json.dumps({"inputs": inputs, "cases": cases})
    )
    named = (
        "protocol.json",
        "output-1/manifest.json",
        "inputs/z.f32",
        "inputs/self_condition_random.f32",
    )
    settings = {
        "weights": _entry(weights, "elf"),
        "encoder": _entry(weights, "encoder"),
        "references": {name: _digest(references / name) for name in named},
        "control_case": "denoise-random",
        "cases": [case["name"] for case in cases],
    }
    with torch.inference_mode():
        record = run.compare_elf(settings, references, weights)
    # The attention of this small random network changes the output by less
    # than the limit of a failure.
    assert record["control"]["outcome"] == "inconclusive"
    assert run.rule.verdict(record, settings["cases"])["verdict"] == "invalid"
    record["control"]["outcome"] = "fail"
    judged = run.rule.verdict(record, settings["cases"])
    assert judged["verdict"] == "pass" and judged["judged"] == 4
    assert judged["largest"]["largest"] <= ROUNDING
    counts = record["reported"]["largest_logit"]
    none = {"tokens": 12, "differ": 0}
    assert counts == {"decode-zero": none, "decode-random": none}
    write(references / "output-1" / "denoise-zero.x0.f32", z)
    with pytest.raises(ValueError, match="not the registered file"):
        run.compare_elf(settings, references, weights)


# --- the judgement ------------------------------------------------------------------


def test_the_last_attempt_is_judged_and_every_one_is_listed(
    run: ModuleType, tmp_path: Path
) -> None:
    target = "sedd-noeos-owt"
    cases = CONFIG["targets"][target]["cases"]
    item = run.rule.compare(torch.ones(4), torch.ones(4), RULE) | {"boundary": "B9"}
    record = {
        "commit": "c",
        "config_sha256": "d",
        "environment": {},
        "items": [{"case": case, **item} for case in cases],
        "other_inputs": [],
        "control": {"outcome": "fail"},
        "reported": {"noise_error": {}},
    }
    record["items"][0]["largest"] = 0.0015
    first = {k: record[k] for k in ("commit", "config_sha256", "environment")}
    path = run.next_record(tmp_path, target)
    path.write_text(json.dumps(first | {"error": "OSError"}))
    alone = run.judgement(tmp_path)
    assert alone[target]["verdict"] == "invalid"
    assert alone["elf-b"]["verdict"] == "not run"

    path = run.next_record(tmp_path, target)
    assert path.name == f"{target}-2.json"
    path.write_text(json.dumps(record))
    judged = run.judgement(tmp_path)[target]
    assert judged["verdict"] == "pass" and judged["record"] == path.name
    assert [a["error"] for a in judged["attempts"]] == ["OSError", None]
    # The earlier limit of the ninth block is 0.00146.
    earlier = judged["reported"]["earlier_rule"]
    assert earlier["outcome"] == "inconclusive"
    assert earlier["not_passed"] == {f"{cases[0]}/B9": 0.0015}

    record["control"] = {"outcome": "pass"}
    assert run.rule.verdict(record, cases)["verdict"] == "invalid"
    record["control"] = {"outcome": "fail"}
    record["items"].pop()
    assert run.rule.verdict(record, cases)["verdict"] == "invalid"


def test_the_comparison_prints_what_is_reported_beside_the_verdict(
    run: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = "sedd-small"
    cases = CONFIG["targets"][target]["cases"]
    item = run.rule.compare(torch.ones(4), torch.ones(4), RULE) | {"boundary": "B9"}
    compared = {
        "items": [{"case": case, **item} for case in cases],
        "other_inputs": [],
        "control": {"outcome": "fail"},
        "reported": {"noise_error": {cases[0]: 2e-6, cases[1]: 0.0}},
    }
    monkeypatch.setattr(run, "RECORDS", tmp_path)
    monkeypatch.setattr(run, "_git", lambda *arguments: "")
    monkeypatch.setattr(run, "compare_sedd", lambda *arguments: compared)
    monkeypatch.setattr(torch, "set_num_threads", lambda threads: None)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda mode: None)
    run.compare(target, tmp_path, tmp_path)
    printed = json.loads(capsys.readouterr().out)
    assert printed["verdict"] == "pass"
    noise = printed["reported"]["noise"]
    assert noise["outcome"] == "inconclusive"
    assert noise["not_passed"] == {cases[0]: 2e-6}
    assert printed.items() <= run.judgement(tmp_path)[target].items()


# --- the result ---------------------------------------------------------------------

RESULTS = "results"
PAGE = (
    Path(__file__).resolve().parents[1] / "docs" / "validation" / "published-ports.md"
)
COMMIT = "fa851eecd1c2fb376e4621d527092c9b46867334"


@pytest.fixture(scope="module")
def judgement() -> dict[str, Any]:
    return json.loads((EXPERIMENT / RESULTS / "judgement.json").read_text())


def test_the_judgement_is_of_the_registered_configuration(
    judgement: dict[str, Any],
) -> None:
    assert set(judgement) == set(CONFIG["targets"])
    listed = manifest(EXPERIMENT, RESULTS)
    assert listed["code_commit"] == COMMIT
    for target, judged in judgement.items():
        assert judged["config_sha256"] == _digest(EXPERIMENT / "config.json")
        assert [a["commit"] for a in judged["attempts"]] == [COMMIT]
        assert judged["environment"]["threads"] == CONFIG["targets"][target]["threads"]
        assert f"outputs/{judged['record']}" in {f["path"] for f in listed["files"]}


def test_the_pages_give_the_judgements_figures(judgement: dict[str, Any]) -> None:
    readme, page = (EXPERIMENT / "README.md").read_text(), PAGE.read_text()
    for target, judged in judgement.items():
        largest = judged["largest"]["largest"]
        figure = f"{largest:.1e}".replace("e-0", "e-") if largest else "0"
        (row,) = (
            line
            for line in readme.splitlines()
            if line.startswith(f"| `{target}` | **")
        )
        assert f"**{judged['verdict']}** | {judged['judged']} arrays, " in row
        assert f"{judged['elements']:,} elements | {figure} " in row
        rows = [
            line
            for line in page.splitlines()
            if line.startswith(f"| `{target}` |") and "_method(" in line
        ]
        assert len(rows) == 1
        assert rows[0].endswith(f"| {judged['verdict']} | {figure} |")
    noise = judgement["sedd-small"]["reported"]["noise"]
    assert noise["outcome"] == "inconclusive"
    assert f"{noise['largest']:.1e}" == "1.9e-06"
    assert judgement["sedd-noeos-owt"]["reported"]["earlier_rule"]["outcome"] == "pass"
    counts = judgement["elf-b"]["reported"]["largest_logit"].values()
    assert sum(c["tokens"] for c in counts) == 8192
    assert sum(c["differ"] for c in counts) == 0


@pytest.mark.experiment_records
def test_the_judgement_is_the_records(
    run: ModuleType, judgement: dict[str, Any]
) -> None:
    directory = records(EXPERIMENT, RESULTS) / "outputs"
    assert run.judgement(directory) == judgement
