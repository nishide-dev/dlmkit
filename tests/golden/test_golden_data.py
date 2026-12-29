"""The golden outputs of the earlier implementation are present and intact.

Stages that re-implement the models and samplers compare with these files;
here only the files themselves are checked: every file is listed in its
manifest with the right SHA-256, every case loads, and each recorded tensor
has the shape, dtype and hash that its metadata states. The published-weight
files are outside the repository; their check is skipped unless
``DLMKIT_GOLDEN_PUBLISHED`` names their directory.
"""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from tests.golden import golden
from tests.golden.golden import GoldenCase, PublishedGolden

LEGACY_COMMIT = "b0ce3d40467efb9072f5d659728fcbd3796cb69a"
PUBLISHED = ("mdlm-owt", "sedd-small", "sedd-noeos-owt", "elf-b")


def test_the_tiny_manifest_lists_every_file_with_its_hash() -> None:
    manifest = golden.tiny_manifest()
    on_disk = {
        path.relative_to(golden.TINY).as_posix()
        for path in golden.TINY.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    assert on_disk == set(manifest["files"])
    for path, digest in manifest["files"].items():
        assert golden.file_sha256(golden.TINY / path) == digest, path
    expected = {f"{name}/{file}" for name in manifest["cases"] for file in golden.FILES}
    assert expected == set(manifest["files"])


def test_the_manifests_record_the_earlier_implementation_and_environment() -> None:
    for manifest in (golden.tiny_manifest(), golden.published_manifest()):
        environment = manifest["environment"]
        assert environment["legacy_tag"] == "v0.5.0"
        assert environment["legacy_commit"] == LEGACY_COMMIT
        assert environment["device"] == "cpu"
        assert environment["dtype"] == "float32"
        assert environment["threads"] == 1
        assert environment["deterministic_algorithms"] is True
        for name in ("python", "torch", "transformers", "safetensors", "numpy"):
            assert environment[name], name


def test_the_tiny_cases_cover_every_family_and_backbone() -> None:
    cases = [golden.load_tiny_case(name).meta for name in golden.tiny_case_names()]
    assert {case["family"] for case in cases} == {
        "absorbing",
        "uniform",
        "gaussian",
        "elf",
    }
    assert {case["backbone"] for case in cases} == {
        "transformer",
        "ddit",
        "ddit-time",
        "elf",
    }
    for family in ("absorbing", "uniform", "gaussian"):
        backbones = {case["backbone"] for case in cases if case["family"] == family}
        assert {"transformer", "ddit-time"} <= backbones, family


@pytest.mark.parametrize("name", golden.tiny_case_names())
def test_each_tiny_case_matches_its_metadata(
    name: str, golden_case: Callable[[str], GoldenCase]
) -> None:
    case = golden_case(name)
    assert case.meta["name"] == name
    listed = case.meta["tensors"]
    assert set(listed) == set(case.tensors)
    for key, value in case.tensors.items():
        assert list(value.shape) == listed[key]["shape"], key
        assert str(value.dtype).removeprefix("torch.") == listed[key]["dtype"], key
        assert golden.tensor_sha256(value) == listed[key]["sha256"], key
    shapes = {key: shape for key, shape, _ in case.meta["state_dict"]}
    assert shapes == {key: list(value.shape) for key, value in case.state_dict.items()}


@pytest.mark.parametrize("name", golden.tiny_case_names())
def test_each_tiny_case_has_predictions_losses_and_samples(
    name: str, golden_case: Callable[[str], GoldenCase]
) -> None:
    case = golden_case(name)
    for key in ("a", "b"):
        recorded = case.with_prefix(f"predict/{key}")
        assert "backbone/output" in recorded
        assert "denoiser/output" in recorded
        assert any(field.startswith("prediction/") for field in recorded)
    losses = [entry for entry in case.meta["losses"].values() if "plain" in entry]
    assert losses and "plain" in case.meta["losses"]["model"]
    samples = [entry for entry in case.meta["samples"].values() if "nfe" in entry]
    assert samples
    for label, entry in case.meta["samples"].items():
        if "nfe" not in entry:
            assert "incompatible" in entry or "rejected" in entry, label
            continue
        tokens = case.tensor(f"sample/{label}/tokens")
        assert tokens.dtype == torch.long
        assert tuple(tokens.shape) == (entry["batch_size"], entry["seq_len"])
        assert (
            case.tensor(f"sample/{label}/call_times").shape[0] == entry["model_calls"]
        )


def test_an_unknown_case_names_the_known_ones() -> None:
    with pytest.raises(KeyError, match="mdlm_ddit"):
        golden.load_tiny_case("no-such-case")


def test_the_published_manifest_describes_each_model() -> None:
    models = golden.published_manifest()["models"]
    assert set(models) == set(PUBLISHED)
    for name, entry in models.items():
        assert entry["repository"] and len(entry["revision"]) == 40, name
        if "skipped" in entry:
            continue
        for source in entry["source_files"].values():
            assert len(source["sha256"]) == 64 and source["bytes"] > 0, name
        assert len(entry["file"]["sha256"]) == 64, name
        assert entry["sample"]["nfe"] >= 1, name
        for key in ("t0", "t1"):
            assert entry["predict"][key]["summary"]["argmax"], name


def test_the_comparison_mode_follows_the_torch_release_and_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(golden.TOLERANT_VARIABLE, raising=False)
    recorded = golden.recorded_torch()
    assert golden.torch_release(recorded) == recorded.split("+")[0]
    assert golden.torch_release("2.15.0+cpu") == "2.15.0"
    monkeypatch.setattr(torch, "__version__", golden.torch_release(recorded) + "+cpu")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    assert golden.comparison_mode() == "bitwise"
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    assert golden.comparison_mode() == "tolerant"
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    assert golden.comparison_mode() == "bitwise"
    # Asked for, on a CPU that rounds otherwise.
    monkeypatch.setenv(golden.TOLERANT_VARIABLE, "1")
    assert golden.comparison_mode() == "tolerant"
    monkeypatch.setenv(golden.TOLERANT_VARIABLE, "0")
    assert golden.comparison_mode() == "bitwise"
    monkeypatch.setattr(torch, "__version__", "2.7.0")
    assert golden.comparison_mode() == "tolerant"


def _mode(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setattr(golden, "comparison_mode", lambda: mode)


def test_bitwise_matching_compares_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    _mode(monkeypatch, "bitwise")
    expected = torch.tensor([1.0, float("-inf"), float("nan"), 2.0, 0.0])
    golden.assert_matches(expected.clone(), expected)
    nudged = expected.clone()
    nudged[0] = torch.nextafter(nudged[0], torch.tensor(2.0))
    with pytest.raises(AssertionError, match="bitwise mode"):
        golden.assert_matches(nudged, expected)
    signed = expected.clone()
    signed[4] = -0.0
    with pytest.raises(AssertionError, match="bitwise mode"):
        golden.assert_matches(signed, expected)
    # A NaN matches a NaN whatever its payload: only its position is compared.
    other_nan = expected.clone()
    other_nan[2] = -float("nan")
    golden.assert_matches(other_nan, expected)
    moved = expected.clone()
    moved[2] = 0.0
    with pytest.raises(AssertionError, match="NaN"):
        golden.assert_matches(moved, expected)


def test_tolerant_matching(monkeypatch: pytest.MonkeyPatch) -> None:
    _mode(monkeypatch, "tolerant")
    expected = torch.tensor([1.0, float("-inf"), float("nan"), 2.0, 0.0])
    near = expected.clone()
    near[0] = 1.0 + 1e-6
    near[4] = -0.0
    golden.assert_matches(near, expected)
    far = expected.clone()
    far[0] = 1.0 + 1e-3
    with pytest.raises(AssertionError, match="tolerant mode"):
        golden.assert_matches(far, expected)
    with pytest.raises(AssertionError, match="absolute tolerance"):
        golden.assert_matches(near, expected, atol=1e-7)
    golden.assert_matches(near, expected, atol=1e-5)
    moved = expected.clone()
    moved[1] = 0.0
    with pytest.raises(AssertionError, match="infinite"):
        golden.assert_matches(moved, expected)


@pytest.mark.parametrize("mode", ["bitwise", "tolerant"])
def test_matching_checks_shape_dtype_and_integers(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    _mode(monkeypatch, mode)
    expected = torch.tensor([1.0, 2.0])
    with pytest.raises(AssertionError, match="shape"):
        golden.assert_matches(expected[:1], expected)
    with pytest.raises(AssertionError, match="shape"):
        golden.assert_matches(expected.double(), expected)
    with pytest.raises(AssertionError, match="1 of 2 differ"):
        golden.assert_matches(torch.tensor([1, 3]), torch.tensor([1, 2]))


def test_the_golden_fixture_uses_one_thread(
    golden_case: Callable[[str], GoldenCase],
) -> None:
    assert torch.get_num_threads() == 1
    assert golden_case("mdlm_ddit").name == "mdlm_ddit"


def test_an_unknown_published_name_fails_and_an_absent_file_skips_until_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for value in ("", str(tmp_path)):
        monkeypatch.setenv(golden.PUBLISHED_ENVIRONMENT_VARIABLE, value)
        with pytest.raises(KeyError, match="mdlm-owt"):
            golden.published_or_skip("sedd-smal")
        with pytest.raises(KeyError):
            golden.load_published("sedd-smal")
        # Unconfigured: skipped. Configured but the file is missing: failed.
        expected = pytest.skip.Exception if not value else pytest.fail.Exception
        with pytest.raises(expected):
            golden.published_or_skip("mdlm-owt")
        with pytest.raises(LookupError):
            golden.load_published("mdlm-owt")


@pytest.mark.parametrize("name", golden.tiny_case_names())
def test_each_tiny_case_has_a_pair_that_differs_only_in_time(
    name: str, golden_case: Callable[[str], GoldenCase]
) -> None:
    case = golden_case(name)
    a, c = case.with_prefix("predict/a/state"), case.with_prefix("predict/c/state")
    assert set(a) == set(c)
    for field in a:
        if field != "t":
            assert torch.equal(a[field], c[field]), field
    assert not torch.equal(a["t"], c["t"])
    # A backbone that reads time gives other outputs at other times; the DDiT
    # without time conditioning replaces the time by 0.
    first = case.tensor("predict/a/backbone/output")
    second = case.tensor("predict/c/backbone/output")
    if case.meta["backbone"] == "ddit":
        assert torch.equal(first, second)
    else:
        assert not torch.equal(first, second)


@pytest.mark.golden_published
@pytest.mark.parametrize("name", PUBLISHED)
def test_each_published_file_matches_its_manifest(
    name: str, published_golden: Callable[[str], PublishedGolden]
) -> None:
    recorded = published_golden(name)
    listed = recorded.entry["tensors"]
    assert set(listed) == set(recorded.tensors)
    for key, value in recorded.tensors.items():
        assert list(value.shape) == listed[key]["shape"], key
        assert str(value.dtype).removeprefix("torch.") == listed[key]["dtype"], key
        assert golden.tensor_sha256(value) == listed[key]["sha256"], key
