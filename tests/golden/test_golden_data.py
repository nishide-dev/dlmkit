"""The golden outputs of the earlier implementation are present and intact.

Stages that re-implement the models and samplers compare with these files;
here only the files themselves are checked: every file is listed in its
manifest with the right SHA-256, every case loads, and each recorded tensor
has the shape, dtype and hash that its metadata states. The published-weight
files are outside the repository; their check is skipped unless
``DLMKIT_GOLDEN_PUBLISHED`` names their directory.
"""

from collections.abc import Callable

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


def test_matching_is_bitwise_under_the_recorded_torch() -> None:
    expected = torch.tensor([1.0, float("-inf"), float("nan"), 2.0])
    golden.assert_matches(expected.clone(), expected)
    nudged = expected.clone()
    nudged[0] = torch.nextafter(nudged[0], torch.tensor(2.0))
    if torch.__version__ == golden.recorded_torch():
        with pytest.raises(AssertionError, match="bitwise"):
            golden.assert_matches(nudged, expected)
    else:
        golden.assert_matches(nudged, expected)
    moved = expected.clone()
    moved[1] = 0.0
    with pytest.raises(AssertionError, match="infinite"):
        golden.assert_matches(moved, expected)
    with pytest.raises(AssertionError, match="shape"):
        golden.assert_matches(expected[:2], expected)
    with pytest.raises(AssertionError, match="1 of 2 differ"):
        golden.assert_matches(torch.tensor([1, 3]), torch.tensor([1, 2]))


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
        assert golden.tensor_sha256(value) == listed[key]["sha256"], key
