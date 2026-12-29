"""The comparison of the publisher-named FLUNG 8B and Nemotron-Labs-Sigma
models with their publishers' code (``compare_8b.py``), on the CPU with
small files.

What is shown here: the published comparisons have the registered numbers of
items; every refusal of the registered tools refuses here too, before a record
is written; on the tiny seeded checkpoints every item passes against the
records the publishers' code made of them, and a changed weight, or a changed
value of a record, fails; and the three items about the loading fail for what
each is for, a tensor that transformers' loading information hides among them.
Nothing here reads the published weights.
"""

import copy
import dataclasses
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
from safetensors.torch import load_file, save_file

from dlmkit.methods.method import BoundMethod
from dlmkit.models import NemotronLabsSigmaModel
from tests.models.ports import compare_8b, registered_records

FAMILIES = ("flung", "sigma")
FIXTURES = {
    "flung": compare_8b.flung.TINY_REFERENCE,
    "sigma": compare_8b.sigma.TINY_REFERENCE,
}
CPU = torch.device("cpu")
COMMIT = "a" * 40


@pytest.fixture(autouse=True)
def _process(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """What the commands expect of the process and change in it: the offline
    mode, no token, torch's settings."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    threads = torch.get_num_threads()
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    dtype = torch.get_default_dtype()
    yield
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    torch.set_default_dtype(dtype)


def _reference(family: str) -> dict[str, Any]:
    return json.loads(FIXTURES[family].read_text())


# --- the registered items ---------------------------------------------------------


@pytest.mark.parametrize(("family", "count"), [("flung", 189), ("sigma", 39)])
def test_the_published_comparison_has_the_registered_items(
    family: str, count: int
) -> None:
    v = compare_8b.FAMILIES[family].tool.v
    assert v.registered_total(tiny=False) == count
    # The items come from the registry: empty records give every one, failed.
    overall = v.judge({}, {}, tiny=False)["summary"]["overall"]
    assert (overall["judged"], overall["registered"]) == (count, count)
    assert overall["passed"] == 0 and overall["verdict"] == "fail"


@pytest.mark.parametrize("family", FAMILIES)
def test_only_the_reading_of_the_network_is_replaced(family: str) -> None:
    entry = compare_8b.FAMILIES[family]
    before = dict(vars(entry.tool))
    judging = dict(vars(entry.tool.v))
    with compare_8b.replaced(entry, {}):
        changed = {n for n, value in vars(entry.tool).items() if value is not before[n]}
        assert dict(vars(entry.tool.v)) == judging
    assert changed == {compare_8b.REPLACED}
    assert not changed & {"compare", "run_port", "check_against_reference", "v"}
    assert dict(vars(entry.tool)) == before


# --- the refusals -----------------------------------------------------------------


@dataclasses.dataclass
class Launch:
    """The command on a changed copy of a tiny record."""

    family: str
    directory: Path
    reference: dict[str, Any]
    registered: bool = True
    """Whether the committed manifest lists the reference's bytes."""

    @property
    def tool(self) -> Any:
        return compare_8b.FAMILIES[self.family].tool

    @property
    def output(self) -> Path:
        return self.directory / "output"

    def __call__(self, *, tiny: bool = True) -> int:
        record = self.directory / "reference.json"
        record.write_text(json.dumps(self.reference))
        arguments = ["--reference", str(record), "--output", str(self.output)]
        listed = registered_records.registered_reference
        if self.registered:
            identity = registered_records.identity_of(record.read_bytes())
            listed = {self.tool.v.NAME: identity}.__getitem__
        with mock.patch.object(registered_records, "registered_reference", listed):
            return compare_8b.main(
                [self.family, *arguments, *(["--tiny"] if tiny else [])]
            )

    def refused(self, match: str, *, tiny: bool = True) -> None:
        """The command stops with ``match`` and writes no record."""
        with pytest.raises(SystemExit, match=match):
            self(tiny=tiny)
        written = self.output.glob("*.json") if self.output.is_dir() else ()
        assert not list(written)


@pytest.fixture(params=FAMILIES)
def launch(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Launch:
    """A launch that no guard refuses before a test changes something, but
    that never gets to load a model."""
    family: str = request.param
    made = Launch(family, tmp_path, _reference(family))
    tool = made.tool
    made.reference["environment"] = tool.v.environment(CPU)
    made.reference["code"]["commit"] = COMMIT
    state = {"commit": COMMIT, "clean": True}
    for module in (compare_8b.flung.v, compare_8b.sigma.v):
        monkeypatch.setattr(module, "code_state", lambda: dict(state))
    # The lower-bound run has other releases than the lock file's.
    monkeypatch.setattr(compare_8b.sigma.v, "check_locked", lambda _: None)

    def loading(*_: Any, **__: Any) -> None:
        raise SystemExit("reached the loading")

    monkeypatch.setattr(compare_8b, "load_publisher_named", loading)
    tool.v.set_torch_settings()
    made.reference["torch_settings"] = tool.v.torch_settings()
    return made


def test_the_launch_of_these_tests_is_not_refused(launch: Launch) -> None:
    launch.refused("reached the loading")


def test_a_run_that_may_go_online_is_refused(
    launch: Launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE")
    launch.refused("HF_HUB_OFFLINE")


@pytest.mark.parametrize("name", ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"])
def test_a_token_is_refused(
    launch: Launch, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name, "x")
    launch.refused(name)


def test_another_default_dtype_is_refused(launch: Launch) -> None:
    torch.set_default_dtype(torch.float64)
    launch.refused("float32")


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [("schema", 0, "schema"), ("kind", "port", "not a reference one")],
)
def test_a_record_of_another_schema_or_kind_is_refused(
    launch: Launch, field: str, value: object, match: str
) -> None:
    launch.reference[field] = value
    launch.refused(match)


def test_a_missing_reference_is_refused(tmp_path: Path) -> None:
    for family in FAMILIES:
        with pytest.raises(SystemExit, match="no reference record"):
            compare_8b.compare(family, tmp_path, tmp_path / "output", tiny=True)


def test_a_reference_of_the_other_mode_is_refused(launch: Launch) -> None:
    launch.reference["mode"] = "published"
    launch.refused("made in the published mode")


def test_a_changed_tree_is_refused(
    launch: Launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed = {"commit": COMMIT, "clean": False}
    monkeypatch.setattr(compare_8b.sigma.v, "code_state", lambda: changed)
    launch.refused("differs from its commit", tiny=False)


def test_the_registered_tools_own_check_of_the_tree_still_runs(
    launch: Launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed = {"commit": COMMIT, "clean": False}
    for module in (compare_8b.flung.v, compare_8b.sigma.v):
        monkeypatch.setattr(module, "code_state", lambda: dict(changed))
    check = compare_8b.sigma.v.check_clean
    calls = []

    def all_but_the_first(allow: bool) -> dict[str, Any]:
        """This tool's own check comes first, and passes here."""
        calls.append(allow)
        return dict(changed) if len(calls) == 1 else check(allow)

    monkeypatch.setattr(compare_8b.sigma.v, "check_clean", all_but_the_first)
    launch.refused("differs from its commit", tiny=False)
    # The registered FLUNG tool has a function of its own.
    assert len(calls) == {"flung": 1, "sigma": 2}[launch.family]


def test_the_registered_record_is_accepted_whatever_commit_it_was_made_at(
    launch: Launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    launch.reference["code"]["commit"] = "b" * 40
    # The refusal that comes after the record's: a published run needs a GPU.
    launch.refused("one GPU", tiny=False)


def test_the_bytes_that_are_checked_are_those_that_are_compared_with(
    launch: Launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record is replaced as soon as it was read."""
    read = Path.read_bytes
    given = []

    def replacing(path: Path) -> bytes:
        data = read(path)
        if path.name == "reference.json":
            path.write_text("replaced")
        return data

    def compare(_: Any, source: Any) -> None:
        given.append(source)
        raise SystemExit("compared")

    monkeypatch.setattr(launch.tool, "compare", compare)
    record = launch.directory / "reference.json"
    record.write_text(json.dumps(launch.reference))
    identity = registered_records.identity_of(record.read_bytes())
    monkeypatch.setattr(registered_records, "registered_reference", lambda _: identity)
    monkeypatch.setattr(Path, "read_bytes", replacing)
    with pytest.raises(SystemExit, match="compared"):
        compare_8b.compare(launch.family, record, launch.output, tiny=False)
    (source,) = given
    assert source.record == launch.reference
    assert source.identity == identity


def test_a_record_that_the_manifest_does_not_list_is_refused(launch: Launch) -> None:
    launch.registered = False
    launch.refused("not the registered record", tiny=False)


def test_an_output_directory_with_files_or_that_git_tracks_is_refused(
    launch: Launch, tmp_path: Path
) -> None:
    launch.output.mkdir()
    (launch.output / "note.txt").write_text("x")
    launch.refused("not empty")
    record = tmp_path / "reference.json"
    with pytest.raises(SystemExit, match="not ignored by git"):
        compare_8b.compare(launch.family, record, Path(__file__).parent, tiny=True)


@pytest.mark.parametrize("count", [0, 2])
def test_a_published_run_needs_exactly_one_visible_gpu(
    launch: Launch, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: count > 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    launch.refused("one GPU", tiny=False)


@pytest.mark.parametrize("field", compare_8b.flung.v.ENVIRONMENT_FIELDS)
def test_an_environment_other_than_the_references_is_refused(
    launch: Launch, field: str
) -> None:
    assert launch.tool.v.ENVIRONMENT_FIELDS == compare_8b.flung.v.ENVIRONMENT_FIELDS
    launch.reference["environment"][field] = "another"
    launch.refused(field)
    del launch.reference["environment"][field]
    launch.refused(field)


def test_other_torch_settings_than_the_references_are_refused(launch: Launch) -> None:
    launch.reference["torch_settings"]["threads"] = 2
    launch.refused("settings")


def test_releases_other_than_the_lock_files_are_refused_for_sigma(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registered FLUNG tool compares the two sides' releases only."""
    locked = {name: "0.0.0" for name in compare_8b.sigma.v.LOCKED_VERSIONS}
    monkeypatch.setattr(compare_8b.sigma.v, "locked_versions", lambda: locked)
    with pytest.raises(SystemExit, match=r"the lock file has 0\.0\.0"):
        compare_8b.compare("sigma", FIXTURES["sigma"], tmp_path / "output", tiny=True)


# --- the published files' branch, on small files ----------------------------------


@pytest.fixture
def flung_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small checkpoint in the place of the pinned files of FLUNG 8B."""
    v = compare_8b.flung.v
    v.write_tiny_checkpoint(tmp_path)
    for name in v.PORT_FILES:
        if name != "config.json":
            (tmp_path / name).write_text(name)
    monkeypatch.setattr(compare_8b.flung, "cached", lambda name: tmp_path / name)
    weights = tmp_path / v.WEIGHT_FILE
    monkeypatch.setattr(v, "WEIGHT_SHA256", v.file_sha256(weights))
    monkeypatch.setattr(v, "WEIGHT_SIZE", weights.stat().st_size)
    pins = {name: v.file_sha256(tmp_path / name) for name in v.PORT_FILES}
    monkeypatch.setattr(v, "PUBLISHER_FILES", pins)
    return tmp_path


def test_the_published_flung_files_are_hashed_loaded_and_bound(
    flung_files: Path, tmp_path: Path
) -> None:
    pytest.importorskip("accelerate")  # device_map
    evidence: dict[str, compare_8b.Loaded] = {}
    with compare_8b.replaced(compare_8b.FAMILIES["flung"], evidence):
        model, path, weights, files = compare_8b.flung.load_port(False, CPU, tmp_path)
    assert isinstance(model, BoundMethod) and not model.network.training
    assert type(model.network) is compare_8b.FlungModel
    assert path == flung_files / "model.safetensors"
    assert weights["hashed"] and set(files or ()) == set(compare_8b.flung.v.PORT_FILES)
    assert evidence[compare_8b.FLUNG_KEY].is_expected_class


@pytest.mark.parametrize("name", ["model.safetensors", "config.json", "vocab.json"])
def test_a_flung_file_that_is_not_the_pinned_one_is_refused_before_loading(
    flung_files: Path, tmp_path: Path, name: str
) -> None:
    content = bytearray((flung_files / name).read_bytes())
    content[-1] ^= 1
    (flung_files / name).write_bytes(content)
    evidence: dict[str, compare_8b.Loaded] = {}
    with (
        compare_8b.replaced(compare_8b.FAMILIES["flung"], evidence),
        pytest.raises(SystemExit, match="not the pinned"),
    ):
        compare_8b.flung.load_port(False, CPU, tmp_path)
    assert not evidence


@pytest.fixture
def sigma_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A small distilled checkpoint of two shards in the place of the pinned
    files, and the checkpoint that names them."""
    v = compare_8b.sigma.v
    v.write_tiny_checkpoint(tmp_path, v.DISTILLED)
    whole = tmp_path / v.TINY_WEIGHT_FILE
    state = load_file(whole)
    whole.unlink()
    names = sorted(state)
    shards = {
        "model-00001-of-00002.safetensors": names[::2],
        "model-00002-of-00002.safetensors": names[1::2],
    }
    for file, held in shards.items():
        save_file(
            {n: state[n] for n in held}, tmp_path / file, metadata={"format": "pt"}
        )
    index = {"metadata": {}, "weight_map": {n: f for f in shards for n in shards[f]}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    monkeypatch.setattr(compare_8b.sigma, "cached", lambda _, name: tmp_path / name)
    return dataclasses.replace(
        v.DISTILLED,
        shards={
            name: (v.file_sha256(tmp_path / name), (tmp_path / name).stat().st_size)
            for name in shards
        },
        files={
            name: v.file_sha256(tmp_path / name)
            for name in ("config.json", "model.safetensors.index.json")
        },
    )


def test_the_published_sigma_shards_are_loaded_and_bound(sigma_files: Any) -> None:
    evidence: dict[str, compare_8b.Loaded] = {}
    with compare_8b.replaced(compare_8b.FAMILIES["sigma"], evidence):
        model = compare_8b.sigma.load_port(sigma_files, sigma_files.repository, CPU)
    assert isinstance(model, BoundMethod)
    assert type(model.network) is NemotronLabsSigmaModel
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    loaded = evidence["distilled"]
    # The names of both shards.
    assert set(loaded.file_names) - set(loaded.model_names) == set(
        compare_8b.NEMOTRON_SIGMA_IGNORED_KEYS
    )


@pytest.mark.parametrize(
    "name", ["model-00002-of-00002.safetensors", "model.safetensors.index.json"]
)
def test_a_sigma_file_that_is_not_the_pinned_one_is_refused_before_loading(
    sigma_files: Any, tmp_path: Path, name: str
) -> None:
    content = bytearray((tmp_path / name).read_bytes())
    content[-1] ^= 1
    (tmp_path / name).write_bytes(content)
    evidence: dict[str, compare_8b.Loaded] = {}
    # The files are checked before the side makes anything with a model.
    side = compare_8b.sigma.v.Side(
        False, CPU, compare_8b.sigma.network_case, compare_8b.sigma.generation_run
    )
    with (
        compare_8b.replaced(compare_8b.FAMILIES["sigma"], evidence),
        pytest.raises(SystemExit, match="not the pinned file"),
    ):
        compare_8b.sigma.record_checkpoint(side, sigma_files, tmp_path)
    assert not evidence


@pytest.mark.parametrize("family", FAMILIES)
def test_a_tensor_off_the_device_is_refused(
    family: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    elsewhere = {"all_on_device": False, "elsewhere": ["x"]}
    monkeypatch.setattr(
        compare_8b.FAMILIES[family].tool.v, "placement", lambda *_: elsewhere
    )
    with pytest.raises(SystemExit, match="not on the run's device"):
        _load_tiny(family, tmp_path)


# --- the items about the loading --------------------------------------------------


def _load_tiny(
    family: str,
    directory: Path,
    change: Callable[[dict[str, torch.Tensor]], object] = lambda _: None,
) -> tuple[compare_8b.Loaded, dict[str, str]]:
    """What loading a tiny checkpoint gives after ``change`` to the tensors of
    its file, and the publisher's digests of the unchanged file (its model
    holds every tensor, in bfloat16)."""
    v = compare_8b.FAMILIES[family].tool.v
    if family == "flung":
        v.write_tiny_checkpoint(directory)
        expected: Any = compare_8b.FlungModel
    else:
        v.write_tiny_checkpoint(directory, v.DISTILLED)
        expected = NemotronLabsSigmaModel
    file = directory / "model.safetensors"
    state = load_file(file)
    digests = {n: v.sha256(t.to(torch.bfloat16)) for n, t in state.items()}
    change(state)
    save_file(state, file, metadata={"format": "pt"})
    model, loaded = compare_8b.load_publisher_named(
        [file], expected, dtype=torch.bfloat16
    )
    v.check_placed(v.placement(model, CPU))
    return loaded, digests


def _failed(
    family: str, loaded: compare_8b.Loaded | None, digests: object, tiny: bool = True
) -> set[str]:
    entry = compare_8b.FAMILIES[family]
    items = compare_8b.entrance_items(
        entry.checkpoints[-1], loaded, entry.ignored, digests, tiny
    )
    assert len(items) == len(compare_8b.ENTRANCE_ITEMS)
    return {i["item"].split("/")[1] for i in items if i["verdict"] == "fail"}


@pytest.mark.parametrize("family", FAMILIES)
def test_an_exact_load_passes(family: str, tmp_path: Path) -> None:
    assert _failed(family, *_load_tiny(family, tmp_path)) == set()


IGNORED = {
    "flung": "flow_velocity_head.bias",
    "sigma": "noise_schedule.increment_values",
}
HELD = {"flung": "self_cond_proj.bias", "sigma": "diffusion_head.weight"}


@pytest.mark.parametrize("family", FAMILIES)
def test_rotary_frequencies_in_a_file_fail_the_names(
    family: str, tmp_path: Path
) -> None:
    """transformers hides them from the loading information of a model that
    has such a buffer, which only the Sigma model does."""
    name = {"flung": "", "sigma": "encoder."}[family] + "rotary_emb.inv_freq"

    def add(state: dict[str, torch.Tensor]) -> None:
        state[name] = torch.zeros(4)

    loaded, digests = _load_tiny(family, tmp_path, add)
    hidden = family == "sigma"
    assert loaded.info["unexpected_keys"] == ([] if hidden else [name])
    failed = _failed(family, loaded, digests)
    assert "names" in failed
    assert ("loading" in failed) is not hidden


@pytest.mark.parametrize("family", FAMILIES)
def test_a_stray_or_a_missing_tensor_fails_the_loading(
    family: str, tmp_path: Path
) -> None:
    def add(state: dict[str, torch.Tensor]) -> None:
        state["stray"] = torch.zeros(4)

    def remove(state: dict[str, torch.Tensor]) -> None:
        del state[HELD[family]]

    for change in (add, remove):
        loaded, digests = _load_tiny(family, tmp_path, change)
        assert {"loading", "names"} <= _failed(family, loaded, digests)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_changed_or_a_missing_ignored_tensor_fails_its_item_only_or_the_names(
    family: str, tmp_path: Path
) -> None:
    name = IGNORED[family]

    def change(state: dict[str, torch.Tensor]) -> None:
        # The next bfloat16 value.
        value = state[name].to(torch.bfloat16)
        value.view(torch.int16)[-1] += 1
        state[name] = value.to(state[name].dtype)

    loaded, digests = _load_tiny(family, tmp_path, change)
    assert _failed(family, loaded, digests) == {"ignored_tensors"}
    loaded, digests = _load_tiny(family, tmp_path, lambda state: state.pop(name))
    assert "ignored_tensors" in _failed(family, loaded, digests)


@pytest.mark.parametrize("field", ["loading information", "class"])
def test_an_incomplete_loading_information_or_another_class_fails(
    tmp_path: Path, field: str
) -> None:
    loaded, digests = _load_tiny("flung", tmp_path)
    if field == "class":
        loaded.is_expected_class = False
    else:
        del loaded.info["missing_keys"]
    assert _failed("flung", loaded, digests) == {"loading"}


@pytest.mark.parametrize("key", sorted(compare_8b.IGNORED))
def test_a_published_ignored_tensor_other_than_the_pinned_one_fails(key: str) -> None:
    pins = compare_8b.IGNORED[key]
    ignored = compare_8b.FAMILIES[
        "flung" if key == compare_8b.FLUNG_KEY else "sigma"
    ].ignored
    assert set(pins) <= set(ignored)
    if key != compare_8b.FLUNG_KEY:
        assert set(pins) == compare_8b.sigma.v.IGNORED_TENSORS[key]
    held = {"held": "0" * 64}
    reference = {**held, **{name: pin.sha256 for name, pin in pins.items()}}

    def verdict(**changes: Any) -> str:
        name = min(pins)
        found = {
            n: {
                "dtype": pin.dtype,
                "shape": list(pin.shape),
                "bfloat16_sha256": pin.sha256,
            }
            for n, pin in pins.items()
        }
        digests = dict(reference)
        if changes.pop("both_sides", False):
            digests[name] = changes["bfloat16_sha256"]
        found[name].update(changes)
        loaded = compare_8b.Loaded(
            "x", True, {}, sorted(reference), sorted(held), found
        )
        items = compare_8b.entrance_items(key, loaded, ignored, digests, tiny=False)
        return items[-1]["verdict"]

    assert verdict() == "pass"
    assert verdict(dtype="float16") == "fail"
    assert verdict(shape=[1]) == "fail"
    assert verdict(bfloat16_sha256="1" * 64) == "fail"
    # Equal on both sides, but not the registered values.
    assert verdict(bfloat16_sha256="1" * 64, both_sides=True) == "fail"


PINS_FILE = Path(__file__).parent / "references" / "8b.ignored-tensors.json"
VALIDATION_PAGE = compare_8b.ROOT / "docs" / "validation" / "published-ports.md"
RUN_HEADING = (
    "\n### The publisher-named FLUNG 8B and Nemotron-Labs-Sigma 8B models "
    "against the publishers' code\n"
)
MANIFESTS = {
    "flung": "flung-8b.records-manifest.json",
    "sigma": "nemotron-labs-sigma-8b-validation.records-manifest.json",
}


def _source(family: str) -> dict[str, Any]:
    """The registered comparison's reference record, as its manifest lists it."""
    manifest = json.loads((PINS_FILE.parent / MANIFESTS[family]).read_text())
    (entry,) = (e for e in manifest["files"] if e["role"] == "reference")
    return entry


@pytest.mark.parametrize("family", FAMILIES)
def test_the_pins_are_those_read_from_the_registered_reference(family: str) -> None:
    kept = json.loads(PINS_FILE.read_text())["families"][family]
    source = _source(family)
    assert kept["source"] == {name: source[name] for name in ("path", "sha256")}
    pins = {
        key: {
            name: {
                "dtype": p.dtype,
                "shape": list(p.shape),
                "bfloat16_sha256": p.sha256,
            }
            for name, p in compare_8b.IGNORED[key].items()
        }
        for key in compare_8b.FAMILIES[family].checkpoints
    }
    assert pins == kept["checkpoints"]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_records_manifest_has_its_form_and_totals(family: str) -> None:
    """A check of the form and the totals of the manifest of the run on the
    published weights, within itself and against the registered numbers and
    the commit the documentation names. It does not check the SHA-256 or the
    sizes against the records, which are kept outside the repository, and
    does not judge the records again."""
    entry = compare_8b.FAMILIES[family]
    name = entry.tool.v.NAME
    path = PINS_FILE.with_name(f"plain-{name}.records-manifest.json")
    manifest = json.loads(path.read_text())
    assert set(manifest) == {"code_commit", "description", "summary", "files"}
    commit = manifest["code_commit"]
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    section = VALIDATION_PAGE.read_text().split(RUN_HEADING)[1].split("\n## ")[0]
    assert re.findall(r"commit `([0-9a-f]+)`", section) == [commit]
    assert len(manifest["files"]) == 6
    assert len({file["role"] for file in manifest["files"]}) == 6
    assert {file["role"]: file["path"] for file in manifest["files"]} == {
        "reference": f"outputs/{name}/reference/reference.json",
        "composed_port": f"outputs/{name}/comparison/port.json",
        "composed_comparison": f"outputs/{name}/comparison/comparison.json",
        "plain_port": f"outputs/{name}/plain/port.json",
        "plain_comparison": f"outputs/{name}/plain/comparison.json",
        "plain": f"outputs/{name}/plain/plain.json",
    }
    for file in manifest["files"]:
        assert set(file) == {"path", "role", "sha256", "size"}
        assert compare_8b.flung.v.digest_well_formed(file["sha256"])
        assert file["size"] > 0
    # The fields are those of the tools' summaries: the FLUNG tool has no
    # inconclusive outcome for the registered items.
    v = entry.tool.v
    expected = dict(v.judge({}, {}, tiny=False)["summary"]["overall"])
    total = v.registered_total(tiny=False)
    assert expected["judged"] == total
    assert ("inconclusive" in expected) is (family == "sigma")
    expected.update(passed=total, failed=0, verdict="pass")
    count = len(compare_8b.ENTRANCE_ITEMS) * len(entry.checkpoints)
    assert manifest["summary"] == {
        "composed": expected,
        "plain_registered_items": expected,
        "plain_entrance": {
            "judged": count,
            "passed": count,
            "failed": 0,
            "inconclusive": 0,
            "observations": 0,
            "verdict": "pass",
        },
        "overall": {"verdict": "pass"},
    }


def test_a_checkpoint_that_was_not_loaded_is_inconclusive() -> None:
    assert _failed("sigma", None, {}) == set()
    items = compare_8b.entrance_items("distilled", None, (), {}, tiny=False)
    assert {item["verdict"] for item in items} == {"inconclusive"}


def test_the_verdict_needs_both_parts_and_the_registered_number() -> None:
    def verdict(registered: str, entrance: str, judged: int = 39) -> str:
        overall = {"verdict": registered, "judged": judged, "registered": 39}
        reason = "x" if entrance == "inconclusive" else None
        item = compare_8b.sigma.v.item("x", {"x": entrance == "pass"}, reason)
        return compare_8b.overall_verdict(overall, [item])

    assert verdict("pass", "pass") == "pass"
    assert verdict("pass", "pass", judged=38) == "fail"
    assert verdict("pass", "fail") == verdict("fail", "pass") == "fail"
    assert verdict("inconclusive", "fail") == "fail"
    assert verdict("inconclusive", "pass") == "inconclusive"
    assert verdict("pass", "inconclusive") == "inconclusive"


# --- the tiny comparisons with the publishers' records ----------------------------


def _skip_in_another_environment(family: str) -> None:
    """Skip the test, naming what differs, unless the environment is the one
    the publisher's tiny record was made in."""
    v = compare_8b.FAMILIES[family].tool.v
    recorded, here = _reference(family)["environment"], v.environment(CPU)
    differences = [
        f"{field}: recorded {recorded[field]!r}, here {here[field]!r}"
        for field in v.ENVIRONMENT_FIELDS
        if recorded[field] != here[field]
    ]
    if differences:
        pytest.skip(
            "not run: the environment differs from the recorded one ("
            + "; ".join(differences)
            + ")"
        )


def _records(output: Path) -> dict[str, dict[str, Any]]:
    return {
        name: json.loads((output / f"{name}.json").read_text())
        for name in ("port", "comparison", "publisher_named")
    }


def _check_marks(family: str, output: Path) -> None:
    """The registered tool's records do not read as those it writes alone,
    nor as the verdict of the whole."""
    v = compare_8b.FAMILIES[family].tool.v
    for kind in ("port", "comparison"):
        with pytest.raises(
            SystemExit, match=f"'publisher-named-.*' record, not a {kind} one"
        ):
            v.load_record(output / f"{kind}.json", kind)
    comparison = json.loads((output / "comparison.json").read_text())
    assert "publisher_named.json" in comparison["publisher_named"]["partial"]
    assert not {"summary", "verdict"} & set(comparison)


@pytest.fixture
def passing(launch: Launch, monkeypatch: pytest.MonkeyPatch) -> Launch:
    """A launch whose registered comparison passes, without a model."""
    v = launch.tool.v

    def compare(args: Any, _: Any) -> Path:
        head = {"schema": v.SCHEMA, "name": v.NAME, "mode": "tiny"}
        v.write_json(args.output / "port.json", {**head, "kind": "port"})
        overall = {"judged": 1, "passed": 1, "registered": 1, "verdict": "pass"}
        comparison = {
            **head,
            "kind": "comparison",
            "environment": {},
            "summary": {"overall": overall},
        }
        v.write_json(args.output / "comparison.json", comparison)
        return args.output / "comparison.json"

    monkeypatch.setattr(launch.tool, "compare", compare)
    return launch


@pytest.mark.parametrize("passes", [True, False])
def test_an_entrance_item_decides_the_result_of_a_passing_comparison(
    passing: Launch, monkeypatch: pytest.MonkeyPatch, passes: bool
) -> None:
    item = compare_8b.sigma.v.item("entrance/names/x", {"x": passes})
    monkeypatch.setattr(compare_8b, "entrance_items", lambda *_: [item])
    assert passing() == (0 if passes else 1)
    result = _records(passing.output)["publisher_named"]
    assert result["registered_summary"]["verdict"] == "pass"
    assert result["verdict"] == ("pass" if passes else "fail")
    _check_marks(passing.family, passing.output)


def test_a_run_that_stops_before_the_entrance_items_leaves_only_marked_records(
    passing: Launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stop(*_: Any) -> None:
        raise RuntimeError("stopped")

    monkeypatch.setattr(compare_8b, "entrance_items", stop)
    with pytest.raises(RuntimeError, match="stopped"):
        passing()
    assert not (passing.output / "publisher_named.json").exists()
    _check_marks(passing.family, passing.output)


# Bit for bit, the references hold for the environment they were recorded in,
# not for every torch release that the package declares.
@pytest.mark.recorded_environment
@pytest.mark.parametrize(("family", "count"), [("flung", 50), ("sigma", 38)])
def test_every_item_passes_on_the_publishers_tiny_record(
    tmp_path: Path, family: str, count: int
) -> None:
    _skip_in_another_environment(family)
    entry = compare_8b.FAMILIES[family]
    output = tmp_path / "output"
    command = [family, "--tiny", "--reference", str(FIXTURES[family])]
    assert compare_8b.main([*command, "--output", str(output)]) == 0
    records = _records(output)
    _check_marks(family, output)
    with pytest.raises(ValueError, match="the record has no summary"):
        entry.tool.v.check_result(records["comparison"])
    result = records["publisher_named"]
    assert result["verdict"] == "pass" and result["mode"] == "tiny"
    registered = result["registered_summary"]
    assert registered == records["comparison"]["registered_summary"]["overall"]
    assert registered["passed"] == registered["registered"] == count
    assert [item["item"] for item in result["entrance"]] == [
        f"entrance/{kind}/{key}"
        for key in entry.checkpoints
        for kind in compare_8b.ENTRANCE_ITEMS
    ]
    names = {name.rsplit(".", 1)[1] for name in result["models"].values()}
    assert names == {"FlungModel" if family == "flung" else "NemotronLabsSigmaModel"}
    for name in ("port", "comparison"):
        assert records[name]["publisher_named"]["models"] == result["models"]
    assert records["comparison"]["port"]["sha256"] == result["records"]["port"]
    for name in ("port", "comparison"):
        digest = entry.tool.v.file_sha256(output / f"{name}.json")
        assert result["records"][name] == digest
    assert str(tmp_path) not in json.dumps(records)

    # The same port against a record with one changed value of a generation.
    reference = _reference(family)
    run = next(iter(reference["generation"].values()))
    calls = run["calls"] if family == "flung" else run["steps"]
    calls[-1]["logits"]["sha256"] = "0" * 64
    port = {**records["port"], "kind": "port"}
    del port["publisher_named"]
    judged = entry.tool.v.judge(reference, port, tiny=True)
    changed = judged["summary"]["overall"]
    assert changed["failed"] >= 1 and changed["judged"] == count
    assert compare_8b.overall_verdict(changed, result["entrance"]) == "fail"


@pytest.mark.recorded_environment
@pytest.mark.parametrize("family", FAMILIES)
def test_a_changed_weight_fails_the_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    _skip_in_another_environment(family)
    load = compare_8b.load_publisher_named
    name = HELD[family]

    def changed(*args: Any, **options: Any) -> Any:
        model, loaded = load(*args, **options)
        with torch.no_grad():
            model.get_parameter(name).view(-1)[0] += 1
        return model, loaded

    monkeypatch.setattr(compare_8b, "load_publisher_named", changed)
    output = tmp_path / "output"
    command = [family, "--tiny", "--reference", str(FIXTURES[family])]
    assert compare_8b.main([*command, "--output", str(output)]) == 1
    records = _records(output)
    assert records["publisher_named"]["verdict"] == "fail"
    # The files are right; what the model computes is not.
    assert records["publisher_named"]["entrance_summary"]["failed"] == 0
    comparison = records["comparison"]
    failed = {
        section: [i["item"] for i in comparison[section] if i["verdict"] == "fail"]
        for section in ("checks", "network", "generation")
    }
    assert any(item.startswith("checks/tensors") for item in failed["checks"])
    assert failed["network"] and failed["generation"]


def test_another_environment_skips_and_names_what_differs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for family in FAMILIES:
        v = compare_8b.FAMILIES[family].tool.v
        recorded = copy.deepcopy(_reference(family)["environment"])
        monkeypatch.setattr(v, "environment", lambda _, found=recorded: found)
        _skip_in_another_environment(family)
        recorded["cpu_capability"] = "another"
        with pytest.raises(pytest.skip.Exception, match="cpu_capability: recorded"):
            _skip_in_another_environment(family)
