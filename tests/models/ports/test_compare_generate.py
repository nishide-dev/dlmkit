"""``compare_generate.py`` and the comparison of ``test_published_generation.py``
proven on tiny models on the CPU: the arguments ``generate`` is given are those
of every registered run, equal outputs pass, and a changed token, count, weight
or a run that raises does not. Nothing here uses a GPU or the published
weights."""

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from dlmkit.models import FlungModel, NemotronLabsSigmaModel
from tests.models.ports import compare_generate as tool
from tests.models.ports import published_gate as base
from tests.models.ports import registered_records
from tests.models.ports import test_published_generation as samplers
from tests.models.ports.progress import ProgressLog
from tests.models.ports.test_8b_validation import (
    FIXTURES,
    _skip_in_another_environment,
)
from tests.support.published_layouts import tiny_model

LAYOUTS = {
    "llada-8b-instruct": "llada",
    "dream-v0-instruct-7b": "dream",
    "diffucoder-7b-cpgrpo": "dream",
}
BUILDERS = {
    "llada-8b-instruct": samplers.llada_sampler,
    "dream-v0-instruct-7b": samplers.dream_sampler,
    "diffucoder-7b-cpgrpo": samplers.diffucoder_sampler,
}
SECRET = "/a/path/that/must/not/be/written"


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _recorded(name: str) -> dict[str, Any]:
    path = base.REFERENCES / f"{name}.generation.json"
    return json.loads(path.read_text())


# --- the arguments ------------------------------------------------------------------


@pytest.mark.parametrize("name", tool.RECORDED)
def test_every_option_of_the_recorded_runs_has_an_argument(name: str) -> None:
    """The settings of the sampler that the comparison of the samplers builds
    are those of the sampler that ``generate`` builds from the arguments."""
    model: Any = tiny_model(LAYOUTS[name], seed=1)
    arguments_of = tool.recorded_arguments(name)
    runs = _recorded(name)["runs"]
    assert [run["name"] for run in runs] == samplers.RUNS[name]
    for run in runs:
        expected, length = BUILDERS[name](run["options"])
        arguments = arguments_of(run["options"])
        assert arguments.pop("max_new_tokens", 128) == length
        found = model.default_sampler(**arguments)
        ours, theirs = vars(found).copy(), vars(expected).copy()
        if name.startswith("llada"):
            # The whole generation as one block is None or its length.
            blocks = [s.pop("block_length") or length for s in (ours, theirs)]
            assert blocks[0] == blocks[1]
        assert ours == theirs, run["name"]


def test_an_option_without_an_argument_is_refused() -> None:
    with pytest.raises(ValueError, match="output_history"):
        tool.dream_arguments({"steps": 4, "output_history": True}, 1e-3)
    with pytest.raises(ValueError, match="time_schedule"):
        tool.sigma_arguments({"time_schedule": "linear"})
    assert tool.sigma_arguments({"time_schedule": "log_snr", "sampler": "ddim"}) == {
        "transition": "ddim"
    }


# --- the recorded runs --------------------------------------------------------------


@pytest.fixture(scope="module", params=tool.RECORDED)
def small(request: pytest.FixtureRequest) -> dict[str, Any]:
    """A tiny model under a registered name, with a record of small runs
    under the registered names and options, made by the samplers."""
    name: str = request.param
    model: Any = tiny_model(LAYOUTS[name], seed=1)
    method = model.default_method()
    generator = torch.Generator().manual_seed(3)
    low = min(model.config.mask_token_id, model.config.vocab_size - 1)
    ids = torch.randint(0, low, (2, 6), generator=generator)
    lengths = "gen_length" if name.startswith("llada") else "max_new_tokens"
    runs = []
    for run in _recorded(name)["runs"]:
        options = {**run["options"], "steps": 4, lengths: 8}
        if name.startswith("llada"):
            blocks = run["options"].get("block_length") != run["options"].get(lengths)
            options["block_length"] = 4 if blocks else 8
        mask = torch.ones_like(ids)
        if any(0 in row for row in run["attention_mask"]):
            mask[1, :2] = 0
        sampler, new = BUILDERS[name](options)
        out = sampler.sample(
            model,
            method=method,
            prompt_ids=ids,
            attention_mask=mask,
            seq_len=ids.shape[1] + new,
            generator=torch.Generator().manual_seed(run["seed"] or 0),
        )
        runs.append(
            {
                "name": run["name"],
                "seed": run["seed"],
                "options": options,
                "input_ids": ids.tolist(),
                "attention_mask": mask.tolist(),
                "output_ids": out.tokens.tolist(),
            }
        )
    return {
        "name": name,
        "model": model,
        "logits": _identity(model, ids),
        "generation": {"runs": runs},
    }


def _identity(model: Any, ids: torch.Tensor) -> dict[str, Any]:
    shift = getattr(model.config, "shift_logits", None)
    if shift is not None:
        model.config.shift_logits = False
    with torch.no_grad():
        logits = model(input_ids=ids).logits
    if shift is not None:
        model.config.shift_logits = shift
    entry = {"dtype": "float32", "sha256": base.tensor_sha256(logits)}
    return {
        "inputs": {tool.IDENTITY: {"input_ids": ids.tolist()}},
        "logits": {tool.IDENTITY: entry},
    }


def _items(small: dict[str, Any], generation: Any = None) -> list[dict[str, Any]]:
    record = small["generation"] if generation is None else generation
    return tool.recorded_items(small["name"], small["model"], small["logits"], record)


def test_generate_gives_the_recorded_runs(small: dict[str, Any]) -> None:
    items = _items(small)
    assert [item["item"] for item in items] == tool.recorded_plan(small["name"])
    assert [i for i in items if i["verdict"] != "pass"] == []
    assert tool.verdict_of(items) == "pass"


@pytest.mark.parametrize("form", ["loop", "step"])
def test_the_samplers_comparison_finds_a_changed_token(
    small: dict[str, Any], form: str
) -> None:
    name, model = small["name"], small["model"]
    runs = copy.deepcopy(small["generation"]["runs"])
    arguments = (model, model.default_method(), runs, BUILDERS[name], form, "cpu")
    assert samplers.differing_runs(*arguments) == []
    runs[1]["output_ids"][0][-1] ^= 1
    (failure,) = samplers.differing_runs(*arguments)
    assert failure.startswith(f"{runs[1]['name']}: tokens differ")


def test_a_changed_token_fails_its_run_only(small: dict[str, Any]) -> None:
    generation = copy.deepcopy(small["generation"])
    changed = generation["runs"][2]
    changed["output_ids"][1][-1] ^= 1
    items = _items(small, generation)
    failed = [item for item in items if item["verdict"] != "pass"]
    assert [item["item"] for item in failed] == [f"generate/{changed['name']}"]
    assert failed[0]["checks"]["token_ids_equal"] is False
    assert failed[0]["first_differing_token"] == [1, 13]
    assert tool.verdict_of(items) == "fail"


def test_an_output_of_another_length_fails(small: dict[str, Any]) -> None:
    generation = copy.deepcopy(small["generation"])
    for row in generation["runs"][0]["output_ids"]:
        row.pop()
    assert _items(small, generation)[1]["verdict"] == "fail"


def test_another_model_than_the_records_generates_nothing(
    small: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    logits = copy.deepcopy(small["logits"])
    logits["logits"][tool.IDENTITY]["sha256"] = "0" * 64

    def called(*_: Any, **__: Any) -> None:
        raise AssertionError("generated")

    monkeypatch.setattr(tool, "recorded_item", called)
    items = tool.recorded_items(
        small["name"], small["model"], logits, small["generation"]
    )
    assert items[0]["verdict"] == "fail"
    assert {item["verdict"] for item in items[1:]} == {"not_run"}
    assert tool.verdict_of(items) == "fail"


def test_a_run_that_raises_is_not_run(
    small: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    item_of = tool.recorded_item
    broken = small["generation"]["runs"][1]["name"]

    def raising(model: Any, run: Any, arguments_of: Any) -> Any:
        if run["name"] == broken:
            raise RuntimeError(SECRET)
        return item_of(model, run, arguments_of)

    monkeypatch.setattr(tool, "recorded_item", raising)
    items = _items(small)
    assert [i["item"] for i in items if i["verdict"] == "not_run"] == [
        f"generate/{broken}"
    ]
    assert tool.verdict_of(items) == "not_run"
    assert SECRET not in json.dumps(items)


def test_a_record_without_a_registered_run_is_refused(small: dict[str, Any]) -> None:
    generation = {"runs": small["generation"]["runs"][:-1]}
    with pytest.raises(SystemExit, match="registered runs"):
        _items(small, generation)


# --- FLUNG and Sigma ----------------------------------------------------------------


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def _run_tiny(family: str, reference: Path, output: Path) -> tuple[int, dict[str, Any]]:
    command = [family, "--tiny", "--reference", str(reference)]
    status = tool.main([*command, "--output", str(output)])
    return status, json.loads(output.read_text())


# The publishers' tiny records hold bit for bit in the environment they were
# recorded in only.
@pytest.mark.recorded_environment
@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("family", tool.FAMILIES)
def test_generate_gives_the_publishers_tiny_runs_and_a_changed_record_fails(
    tmp_path: Path, family: str
) -> None:
    _skip_in_another_environment(family)
    status, result = _run_tiny(family, FIXTURES[family], tmp_path / "result.json")
    assert (status, result["verdict"]) == (0, "pass")
    names = [item["item"] for item in result["items"]]
    assert names == tool.FAMILIES[family][1](True)
    assert str(tmp_path) not in json.dumps(result)

    # One changed token of the first run, one count too many of the second.
    reference = json.loads(FIXTURES[family].read_text())
    first, second = list(reference["generation"].values())[:2]
    if family == "flung":
        first["result"]["ids"][0] ^= 1
        first["result"]["reply_ids"][0] ^= 1
        second["calls"].append(second["calls"][-1])
    else:
        first["tokens"][0] ^= 1
        second["nfe"] += 1
    changed = tmp_path / "reference.json"
    changed.write_text(json.dumps(reference))
    status, result = _run_tiny(family, changed, tmp_path / "changed.json")
    assert (status, result["verdict"]) == (1, "fail")
    failed = [item for item in result["items"] if item["verdict"] != "pass"]
    assert [item["item"] for item in failed] == names[:2]
    assert failed[0]["checks"]["token_ids_equal"] is False
    assert failed[1]["checks"]["token_ids_equal"] is True


@pytest.mark.recorded_environment
@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize(
    ("family", "model_class"),
    [("flung", FlungModel), ("sigma", NemotronLabsSigmaModel)],
)
def test_a_generate_that_raises_leaves_no_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, model_class: Any
) -> None:
    _skip_in_another_environment(family)

    def raising(*_: Any, **__: Any) -> None:
        raise RuntimeError(SECRET)

    monkeypatch.setattr(model_class, "generate", raising)
    status, result = _run_tiny(family, FIXTURES[family], tmp_path / "result.json")
    assert (status, result["verdict"]) == (1, "not_run")
    assert SECRET not in json.dumps(result)


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("kind", [RuntimeError, SystemExit])
def test_the_items_judged_before_a_failed_loading_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: type[BaseException]
) -> None:
    """The first of the two checkpoints is judged (one run of it fails); the
    second cannot be loaded, by an error or by a refusal."""
    monkeypatch.setattr(tool.sigma, "check_against_reference", lambda *_: None)
    load = tool._sigma_model
    second = tool.sigma.v.CHECKPOINTS[1]

    def loading(checkpoint: Any, *args: Any) -> Any:
        if checkpoint is second:
            raise kind(SECRET)
        return load(checkpoint, *args)

    judged = {
        run.name: "fail" if index == 0 else "pass"
        for index, run in enumerate(tool.sigma.v.RUNS)
        if run.checkpoint is not second
    }

    def item(model: Any, run: Any, *_: Any) -> dict[str, Any]:
        return tool.judged(
            f"generate/{run.name}", {"equal": judged[run.name] == "pass"}
        )

    monkeypatch.setattr(tool, "_sigma_model", loading)
    monkeypatch.setattr(tool, "sigma_item", item)
    status, result = _run_tiny("sigma", FIXTURES["sigma"], tmp_path / "result.json")
    assert (status, result["verdict"]) == (1, "fail")
    found = {i["item"]: i for i in result["items"]}
    assert list(found) == tool.sigma_plan(True)
    assert len(judged) == 4
    for run in tool.sigma.v.RUNS:
        kept = found[f"generate/{run.name}"]
        assert kept["verdict"] == judged.get(run.name, "not_run")
        if run.checkpoint is second:
            assert kept["error"]["type"] == f"builtins.{kind.__name__}"
    assert SECRET not in json.dumps(result)


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("family", tool.FAMILIES)
def test_a_published_run_reads_the_registered_record_only(
    monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    def run() -> None:
        tool.run_family(family, FIXTURES[family], False, ProgressLog())

    v = tool.FAMILIES[family][0].v
    parse = v.parse_record
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def of_another_commit(*args: Any) -> dict[str, Any]:
        record = parse(*args)
        record["code"]["commit"] = "b" * 40
        return record

    monkeypatch.setattr(v, "parse_record", of_another_commit)
    with pytest.raises(SystemExit, match="not the registered record"):
        run()
    identity = registered_records.identity_of(FIXTURES[family].read_bytes())
    monkeypatch.setattr(
        registered_records, "registered_reference", {v.NAME: identity}.__getitem__
    )
    # The refusal that comes next: a published run needs a GPU.
    with pytest.raises(SystemExit, match="one GPU"):
        run()


@pytest.mark.usefixtures("offline")
def test_a_failed_loading_of_the_only_checkpoint_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def loading(*_: Any, **__: Any) -> Any:
        raise RuntimeError(SECRET)

    monkeypatch.setattr(tool.flung, "check_against_reference", lambda *_: None)
    monkeypatch.setattr(tool.flung, "load_port", loading)
    status, result = _run_tiny("flung", FIXTURES["flung"], tmp_path / "result.json")
    assert (status, result["verdict"]) == (1, "not_run")

    name = tool.RECORDED[0]
    monkeypatch.setattr(tool, "read_complete", loading)
    monkeypatch.setattr(tool, "environment", lambda _: {})
    monkeypatch.setattr(tool, "check_environment", lambda *_: None)
    made = tool.run_recorded(name, tmp_path, ProgressLog())
    assert [item["item"] for item in made["items"]] == tool.recorded_plan(name)
    for items in (result["items"], made["items"]):
        assert {item["verdict"] for item in items} == {"not_run"}
        assert all(item["error"]["type"] == "builtins.RuntimeError" for item in items)
        assert SECRET not in json.dumps(items)


@pytest.mark.usefixtures("offline")
def test_an_interrupted_comparison_is_final_with_what_it_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted in the second run, and started again with the same output."""
    monkeypatch.setattr(tool.sigma, "check_against_reference", lambda *_: None)
    output = tmp_path / "result.json"
    plan = tool.sigma_plan(True)
    called: list[str] = []

    def item(model: Any, run: Any, *_: Any) -> dict[str, Any]:
        called.append(f"generate/{run.name}")
        if len(called) == 2:
            raise KeyboardInterrupt
        return tool.judged(called[-1], {"equal": False})

    monkeypatch.setattr(tool, "sigma_item", item)
    with pytest.raises(KeyboardInterrupt):
        _run_tiny("sigma", FIXTURES["sigma"], output)
    assert not output.exists()

    def never(*_: Any, **__: Any) -> None:
        raise AssertionError("run again")

    # Neither the environment nor the files are needed for the report.
    monkeypatch.setattr(tool, "sigma_item", never)
    monkeypatch.setattr(tool, "_sigma_model", never)
    monkeypatch.setattr(tool, "run_family", never)
    status, result = _run_tiny("sigma", FIXTURES["sigma"], output)
    assert (status, result["verdict"]) == (1, "fail")
    assert "an item was judged" in result["interrupted"]
    assert [i["name"] for i in result["items"]] == plan
    assert [i["verdict"] for i in result["items"]] == ["fail", *["not_run"] * 5]


@pytest.mark.usefixtures("offline")
def test_a_start_that_judged_nothing_may_be_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tool.sigma, "check_against_reference", lambda *_: None)
    monkeypatch.setattr(
        tool, "sigma_item", lambda _, run, *__: tool.judged(f"generate/{run.name}", {})
    )
    output = tmp_path / "result.json"
    load = tool._sigma_model

    def loading(error: type[BaseException]) -> Any:
        def raising(*_: Any) -> None:
            raise error(SECRET)

        return raising

    monkeypatch.setattr(tool, "_sigma_model", loading(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        _run_tiny("sigma", FIXTURES["sigma"], output)
    monkeypatch.setattr(tool, "_sigma_model", loading(torch.OutOfMemoryError))
    _, result = _run_tiny("sigma", FIXTURES["sigma"], output)
    assert len(result["attempts"]) == 1
    output.rename(tmp_path / "result.1.json")
    monkeypatch.setattr(tool, "_sigma_model", loading(OSError))
    _run_tiny("sigma", FIXTURES["sigma"], output)
    output.rename(tmp_path / "result.2.json")

    # An error of the loading is final, unless its cause is named.
    _, result = _run_tiny("sigma", FIXTURES["sigma"], output)
    assert "raised an error" in result["interrupted"]
    output.rename(tmp_path / "result.3.json")
    monkeypatch.setattr(tool, "_sigma_model", load)
    command = ["sigma", "--tiny", "--reference", str(FIXTURES["sigma"])]
    command += ["--output", str(output), "--external-failure", "a lost mount"]
    assert tool.main(command) == 1
    result = json.loads(output.read_text())
    assert {i["verdict"] for i in result["items"]} == {"fail"}
    causes = [a["named_external_by_the_operator"] for a in result["attempts"]]
    assert causes == [[], [], ["a lost mount"]]
    assert SECRET not in json.dumps(result)


def test_the_published_plans_are_the_registered_ones() -> None:
    assert [len(tool.recorded_plan(name)) for name in tool.RECORDED] == [9, 9, 10]
    assert len(tool.flung_plan(False)) == 8
    assert tool.sigma_plan(False) == [
        f"generate/{group}.{prompt}"
        for group in ("G1", "G2", "G3")
        for prompt in ("chat", "code")
    ]


# --- the verdict and the refusals ---------------------------------------------------


def test_the_items_are_the_planned_ones() -> None:
    passed = tool.judged("a", {"x": True})
    assert passed["verdict"] == "pass"
    assert tool.judged("a", {})["verdict"] == "fail"
    assert tool.judged("a", {"x": True, "y": False})["verdict"] == "fail"
    items = tool.completed(["a", "b"], [passed])
    assert [item["verdict"] for item in items] == ["pass", "not_run"]
    assert tool.verdict_of(items) == "not_run"
    assert tool.verdict_of([]) == "not_run"
    for found in ([passed, passed], [tool.judged("c", {"x": True})]):
        with pytest.raises(RuntimeError):
            tool.completed(["a", "b"], found)


def test_another_environment_than_the_records_is_refused() -> None:
    record = {"torch": "2.15.0", "gpu": "a", "cuda": "13.2", "cudnn": 1}
    tool.check_environment({**record, "torch": "2.15.0+cu132"}, record)
    for field in tool.SAME_ENVIRONMENT:
        with pytest.raises(SystemExit, match=field):
            tool.check_environment({**record, field: "other"}, record)


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("change", ["output", "tree", "gpu", "online"])
def test_what_is_refused_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    def loaded(*_: Any, **__: Any) -> None:
        raise AssertionError("loaded")

    state = {"commit": "0" * 40, "clean": change != "tree"}
    monkeypatch.setattr(tool.sigma.v, "code_state", lambda: state)
    monkeypatch.setattr(tool, "check_versions", lambda: None)
    monkeypatch.setattr(tool, "run_recorded", loaded)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if change == "online":
        monkeypatch.delenv("HF_HUB_OFFLINE")
    output = tmp_path / "result.json"
    if change == "output":
        output.write_text("{}")
    match = {
        "output": "the output exists",
        "tree": "differs from its commit|clean",
        "gpu": "needs one GPU",
        "online": "HF_HUB_OFFLINE",
    }[change]
    command = ["recorded", "--checkpoint", tool.RECORDED[0], "--weights", "x"]
    with pytest.raises(SystemExit, match=match):
        tool.main([*command, "--output", str(output)])


def test_other_releases_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "locked_versions", lambda: {"torch": "0.0.1"})
    with pytest.raises(SystemExit, match="torch"):
        tool.check_versions()
