"""The FLUNG / MDLM comparison's script on the CPU: the rows, the
schedule, the arms' models, training that continues from its checkpoint,
seeded sampling that fills in missing chunks, scoring, the single judgement,
the probe and the smoke test. Tiny random models, random rows and the tiny
stand-in scorer of the evaluation tests; no network."""

import importlib.util
import itertools
import json
import math
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "flung_mdlm_owt" / "run.py"
CPU = torch.device("cpu")

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("flung_mdlm_owt_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(run: ModuleType) -> dict[str, Any]:
    return run.smoke_config(
        run.CONFIG,
        vocab_size=257,
        max_length=16,
        steps=4,
        sequence_length=8,
        num_samples=4,
        chunk_size=2,
        sampling_steps=3,
    )


def _rows() -> torch.Tensor:
    return torch.randint(0, 257, (16, 8), generator=torch.Generator().manual_seed(0))


def test_the_rows_are_one_stream_cut_to_length(run: ModuleType) -> None:
    rows = run.pack([[1, 2, 3], [4], [5, 6]], eos=0, length=3)
    assert rows.tolist() == [[1, 2, 3], [0, 4, 0], [5, 6, 0]]
    assert run.pack([[1, 2, 3, 4]], eos=0, length=3).tolist() == [[1, 2, 3]]
    drawn = run.draw_rows(torch.arange(20).view(10, 2), 4, seed=1)
    assert drawn.shape == (4, 2)
    assert torch.equal(drawn, run.draw_rows(torch.arange(20).view(10, 2), 4, seed=1))
    assert drawn[:, 0].tolist() == sorted(drawn[:, 0].tolist())
    with pytest.raises(ValueError, match="cannot draw 11 of 10"):
        run.draw_rows(torch.arange(20).view(10, 2), 11, seed=1)


def test_the_schedule_warms_up_holds_and_decays(run: ModuleType) -> None:
    training = {
        "learning_rate": 1.0,
        "warmup_fraction": 0.1,
        "decay_fraction": 0.2,
    }
    rates = [run.learning_rate(step, training, 100) for step in range(100)]
    assert rates[0] == pytest.approx(0.1)
    assert rates[9] == pytest.approx(1.0)
    assert rates[10:80] == [1.0] * 70
    assert rates[80] == pytest.approx(1.0)
    assert rates[99] == pytest.approx(1 / 20)
    assert all(a >= b for a, b in itertools.pairwise(rates[80:]))


def test_the_arms_are_the_registered_presets(run: ModuleType) -> None:
    from dlmkit.functional.gaussian import decodability_boundary
    from dlmkit.models import EmbeddingRepresentationConfig

    flung = run.arm_config("flung", run.CONFIG)
    representation = flung.representation
    assert isinstance(representation, EmbeddingRepresentationConfig)
    assert (representation.vocab_size, representation.embedding_dim) == (50257, 768)
    assert representation.row_norm == 1.2 and representation.unit_norm_init is True
    boundary = decodability_boundary(1.2, 50257, 768)
    mean = flung.objective["time_sampler"]["mean"]
    assert mean == pytest.approx(
        torch.logit(torch.tensor(boundary, dtype=torch.float64)).item()
    )
    assert flung.sampler == run.CONFIG["arms"]["flung"]["sampler"]
    mdlm = run.arm_config("mdlm", run.CONFIG)
    assert mdlm.network.vocab_size == 50258
    assert (mdlm.network.hidden_size, mdlm.network.num_layers) == (768, 12)
    assert (flung.network.hidden_size, flung.network.num_layers) == (768, 12)
    assert mdlm.sampler == run.CONFIG["arms"]["mdlm"]["sampler"]


@needs_git
def test_training_continues_from_its_checkpoint(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(run)
    options = run.TINY_NETWORK
    whole = run.train(
        "flung",
        _rows(),
        tmp_path / "whole",
        config=config,
        device=CPU,
        root=ROOT,
        network_options=options,
    )
    assert whole["steps"] == 4
    step = run.train_step

    def failing(*args: Any, **kwargs: Any) -> float:
        if kwargs["step"] == 3:
            raise RuntimeError("interrupted")
        return step(*args, **kwargs)

    monkeypatch.setattr(run, "train_step", failing)
    with pytest.raises(RuntimeError, match="interrupted"):
        run.train(
            "flung",
            _rows(),
            tmp_path / "parts",
            config=config,
            device=CPU,
            root=ROOT,
            network_options=options,
        )
    assert not (tmp_path / "parts" / "flung" / "train.json").exists()
    # Lines past the checkpoint (step 2), one of them cut off, as a run
    # stopped between a log line and the next checkpoint would leave.
    log = tmp_path / "parts" / "flung" / "log.jsonl"
    log.write_text('{"step": 3, "loss": 1.0}\n{"step": 4, "lo')
    monkeypatch.setattr(run, "train_step", step)
    run.train(
        "flung",
        _rows(),
        tmp_path / "parts",
        config=config,
        device=CPU,
        root=ROOT,
        network_options=options,
    )
    from safetensors.torch import load_file

    first = load_file(tmp_path / "whole" / "flung" / "final" / "model.safetensors")
    second = load_file(tmp_path / "parts" / "flung" / "final" / "model.safetensors")
    assert first.keys() == second.keys()
    assert all(torch.equal(first[key], second[key]) for key in first)
    assert log.read_text() == (tmp_path / "whole" / "flung" / "log.jsonl").read_text()


def _train(
    run: ModuleType, out: Path, config: dict[str, Any], arm: str = "mdlm"
) -> Any:
    """Train an arm on ``_rows()``, with their data record written first."""
    if not (out / "data" / "data.json").exists():
        rows = _rows()
        run.save_rows(out / "data", config["data"], rows, rows[:4], held_out_rows=4)
    return run.train(
        arm,
        _rows(),
        out,
        config=config,
        device=CPU,
        root=ROOT,
        network_options=run.TINY_NETWORK,
    )


@needs_git
def test_the_first_log_line_may_precede_the_first_checkpoint(
    run: ModuleType, tmp_path: Path
) -> None:
    config = _config(run)
    config["training"]["checkpoint_every"] = 1000
    _train(run, tmp_path, config)
    lines = (tmp_path / "mdlm" / "log.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in lines] == [4]
    assert (tmp_path / "mdlm" / "checkpoint.pt").is_file()


@needs_git
def test_a_checkpoint_of_another_configuration_is_refused(
    run: ModuleType, tmp_path: Path
) -> None:
    config = _config(run)
    (tmp_path / "mdlm").mkdir()
    torch.save({"train_sha256": "0" * 64}, tmp_path / "mdlm" / "checkpoint.pt")
    with pytest.raises(SystemExit, match="remove it to make it again"):
        _train(run, tmp_path, config)


@needs_git
def test_a_finished_arm_is_reused_only_under_its_configuration(
    run: ModuleType, tmp_path: Path
) -> None:
    config = _config(run)
    record = _train(run, tmp_path, config)
    assert _train(run, tmp_path, config) == record
    changed = _config(run)
    changed["training"]["learning_rate"] = 1e-3
    with pytest.raises(SystemExit, match="under another configuration"):
        _train(run, tmp_path, changed)
    with pytest.raises(SystemExit, match="under another configuration"):
        run.train(
            "mdlm",
            _rows() + 1,
            tmp_path,
            config=config,
            device=CPU,
            root=ROOT,
            network_options=run.TINY_NETWORK,
        )
    weights = tmp_path / "mdlm" / "final" / "model.safetensors"
    weights.write_bytes(weights.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="its model differs from its record"):
        _train(run, tmp_path, config)


@needs_git
def test_the_saved_configuration_is_part_of_the_model(
    run: ModuleType, tmp_path: Path
) -> None:
    config = _config(run)
    _train(run, tmp_path, config)
    saved = tmp_path / "mdlm" / "final" / "config.json"
    saved.write_text(saved.read_text().replace("{", '{"extra": 1, ', 1))
    with pytest.raises(SystemExit, match="its model differs from its record"):
        _train(run, tmp_path, config)
    with pytest.raises(SystemExit, match="its model differs from its record"):
        run.sample("mdlm", tmp_path, config=config, device=CPU)


@needs_git
def test_sampling_refuses_a_model_trained_under_other_settings(
    run: ModuleType, tmp_path: Path
) -> None:
    config = _config(run)
    _train(run, tmp_path, config)
    changed = _config(run)
    changed["training"]["learning_rate"] = 1e-3
    with pytest.raises(SystemExit, match="under another configuration"):
        run.sample("mdlm", tmp_path, config=changed, device=CPU)
    other = _rows() + 1
    run.save_rows(tmp_path / "data", config["data"], other, other[:4], held_out_rows=4)
    with pytest.raises(SystemExit, match="trained from other rows"):
        run.sample("mdlm", tmp_path, config=config, device=CPU)


def _poisoned(model: Any) -> Any:
    """``model`` with every gradient of its first parameter made infinite,
    the loss staying finite."""
    parameter = next(model.parameters())
    parameter.register_hook(lambda grad: torch.full_like(grad, math.inf))
    return model


def test_a_non_finite_gradient_stops_before_the_step(run: ModuleType) -> None:
    config = _config(run)
    model = _poisoned(run.build_model("mdlm", config, 0, **run.TINY_NETWORK))
    optimizer = run.make_optimizer(model, config["training"])
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with pytest.raises(FloatingPointError, match="nothing was stepped"):
        run.train_step(
            model,
            optimizer,
            _rows()[:4],
            step=0,
            training=config["training"],
            max_steps=4,
            device=CPU,
        )
    after = model.state_dict()
    assert all(torch.equal(before[name], after[name]) for name in before)
    assert not optimizer.state


@needs_git
def test_a_non_finite_gradient_writes_no_checkpoint(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(run)
    build = run.build_model
    monkeypatch.setattr(run, "build_model", lambda *a, **k: _poisoned(build(*a, **k)))
    with pytest.raises(FloatingPointError, match="at step 0"):
        _train(run, tmp_path, config)
    assert not (tmp_path / "mdlm" / "checkpoint.pt").exists()


def test_the_log_is_cut_back_to_the_step_it_continues_from(
    run: ModuleType, tmp_path: Path
) -> None:
    log = tmp_path / "log.jsonl"
    lines = [json.dumps({"step": step, "loss": 1.0}) + "\n" for step in (1, 2, 3)]
    log.write_text("".join(lines) + '{"step": 4, "lo')
    run.trim_log(log, 2)
    assert log.read_text() == "".join(lines[:2])
    run.trim_log(log, 0)
    assert log.read_text() == ""
    run.trim_log(tmp_path / "missing.jsonl", 3)
    assert not (tmp_path / "missing.jsonl").exists()


@pytest.mark.parametrize("steps", [None, 0, -4, 2.5, True])
def test_training_refuses_a_step_count_that_is_not_positive(
    run: ModuleType, tmp_path: Path, steps: object
) -> None:
    config = _config(run)
    config["training"]["max_steps"] = steps
    with pytest.raises(SystemExit, match="max_steps"):
        run.train("mdlm", _rows(), tmp_path, config=config, device=CPU, root=ROOT)


def test_rows_of_another_data_configuration_are_refused(
    run: ModuleType, tmp_path: Path
) -> None:
    rows = _rows()
    data = run.CONFIG["data"]
    run.save_tensors(tmp_path / "data" / "train.pt", rows)
    run.write_json(
        tmp_path / "data" / "data.json",
        {
            "data_sha256": run.config_sha256(data),
            "train_sha256": run.tokens_sha256(rows),
        },
    )
    assert torch.equal(run.load_rows(tmp_path, "train", data)[0], rows)
    with pytest.raises(SystemExit, match="another data configuration"):
        run.load_rows(tmp_path, "train", {**data, "train_documents": 5})
    run.save_tensors(tmp_path / "data" / "train.pt", rows + 1)
    with pytest.raises(SystemExit, match="differ from their record"):
        run.load_rows(tmp_path, "train", data)


@needs_git
def test_sampling_fills_in_missing_chunks_with_the_same_tokens(
    run: ModuleType, tmp_path: Path
) -> None:
    config = _config(run)
    _train(run, tmp_path, config)
    assert run.sample("mdlm", tmp_path, config=config, device=CPU) == 2
    path = tmp_path / "mdlm" / "samples" / "chunk-1.pt"
    first = torch.load(path)["tokens"]
    assert first.shape == (2, 8)
    path.unlink()
    assert run.sample("mdlm", tmp_path, config=config, device=CPU) == 1
    assert torch.equal(torch.load(path)["tokens"], first)
    assert run.sample("mdlm", tmp_path, config=config, device=CPU) == 0
    changed = _config(run)
    changed["arms"]["mdlm"]["sampler"]["time_grid"]["num_steps"] = 5
    with pytest.raises(SystemExit, match="under other settings"):
        run.sample("mdlm", tmp_path, config=changed, device=CPU)


@needs_git
def test_scores_are_reused_only_for_their_ids_and_settings(
    run: ModuleType, tmp_path: Path
) -> None:
    config = _config(run)
    for arm in ("flung", "mdlm"):
        _train(run, tmp_path, config, arm)
        run.sample(arm, tmp_path, config=config, device=CPU)
    scorer = run.stand_in_scorer(ROOT)
    reference = _rows()[:4]
    assert run.score(tmp_path, scorer, config=config, reference=reference) == 6
    assert run.score(tmp_path, scorer, config=config, reference=reference) == 0
    with pytest.raises(SystemExit, match="scored from other ids"):
        run.score(tmp_path, scorer, config=config, reference=reference + 1)
    changed = _config(run)
    changed["scoring"]["eos_targets"] = "exclude"
    with pytest.raises(SystemExit, match="under other settings"):
        run.judge(tmp_path, config=changed, reference=reference)
    retrained = _config(run)
    retrained["training"]["learning_rate"] = 1e-3
    with pytest.raises(SystemExit, match="under another configuration"):
        run.judge(tmp_path, config=retrained, reference=reference)
    path = tmp_path / "mdlm" / "samples" / "chunk-0.pt"
    chunk = torch.load(path)
    torch.save({**chunk, "sample_sha256": "0" * 64}, path)
    with pytest.raises(SystemExit, match="sampled from another model"):
        run.score(tmp_path, scorer, config=config, reference=reference)


def test_scoring_refuses_an_id_outside_the_vocabulary(run: ModuleType) -> None:
    scorer = run.stand_in_scorer(ROOT)
    tokens = torch.tensor([[1, 2, 257]])
    with pytest.raises(ValueError, match=r"outside \[0, 257\)"):
        run.score_tokens(scorer, tokens, _config(run)["scoring"], 257)


def test_the_scores_are_the_scorers(run: ModuleType) -> None:
    from dlmkit.evaluation import generative_perplexity

    scorer = run.stand_in_scorer(ROOT)
    scoring = _config(run)["scoring"]
    tokens = _rows()[:3]
    values = run.score_tokens(scorer, tokens, scoring, 257)
    texts = [
        scorer.tokenizer.decode(row.tolist(), skip_special_tokens=False)
        for row in tokens
    ]
    direct = generative_perplexity(
        scorer,
        texts,
        eos_targets="first",
        reduction="tokens",
        max_length=16,
        truncation="allow",
    )
    assert run.rule.gen_ppl(values["nll_sum"], values["scored_tokens"]) == (
        pytest.approx(direct.perplexity, rel=1e-6)
    )


def test_the_probe_times_both_parts(run: ModuleType) -> None:
    config = _config(run)
    config["training"].update(probe_steps=2, probe_warmup_steps=1)
    record = run.probe("flung", config=config, device=CPU, **run.TINY_NETWORK)
    assert record["step_seconds"] > 0 and record["sampling_chunk_seconds"] > 0
    assert record["environment"]["device"] == "cpu"


def test_the_suggestion_keeps_the_margin_and_is_never_zero(run: ModuleType) -> None:
    records = [{"step_seconds": 0.5}, {"step_seconds": 0.25}]
    # The slower arm: 0.8 * 3600 / 0.5 = 5760 steps, rounded down to 5000.
    assert run.suggest_steps(records, 1000, 0.2, 1) == 5000
    assert run.suggest_steps(records, 1000, 0.0, 1) == 7000
    # Eight hours: 0.8 * 8 * 3600 / 0.5 = 46080 steps, rounded down to 46000.
    assert run.suggest_steps(records, 1000, 0.2, 8) == 46000
    with pytest.raises(SystemExit, match="nothing is suggested"):
        run.suggest_steps([{"step_seconds": 4.0}], 1000, 0.2, 1)


def test_the_data_command_names_the_extra_it_needs(run: ModuleType) -> None:
    import ast

    # pyarrow comes with the extra datasets; the script imports it only
    # inside the data functions, and the documented command installs it.
    tree = ast.parse(SCRIPT.read_text())
    top = [
        alias.name
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    ]
    top += [
        node.module
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module
    ]
    assert not any(name.startswith("pyarrow") for name in top)
    readme = (SCRIPT.parent / "README.md").read_text()
    command = (
        'RUN_DATA="uv run --locked --extra datasets python'
        ' experiments/flung_mdlm_owt/run.py"'
    )
    assert command in readme


def test_packing_in_batches_keeps_the_order_and_boundaries(run: ModuleType) -> None:
    documents = [[1, 2, 3], [4], [5, 6], [7, 8, 9, 10], [11]]
    whole = run.pack(documents, eos=0, length=3)
    for split in (1, 2, 3):
        batches = [documents[i : i + split] for i in range(0, len(documents), split)]
        assert torch.equal(run.pack_batches(batches, eos=0, length=3), whole)
    assert run.document_spans([3, 2, 4], 0, 4) == [(0, 0, 3), (1, 0, 1)]
    assert run.document_spans([3, 2, 4], 6, 3) == [(2, 1, 4)]
    with pytest.raises(ValueError, match="no documents"):
        run.document_spans([3, 2, 4], 8, 2)


@needs_git
def test_the_smoke_test_runs_the_whole_pipeline_once(
    run: ModuleType, tmp_path: Path
) -> None:
    judged = run.smoke(ROOT, tmp_path)
    assert judged == json.loads((tmp_path / "judgement.json").read_text())
    assert set(judged["arms"]) == {"flung", "mdlm"}
    assert judged["arms"]["flung"]["samples"] == 8
    assert judged["reference"]["samples"] == 8
    assert (tmp_path / "flung" / "train.json").is_file()
    head = run.commit(ROOT)
    assert judged["code"]["train"] == {"flung": head, "mdlm": head}
    assert judged["code"]["data"] == head and judged["code"]["scores"] == [head]
    with pytest.raises(SystemExit, match="already written"):
        run.judge(tmp_path, config=run.CONFIG, reference=torch.zeros(8, 16))
