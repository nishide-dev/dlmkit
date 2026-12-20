"""The FLUNG / MDLM comparison's script on the CPU: the rows, the
schedule, the arms' models, training that continues from its checkpoint,
seeded sampling that fills in missing chunks, scoring, the single judgement,
the probe and the smoke test. Tiny random models, random rows and the tiny
stand-in scorer of the evaluation tests; no network."""

import importlib.util
import itertools
import json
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


@needs_git
def test_a_checkpoint_of_another_configuration_is_refused(
    run: ModuleType, tmp_path: Path
) -> None:
    config = _config(run)
    torch.save({"config_sha256": "0" * 64}, (tmp_path / "x.pt"))
    (tmp_path / "mdlm").mkdir()
    shutil.move(tmp_path / "x.pt", tmp_path / "mdlm" / "checkpoint.pt")
    with pytest.raises(ValueError, match="another configuration"):
        run.train(
            "mdlm",
            _rows(),
            tmp_path,
            config=config,
            device=CPU,
            root=ROOT,
            network_options=run.TINY_NETWORK,
        )


def test_training_refuses_an_unfixed_step_count(
    run: ModuleType, tmp_path: Path
) -> None:
    config = _config(run)
    config["training"]["max_steps"] = None
    with pytest.raises(SystemExit, match="max_steps is not fixed"):
        run.train("mdlm", _rows(), tmp_path, config=config, device=CPU, root=ROOT)


@needs_git
def test_sampling_fills_in_missing_chunks_with_the_same_tokens(
    run: ModuleType, tmp_path: Path
) -> None:
    config = _config(run)
    run.train(
        "mdlm",
        _rows(),
        tmp_path,
        config=config,
        device=CPU,
        root=ROOT,
        network_options=run.TINY_NETWORK,
    )
    assert run.sample("mdlm", tmp_path, config=config, device=CPU) == 2
    first = torch.load(tmp_path / "mdlm" / "samples" / "chunk-1.pt")
    assert first.shape == (2, 8)
    (tmp_path / "mdlm" / "samples" / "chunk-1.pt").unlink()
    assert run.sample("mdlm", tmp_path, config=config, device=CPU) == 1
    assert torch.equal(torch.load(tmp_path / "mdlm" / "samples" / "chunk-1.pt"), first)
    assert run.sample("mdlm", tmp_path, config=config, device=CPU) == 0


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
    assert (
        run.suggest_steps([{"step_seconds": 0.5}, {"step_seconds": 0.25}], 1000) == 7000
    )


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
    with pytest.raises(SystemExit, match="already written"):
        run.judge(tmp_path, config=run.CONFIG, reference_rows=8)
