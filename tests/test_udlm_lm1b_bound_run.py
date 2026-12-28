"""The UDLM LM1B bound experiment's script: the padded rows, the per-row
values with every position corrupted and seen and only the scored positions
summed, and the Duo bound's pilot, guard, run and judgement run with this
comparison's settings. A tiny random UDLM model and temporary git
repositories on the CPU; no network."""

import dataclasses
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from dlmkit.evaluation import score_entropy_nelbo
from dlmkit.methods import BoundMethod, udlm_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.types import DiffusionState

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "experiments" / "udlm_lm1b_bound" / "run.py"
CPU = torch.device("cpu")
VOCAB = 23
LENGTH = 8
ROWS = 10
CLS, SEP, PAD = 1, 2, 0

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("udlm_lm1b_bound_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny() -> BoundMethod:
    """A tiny UDLM model with every parameter perturbed (the output layer
    starts at zero, which would make every prediction uniform)."""
    torch.manual_seed(0)
    config = DDiTConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
        time_conditioning=True,
        rotary_frequencies="reciprocal",
    )
    network = DDiTModel(config)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    return udlm_method(vocab_size=VOCAB).bind(network)


def _full_rows() -> torch.Tensor:
    """Rows without padding."""
    generator = torch.Generator().manual_seed(4)
    return torch.randint(3, VOCAB, (4, LENGTH), generator=generator)


def _rows() -> torch.Tensor:
    """Padded rows as the data builds them: ``[CLS]``, a sentence of 1 to 6
    ids, ``[SEP]``, ``[PAD]``."""
    generator = torch.Generator().manual_seed(5)
    sentences = [
        torch.randint(3, VOCAB, (1 + i % 6,), generator=generator).tolist()
        for i in range(ROWS)
    ]
    rows = torch.full((ROWS, LENGTH), PAD)
    for i, sentence in enumerate(sentences):
        row = [CLS, *sentence, SEP]
        rows[i, : len(row)] = torch.tensor(row)
    return rows


def _scored_tokens() -> int:
    return int((_rows() != PAD).sum())


# The rows.


def test_the_rows_are_one_padded_sentence_each(run: ModuleType) -> None:
    rows, counts = run.build_rows([[5, 6], [7, 8, 9, 10, 11, 12, 13, 14]], length=6)
    assert rows.tolist() == [
        [101, 5, 6, 102, 0, 0],
        [101, 7, 8, 9, 10, 102],
    ]
    assert counts == {"rows": 2, "scored_tokens": 10, "truncated": 1}


def test_a_sentence_holding_the_pad_id_is_refused(run: ModuleType) -> None:
    with pytest.raises(ValueError, match="PAD"):
        run.build_rows([[5, 0, 6]], length=6)


# The values.


def _sums(
    run: ModuleType,
    model: Any,
    rows: torch.Tensor,
    scored: torch.Tensor,
    seed: int,
    t_min: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return run.scored_sums(
        model, rows, scored, num_time_samples=2, t_min=t_min, generator=generator
    )


def test_with_every_position_scored_the_sums_are_the_librarys_bound(
    run: ModuleType,
) -> None:
    model = _tiny()
    rows = _full_rows()
    diffusion, prior = _sums(
        run, model, rows, torch.ones_like(rows, dtype=torch.bool), 7
    )
    bound = score_entropy_nelbo(
        model.model,
        rows,
        method=model.method,
        num_time_samples=2,
        num_replicates=1,
        generator=torch.Generator().manual_seed(7),
        t_min=1e-3,
    )
    assert torch.equal(diffusion, bound.diffusion[0])
    assert torch.equal(prior, bound.prior)


def test_the_scored_sum_is_the_masked_part_of_the_full_sum(run: ModuleType) -> None:
    model = _tiny()
    rows = _rows()
    scored = rows != PAD
    every = torch.ones_like(scored)
    full, full_prior = _sums(run, model, rows, every, 9)
    part, part_prior = _sums(run, model, rows, scored, 9)
    rest, rest_prior = _sums(run, model, rows, ~scored, 9)
    # The same draws: the scored and unscored positions add up to the whole.
    torch.testing.assert_close(part + rest, full, rtol=1e-12, atol=0.0)
    torch.testing.assert_close(part_prior + rest_prior, full_prior, rtol=1e-12, atol=0)
    padded = ~scored.all(dim=1)
    assert bool((part > 0).all())
    assert bool(padded.any()) and bool((rest[padded] > 0).all())


def test_every_position_is_corrupted_and_seen_by_the_network(run: ModuleType) -> None:
    model = _tiny()
    rows = _rows()
    seen: list[DiffusionState] = []
    inner = model.predict

    def predict(state: DiffusionState) -> Any:
        seen.append(state)
        return inner(state)

    model.predict = predict  # ty: ignore[invalid-assignment]  # records the calls
    try:
        _sums(run, model, rows, rows != PAD, 11, t_min=0.9)
    finally:
        del model.predict
    assert len(seen) == 2
    padding = rows == PAD
    for state in seen:
        assert state.attention_mask is None
        # Near t = 1 almost every token is redrawn: padding included.
        assert bool((state.x[padding] != PAD).any())


def test_a_unit_score_gives_the_hand_computed_scored_sum(run: ModuleType) -> None:
    """With the score set to 1 everywhere (``log_score = 0``), the score
    entropy of a position is ``sigma pi sum_{y != x_t} (1 + r_y log r_y -
    r_y)``, computed here from the recorded ``x_t`` and ``t`` with the
    log-linear schedule, and summed over the scored positions only."""
    model = _tiny()
    rows = _rows()
    scored = rows != PAD
    seen: list[DiffusionState] = []
    inner = model.predict

    def predict(state: DiffusionState) -> Any:
        seen.append(state)
        found = inner(state)
        assert found.log_score is not None
        return dataclasses.replace(found, log_score=torch.zeros_like(found.log_score))

    model.predict = predict  # ty: ignore[invalid-assignment]  # records the calls
    try:
        diffusion, _ = _sums(run, model, rows, scored, 13)
    finally:
        del model.predict
    eps = 1e-3
    expected = [0.0] * ROWS
    for state in seen:
        for i in range(ROWS):
            t = float(state.t[i])
            alpha = 1 - (1 - eps) * t
            sigma = (1 - eps) / alpha
            for j in range(LENGTH):
                if not bool(scored[i, j]):
                    continue
                x0, xt = int(rows[i, j]), int(state.x[i, j])

                def q(y: int, x0: int = x0, alpha: float = alpha) -> float:
                    return alpha * (y == x0) + (1 - alpha) / VOCAB

                total = 0.0
                for y in range(VOCAB):
                    if y != xt:
                        r = q(y) / q(xt)
                        total += 1 + r * math.log(r) - r
                expected[i] += sigma / VOCAB * total * (1 - 1e-3) / 2
    assert len(seen) == 2
    torch.testing.assert_close(
        diffusion, torch.tensor(expected, dtype=torch.float64), rtol=1e-10, atol=0.0
    )


def test_the_row_values_scale_the_scored_sums_to_the_split(
    run: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(run.CONFIG["data"], "rows", ROWS)
    monkeypatch.setitem(run.CONFIG["data"], "scored_tokens", _scored_tokens())
    model = _tiny()
    rows = _rows()
    values, prior, inputs = run.row_values(
        model,
        rows,
        num_time_samples=2,
        t_min=1e-3,
        seed=3,
        precision="fp32",
        device=CPU,
        batch_size=4,
    )
    generator = torch.Generator().manual_seed(3)
    expected: list[float] = []
    for start in range(0, ROWS, 4):
        batch = rows[start : start + 4]
        diffusion, _ = run.scored_sums(
            model,
            batch,
            batch != PAD,
            num_time_samples=2,
            t_min=1e-3,
            generator=generator,
        )
        expected += (diffusion * (ROWS / _scored_tokens())).tolist()
    assert values == expected and len(prior) == ROWS
    # The mean of the values is the token-weighted mean over the scored tokens.
    total = sum(v * _scored_tokens() / ROWS for v in values)
    assert sum(values) / ROWS == pytest.approx(total / _scored_tokens(), rel=1e-12)
    again = run.row_values(
        model,
        rows,
        num_time_samples=2,
        t_min=1e-3,
        seed=3,
        precision="bf16",
        device=CPU,
        batch_size=4,
    )
    assert again[2] == inputs and again[0] != values


# The Duo bound's script with this comparison's settings.


def test_the_duo_bound_script_runs_with_this_comparisons_settings(
    run: ModuleType,
) -> None:
    assert run.base.CONFIG is run.CONFIG
    assert run.base.rule is run.rule
    assert run.base.row_values is run.row_values
    assert run.base.pilot_row_indices is run.pilot_row_indices
    registered = Path("experiments", "udlm_lm1b_bound", "registered")
    assert registered == run.base.REGISTERED_DIRECTORY
    assert "experiments/udlm_lm1b_bound" in run.base.CLEAN_PATHS
    assert run.rule.summary("consistent").startswith(
        "The likelihood bound of the published UDLM checkpoint on the LM1B"
    )


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def _config(run: ModuleType) -> dict[str, Any]:
    """The configuration scaled to the tiny model: 10 rows of 8 positions in
    chunks of 4, batches of 2, a pilot of 4 rows, one paired chunk, on the
    CPU."""
    config = json.loads((SCRIPT.parent / "config.json").read_text())
    rows = _rows()
    config["data"].update(
        rows=ROWS,
        sequence_length=LENGTH,
        scored_tokens=_scored_tokens(),
        rows_sha256=hashlib.sha256(rows.to(torch.int32).numpy().tobytes()).hexdigest(),
    )
    config["estimator"].update(batch_size=2, chunk_rows=4, device="cpu")
    config["rule"].update(pilot_rows=4, pair_chunks=1, gate=10.0, consistent_floor=0.5)
    return config


def _repository(run: ModuleType, tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for directory in run.CLEAN_PATHS:
        if directory != "uv.lock":
            (root / directory).mkdir(parents=True, exist_ok=True)
            (root / directory / "code.py").write_text("x = 1\n")
    (root / "uv.lock").write_text("lock\n")
    (root / ".gitignore").write_text("/outputs/\n")
    (root / run.CONFIG_PATH).write_text(json.dumps(_config(run), indent=2) + "\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "code")
    return root


@needs_git
def test_the_pilot_run_and_judgement_go_through(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repository(run, tmp_path)
    config = _config(run)
    monkeypatch.setitem(run.CONFIG["data"], "rows", ROWS)
    monkeypatch.setitem(run.CONFIG["data"], "scored_tokens", _scored_tokens())
    found = run.pilot_values(_tiny(), _rows(), config=config, device=CPU)
    registration = run.finish_pilot(
        root, found, checkpoint=config["checkpoint"], environment={"versions": {}}
    )
    assert registration["code_digest"] == run.code_digest(root)
    pilot = json.loads((root / run.RELATIVE_OUT / "pilot" / "pilot.json").read_text())
    indices = run.pilot_row_indices(ROWS, 4, seed=run.rule.pilot_rows_seed())
    assert pilot["rows"]["indices"] == indices
    registered = root / run.REGISTERED_DIRECTORY
    registered.mkdir(parents=True)
    for name in ("pilot.json", "registration.json"):
        shutil.copy(root / run.RELATIVE_OUT / "pilot" / name, registered / name)
    _git(root, "add", str(run.REGISTERED_DIRECTORY))
    _git(root, "commit", "-q", "-m", "registration")

    def setup(registration: Any) -> tuple[Any, Any, Any, dict[str, Any]]:
        return _tiny(), _rows(), CPU, {}

    invocation = run.run_all(root, setup=setup)
    assert invocation["completed"] == ["main", "pair"]
    judged = run.judge_all(root)
    assert judged["status"] in run.rule.STATUSES
    assert judged["summary"] == run.rule.summary(judged["status"])
    assert run.judgement_path(root).is_file()


def test_the_configuration_is_the_approved_rule(run: ModuleType) -> None:
    config = run.CONFIG
    assert config["rule"]["provisional"] is False
    assert "2026-12-20" in config["rule"]["provisional_note"]
    assert config["target"]["perplexity"] == 31.28
    assert config["estimator"]["t_min"] == 0.001
    assert config["precision"]["main"] == "bf16"
    assert config["precision"]["pair"] == "fp32"
    rule = config["rule"]
    assert rule["num_time_samples_menu"] == [1, 2, 4]
    assert rule["target_relative_standard_error"] == 0.0025
    assert rule["gate"] == 0.005
    assert rule["pair_chunks"] == 16
    duo = json.loads(
        (REPOSITORY / "experiments" / "duo_owt_bound" / "config.json").read_text()
    )["rule"]
    for key in ("consistent_floor", "interval_multiplier", "inconclusive_margin"):
        assert rule[key] == duo[key], key


def test_the_page_states_the_configured_constants(run: ModuleType) -> None:
    page = (
        REPOSITORY / "docs" / "concepts" / "evaluation" / "benchmarks.md"
    ).read_text()
    section = page.split("## LM1B likelihood bound of UDLM", 1)[1].split("\n## ", 1)[0]
    text = section.split("### The comparison rule (UDLM, LM1B)", 1)[1]
    text = text.split("\n### ", 1)[0]
    rows = {
        cells[0].strip("`"): cells[1]
        for line in text.splitlines()
        if line.startswith("| `rule.")
        for cells in [[cell.strip() for cell in line.split("|")[1:-1]]]
    }
    r = run.CONFIG["rule"]
    assert rows == {
        "rule.gate": f"{r['gate']:.1%}",
        "rule.target_relative_standard_error": (
            f"{r['target_relative_standard_error']:.2%}"
        ),
        "rule.consistent_floor": f"{r['consistent_floor']:.0%}",
        "rule.interval_multiplier": f"{r['interval_multiplier']:g}",
        "rule.inconclusive_margin": f"{r['inconclusive_margin']:.0%}",
        "rule.pilot_rows": f"{r['pilot_rows']:,}",
        "rule.pair_chunks": str(r["pair_chunks"]),
        "rule.seed_constant": str(r["seed_constant"]),
    }
    data = run.CONFIG["data"]
    for figure in (
        f"{data['rows']:,}",
        f"{data['scored_tokens']:,}",
        str(data["truncated"]),
        data["rows_sha256"],
        run.CONFIG["checkpoint"]["revision"],
    ):
        assert figure in section, figure
