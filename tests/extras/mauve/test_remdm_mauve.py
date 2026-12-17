"""The descriptive MAUVE measurement of the ReMDM comparison end to end with
mauve-text: reference blocks packed and drawn from synthetic documents,
synthetic registered runs checked by hash, both decoded and featurised by
the tiny stand-in scorer, written, read back and measured over seeds. CPU,
no network."""

import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
import torch

from dlmkit.data import tokenize_documents
from dlmkit.evaluation import mauve_over_seeds, mauve_score
from tests.evaluation.test_tasks import _tiny_scorer
from tests.test_remdm_mauve import (
    RUNS,
    VERDICT_WORDS,
    synthetic_registration,
    write_run,
)

SCRIPT = Path(__file__).resolve().parents[3] / "experiments" / "remdm_mauve" / "run.py"


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("remdm_mauve_run_e2e", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_measurement_end_to_end(run: ModuleType, tmp_path: Path) -> None:
    scorer = _tiny_scorer()
    eos = scorer.eos_id
    # The tiny scorer has 16 positions: blocks of 12, features at most 16.
    features_config = {**run.CONFIG["features"], "max_length": 16}
    generator = torch.Generator().manual_seed(0)
    documents = [
        "".join(
            chr(97 + int(c))
            for c in torch.randint(0, 8, (int(n),), generator=generator)
        )
        for n in torch.randint(2, 20, (120,), generator=generator)
    ]

    def encode(texts: list[str]) -> list[list[int]]:
        return tokenize_documents(scorer.tokenizer, texts)

    rows, counts = run.build_rows(
        documents, encode, eos=eos, block_size=12, documents_per_group=10
    )
    reference = {
        "documents": 120,
        "eos_token_id": eos,
        "block_size": 12,
        "documents_per_group": 10,
        "rows": counts["rows"],
        "rows_sha256": run.rows_sha256(rows),
        "blocks": 40,
    }
    blocks, blocks_record = run.reference_blocks(
        documents, encode, reference, draw_seed=run.CONFIG["draw_seed"]
    )
    assert len(blocks) == 40 and all(b[0] == b[-1] == eos for b in blocks)
    texts = run.decode_rows(scorer, blocks)
    assert all(
        t.startswith("<|endoftext|>") and t.endswith("<|endoftext|>") for t in texts
    )
    reference_features, account = run.featurise(scorer, texts, features_config)
    assert account["points"] == 40 and account["width"] == 8
    assert account["texts_sha256"] == run.sha256_texts(texts)
    assert account["features_sha256"] == run.features_sha256(reference_features)
    out = tmp_path / "out"
    run.write_tensor(out / "reference" / "reference.features.pt", reference_features)
    run.write_record(out / "reference" / "reference.json", account)

    registration, digest = synthetic_registration(tmp_path)
    for j, name in enumerate(RUNS):
        directory = tmp_path / "run" / name
        write_run(run, directory, name, registration, digest, offset=100 * j)
        rows, files = run.run_tokens(directory, name, registration, digest)
        texts = run.decode_rows(scorer, rows)
        # The registered scoring's decoding.
        assert texts[0] == scorer.tokenizer.decode(rows[0], skip_special_tokens=False)
        found, found_account = run.featurise(scorer, texts, features_config)
        assert found_account["points"] == 10
        run.write_tensor(out / "samples" / f"{name}.features.pt", found)
        run.write_record(
            out / "samples" / f"{name}.json", {**found_account, "chunks": files}
        )

    loaded, _ = run.load_features(out / "reference", "reference")
    assert torch.equal(loaded, reference_features)
    samples = {name: run.load_features(out / "samples", name)[0] for name in RUNS}
    config = {**run.CONFIG, "mauve": {**run.CONFIG["mauve"], "seeds": [25, 20265010]}}
    report = run.build_report(config, loaded, samples, mauve_over_seeds)

    for name in RUNS:
        found = report["runs"][name]
        assert found["sample_points"] == 10 and found["reference_points"] == 40
        # "auto": a tenth of the smaller set, at least 2.
        assert found["first_seed"]["num_buckets"] == 2
        for row in found["per_seed"]:
            direct = mauve_score(loaded, samples[name], seed=row["seed"])
            assert (row["mauve"], row["mauve_star"]) == (
                direct.mauve,
                direct.mauve_star,
            )
        assert found["versions"]["mauve-text"]
    per_seed = report["difference"]["per_seed"]
    assert [row["mauve"] for row in per_seed] == [
        b["mauve"] - a["mauve"]
        for a, b in zip(
            report["runs"]["mdlm"]["per_seed"],
            report["runs"]["remdm"]["per_seed"],
            strict=True,
        )
    ]
    text = json.dumps(report).lower()
    assert not [word for word in VERDICT_WORDS if word in text]
    assert blocks_record["blocks"] == 40


def test_the_commands_end_to_end(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The commands as the operator runs them, with the tiny stand-in scorer
    # on the CPU instead of GPT-2 Large on a GPU, a stand-in dataset file
    # and synthetic registered runs; the working tree counts as clean.
    scorer = _tiny_scorer()
    eos = scorer.eos_id
    generator = torch.Generator().manual_seed(1)
    documents = [
        "".join(
            chr(97 + int(c))
            for c in torch.randint(0, 8, (int(n),), generator=generator)
        )
        for n in torch.randint(2, 20, (60,), generator=generator)
    ]

    def encode(texts: list[str]) -> list[list[int]]:
        return tokenize_documents(scorer.tokenizer, texts)

    rows, counts = run.build_rows(
        documents, encode, eos=eos, block_size=12, documents_per_group=10
    )
    config = json.loads(json.dumps(run.CONFIG))
    config["reference"].update(
        documents=60,
        eos_token_id=eos,
        block_size=12,
        documents_per_group=10,
        rows=counts["rows"],
        rows_sha256=run.rows_sha256(rows),
        blocks=30,
    )
    config["features"].update(max_length=16)
    registration, digest = synthetic_registration(tmp_path)
    config["samples"].update(
        registration=str(tmp_path / "registration.json"), registration_sha256=digest
    )
    monkeypatch.setattr(run, "CONFIG", config)
    monkeypatch.setattr(run, "load_documents", lambda reference: documents)
    monkeypatch.setattr(run, "_pinned_tokenizer", lambda: scorer.tokenizer)
    monkeypatch.setattr(run, "_setup", lambda: (scorer, torch.device("cpu")))
    monkeypatch.setattr(run, "check_clean", lambda: {"commit": "0" * 40, "clean": True})
    remdm_out = tmp_path / "remdm"
    for j, name in enumerate(RUNS):
        write_run(run, remdm_out / "run" / name, name, registration, digest, offset=j)
    out = tmp_path / "out"

    run.blocks_command(argparse.Namespace(output=str(out)))
    run.reference_command(argparse.Namespace(output=str(out)))
    samples = argparse.Namespace(
        output=str(out), remdm_outputs=str(remdm_out), run="all"
    )
    with pytest.raises(run.RefusedError, match="not judged"):
        run.samples_command(samples)
    (remdm_out / "judgement.json").write_text("{}\n")
    run.samples_command(samples)
    run.report_command(argparse.Namespace(output=str(out)))

    report = json.loads((out / "report.json").read_text())
    for name in RUNS:
        found = report["runs"][name]
        assert found["available"] is True
        assert [row["seed"] for row in found["per_seed"]] == config["mauve"]["seeds"]
        record = report["inputs"]["samples"][name]
        assert [c["chunk"] for c in record["chunks"]] == [0, 1, 2]
        assert record["registration_sha256"] == digest
    assert report["difference"]["available"] is True
    blocks = report["inputs"]["reference"]["blocks"]
    assert blocks["rows"] == counts["rows"] and blocks["blocks"] == 30
    assert "indices" not in blocks
    # Nothing is replaced.
    for command in (run.reference_command, run.report_command):
        with pytest.raises(FileExistsError):
            command(argparse.Namespace(output=str(out)))
    with pytest.raises(FileExistsError):
        run.samples_command(samples)
    text = json.dumps(report).lower()
    assert not [word for word in VERDICT_WORDS if word in text]
