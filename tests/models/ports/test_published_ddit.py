"""The publisher-named ``MDLM`` and ``BD3LM`` on the published files:
``mdlm-owt`` and the four BD3-LM checkpoints, on the CPU in float32 with one
intra-op thread.

For each file:

- its identity: the SHA-256 of ``config.json`` and ``model.safetensors``, or
  nothing is read (every test below goes through this check);
- the entrance: ``AutoModel.from_pretrained`` with
  ``trust_remote_code=False`` gives the publisher-named class, and no module of the
  publisher's code is imported. Nothing is missing, unexpected or mismatched,
  and, because transformers leaves some names out of that report, the names
  and bits in the file are those of the model's state;
- the save: the same names and bits, read back the same, and the model read
  back predicts bit for bit what the first one does;
- the values the network does not compute with: the stored rotary frequencies,
  and for BD3-LM the stored range of training times, which is also what
  ``time_range()`` returns, and the block length;
- the predictions through the bound method, which are finite where they are
  read; for BD3-LM also the two-stream input of the objective, and block by
  block with and without the cache.

Against records:

- ``mdlm-owt``: every tensor recorded from the earlier implementation (not
  the publisher's code), predictions and samples, by the goldens' rule;
- BD3-LM: the twelve cases recorded from the publishers' network, compared as
  ``test_published_bd3lm.py`` compares the port with the same
  records, with its guards, criteria and bounds: unconditionally the shapes
  and the argmax at every position, and at the coordinates of the committed
  summaries (a subset of the logits, not the registered criterion) twice the
  largest difference measured for the port, which is 0; and, only
  when the publishers' full logits are available locally, the registered
  criterion over the full tensors (the argmax everywhere and a largest
  absolute difference of at most ``1e-4``), the same bound, and the
  publishers' bit patterns (``-0.0`` and ``0.0`` differ). As there, the
  environment is not compared with the recorded one (the publishers' code ran
  with transformers 4.49.0): in an environment whose arithmetic differs, the
  exact checks fail rather than skip.

The files are not distributed and are never downloaded here. ``mdlm-owt`` is
marked ``golden_published`` and read from ``DLMKIT_PUBLISHED_WEIGHTS`` (see
``tests/models/test_golden_published.py``); BD3-LM is marked
``published_ports`` and read from ``DLMKIT_PORT_WEIGHTS``, the full logits
from ``DLMKIT_BD3LM_PUBLISHER_LOGITS`` (see ``test_published_bd3lm.py``).
Without the variables the tests are skipped.
"""

import hashlib
import json
import os
import sys
from functools import cache
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers import DynamicCache

from dlmkit.functional.block import (
    block_causal_structure,
    block_diffusion_structure,
    two_stream_position_ids,
)
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import bd3lm_method, mdlm_method
from dlmkit.models.ddit.configuration_published_ddit import BD3LMConfig, MDLMConfig
from dlmkit.models.ddit.modeling_published_ddit import BD3LM, MDLM
from dlmkit.samplers import StepSampler
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.models.ports import test_published_bd3lm as published_bd3lm
from tests.models.ports.complete_loading import read_complete
from tests.models.ports.test_published_ports import (
    REFERENCES,
    _weights,
    one_thread,  # noqa: F401 (a fixture)
)
from tests.models.test_udlm_duo import _published_layout
from tests.support import golden_methods
from tests.support.ddit_layouts import checks
from tests.support.golden_samplers import PUBLISHED_SAMPLERS, run
from tests.support.stored_frequencies import check_stored_frequencies
from tests.support.stored_time_range import (
    NAMES,
    PUBLISHED_RANGES,
    check_stored_time_range,
)

pytestmark = pytest.mark.filterwarnings("error")


VOCAB, MASK, CONTEXT, HEAD_DIM = 50258, 50257, 1024, 64
FREQUENCIES = "backbone.rotary_emb.inv_freq"

BLOCK_SIZES = {
    "bd3lm-owt-block-size4": 4,
    "bd3lm-owt-block-size8": 8,
    "bd3lm-owt-block-size16": 16,
    "bd3lm-owt-block-size1024-pretrain": 1024,
}
DIGESTS = {
    "mdlm-owt": {
        "config.json": (
            "605429edee54b28322b94c3a018982ddb74bf94e3bf15f4ae7d5fbc73613138c"
        ),
        "model.safetensors": (
            "47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4"
        ),
    },
    "bd3lm-owt-block-size4": {
        "config.json": (
            "d4b6d7f12f569849d0229a15871106b7e996edb7302b0e79756228e12f8a8ff5"
        ),
        "model.safetensors": (
            "4b530d7c1b88973ab78b25fd47226141b5090ec3c245fff7f480c41e9bc549fd"
        ),
    },
    "bd3lm-owt-block-size8": {
        "config.json": (
            "97b4c3db030398969f25107b66f10e68250d7251aa046a26b30cbe787f684ccb"
        ),
        "model.safetensors": (
            "3e5ad9cca0e9f1562edcb4db1426d806d83a1faa25945f6e291395e673eca229"
        ),
    },
    "bd3lm-owt-block-size16": {
        "config.json": (
            "eb7a9564bff7af821f677872c1c0d4b1aa174f717b84b947b89df9fa32192730"
        ),
        "model.safetensors": (
            "40e9a2a47cadaf500353e3c50c881b026507213e30bb28fa761e44f69b12c722"
        ),
    },
    "bd3lm-owt-block-size1024-pretrain": {
        "config.json": (
            "498b56deacdef6a4b35be74be862016213c738df77dad2e005c0a1f8d467e9b0"
        ),
        "model.safetensors": (
            "fa47e59da8cc65a1ffc63abd8e403a629726f722b26da79439c35dae535cfcfc"
        ),
    },
}
"""The SHA-256 the files must have, of two strengths:

- the five weights and ``mdlm-owt``'s configuration: the values that earlier
  records of the repository hold for the pinned revisions
  (``tests/golden/published/manifest.json``,
  ``experiments/bd3lm_table4/config.json``);
- the four BD3-LM configurations: taken from the local copies that these tests
  first read; no earlier record was found. They detect a later change of the
  copy, and do not establish that it is the publisher's file at the pinned
  revision."""

BD3LMS = [pytest.param(name, marks=pytest.mark.published_ports) for name in BLOCK_SIZES]
EVERY = [pytest.param("mdlm-owt", marks=pytest.mark.golden_published), *BD3LMS]


# --- the files -------------------------------------------------------------------


@cache
def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _check_digests(name: str, directory: Path) -> None:
    for file, expected in DIGESTS[name].items():
        actual = _digest(directory / file)
        assert actual == expected, f"{name}: {file} has SHA-256 {actual}"


def published_directory(name: str) -> Path:
    """The directory of the published files, whose digests are checked; the
    test is skipped when its variable is not set."""
    weights = golden_methods._weights if name == "mdlm-owt" else _weights
    directory = weights(name)
    _check_digests(name, directory)
    return directory


@pytest.mark.parametrize("changed", ["config.json", "model.safetensors"])
def test_a_changed_file_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    """On small files in the place of the published ones."""
    contents = {"config.json": b"{}", "model.safetensors": b"weights"}
    digests = {f: hashlib.sha256(data).hexdigest() for f, data in contents.items()}
    monkeypatch.setitem(DIGESTS, "mdlm-owt", digests)
    for name in ("same", "other"):
        (tmp_path / name).mkdir()
        for file, data in contents.items():
            (tmp_path / name / file).write_bytes(data)
    _check_digests("mdlm-owt", tmp_path / "same")
    (tmp_path / "other" / changed).write_bytes(contents[changed] + b" ")
    with pytest.raises(AssertionError, match=f"mdlm-owt: {changed} has SHA-256"):
        _check_digests("mdlm-owt", tmp_path / "other")


def test_substituted_publisher_logits_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a small tensor in the place of the published ones."""
    theirs = torch.arange(6.0).view(1, 2, 3)
    digest = hashlib.sha256(theirs.numpy().tobytes()).hexdigest()
    entry = {"shape": [1, 2, 3], "dtype": "float32", "sha256": digest}
    reference = {"logits": {"train": entry}}
    (tmp_path / "small.cpu.json").write_text(json.dumps(reference))
    monkeypatch.setattr(published_bd3lm, "REFERENCES", tmp_path)
    torch.save({"train": theirs}, tmp_path / "small.cpu.pt")
    read = published_bd3lm.publisher_logits(tmp_path, "small")
    assert torch.equal(read["train"], theirs)
    substituted = theirs.clone()
    substituted[0, 0, 0] = -0.0  # an equal value, other bits
    torch.save({"train": substituted}, tmp_path / "small.cpu.pt")
    with pytest.raises(AssertionError, match="SHA-256"):
        published_bd3lm.publisher_logits(tmp_path, "small")
    torch.save({"other": theirs}, tmp_path / "small.cpu.pt")
    with pytest.raises(AssertionError):
        published_bd3lm.publisher_logits(tmp_path, "small")


def _bound(name: str, directory: Path) -> BoundMethod:
    """The publisher-named network read from the files, bound to its method; what the
    file says of the method is read from the model."""
    if name == "mdlm-owt":
        network = read_complete(name, directory)
        assert type(network) is MDLM
        return mdlm_method(mask_token_id=network.config.vocab_size - 1).bind(network)
    network = read_complete(name, directory)
    assert type(network) is BD3LM
    return bd3lm_method(
        mask_token_id=network.config.vocab_size - 1,
        block_size=network.config.block_size,
        time_range=network.time_range(),
    ).bind(network)


# --- the entrance, the save and the stored values ---------------------------------


@pytest.mark.parametrize("name", EVERY)
def test_the_file_is_read_and_saved_as_it_is(
    tmp_path: Path,
    name: str,
    one_thread: None,  # noqa: F811
) -> None:
    directory = published_directory(name)
    file = directory / "model.safetensors"
    tensors = load_file(file)
    block_size = BLOCK_SIZES.get(name)
    scalars = {} if block_size is None else dict.fromkeys(NAMES, ())
    assert {n: tuple(v.shape) for n, v in tensors.items()} == (
        _published_layout(VOCAB) | scalars
    )
    assert {value.dtype for value in tensors.values()} == {torch.float32}

    remote = {module for module in sys.modules if "transformers_modules" in module}
    model = checks.load(directory, trust_remote_code=False)
    assert {m for m in sys.modules if "transformers_modules" in m} == remote
    config = model.config
    if block_size is None:
        assert type(model) is MDLM and type(config) is MDLMConfig
    else:
        assert type(model) is BD3LM and type(config) is BD3LMConfig
        assert config.block_size == block_size and config.var_min is True
        assert model.time_range() == PUBLISHED_RANGES[block_size]
    assert not model.training
    assert config.vocab_size == VOCAB
    assert config.max_position_embeddings == CONTEXT

    # The file's names, which the loading information alone would not show.
    checks.assert_same_tensors(model.state_dict(), tensors)
    saved = tmp_path / "saved"
    try:
        again = checks.assert_saves_as_published(model, saved, tensors)
        # Plain, padded, structured and with position ids.
        checks.assert_same_predictions(again, model, VOCAB, time_conditioning=False)
        for checked in (file, saved / "model.safetensors"):
            check_stored_frequencies(checked, FREQUENCIES, HEAD_DIM)
            if block_size is not None:
                check_stored_time_range(checked, PUBLISHED_RANGES[block_size])
    finally:
        # About 680 MB.
        (saved / "model.safetensors").unlink(missing_ok=True)


# --- the predictions -------------------------------------------------------------


def _tokens(batch: int, length: int) -> tuple[Tensor, Tensor]:
    """Clean tokens, and the same with about half of them masked."""
    generator = torch.Generator().manual_seed(80)
    clean = torch.randint(0, MASK, (batch, length), generator=generator)
    masked = torch.rand(clean.shape, generator=generator) < 0.5
    return clean, clean.masked_fill(masked, MASK)


def _states() -> dict[str, DiffusionState]:
    length = 24
    x, t = _tokens(2, length)[1], torch.tensor([0.3, 0.8])
    valid = torch.ones(2, length, dtype=torch.bool)
    valid[0, :3] = False
    valid[1, -5:] = False
    return {
        "plain": DiffusionState(x=x, t=t),
        "padded": DiffusionState(x=x, t=t, attention_mask=valid),
        "structure": DiffusionState(
            x=x,
            t=t,
            attention_structure=block_causal_structure(length, 4),
            position_ids=torch.arange(length)[None] + 7,
        ),
    }


def _two_streams(block_size: int, length: int) -> DiffusionState:
    clean, noisy = _tokens(1, length)
    return DiffusionState(
        x=torch.cat([noisy, clean], dim=1),
        t=torch.cat([torch.full((1, length), 0.5), torch.zeros(1, length)], dim=1),
        attention_structure=block_diffusion_structure(length, block_size),
        position_ids=two_stream_position_ids(length),
    )


Call = tuple[DiffusionState, int | None]
"""A state, and ``commit_until`` of a call with the cache (``None``: without)."""


def _block_by_block(block_size: int, length: int) -> list[Call]:
    """Each block after its clean prefix, with the cache of the prefix and
    then without it."""
    clean, noisy = _tokens(1, length)
    calls: list[Call] = []
    for start in range(0, length, block_size):
        end = start + block_size
        state = DiffusionState(
            x=torch.cat([clean[:, :start], noisy[:, start:end]], dim=1),
            t=torch.cat([torch.zeros(1, start), torch.full((1, block_size), 0.5)], 1),
            attention_structure=block_causal_structure(end, block_size),
            position_ids=torch.arange(end)[None],
        )
        calls += [(state, start), (state, None)]
    return calls


@pytest.mark.parametrize("name", EVERY)
def test_the_predictions_are_finite(
    name: str,
    one_thread: None,  # noqa: F811
) -> None:
    """At the masked positions, over every token but the mask."""
    bound = _bound(name, published_directory(name))
    calls: list[Call] = [(state, None) for state in _states().values()]
    block_size = BLOCK_SIZES.get(name)
    if block_size is not None:
        # Four blocks, or the one block of the pretrained model.
        length = min(4 * block_size, CONTEXT)
        calls.append((_two_streams(block_size, length), None))
        calls += _block_by_block(block_size, length)
    cache = DynamicCache()
    for state, commit_until in calls:
        options: dict[str, Any] = {}
        if commit_until is not None:
            options = {"cache": cache, "commit_until": commit_until}
        with torch.no_grad():
            prediction = bound.predict(state, **options)
        assert prediction.x0 is None and prediction.log_score is None
        assert prediction.log_probs is not None
        read = state.x == MASK
        if state.attention_mask is not None:
            read = read & state.attention_mask
        # With a cache, the prediction is of the positions after the prefix.
        read = read[:, state.x.shape[1] - prediction.log_probs.shape[1] :]
        assert bool(read.any())
        assert bool(prediction.log_probs[read][:, :MASK].isfinite().all())


# --- mdlm-owt against the earlier implementation's records ---------------------------


@pytest.mark.golden_published
def test_mdlms_recorded_predictions(published_golden) -> None:
    recorded = published_golden("mdlm-owt")
    bound = _bound("mdlm-owt", published_directory("mdlm-owt"))
    body = cast(MDLM, bound.network).backbone
    seen: dict[str, Tensor] = {}
    # The recorded backbone reads the embedded tokens and the time, and its
    # output is what the projection to the vocabulary reads.
    hooks = [
        body.register_forward_hook(
            lambda module, args, output: seen.update({"backbone/input/1": args[1]})
        ),
        body.vocab_embed.register_forward_hook(
            lambda module, args, output: seen.update({"backbone/input/0": output})
        ),
        body.output_layer.linear.register_forward_hook(
            lambda module, args, output: seen.update({"backbone/output": args[0]})
        ),
        bound.network.register_forward_hook(
            lambda module, args, kwargs, output: seen.update(
                {
                    "denoiser/input/x": kwargs["input_ids"],
                    "denoiser/input/t": kwargs["timestep"],
                    "denoiser/output": output.logits,
                }
            ),
            with_kwargs=True,
        ),
    ]
    compared = set()
    for key in ("t0", "t1"):
        prefix = f"predict/{key}/"
        fields = {
            name.removeprefix(prefix): value
            for name, value in recorded.tensors.items()
            if name.startswith(prefix)
        }
        state = DiffusionState(x=fields.pop("state/x"), t=fields.pop("state/t"))
        seen.clear()
        with torch.no_grad():
            prediction = bound.predict(state)
        assert prediction.x0 is None and prediction.log_score is None
        assert prediction.log_probs is not None
        actual = {**seen, "prediction/log_probs": prediction.log_probs}
        assert actual.keys() == fields.keys()
        for name, value in fields.items():
            golden.assert_matches(actual[name], value, what=f"{key} {name}")
            compared.add(prefix + name)
    for hook in hooks:
        hook.remove()
    assert len(compared) == 14


@pytest.mark.golden_published
@pytest.mark.parametrize("form", ["loop", "step"])
def test_mdlms_recorded_samples(published_golden, form: str) -> None:
    """Not evidence that generation detects a small numerical regression: four
    steps and the choice of discrete tokens can hide small differences of the
    logits. With the other float32 expression of the rotary frequencies the
    recorded predictions changed and these samples did not."""
    recorded = published_golden("mdlm-owt")
    bound = _bound("mdlm-owt", published_directory("mdlm-owt"))
    sampler = PUBLISHED_SAMPLERS["mdlm-owt"]()
    sample = sampler.sample_bound
    if form == "step":
        sample = StepSampler(sampler.scheduler_bound(bound)).sample_bound
    entry, tensors = recorded.entry["sample"], recorded.tensors
    result = run(
        sample, bound, batch_size=entry["batch_size"], seq_len=entry["seq_len"]
    )
    golden.assert_matches(result.output.tokens, tensors["sample/tokens"], what="tokens")
    assert result.output.nfe == entry["nfe"]
    assert len(result.calls) == entry["model_calls"]
    golden.assert_matches(result.call_times, tensors["sample/call_times"], what="times")
    golden.assert_matches(
        result.generator_next, tensors["sample/generator_next"], what="draws"
    )
    if golden.comparison_mode() == "bitwise":
        assert result.generator_state_sha256 == entry["generator_state_sha256"]


# --- BD3-LM against the publishers' network -----------------------------------------


def _compare(name: str) -> dict[str, tuple[Tensor, dict[str, Any]]]:
    """Each case's logits of the publisher-named network and the summary of the
    publishers', after the unconditional checks."""
    directory = published_directory(name)
    reference = json.loads((REFERENCES / f"{name}.cpu.json").read_text())
    assert list(reference["inputs"]) == list(published_bd3lm.CASES)
    model = _bound(name, directory)
    out = {}
    with torch.no_grad():
        for case, inputs in reference["inputs"].items():
            expected = reference["logits"][case]
            logits = published_bd3lm._logits(model, inputs)
            assert list(logits.shape) == expected["shape"], case
            assert logits.argmax(-1).tolist() == expected["argmax"], case
            out[case] = (logits, expected)
    return out


@pytest.mark.parametrize("name", BD3LMS)
def test_bd3lms_argmax_and_recorded_subset_are_the_publishers(
    name: str,
    one_thread: None,  # noqa: F811
) -> None:
    for case, (logits, expected) in _compare(name).items():
        largest = logits.max(-1).values[0]
        differences = [
            abs(float(largest[position]) - value)
            for position, value in enumerate(expected["max_logit"][0])
        ] + [
            abs(float(logits[b, position, token]) - value)
            for b, position, token, value in expected["samples"]
        ]
        bound = 2 * published_bd3lm.RECORDED_SUBSET[name][case]
        assert max(differences) <= bound, (case, max(differences), bound)


@pytest.mark.parametrize("name", BD3LMS)
def test_bd3lm_meets_the_registered_criterion_over_the_full_logits(
    name: str,
    one_thread: None,  # noqa: F811
) -> None:
    variable = published_bd3lm.FULL_LOGITS_VARIABLE
    directory = os.environ.get(variable, "")
    if not directory:
        pytest.skip(f"{variable} is not set (the publishers' logits)")
    full = published_bd3lm.publisher_logits(Path(directory).expanduser(), name)
    largest = {}
    for case, (logits, _) in _compare(name).items():
        theirs = full[case]
        assert torch.equal(logits.argmax(-1), theirs.argmax(-1)), case
        assert torch.equal(logits.view(torch.int32), theirs.view(torch.int32)), case
        largest[case] = float((logits - theirs).abs().max())
        bound = 2 * published_bd3lm.RECORDED_FULL[name][case]
        assert largest[case] <= bound, (case, largest[case], bound)
    missed = {c: v for c, v in largest.items() if v > published_bd3lm.CRITERION}
    assert not missed, missed
