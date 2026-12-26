"""The publisher-named networks of SEDD, UDLM and Duo on the published files,
on the CPU in float32 with one intra-op thread:

- ``sedd-small`` (``louaaron/sedd-small``), converted once by
  ``convert_sedd_checkpoint`` into ``SEDD``;
- ``sedd-noeos-owt``, read by ``BD3LM``;
- ``udlm-lm1b``, read by ``UDLM``;
- ``duo`` and ``duo-distilled``, read by ``DUO``.

For each file:

- its identity: the SHA-256 of ``config.json`` and of the weights, or nothing
  is read (every test on a file goes through this check);
- the entrance: the conversion, or ``AutoModel.from_pretrained`` after
  ``register_plain_models`` with ``trust_remote_code=False``, which imports no
  module of the publisher's code and reports nothing missing, unexpected or
  mismatched. The names and bits in the file are those of the model's state;
- the save: the same names and bits, read back the same, and the model read
  back predicts bit for bit what the first one does;
- the values that are not weights: the stored rotary frequencies, which are
  the bits the network computes, and the range of times of
  ``sedd-noeos-owt``, which is also what ``time_range()`` returns;
- against the composed model holding the tensors that ``convert_checkpoint``
  reads from the same file, in the same process, bit for bit: the prediction,
  a short sample, and the loss, the metrics and the gradients of one batch.
  ``convert_checkpoint`` builds SEDD with the other float32 expression of the
  rotary frequencies, so for SEDD its tensors are put into the preset with the
  publisher's (``rotary_frequencies="reciprocal"``). The two models share the
  computation, so an error in it does not show here. Each of the two gets its
  own copy of the inputs, which it must leave as they are.

The two SEDD files also have the outputs of the earlier implementation (not
the publisher's code). They were recorded with the other expression, so they
are compared with the test-only classes that compute it; how far the product
classes are from them is bounded on its own. The comparison follows the
goldens' rule (``tests/golden/golden.py``): bit for bit with the torch release
they were recorded with and one thread, within a tolerance with another.

UDLM and Duo have no recorded outputs here. Nothing is compared with a
publisher's code.

The files are not distributed and are never downloaded here. SEDD's tests are
marked ``golden_published`` and need two variables, also those that read no
recorded output: they are skipped unless ``DLMKIT_GOLDEN_PUBLISHED`` names the
recorded outputs and ``DLMKIT_PUBLISHED_WEIGHTS`` the weights (see
``tests/models/test_golden_published.py``). UDLM's and Duo's are marked
``published_files`` and are skipped unless ``DLMKIT_PUBLISHED_FILES`` names
their files (see ``tests/models/test_udlm_duo.py``). Each directory also needs
the ``config.json`` beside the weights. With the variables set, a missing file
or another digest fails the test.
"""

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import (
    duo_method,
    duo_sampler,
    sedd_method,
    sedd_sampler,
    udlm_method,
    udlm_sampler,
)
from dlmkit.functional.block import block_causal_structure
from dlmkit.models import (
    DiffusionLanguageModel,
    convert_checkpoint,
    sedd_config,
)
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.conversion import _read
from dlmkit.models.ddit._network_call import rotary_frequencies
from dlmkit.models.ddit._plain_configuration import BD3LMConfig, SEDDConfig
from dlmkit.models.ddit._plain_conversion import convert_sedd_checkpoint
from dlmkit.models.ddit._plain_modeling import BD3LM, SEDD
from dlmkit.models.ddit._plain_udlm_duo import DUO, UDLM, DUOConfig, UDLMConfig
from dlmkit.registry import to_config
from dlmkit.samplers import InterpolatingAncestralSampler, Sampler, StepSampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.models.ports.test_plain_published_ddit import _digest
from tests.models.ports.test_published_ports import (
    one_thread,  # noqa: F401 (a fixture)
)
from tests.models.test_udlm_duo import (
    CHECKPOINTS,
    _published_file,
    _published_layout,
)
from tests.plain import test_sedd_method as sedd_checks
from tests.plain import test_udlm_duo_method as udlm_duo_checks
from tests.plain.ddit_layouts import checks, sedd
from tests.plain.test_llada_method import assert_same_prediction
from tests.support import golden_models
from tests.support.bits import assert_same_bits, same_bits
from tests.support.copies import on_copies
from tests.support.golden_samplers import PUBLISHED_SAMPLERS, run
from tests.support.stored_frequencies import check_stored_frequencies
from tests.support.stored_time_range import NAMES, check_stored_time_range

pytestmark = pytest.mark.filterwarnings("error")

Register = Callable[[Callable[[], object]], None]

HEAD_DIM = 64
STORED_RANGE = (0.001, 1.0)
"""The range of times in the weights of ``sedd-noeos-owt``. Its
``config.json`` states 0.001 and 0.999."""

SEDDS = ("sedd-small", "sedd-noeos-owt")
CLASSES: dict[str, tuple[type[Any], type[Any]]] = {
    "sedd-small": (SEDDConfig, SEDD),
    "sedd-noeos-owt": (BD3LMConfig, BD3LM),
    "udlm-lm1b": (UDLMConfig, UDLM),
    "duo": (DUOConfig, DUO),
    "duo-distilled": (DUOConfig, DUO),
}
VOCAB = dict.fromkeys(CLASSES, 50258) | {"udlm-lm1b": 30522}
CONTEXT = dict.fromkeys(CLASSES, 1024) | {"udlm-lm1b": 128}

DIGESTS = {
    "sedd-small": {
        "config.json": (
            "0dd2ade4935414ac3190fcf8e7ac6d38d4451c3ca83030a3410b33401439cfcb"
        ),
        "pytorch_model.bin": (
            "4a93557e3508c3e1ce7a179f5b5d361a822f038751806027246484ba9b4d01ee"
        ),
    },
    "sedd-noeos-owt": {
        "config.json": (
            "77a66a47998cf97fd8deb00d57425706a56656ef69df6bcc496c965f0fb958f7"
        ),
        "model.safetensors": (
            "86e7d46b80e20feafd5d75b303cf1ad305b02aba4c4a4a8ad8cdf847a53169db"
        ),
    },
    "udlm-lm1b": {
        "config.json": (
            "6a81b36eddb898645c7562a39b5f8a60c125b1f26f8c065978cc4e610397e11a"
        ),
        "model.safetensors": (
            "066245589f1e513300f3b0a6dcb253fdefbf6db3058c6b1e52918dec177dc189"
        ),
    },
    "duo": {
        "config.json": (
            "d133d602759160b42108668782c2ec154ddbb066873359cde89b42554af61c20"
        ),
        "model.safetensors": (
            "c9e98629579f5dc7c7fcf15cd10c66f585fd6cfa31a9ce4ac09255bc84ec9ad3"
        ),
    },
    "duo-distilled": {
        "config.json": (
            "5c4f85638cb277355344c47c31b43b3c47fd4d9e6f932e30b56ff8f4f76317e1"
        ),
        "model.safetensors": (
            "c4b66c48780483f7079e47b1a56e6245a12d83057533455f447e822ef20fe93f"
        ),
    },
}
"""The SHA-256 the files must have. Four of SEDD's (weights and
configurations) are those of ``tests/golden/published/manifest.json``, and the
three weights of UDLM and Duo those of ``CHECKPOINTS`` in
``tests/models/test_udlm_duo.py``, both recorded for the pinned revisions; a
test compares them. The three configurations of UDLM and Duo have no such
record: theirs were computed from local copies whose git blob ids are the ones
the Hub lists for those revisions, which no test checks."""

EACH_SEDD = [pytest.param(name, marks=pytest.mark.golden_published) for name in SEDDS]
EVERY = [
    *EACH_SEDD,
    *(
        pytest.param(name, marks=pytest.mark.published_files)
        for name in CLASSES
        if name not in SEDDS
    ),
]


# --- the files -------------------------------------------------------------------


def test_the_digests_are_the_recorded_ones() -> None:
    manifest = json.loads(golden.PUBLISHED_MANIFEST.read_text())["models"]
    for name in SEDDS:
        sources = manifest[name]["source_files"].values()
        assert DIGESTS[name] == {f["file"]: f["sha256"] for f in sources}
    for name, (_, _, _, sha256, _) in CHECKPOINTS.items():
        assert DIGESTS[name]["model.safetensors"] == sha256
    assert set(DIGESTS) == {*SEDDS, *CHECKPOINTS} == set(CLASSES)


def check_digests(directory: Path, digests: dict[str, str]) -> None:
    """Fail unless every named file has its SHA-256."""
    for file, expected in digests.items():
        actual = _digest(directory / file)
        assert actual == expected, f"{file} has SHA-256 {actual}"


def test_a_changed_file_is_refused(tmp_path: Path) -> None:
    contents = {"config.json": b"{}", "model.safetensors": b"weights"}
    digests = {f: hashlib.sha256(data).hexdigest() for f, data in contents.items()}
    for changed in (None, *contents):
        directory = tmp_path / str(changed)
        directory.mkdir()
        for file, data in contents.items():
            (directory / file).write_bytes(data + b" " * (file == changed))
        if changed is None:
            check_digests(directory, digests)
            continue
        with pytest.raises(AssertionError, match=f"{changed} has SHA-256"):
            check_digests(directory, digests)


def test_wrong_files_are_refused_before_they_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``published_directory`` is the only way to the files in this module."""
    monkeypatch.setenv(golden_models.WEIGHTS_VARIABLE, str(tmp_path))
    monkeypatch.setenv(golden.FILES_ENVIRONMENT_VARIABLE, str(tmp_path))
    for name in CLASSES:
        if name in SEDDS:
            directory = tmp_path / golden_models.WEIGHTS[name]
        else:
            repository, revision, *_ = CHECKPOINTS[name]
            directory = tmp_path.joinpath(
                "pretrained",
                "models--" + repository.replace("/", "--"),
                "snapshots",
                revision,
            )
        directory.mkdir(parents=True)
        for file in DIGESTS[name]:
            (directory / file).write_bytes(b"another file")
        with pytest.raises(AssertionError, match="has SHA-256"):
            _pair(name)


def published_directory(name: str) -> Path:
    """The directory of the published files, whose digests are checked; the
    test is skipped when its variable is not set."""
    if name in SEDDS:
        directory = golden_models._weights(name)
    else:
        directory = _published_file(name).parent
    check_digests(directory, DIGESTS[name])
    return directory


def _network(name: str, directory: Path) -> Any:
    if name == "sedd-small":
        return convert_sedd_checkpoint(directory)
    return CLASSES[name][1].from_pretrained(directory)


def _bind(name: str, network: Any) -> BoundMethod:
    """The network bound to its method; what the file says of the method is
    read from the model."""
    vocab_size = network.config.vocab_size
    if name in SEDDS:
        time_range = network.time_range() if name == "sedd-noeos-owt" else None
        method = sedd_method(mask_token_id=vocab_size - 1, time_range=time_range)
    elif name == "udlm-lm1b":
        method = udlm_method(vocab_size=vocab_size)
    else:
        method = duo_method(vocab_size=vocab_size)
    return method.bind(network)


def _composed(name: str, directory: Path) -> DiffusionLanguageModel:
    """The composed model with the tensors and the publisher's expression of
    the rotary frequencies."""
    model = convert_checkpoint(name, directory)
    if name not in SEDDS:
        return model
    assert model.network.config.rotary_frequencies == "negative_power"
    other = DiffusionLanguageModel(sedd_config(rotary_frequencies="reciprocal"))
    other.load_state_dict(model.state_dict(), strict=True)
    return other.eval()


def _pair(name: str) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The composed and the bound model of the same files, whose digests are
    checked first."""
    directory = published_directory(name)
    return _composed(name, directory), _bind(name, _network(name, directory))


# --- the entrance, the save and the stored values ---------------------------------


@pytest.mark.parametrize("name", EVERY)
def test_the_file_is_read_and_saved_as_it_is(
    tmp_path: Path,
    plain_auto: Register,
    name: str,
    one_thread: None,  # noqa: F811
) -> None:
    directory = published_directory(name)
    (weights,) = set(DIGESTS[name]) - {"config.json"}
    tensors: dict[str, Tensor] = _read(directory / weights)
    prefix = "" if name == "sedd-small" else "backbone."
    layout = {
        prefix + n.removeprefix("backbone."): shape
        for n, shape in _published_layout(VOCAB[name]).items()
    }
    if name == "sedd-noeos-owt":
        layout |= dict.fromkeys(NAMES, ())
    assert {n: tuple(v.shape) for n, v in tensors.items()} == layout
    assert {value.dtype for value in tensors.values()} == {torch.float32}

    plain_auto(register_plain_models)
    remote = {module for module in sys.modules if "transformers_modules" in module}
    if name == "sedd-small":
        network: Any = convert_sedd_checkpoint(directory)
    else:
        network = checks.load(directory, trust_remote_code=False)
    model: Any = network
    assert {m for m in sys.modules if "transformers_modules" in m} == remote
    config_class, model_class = CLASSES[name]
    assert type(model) is model_class and type(model.config) is config_class
    assert not model.training and model.reads_time
    assert model.config.vocab_size == VOCAB[name]
    assert model.config.max_position_embeddings == CONTEXT[name]

    # The file's names, which the loading information alone would not show.
    checks.assert_same_tensors(model.state_dict(), tensors)
    saved = tmp_path / "saved"
    frequencies = f"{prefix}{sedd.FREQUENCIES}"
    try:
        again: Any = checks.assert_saves_as_published(model, saved, tensors)
        # Plain, padded, structured and with position ids.
        checks.assert_same_predictions(
            again, model, VOCAB[name], time_conditioning=True
        )
        file = saved / "model.safetensors"
        check_stored_frequencies(file, frequencies, HEAD_DIM)
        if name == "sedd-noeos-owt":
            check_stored_time_range(file, STORED_RANGE)
    finally:
        # 560 to 680 MB.
        (saved / "model.safetensors").unlink(missing_ok=True)

    cpu = torch.device("cpu")
    computed = rotary_frequencies(HEAD_DIM, "reciprocal", cpu)
    assert_same_bits(tensors[frequencies], computed, "rotary frequencies")
    # The stored bits tell the two expressions apart.
    other = rotary_frequencies(HEAD_DIM, "negative_power", cpu)
    assert not same_bits(tensors[frequencies], other)
    if name == "sedd-noeos-owt":
        assert model.time_range() == again.time_range() == STORED_RANGE
        config = model.config
        assert (config.sampling_eps_min, config.sampling_eps_max) == (0.001, 0.999)


# --- against the composed model of the same file -----------------------------------


def _tokens(name: str, length: int) -> tuple[Tensor, Tensor]:
    """Clean tokens, and the same with about half of them masked or, for
    uniform diffusion, replaced."""
    generator = torch.Generator().manual_seed(80)
    size = VOCAB[name] - 1 if name in SEDDS else VOCAB[name]
    clean = torch.randint(0, size, (2, length), generator=generator)
    changed = torch.rand(clean.shape, generator=generator) < 0.5
    if name in SEDDS:
        return clean, clean.masked_fill(changed, size)
    noise = torch.randint(0, size, clean.shape, generator=generator)
    return clean, torch.where(changed, noise, clean)


def _states(name: str) -> dict[str, DiffusionState]:
    length = 24
    x, t = _tokens(name, length)[1], torch.tensor([0.3, 0.8])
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


SHORT_SAMPLERS: dict[str, tuple[Callable[[], Sampler], int]] = {
    # The options of each preset's sampler at 4 steps, and the calls.
    "sedd-small": (PUBLISHED_SAMPLERS["sedd-small"], 5),
    "sedd-noeos-owt": (PUBLISHED_SAMPLERS["sedd-noeos-owt"], 5),
    "udlm-lm1b": (
        lambda: InterpolatingAncestralSampler(
            LinearTimeGrid(4, t_end=1e-5), final_step="stop"
        ),
        4,
    ),
    "duo": (
        lambda: InterpolatingAncestralSampler(
            LinearTimeGrid(4, t_end=1e-5),
            sampling_dtype="float64",
            final_step="denoise",
        ),
        5,
    ),
    # The publisher's few-step setting.
    "duo-distilled": (udlm_duo_checks._distilled_sampler, 9),
}


@pytest.mark.parametrize("name", EVERY)
def test_the_predictions_and_a_short_sample_are_the_composed_models(
    name: str,
    one_thread: None,  # noqa: F811
) -> None:
    composed, bound = _pair(name)
    for part in ("process", "parameterization"):
        mine, theirs = getattr(bound, part), getattr(composed, part)
        assert type(mine) is type(theirs) and to_config(mine) == to_config(theirs)
    assert bound.time_input == composed.config.time_input == "total_noise"
    preset = {"udlm-lm1b": udlm_sampler}.get(
        name, sedd_sampler if name in SEDDS else duo_sampler
    )
    assert to_config(preset()) == composed.config.sampler
    for state in _states(name).values():
        with torch.no_grad():
            prediction, expected = on_copies(state, bound.predict, composed.predict)
        assert_same_prediction(prediction, expected)
        # Clean and padded positions are not read: 0 at the token, else -inf.
        read = state.x == VOCAB[name] - 1 if name in SEDDS else state.x >= 0
        if state.attention_mask is not None:
            read = read & state.attention_mask
        assert prediction.log_score is not None and bool(read.any())
        assert bool(prediction.log_score[read].isfinite().all())

    sampler, calls = SHORT_SAMPLERS[name]
    options = {"batch_size": 2, "seq_len": 32}
    actual = sedd_checks._sample(sampler(), bound, "loop", **options)
    reference = sedd_checks._sample(sampler(), composed, "loop", **options)
    sedd_checks._assert_same_samples(actual, reference)
    assert len(actual[2]) == calls


@pytest.mark.parametrize("name", EVERY)
def test_the_loss_and_the_gradients_are_the_composed_models(
    name: str,
    one_thread: None,  # noqa: F811
) -> None:
    """In train mode, with the published dropout. For ``sedd-noeos-owt`` the
    method has the range that the file stores and the composed model drops it:
    the times are the same."""
    composed, bound = _pair(name)
    batch = {"input_ids": _tokens(name, 24)[0]}
    checked = sedd_checks if name in SEDDS else udlm_duo_checks
    checked._compare_losses(composed, bound, batch)
    if name == "sedd-noeos-owt":
        # The range of config.json is another one, with other times.
        losses = []
        for time_range in (STORED_RANGE, (0.001, 0.999)):
            method = sedd_method(mask_token_id=VOCAB[name] - 1, time_range=time_range)
            generator = torch.Generator().manual_seed(12)
            own = {"input_ids": _tokens(name, 24)[0]}
            with torch.no_grad():
                losses.append(method.loss(bound.model.eval(), own, generator).loss)
        assert not same_bits(*losses)


# --- SEDD against the earlier implementation's records -------------------------------


def _with_the_recorded_expression(name: str, network: Any) -> Any:
    """The test-only network with the same tensors and the expression of the
    rotary frequencies that the outputs were recorded with."""
    classes: dict[str, tuple[Any, Any]] = {
        "sedd-small": (sedd.NegativePowerSEDDConfig, sedd.NegativePowerSEDD),
        "sedd-noeos-owt": (sedd.NegativePowerBD3LMConfig, sedd.NegativePowerBD3LM),
    }
    config_class, model_class = classes[name]
    other = model_class(config_class(**network.config.to_diff_dict()))
    other.load_state_dict(network.state_dict(), strict=True)
    return other.eval()


def _recorded_states(recorded: Any) -> dict[str, tuple[DiffusionState, dict]]:
    """Each recorded state, and what was recorded of its prediction."""
    out = {}
    for key in ("t0", "t1"):
        prefix = f"predict/{key}/"
        fields = {
            name.removeprefix(prefix): value
            for name, value in recorded.tensors.items()
            if name.startswith(prefix)
        }
        state = DiffusionState(x=fields.pop("state/x"), t=fields.pop("state/t"))
        out[key] = (state, fields)
    return out


@pytest.mark.parametrize("name", EACH_SEDD)
def test_the_recorded_predictions(published_golden, name: str) -> None:
    recorded = published_golden(name)
    directory = published_directory(name)
    network = _with_the_recorded_expression(name, _network(name, directory))
    bound = _bind(name, network)
    body = network if name == "sedd-small" else network.backbone
    seen: dict[str, Tensor] = {}
    # The recorded backbone reads the embedded tokens and the noise, and its
    # output is what the projection to the vocabulary reads.
    body.vocab_embed.register_forward_hook(
        lambda module, args, output: seen.update({"backbone/input/0": output})
    )
    body.output_layer.linear.register_forward_hook(
        lambda module, args, output: seen.update({"backbone/output": args[0]})
    )
    network.register_forward_hook(
        lambda module, args, kwargs, output: seen.update(
            {
                "denoiser/input/x": kwargs["input_ids"],
                "backbone/input/1": kwargs["timestep"],
                "denoiser/input/total_noise": kwargs["timestep"],
                "denoiser/output": output.logits,
            }
        ),
        with_kwargs=True,
    )
    for key, (state, fields) in _recorded_states(recorded).items():
        seen.clear()
        with torch.no_grad():
            prediction = bound.predict(state)
        assert prediction.x0 is None and prediction.log_probs is None
        assert prediction.log_score is not None
        actual = {
            **seen,
            "denoiser/input/t": state.t,
            "prediction/log_score": prediction.log_score,
        }
        assert actual.keys() == fields.keys()
        for field, value in fields.items():
            golden.assert_matches(actual[field], value, what=f"{key} {field}")


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("name", EACH_SEDD)
def test_the_recorded_samples(published_golden, name: str, form: str) -> None:
    """Four steps and discrete tokens can hide small differences of the
    logits."""
    recorded = published_golden(name)
    network = _network(name, published_directory(name))
    bound = _bind(name, _with_the_recorded_expression(name, network))
    sampler = PUBLISHED_SAMPLERS[name]()
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(bound)).sample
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


LARGEST_DIFFERENCE = {
    "sedd-small": {"t0": 2.6702880859375e-05, "t1": 4.00543212890625e-05},
    "sedd-noeos-owt": {"t0": 6.008148193359375e-05, "t1": 8.678436279296875e-05},
}
"""The largest absolute difference of the logits between the product classes
and the recorded outputs, measured once with torch 2.15.0 on the CPU and one
thread. The rotary frequencies of the two differ at 12 of 32 places. The
recorded logits reach 26 to 28 in magnitude."""


@pytest.mark.parametrize("name", EACH_SEDD)
def test_the_publishers_expression_moves_the_recorded_logits_little(
    published_golden, name: str
) -> None:
    """Not a criterion of agreement: it bounds how far the two expressions are
    from one another on the published weights. The difference is not zero and
    at most twice the one measured once, which is not itself asserted. The most
    likely token of every position is the recorded one."""
    recorded = published_golden(name)
    network = _network(name, published_directory(name))
    for key, (state, fields) in _recorded_states(recorded).items():
        noise, expected = (
            fields["denoiser/input/total_noise"],
            fields["denoiser/output"],
        )
        with torch.no_grad():
            logits = network(state.x, noise).logits
        assert torch.equal(logits.argmax(-1), expected.argmax(-1)), key
        largest = float((logits - expected).abs().max())
        assert 0 < largest <= 2 * LARGEST_DIFFERENCE[name][key], (key, largest)
