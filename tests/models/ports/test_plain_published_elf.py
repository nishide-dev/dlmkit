"""The plain ``ELF`` on the published ELF-B checkpoint and the published
T5-small encoder, on the CPU in float32 with one intra-op thread:

- the identity of the files: their SHA-256, or nothing is read (every test on
  the files goes through this check);
- the conversion (``convert_elf_checkpoint``): the model holds the names and
  bits of the 167 tensors of the moving average, but for the two kernels,
  which are transposed under their layers' names, and the encoder's weights,
  frozen;
- the save: the 167 tensors without the encoder's, read back by ``AutoModel``
  with nothing missing, unexpected or mismatched and the encoder from its
  referenced repository and revision; the model read back computes bit for bit
  what the first one does;
- against the composed model that ``convert_checkpoint`` reads from the same
  files, in the same process, bit for bit: the predictions of both modes, the
  encoder's states, the unembedding, a short sample, and the loss, the metrics
  and the gradients of one batch. The two models share the computation, so an
  error in it does not show here;
- against the outputs recorded from the earlier implementation (not the
  publisher's code), by the goldens' rule: the predictions and the unembedding
  at two times, the encoding of one padded batch, and a four-step sample in
  both forms.

Nothing is compared with the publisher's code. The files are not distributed
and are never downloaded here. The tests are marked ``golden_published`` and
read ``DLMKIT_PUBLISHED_WEIGHTS`` (see
``tests/models/test_golden_published.py``), which also needs the
``config.yml`` beside the checkpoint; without the variable they are skipped.
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers.models.t5.modeling_t5 import T5EncoderModel

from dlmkit._methods.method import BoundMethod
from dlmkit.models import DiffusionLanguageModel
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.conversion import _read
from dlmkit.models.elf._plain_conversion import convert_elf_checkpoint
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.models.elf.configuration_elf import T5_SMALL_REVISION, T5_SMALL_SOURCE
from dlmkit.objectives import ELFState
from dlmkit.registry import to_config
from dlmkit.samplers import StepSampler
from tests.golden import golden
from tests.models.ports.test_plain_published_score_ddit import check_digests
from tests.models.ports.test_published_ports import (
    one_thread,  # noqa: F401 (a fixture)
)
from tests.plain import elf_layout as layout
from tests.plain.ddit_layouts import checks
from tests.plain.test_elf_loading import (
    _assert_the_published_tensors,
    _method,
    _without_encoder,
)
from tests.plain.test_llada_method import assert_same, assert_same_prediction
from tests.support import golden_models
from tests.support.bits import assert_same_bits, same_bits
from tests.support.golden_samplers import PUBLISHED_SAMPLERS, run

pytestmark = pytest.mark.filterwarnings("error")

Register = Callable[[Callable[[], object]], None]

VOCAB, WIDTH = 32100, 512
WEIGHTS = {
    "config.yml": "cce48467f0a54b99d9512e2d0bc670f9cddcc211436c98a0076591f0be9ebfa8",
    "checkpoint_95085": (
        "52c21bfb7f920e785e0e780645c411c94e4541af4cee8f85b6f555f826d4c283"
    ),
}
ENCODER = {
    "config.json": "530e25060e3a8d5f7b0fcf53bfea9f3601165161f3b1914676e98d97cf07bcf1",
    "model.safetensors": (
        "bd944e5f1b3ad9b70dd9d00010a517059e19265671076b8b0a4a58d9491842bc"
    ),
}
"""The SHA-256 the files must have. Those of the two weights are the ones that
``tests/golden/published/manifest.json`` records for the pinned revisions. The
two configurations have no such record: theirs were computed from copies in a
local Hub cache at those revisions, whose git blob ids are the names the cache
gives them."""


# --- the files -------------------------------------------------------------------


def test_the_digests_are_the_recorded_ones() -> None:
    manifest = json.loads(golden.PUBLISHED_MANIFEST.read_text())["models"]["elf-b"]
    sources = manifest["source_files"]
    for listed, digests in (("weights", WEIGHTS), ("encoder", ENCODER)):
        assert digests[sources[listed]["file"]] == sources[listed]["sha256"]
    assert (T5_SMALL_SOURCE, T5_SMALL_REVISION) == (
        "google-t5/t5-small",
        "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
    )


def published_directories() -> tuple[Path, Path]:
    """The directories of the checkpoint and of the encoder, whose digests are
    checked; the test is skipped when the variable is not set."""
    file = golden_models._weights("elf-b")
    weights, encoder = file.parent, file.parents[2] / golden_models.ELF_ENCODER
    check_digests(weights, WEIGHTS)
    check_digests(encoder, ENCODER)
    return weights, encoder


def _convert() -> ELF:
    weights, encoder = published_directories()
    return convert_elf_checkpoint(weights, encoder=encoder, local_files_only=True)


def _hub_cache(directory: Path, encoder: Path) -> Path:
    """A Hub cache that holds the checked copy of the encoder as the
    repository and the revision that the configuration references."""
    name = "models--" + T5_SMALL_SOURCE.replace("/", "--")
    snapshot = directory / name / "snapshots" / T5_SMALL_REVISION
    snapshot.mkdir(parents=True)
    for file in ENCODER:
        (snapshot / file).symlink_to((encoder / file).resolve())
    return directory


# --- the conversion and the save ---------------------------------------------------


def _states() -> dict[str, ELFState]:
    """Rows of both modes: plain, with a self-conditioning input, and
    padded."""
    generator = torch.Generator().manual_seed(80)
    x, condition = torch.randn(2, 3, 24, WIDTH, generator=generator).unbind()
    given: dict[str, Any] = {
        "x": x,
        "t": torch.tensor([0.3, 0.8, 0.0]),
        "guidance_scale": torch.tensor([0.5, 3.0, 1.0]),
        "decode": torch.tensor([False, False, True]),
    }
    valid = torch.ones(3, 24, dtype=torch.bool)
    valid[1, 15:] = False
    return {
        "plain": ELFState(**given, self_condition=torch.zeros_like(x)),
        "conditioned": ELFState(**given, self_condition=condition),
        "padded": ELFState(**given, self_condition=condition, attention_mask=valid),
    }


def _tokens() -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(81)
    ids = torch.randint(0, VOCAB, (6, 24), generator=generator)
    valid = torch.ones(6, 24, dtype=torch.bool)
    valid[1, 15:] = False
    return ids, valid


def _assert_same_outputs(actual: BoundMethod, expected: Any) -> None:
    """The predictions, the unembedding and the encoder's states, bit for
    bit."""
    mine: Any = actual.representation
    theirs: Any = expected.representation
    with torch.no_grad():
        for state in _states().values():
            reference = expected.predict(state)
            assert_same_prediction(actual.predict(state), reference)
            x0 = reference.x0
            assert x0 is not None and bool(x0.isfinite().all()) and x0.std() > 0
            assert_same(mine.unembed_logits(x0), theirs.unembed_logits(x0), "logits")
            assert_same(mine.unembed(x0), theirs.unembed(x0), "tokens")
        ids, valid = _tokens()
        for mask in (None, valid):
            assert_same(mine.encode(ids, mask), theirs.encode(ids, mask), "states")


@pytest.mark.golden_published
def test_the_checkpoint_is_converted_saved_and_read_back(
    tmp_path: Path,
    plain_auto: Register,
    one_thread: None,  # noqa: F811
) -> None:
    weights, encoder = published_directories()
    checkpoint = _read(weights / "checkpoint_95085")
    tensors: dict[str, Tensor] = checkpoint["ema_params1"]
    assert {n: tuple(v.shape) for n, v in tensors.items()} == layout.shapes(
        layers=12, width=768, heads=12, dim=WIDTH, bottleneck=128, vocab=VOCAB
    )
    assert {value.dtype for value in tensors.values()} == {torch.float32}
    # The trained weights have the same names and other values.
    trained = checkpoint["params"]
    assert set(trained) == set(tensors)
    assert not any(same_bits(trained[name], value) for name, value in tensors.items())

    source = T5EncoderModel.from_pretrained(encoder, local_files_only=True).eval()
    model = _convert()
    assert type(model) is ELF and not model.training
    config = model.config
    assert (config.vocab_size, config.max_position_embeddings) == (VOCAB, 1024)
    assert (config.latent_mean, config.latent_std) == (0.0, 0.2)
    assert config.encoder_source == T5_SMALL_SOURCE
    assert config.encoder_revision == T5_SMALL_REVISION
    _assert_the_published_tensors(_without_encoder(model), tensors)
    layout.assert_same_encoder(model, source)

    plain_auto(register_plain_models)
    remote = {module for module in sys.modules if "transformers_modules" in module}
    saved = tmp_path / "saved"
    try:
        model.save_pretrained(saved)
        _assert_the_published_tensors(load_file(saved / "model.safetensors"), tensors)
        again: Any = checks.load(
            saved,
            trust_remote_code=False,
            cache_dir=_hub_cache(tmp_path / "hub", encoder),
            local_files_only=True,
        )
    finally:
        # About 420 MB.
        (saved / "model.safetensors").unlink(missing_ok=True)
    assert {m for m in sys.modules if "transformers_modules" in m} == remote
    assert type(again) is ELF
    checks.assert_same_tensors(again.state_dict(), model.state_dict())
    layout.assert_same_encoder(again, source)
    _assert_same_outputs(_method().bind(again), _method().bind(model))


# --- against the composed model of the same files ------------------------------------


def _pair() -> tuple[DiffusionLanguageModel, BoundMethod]:
    composed = golden_models.published_model("elf-b")
    return composed, _method().bind(_convert())


@pytest.mark.golden_published
def test_the_outputs_and_a_short_sample_are_the_composed_models(
    one_thread: None,  # noqa: F811
) -> None:
    composed, bound = _pair()
    for part in ("process", "parameterization", "objective"):
        mine, theirs = getattr(bound, part), getattr(composed, part)
        assert type(mine) is type(theirs) and to_config(mine) == to_config(theirs)
    assert bound.time_input == composed.config.time_input
    _assert_same_outputs(bound, composed)
    results = []
    for model in (composed, bound):
        sampler = PUBLISHED_SAMPLERS["elf-b"]()
        results.append(run(sampler.sample, model, batch_size=2, seq_len=32))
    expected, actual = results
    assert_same(actual.output.tokens, expected.output.tokens, "tokens")
    assert_same(actual.output.final_state, expected.output.final_state, "final state")
    assert_same(actual.call_times, expected.call_times, "times")
    assert actual.output.nfe == expected.output.nfe == len(actual.calls) == 5
    assert actual.generator_state_sha256 == expected.generator_state_sha256


@pytest.mark.golden_published
def test_the_loss_and_the_gradients_are_the_composed_models(
    one_thread: None,  # noqa: F811
) -> None:
    composed, bound = _pair()
    composed.train()
    bound.train()
    ids, valid = _tokens()
    batch = {"input_ids": ids, "attention_mask": valid}
    generators = [torch.Generator().manual_seed(12) for _ in range(2)]
    torch.manual_seed(5)
    expected = composed(**batch, generator=generators[0])
    expected.loss.backward()
    torch.manual_seed(5)
    actual = bound.method.loss(bound.model, batch, generators[1])
    actual.loss.backward()
    assert torch.equal(generators[0].get_state(), generators[1].get_state())
    assert_same(actual.loss, expected.loss, "loss")
    assert actual.metrics is not None and expected.metrics is not None
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    theirs = {name: p.grad for name, p in composed.named_parameters()}
    compared = 0
    for name, parameter in bound.network.named_parameters():
        if name.startswith("encoder."):
            assert parameter.grad is None, name
            continue
        reference = theirs[layout.todays_name(layout.KERNELS.get(name, name))]
        assert reference is not None and parameter.grad is not None, name
        assert_same_bits(parameter.grad, reference, name)
        # The seed draws rows of both modes, so that every tensor is used.
        assert bool(reference.any()), name
        compared += 1
    assert compared == 167


# --- against the earlier implementation's records ------------------------------------


@pytest.mark.golden_published
def test_the_recorded_outputs(published_golden) -> None:
    recorded = published_golden("elf-b")
    network = _convert()
    bound = _method().bind(network)
    seen: dict[str, Any] = {}
    original = network._run_backbone

    def backbone(*args: Any) -> Tensor:
        output = original(*args)
        seen["backbone"] = (args, output)
        return output

    network.__dict__["_run_backbone"] = backbone
    network.register_forward_hook(
        lambda module, args, kwargs, output: seen.update(network=(kwargs, output)),
        with_kwargs=True,
    )
    representation: Any = bound.representation
    for key in ("t0", "t1"):
        prefix = f"predict/{key}/"
        fields = {
            name.removeprefix(prefix): value
            for name, value in recorded.tensors.items()
            if name.startswith(prefix)
        }
        state = ELFState(
            **{
                name.removeprefix("state/"): fields.pop(name)
                for name in list(fields)
                if name.startswith("state/")
            }
        )
        with torch.no_grad():
            prediction = bound.predict(state)
            assert prediction.x0 is not None
            logits = representation.unembed_logits(prediction.x0)
        assert prediction.log_probs is None and prediction.log_score is None
        args, hidden = seen["backbone"]
        given, output = seen["network"]
        # The attention mask, which the recorded calls did not have.
        assert args[4] is None and given["attention_mask"] is None
        actual = {
            **{f"backbone/input/{i}": value for i, value in enumerate(args[:4])},
            "backbone/output": hidden,
            "denoiser/input/x": given["latents"],
            "denoiser/input/t": given["timestep"],
            "denoiser/input/self_condition": given["self_condition"],
            "denoiser/input/guidance_scale": given["guidance_scale"],
            "denoiser/input/decode": given["decode"],
            "denoiser/output": output.logits,
            "prediction/x0": prediction.x0,
            "unembed_logits": logits,
        }
        assert actual.keys() == fields.keys()
        for name, value in fields.items():
            golden.assert_matches(actual[name], value, what=f"{key} {name}")
    encoded = representation.encode(
        recorded.tensors["representation/input_ids"],
        recorded.tensors["representation/attention_mask"],
    )
    golden.assert_matches(
        encoded, recorded.tensors["representation/encode_masked"], what="encoding"
    )


@pytest.mark.golden_published
@pytest.mark.parametrize("form", ["loop", "step"])
def test_the_recorded_samples(published_golden, form: str) -> None:
    recorded = published_golden("elf-b")
    bound = _method().bind(_convert())
    sampler = PUBLISHED_SAMPLERS["elf-b"]()
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(bound)).sample
    entry, tensors = recorded.entry["sample"], recorded.tensors
    result = run(
        sample, bound, batch_size=entry["batch_size"], seq_len=entry["seq_len"]
    )
    assert result.output.nfe == entry["nfe"]
    assert len(result.calls) == entry["model_calls"]
    for value, name in (
        (result.output.tokens, "tokens"),
        (result.output.final_state, "final_state"),
        (result.call_times, "call_times"),
        (result.generator_next, "generator_next"),
    ):
        golden.assert_matches(value, tensors[f"sample/{name}"], what=name)
    if golden.comparison_mode() == "bitwise":
        assert result.generator_state_sha256 == entry["generator_state_sha256"]
