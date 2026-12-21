"""The experts implementation of the DiffusionGemma port.

The port's network holds transformers' own experts modules, so it runs the
implementation transformers selects for transformers' own DiffusionGemma
classes, and takes the choice in transformers' ways: ``set_experts_implementation``
and the ``experts_implementation`` keyword of ``from_pretrained`` (through
the composed model, ``{"network": ...}``).

transformers decides whether a class may choose its experts implementation by
reading its module's source, and caches the answer on the class, so a
subclass can inherit the answer cached on a parent by an earlier model in the
process. Each test here starts without any cached answer (the fixture below
removes them and restores them afterwards). Writing a checkpoint builds
transformers' model, so the tests that write one remove the answers again
afterwards; every test then builds or loads the port before any transformers
DiffusionGemma model, so that the result does not depend on what ran before.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import PreTrainedModel
from transformers.models.diffusion_gemma import (
    DiffusionGemmaConfig as TransformersDiffusionGemmaConfig,
)
from transformers.models.diffusion_gemma import (
    DiffusionGemmaForBlockDiffusion,
    modeling_diffusion_gemma,
)
from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaTextExperts,
)

from dlmkit.models import DiffusionGemmaModel, DiffusionLanguageModel
from dlmkit.models.diffusion_gemma import modeling_diffusion_gemma as port_module
from tests.models.ports.test_diffusion_gemma import TEXT, VISION, C, _config
from tests.models.ports.test_diffusion_gemma_published import write_published

CACHED = "_can_set_experts_implementation_cached_value"


def _classes() -> list[type]:
    found: list[type] = [DiffusionLanguageModel]
    for module in (modeling_diffusion_gemma, port_module):
        found += [
            value
            for value in vars(module).values()
            if isinstance(value, type) and issubclass(value, PreTrainedModel)
        ]
    return found


def _forget() -> None:
    """Remove the answers cached during the test."""
    for cls in _classes():
        if CACHED in vars(cls):
            delattr(cls, CACHED)


@pytest.fixture(autouse=True)
def _no_cached_answers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for cls in _classes():
        if CACHED in vars(cls):
            monkeypatch.delattr(cls, CACHED)
    yield
    # monkeypatch restores only what it removed.
    _forget()


def _checkpoint(directory: Path) -> Path:
    """A small checkpoint in the publisher's layout, written by transformers'
    model, with the answers that writing cached removed."""
    write_published(directory, seed=3)
    _forget()
    return directory


def _in_effect(model: nn.Module) -> set[str]:
    """The implementations the experts modules run: the value each reads
    from its configuration at every call (transformers' experts decorator
    stores the configuration on the module without declaring it)."""
    found = {
        vars(module)["config"]._experts_implementation
        for module in model.modules()
        if isinstance(module, DiffusionGemmaTextExperts)
    }
    assert found
    return found


def _transformers_default() -> set[str]:
    config = TransformersDiffusionGemmaConfig(
        text_config=dict(TEXT), vision_config=dict(VISION), canvas_length=C
    )
    return _in_effect(DiffusionGemmaForBlockDiffusion(config))


def test_a_built_network_runs_transformers_default() -> None:
    network = DiffusionGemmaModel(_config())
    assert _in_effect(network) == _transformers_default()


def test_a_loaded_network_runs_transformers_default(tmp_path: Path) -> None:
    model = DiffusionLanguageModel.from_pretrained(str(_checkpoint(tmp_path)))
    found = _in_effect(model)
    publisher = DiffusionGemmaForBlockDiffusion.from_pretrained(tmp_path)
    assert found == _in_effect(publisher)
    saved = tmp_path / "saved"
    model.network.save_pretrained(saved)
    _forget()
    assert _in_effect(DiffusionGemmaModel.from_pretrained(saved)) == found


@pytest.mark.parametrize("experts", ["eager", "grouped_mm"])
def test_the_network_sets_the_implementation(experts: str) -> None:
    network = DiffusionGemmaModel(_config())
    other = "grouped_mm" if experts == "eager" else "eager"
    network.set_experts_implementation(other)
    network.set_experts_implementation(experts)
    assert _in_effect(network) == {experts}
    assert network.get_experts_implementation()["text_config"] == experts


@pytest.mark.parametrize("experts", ["eager", "grouped_mm"])
def test_loading_takes_the_implementation(tmp_path: Path, experts: str) -> None:
    model = DiffusionLanguageModel.from_pretrained(
        str(_checkpoint(tmp_path)), experts_implementation={"network": experts}
    )
    assert _in_effect(model) == {experts}
    saved = tmp_path / "saved"
    model.network.save_pretrained(saved)
    network = DiffusionGemmaModel.from_pretrained(saved, experts_implementation=experts)
    assert _in_effect(network) == {experts}


def test_the_choice_is_not_saved(tmp_path: Path) -> None:
    """transformers does not write the experts implementation to the saved
    configuration, so a model saved with ``"eager"`` and read back without a
    choice runs the default again: the port, directly and through the
    composed model, as transformers' own class does."""
    checkpoint = _checkpoint(tmp_path / "checkpoint")
    network = DiffusionGemmaModel(_config())
    network.set_experts_implementation("eager")
    network.save_pretrained(tmp_path / "network")
    model = DiffusionLanguageModel.from_pretrained(
        str(checkpoint), experts_implementation={"network": "eager"}
    )
    assert _in_effect(model) == {"eager"}
    model.save_pretrained(tmp_path / "model")
    for directory in ("network", "model"):
        text = (tmp_path / directory / "config.json").read_text()
        assert "experts_implementation" not in text
    reread = DiffusionGemmaModel.from_pretrained(tmp_path / "network")
    assert _in_effect(reread) == {"grouped_mm"}
    composed = DiffusionLanguageModel.from_pretrained(str(tmp_path / "model"))
    assert _in_effect(composed) == {"grouped_mm"}
    publisher = DiffusionGemmaForBlockDiffusion.from_pretrained(
        checkpoint, experts_implementation="eager"
    )
    publisher.save_pretrained(tmp_path / "publisher")
    reread = DiffusionGemmaForBlockDiffusion.from_pretrained(tmp_path / "publisher")
    assert _in_effect(reread) == {"grouped_mm"}


def test_both_implementations_give_the_same_float32_logits() -> None:
    torch.manual_seed(0)
    network = DiffusionGemmaModel(_config()).eval()
    clean, length = 5, 11
    tokens = torch.randint(
        0, TEXT["vocab_size"], (2, length), generator=torch.Generator().manual_seed(1)
    )
    time = torch.full((2, length), 0.5)
    time[:, :clean] = 0.0
    rows = torch.arange(length)[:, None]
    structure = ((torch.arange(length)[None, :] <= rows) | (rows >= clean))[None, None]

    def logits(experts: str) -> torch.Tensor:
        network.set_experts_implementation(experts)
        with torch.no_grad():
            return network(
                input_ids=tokens,
                timestep=time,
                attention_mask=structure.expand(2, 1, length, length),
                position_ids=torch.arange(length)[None],
            ).logits

    # Observed equal bit for bit in float32 on the CPU for this configuration
    # (a regression target); other devices and kernels may round otherwise.
    assert torch.equal(logits("eager"), logits("grouped_mm"))


def test_in_bfloat16_the_implementations_differ_by_rounding_only() -> None:
    """In bfloat16 the router's weights stay float32, and the two
    implementations round the weighted outputs of the experts at different
    points. Each rounds the ``K`` weighted outputs and their sum to bfloat16,
    each rounding at most half a spacing (``eps / 2`` of the magnitude), so
    each is within ``eps * S`` of the exact sum, ``S`` being the sum of the
    weighted outputs' magnitudes, and the two within ``2 * eps * S`` (to
    first order). Where the outputs cancel, this is many spacings of the
    result; up to ``1.0 * eps * S`` was observed. Through the network's
    layers the differences grow (on the configuration of
    ``test_both_implementations_give_the_same_float32_logits`` in bfloat16,
    up to about 0.034 on logits no larger than 0.44 in magnitude were
    observed), so the network's logits are not compared in bfloat16."""
    torch.manual_seed(0)
    network = DiffusionGemmaModel(_config()).to(torch.bfloat16).eval()
    experts = next(
        module
        for module in network.modules()
        if isinstance(module, DiffusionGemmaTextExperts)
    )
    generator = torch.Generator().manual_seed(0)
    tokens, k = 256, TEXT["top_k_experts"]
    hidden = 3 * torch.randn(tokens, TEXT["hidden_size"], generator=generator)
    hidden = hidden.to(torch.bfloat16)
    experts_count = TEXT["num_experts"]
    index = torch.stack(
        [torch.randperm(experts_count, generator=generator)[:k] for _ in range(tokens)]
    )
    weights = torch.softmax(torch.randn(tokens, k, generator=generator), dim=-1)

    def output(experts_implementation: str, columns: slice) -> torch.Tensor:
        network.set_experts_implementation(experts_implementation)
        with torch.no_grad():
            return experts(hidden, index[:, columns], weights[:, columns]).float()

    eager = output("eager", slice(None))
    grouped = output("grouped_mm", slice(None))
    magnitude = sum(output("eager", slice(j, j + 1)).abs() for j in range(k))
    assert isinstance(magnitude, torch.Tensor)
    bound = 2 * torch.finfo(torch.bfloat16).eps * magnitude
    assert not torch.equal(eager, grouped)
    assert ((eager - grouped).abs() <= bound).all()
