"""``from_pretrained(device_map="auto")`` with parts offloaded to the CPU and
to the disk gives the same outputs as the model loaded whole."""

from pathlib import Path

import torch
from transformers.models.t5.configuration_t5 import T5Config

from dlmkit.models import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    elf_config,
    mdlm_config,
)
from dlmkit.objectives import MDLMObjective
from dlmkit.registry import register
from dlmkit.schedules import TimeSampler

TINY_T5 = T5Config(
    vocab_size=64, d_model=16, d_kv=4, d_ff=32, num_layers=2, num_heads=4,
    dropout_rate=0.0,
)  # fmt: skip


def _config(name: str) -> DiffusionLanguageModelConfig:
    if name == "mdlm":
        return mdlm_config(
            vocab_size=64, hidden_size=64, num_layers=4, num_heads=4, cond_dim=16,
            dropout=0.0,
        )  # fmt: skip
    return elf_config(
        encoder=TINY_T5, allow_random_encoder=True, vocab_size=60,
        max_position_embeddings=16, bottleneck_dim=4, hidden_size=64,
        num_layers=4, num_heads=4,
    )  # fmt: skip


def _saved(path: Path, name: str = "mdlm") -> Path:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(_config(name))
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(path)
    return path


def _outputs(model: DiffusionLanguageModel) -> tuple[torch.Tensor, ...]:
    ids = torch.randint(0, 60, (2, 12), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        loss = model(input_ids=ids, generator=torch.Generator().manual_seed(3)).loss
        assert loss is not None
        if model.representation is not None:
            return (loss,)
        log_probs = model(input_ids=ids, timestep=torch.tensor([0.3, 0.8])).log_probs
    assert log_probs is not None
    return loss, log_probs


def test_offloading_to_the_cpu_and_the_disk_keeps_the_outputs(tmp_path: Path) -> None:
    path = _saved(tmp_path / "model")
    whole = DiffusionLanguageModel.from_pretrained(path)
    offloaded = DiffusionLanguageModel.from_pretrained(
        path,
        device_map="auto",
        max_memory={"cpu": 600_000},
        offload_folder=str(tmp_path / "offload"),
    )
    placements = set(offloaded.hf_device_map.values())
    assert "disk" in placements and placements - {"disk"}
    for actual, expected in zip(_outputs(offloaded), _outputs(whole), strict=True):
        assert torch.equal(actual, expected)


def test_an_elf_network_offloaded_to_the_disk_keeps_the_loss(tmp_path: Path) -> None:
    # An explicit map: "auto" would split ELF's backbone, whose time, guidance
    # and mode tokens are parameters of the backbone itself, and accelerate
    # warns that such keys are not submodules (the outputs are the same).
    path = _saved(tmp_path / "model", "elf")
    whole = DiffusionLanguageModel.from_pretrained(path)
    device_map = {
        "network": "disk",
        "representation": "cpu",
        "process": "cpu",
        "parameterization": "cpu",
        "objective": "cpu",
    }
    offloaded = DiffusionLanguageModel.from_pretrained(
        path, device_map=device_map, offload_folder=str(tmp_path / "offload")
    )
    assert offloaded.hf_device_map == device_map
    for actual, expected in zip(_outputs(offloaded), _outputs(whole), strict=True):
        assert torch.equal(actual, expected)


def test_device_map_auto_on_the_cpu_alone_keeps_the_outputs(tmp_path: Path) -> None:
    path = _saved(tmp_path / "model")
    whole = DiffusionLanguageModel.from_pretrained(path)
    mapped = DiffusionLanguageModel.from_pretrained(path, device_map="cpu")
    assert {p.device.type for p in mapped.parameters()} == {"cpu"}
    for actual, expected in zip(_outputs(mapped), _outputs(whole), strict=True):
        assert torch.equal(actual, expected)


@register("test_offload_mdlm_with_buffer")
class _ObjectiveWithBuffer(MDLMObjective):
    """A user's objective that holds a tensor (a buffer)."""

    # Annotated with the kind, so that the saved time sampler "uniform" (also
    # the name of a process) is read as a time sampler.
    def __init__(self, time_sampler: TimeSampler | None = None) -> None:
        super().__init__(time_sampler)
        self.register_buffer("scale", torch.ones(()))


def test_only_the_hooks_of_components_without_tensors_are_removed(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(_config("mdlm"))
    model.swap(objective=_ObjectiveWithBuffer())
    model.save_pretrained(tmp_path / "model")
    offloaded = DiffusionLanguageModel.from_pretrained(
        tmp_path / "model",
        device_map="auto",
        max_memory={"cpu": 600_000},
        offload_folder=str(tmp_path / "offload"),
    )
    assert not hasattr(offloaded.process, "_hf_hook")
    assert not hasattr(offloaded.parameterization, "_hf_hook")
    # A component that holds tensors keeps the hook that places them.
    assert hasattr(offloaded.objective, "_hf_hook")
