"""Sharing a model that holds a user's components with transformers' own
custom-code mechanism, used as it is.

The user's module subclasses the composed model and its configuration (with
its own ``model_type`` and an explicit ``__init__``), registers both for the
Auto classes and holds the user's objective and network. ``save_pretrained``
then copies the module next to the weights and writes ``auto_map``, and
another process loads the model with
``AutoModel.from_pretrained(directory, trust_remote_code=True)``.

Every model here is saved and loaded in separate Python processes, so that
the loading process has not imported the user's module and the test process
registers nothing. The module is a real file in a temporary directory (a class
defined in ``__main__`` is not copied, which is one of the cases). The
processes run offline, with the Hugging Face home and module cache inside the
test's temporary directory, so the user's caches are not touched.

The behaviour pinned here is transformers' (the version in the lock); the
tests record what DLMKit's users meet when they follow the guide's recipe.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

USER_MODULE = '''\
"""A user's method: a network, an objective and the composed model's
subclass, registered for transformers' Auto classes."""

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.models import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    DiffusionNetwork,
    NetworkOutput,
)
from dlmkit.objectives import MDLMObjective
from dlmkit.registry import register


class TinyMixerConfig(PreTrainedConfig):
    model_type = "sharing_test_mixer"

    def __init__(self, vocab_size: int = 9, hidden_size: int = 16, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        super().__init__(**kwargs)


class TinyMixer(DiffusionNetwork):
    config_class = TinyMixerConfig
    reads_time = False
    capabilities = ()

    def __init__(self, config: TinyMixerConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.mix = nn.Linear(config.hidden_size, config.hidden_size)
        self.head = nn.Linear(config.hidden_size, config.vocab_size)
        self.post_init()

    def forward(self, input_ids=None, timestep=None, attention_mask=None, **kwargs):
        h = self.embed(input_ids)
        pooled = h.mean(1, keepdim=True)
        return NetworkOutput(logits=self.head(torch.relu(h + self.mix(pooled))))


AutoConfig.register("sharing_test_mixer", TinyMixerConfig, exist_ok=True)
AutoModel.register(TinyMixerConfig, TinyMixer, exist_ok=True)


@register("sharing_test_scaled_mdlm")
class ScaledMDLMObjective(MDLMObjective):
    """MDLM's loss multiplied by a constant."""

    def __init__(self, scale: float = 1.0, normalization: str = "token") -> None:
        super().__init__(normalization=normalization)
        self.scale = scale

    def forward(self, model, input_ids, attention_mask=None, **kwargs):
        out = super().forward(model, input_ids, attention_mask, **kwargs)
        out.loss = out.loss * self.scale
        return out


class SharedDLMConfig(DiffusionLanguageModelConfig):
    model_type = "sharing_test_dlm"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class SharedDLM(DiffusionLanguageModel):
    config_class = SharedDLMConfig


SharedDLMConfig.register_for_auto_class()
SharedDLM.register_for_auto_class("AutoModel")
'''

SAME_TYPE_MODULE = (
    USER_MODULE.replace("sharing_test_", "sharing_same_type_")
    .replace('    model_type = "sharing_same_type_dlm"\n\n', "")
    .replace("SharedDLM", "SameTypeDLM")
)
"""The same module, whose configuration subclass keeps DLMKit's own
``model_type``."""

COMMON = """\
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from dlmkit.types import DiffusionState

VOCAB = 9


def state():
    draws = torch.Generator().manual_seed(1)
    x = torch.randint(0, VOCAB - 1, (2, 6), generator=draws)
    x[:, ::2] = VOCAB - 1
    return DiffusionState(x=x, t=torch.tensor([0.3, 0.7]))


def outputs(model):
    from dlmkit.samplers import ConfidenceUnmaskingSampler

    model.eval()
    with torch.no_grad():
        prediction = model.predict(state())
        tokens = model.generate(
            sampler=ConfidenceUnmaskingSampler(num_steps=3),
            batch_size=2,
            seq_len=6,
            generator=torch.Generator().manual_seed(0),
        ).tokens
    tensors = {f"weight.{k}": v.contiguous() for k, v in model.state_dict().items()}
    tensors["log_probs"] = prediction.log_probs.contiguous()
    tensors["tokens"] = tokens.contiguous()
    return tensors


def report(**fields):
    # On a line of its own: transformers' prompt does not end its line.
    print("\\nRESULT " + json.dumps(fields))
"""

SAVE = (
    COMMON
    + """
code, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(code))

import same_type_method
import shared_method
from dlmkit.models import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    mdlm_config,
)


def build(module, model_class, config_class):
    torch.manual_seed(0)
    config = mdlm_config(
        network=module.TinyMixerConfig(vocab_size=VOCAB),
        objective=module.ScaledMDLMObjective(scale=0.5),
    )
    return model_class(config_class(**config.to_dict()))


model = build(shared_method, shared_method.SharedDLM, shared_method.SharedDLMConfig)
model.save_pretrained(out / "shared")
save_file(outputs(model), out / "shared-reference.safetensors")

model = build(
    same_type_method,
    same_type_method.SameTypeDLM,
    same_type_method.SameTypeDLMConfig,
)
model.save_pretrained(out / "same_type")


# The network alone registered for the Auto classes, in a model of DLMKit's
# own class.
shared_method.TinyMixerConfig.register_for_auto_class()
shared_method.TinyMixer.register_for_auto_class("AutoModel")
model = build(shared_method, DiffusionLanguageModel, DiffusionLanguageModelConfig)
model.save_pretrained(out / "network_only")


# The subclasses defined in __main__ (this script), as in a notebook.
class MainDLMConfig(DiffusionLanguageModelConfig):
    model_type = "sharing_test_main_dlm"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class MainDLM(DiffusionLanguageModel):
    config_class = MainDLMConfig


MainDLMConfig.register_for_auto_class()
MainDLM.register_for_auto_class("AutoModel")
model = build(shared_method, MainDLM, MainDLMConfig)
model.save_pretrained(out / "main")
report(ok=True)
"""
)

LOAD = (
    COMMON
    + """
directory, how = Path(sys.argv[1]), sys.argv[2]
extra = sys.argv[3:]
try:
    if how == "auto":
        from transformers import AutoModel

        model = AutoModel.from_pretrained(directory, trust_remote_code=True)
    elif how == "auto_after_dlmkit":
        import dlmkit.models  # noqa: F401
        from transformers import AutoModel

        model = AutoModel.from_pretrained(directory, trust_remote_code=True)
    elif how == "auto_untrusted":
        from transformers import AutoModel

        model = AutoModel.from_pretrained(directory)
    elif how == "auto_refused":
        from transformers import AutoModel

        model = AutoModel.from_pretrained(directory, trust_remote_code=False)
    elif how == "dlmkit":
        from dlmkit.models import DiffusionLanguageModel

        model = DiffusionLanguageModel.from_pretrained(directory)
    elif how == "dlmkit_trusted":
        from dlmkit.models import DiffusionLanguageModel

        model = DiffusionLanguageModel.from_pretrained(
            directory, trust_remote_code=True
        )
    elif how == "subclass":
        sys.path.insert(0, extra[0])
        import shared_method

        model = shared_method.SharedDLM.from_pretrained(directory)
    else:
        raise AssertionError(how)
except Exception as error:
    report(ok=False, type=type(error).__name__, message=str(error))
    raise SystemExit(0)

fields = {
    "model": type(model).__name__,
    "model_module": type(model).__module__,
    "config": type(model.config).__name__,
    "network": type(model.network).__name__,
    "network_module": type(model.network).__module__,
    "objective": type(model.objective).__name__,
    "objective_module": type(model.objective).__module__,
    "scale": model.objective.scale,
}
tensors = outputs(model)
if "--compare" in extra:
    reference = load_file(extra[extra.index("--compare") + 1])
    fields["same_keys"] = sorted(reference) == sorted(tensors)
    fields["equal"] = sorted(
        key
        for key in reference
        if key in tensors
        and reference[key].dtype == tensors[key].dtype
        and torch.equal(reference[key], tensors[key])
    ) == sorted(reference)
if "--save" in extra:
    model.save_pretrained(extra[extra.index("--save") + 1])
if "--import-original" in extra:
    sys.path.insert(0, extra[extra.index("--import-original") + 1])
    try:
        import shared_method  # noqa: F401
    except Exception as error:
        fields["import_error"] = {"type": type(error).__name__, "message": str(error)}
report(ok=True, **fields)
"""
)


def _environment(home: Path) -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("HF_", "TRANSFORMERS_", "HUGGINGFACE_"))
        and key != "PYTHONPATH"
    }
    environment.update(
        HF_HOME=str(home),
        HF_MODULES_CACHE=str(home / "modules"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
    )
    return environment


def _run(
    root: Path, script: str, *args: str | Path, answer: str | None = None
) -> dict[str, Any]:
    """Run ``script`` (a file in ``root / "scripts"``) in a fresh interpreter,
    from an empty directory, and return the fields it reported, with its
    standard output and error as ``"stdout"`` and ``"stderr"``.

    Without ``answer``, stdin is closed (a process that cannot be asked);
    with it, ``answer`` is what stdin holds (a user typing it at a prompt)."""
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / script), *map(str, args)],
        cwd=root / "cwd",
        env=_environment(root / "hf"),
        stdin=subprocess.DEVNULL if answer is None else None,
        input=answer,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    assert result.returncode == 0 and len(lines) == 1, result.stdout + result.stderr
    return {
        **json.loads(lines[0].removeprefix("RESULT ")),
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The four checkpoints, saved by one process that imported the user's
    module from a temporary directory."""
    root = tmp_path_factory.mktemp("sharing")
    for name in ("code", "scripts", "cwd", "hf", "out"):
        (root / name).mkdir()
    (root / "code" / "shared_method.py").write_text(USER_MODULE)
    (root / "code" / "same_type_method.py").write_text(SAME_TYPE_MODULE)
    (root / "scripts" / "save.py").write_text(SAVE)
    (root / "scripts" / "load.py").write_text(LOAD)
    result = _run(root, "save.py", root / "code", root / "out")
    assert result["ok"] is True
    (root / "save.log").write_text(result["stderr"])
    return root


def _files(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def _config(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "config.json").read_text())


def test_save_pretrained_copies_the_module_and_writes_auto_map(saved: Path) -> None:
    directory = saved / "out" / "shared"
    assert _files(directory) == ["config.json", "model.safetensors", "shared_method.py"]
    assert (directory / "shared_method.py").read_text() == USER_MODULE
    config = _config(directory)
    assert config["model_type"] == "sharing_test_dlm"
    assert config["auto_map"] == {
        "AutoConfig": "shared_method.SharedDLMConfig",
        "AutoModel": "shared_method.SharedDLM",
    }
    # The components and the network are written as for any DLMKit model.
    assert config["objective"]["type"] == "sharing_test_scaled_mdlm"
    assert config["objective"]["scale"] == 0.5
    assert config["network"]["model_type"] == "sharing_test_mixer"


def test_another_process_loads_it_with_trust_remote_code(saved: Path) -> None:
    out = saved / "out"
    loaded = _run(
        saved,
        "load.py",
        out / "shared",
        "auto",
        "--compare",
        out / "shared-reference.safetensors",
        "--save",
        out / "resaved",
    )
    assert loaded["ok"] is True
    assert loaded["model"] == "SharedDLM"
    assert loaded["config"] == "SharedDLMConfig"
    assert loaded["network"] == "TinyMixer"
    assert loaded["objective"] == "ScaledMDLMObjective"
    assert loaded["scale"] == 0.5
    # The classes come from the copied file, imported as a dynamic module.
    for key in ("model_module", "network_module", "objective_module"):
        assert loaded[key].startswith("transformers_modules."), loaded[key]
        assert loaded[key].endswith(".shared_method"), loaded[key]
    # Weights, prediction and generation with a fixed generator: bit for bit.
    assert loaded["same_keys"] is True
    assert loaded["equal"] is True
    assert "Warning" not in loaded["stderr"]
    # transformers imports the copy from its module cache (here, inside the
    # test's directory).
    copies = list((saved / "hf" / "modules").rglob("shared_method.py"))
    assert copies
    assert all(copy.read_text() == USER_MODULE for copy in copies)

    # Saved again by the loading process, read again by a third. transformers
    # also writes a generation_config.json this time.
    resaved = out / "resaved"
    assert _files(resaved) == [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "shared_method.py",
    ]
    assert _config(resaved)["auto_map"] == _config(out / "shared")["auto_map"]
    again = _run(
        saved,
        "load.py",
        resaved,
        "auto",
        "--compare",
        out / "shared-reference.safetensors",
    )
    assert again["ok"] is True
    assert again["model"] == "SharedDLM"
    assert again["equal"] is True


def test_importing_dlmkit_first_does_not_change_the_loading(saved: Path) -> None:
    loaded = _run(
        saved,
        "load.py",
        saved / "out" / "shared",
        "auto_after_dlmkit",
        "--compare",
        saved / "out" / "shared-reference.safetensors",
    )
    assert loaded["ok"] is True
    assert loaded["model"] == "SharedDLM"
    assert loaded["equal"] is True


PROMPT = "Do you wish to run the custom code? [y/N]"
"""The end of transformers' question when ``trust_remote_code`` is omitted."""


def test_an_omitted_trust_remote_code_asks_and_a_process_that_cannot_answer_refuses(
    saved: Path,
) -> None:
    loaded = _run(saved, "load.py", saved / "out" / "shared", "auto_untrusted")
    assert PROMPT in loaded["stdout"]
    assert loaded["ok"] is False
    assert loaded["type"] == "ValueError"
    assert "contains custom code which must be executed" in loaded["message"]
    assert "trust_remote_code=True" in loaded["message"]


def test_an_omitted_trust_remote_code_runs_the_code_once_the_prompt_is_approved(
    saved: Path,
) -> None:
    loaded = _run(
        saved,
        "load.py",
        saved / "out" / "shared",
        "auto_untrusted",
        "--compare",
        saved / "out" / "shared-reference.safetensors",
        answer="y\ny\n",
    )
    # transformers asks twice in one load (once for the configuration class,
    # once for the model class), and both must be approved.
    assert loaded["stdout"].count(PROMPT) == 2
    assert loaded["ok"] is True
    assert loaded["model"] == "SharedDLM"
    assert loaded["model_module"].startswith("transformers_modules.")
    assert loaded["equal"] is True


def test_an_omitted_trust_remote_code_refuses_unless_every_prompt_is_approved(
    saved: Path,
) -> None:
    loaded = _run(
        saved, "load.py", saved / "out" / "shared", "auto_untrusted", answer="n\n"
    )
    assert loaded["stdout"].count(PROMPT) == 1
    assert loaded["ok"] is False
    assert loaded["type"] == "ValueError"
    assert "contains custom code which must be executed" in loaded["message"]
    # Approving the first question only: the second finds no answer.
    loaded = _run(
        saved, "load.py", saved / "out" / "shared", "auto_untrusted", answer="y\n"
    )
    assert loaded["stdout"].count(PROMPT) == 2
    assert loaded["ok"] is False
    assert loaded["type"] == "ValueError"


def test_an_explicit_false_refuses_without_asking(saved: Path) -> None:
    loaded = _run(saved, "load.py", saved / "out" / "shared", "auto_refused")
    assert PROMPT not in loaded["stdout"]
    assert loaded["ok"] is False
    assert loaded["type"] == "ValueError"
    assert "contains custom code which must be executed" in loaded["message"]
    assert "trust_remote_code=True" in loaded["message"]


def test_diffusion_language_model_from_pretrained_refuses_the_subclass_type(
    saved: Path,
) -> None:
    for how in ("dlmkit", "dlmkit_trusted"):
        loaded = _run(saved, "load.py", saved / "out" / "shared", how)
        assert loaded["ok"] is False, how
        assert loaded["type"] == "ValueError", how
        assert "config.json has model_type 'sharing_test_dlm'" in loaded["message"]
        assert "which DLMKit does not read" in loaded["message"]


def test_the_subclass_loads_its_own_checkpoint_after_importing_the_module(
    saved: Path,
) -> None:
    loaded = _run(
        saved,
        "load.py",
        saved / "out" / "shared",
        "subclass",
        saved / "code",
        "--compare",
        saved / "out" / "shared-reference.safetensors",
    )
    assert loaded["ok"] is True
    assert loaded["model"] == "SharedDLM"
    assert loaded["model_module"] == "shared_method"
    assert loaded["equal"] is True


def test_importing_the_original_module_after_the_copy_conflicts(saved: Path) -> None:
    loaded = _run(
        saved,
        "load.py",
        saved / "out" / "shared",
        "auto",
        "--import-original",
        saved / "code",
    )
    assert loaded["ok"] is True
    error = loaded["import_error"]
    assert error["type"] == "ValueError"
    assert (
        "the Objective name 'sharing_test_scaled_mdlm' is already registered for "
        "transformers_modules."
    ) in error["message"]


def test_keeping_dlmkit_model_type_loses_auto_map_once_dlmkit_is_imported(
    saved: Path,
) -> None:
    directory = saved / "out" / "same_type"
    config = _config(directory)
    assert config["model_type"] == "dlmkit_diffusion_language_model"
    assert config["auto_map"] == {
        "AutoConfig": "same_type_method.SameTypeDLMConfig",
        "AutoModel": "same_type_method.SameTypeDLM",
    }
    # transformers prefers a class registered locally for the model_type over
    # auto_map: once dlmkit.models is imported, the copied module is never
    # imported, so the user's network is unknown.
    loaded = _run(saved, "load.py", directory, "auto_after_dlmkit")
    assert loaded["ok"] is False
    assert loaded["type"] == "ValueError"
    assert loaded["message"].startswith(
        "the network configuration has model_type 'sharing_same_type_mixer', for "
        "which no configuration class is registered"
    )
    # Without importing DLMKit first, auto_map is followed.
    loaded = _run(saved, "load.py", directory, "auto")
    assert loaded["ok"] is True
    assert loaded["model"] == "SameTypeDLM"


def test_a_network_registered_alone_is_not_copied(saved: Path) -> None:
    directory = saved / "out" / "network_only"
    assert _files(directory) == ["config.json", "model.safetensors"]
    config = _config(directory)
    assert "auto_map" not in config
    assert "auto_map" not in config["network"]
    loaded = _run(saved, "load.py", directory, "dlmkit_trusted")
    assert loaded["ok"] is False
    assert loaded["type"] == "ValueError"
    assert loaded["message"].startswith(
        "the network configuration has model_type 'sharing_test_mixer', for which "
        "no configuration class is registered with transformers' AutoConfig; "
        "import the module that registers it first, or share the model together "
        "with that module"
    )


def test_a_class_defined_in_main_is_not_copied(saved: Path) -> None:
    directory = saved / "out" / "main"
    assert _files(directory) == ["config.json", "model.safetensors"]
    assert "auto_map" not in _config(directory)
    # transformers logs that it cannot save code defined in __main__ (through
    # its logger, not the warnings module).
    log = (saved / "save.log").read_text()
    assert "We can't save the code defining MainDLM(" in log
    assert "We can't save the code defining MainDLMConfig {" in log
    assert "as it's been defined in __main__" in log
    loaded = _run(saved, "load.py", directory, "auto")
    assert loaded["ok"] is False
    assert loaded["type"] == "ValueError"
    assert loaded["message"].startswith(
        "The checkpoint you are trying to load has model type "
        "`sharing_test_main_dlm` but Transformers does not recognize this "
        "architecture."
    )
