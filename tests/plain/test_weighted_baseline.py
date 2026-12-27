"""The publisher-named models with a method outside them against the baseline
records whose initial weights need no composed model.

``tests/plain/baseline/weighted.py`` builds each case's model, runs the case
and records it; the manifest ``weighted.json`` names the pinned commit, the
record part with the SHA-256 of its files, the cases, and the order in which
each family's weights are drawn. A case is compared by bit patterns, and only
in the environment of the record (``procedures.environment``); elsewhere it is
skipped, which counts as not run. With ``DLMKIT_BASELINE_STRICT=1`` the root
``conftest.py`` requires every test of this file that the manifest implies,
beside those of ``tests/plain/test_baseline.py``. The last three tests give a
case's outputs by another path (the step form of a sampler, gradient
checkpointing, SEDD's weights in another published layout) and compare them with
the same record; ``WEIGHTED_COMPARISONS`` there names them, so the strict run
requires them too.

Nothing here imports the composed model by itself; ``import dlmkit.models``
still loads it.
"""

import ast
import json
import re
from collections.abc import Callable
from functools import cache
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from safetensors.torch import load_file
from torch import Tensor

from dlmkit.methods.method import BoundMethod
from dlmkit.models.ddit._plain_configuration import BD3LMConfig
from dlmkit.models.ddit._plain_modeling import BD3LM
from dlmkit.samplers import LLaDASampler, MaskedAncestralSampler, StepSampler
from tests.plain.baseline import manifest, procedures, weighted
from tests.support.bits import bit_differences, same_values

MANIFEST = manifest.load(procedures.HERE, weighted.MANIFEST)
BASELINE = "tests.plain.baseline"
CASES = manifest.required_cases(MANIFEST)


@cache
def _part(name: str) -> tuple[dict[str, Any], dict[str, Tensor]]:
    path = procedures.HERE / f"{name}.json"
    return json.loads(path.read_text()), load_file(path.with_suffix(".safetensors"))


def _recorded(source: dict[str, Any], case: str) -> tuple[procedures.Outputs, dict]:
    """The recorded outputs of the case, and the environment of its record."""
    (name,) = [part["name"] for part in source["parts"] if case in part["cases"]]
    content, tensors = _part(name)
    entry = content["cases"][case]
    outputs = procedures.Outputs(
        {key: tensors[f"{case}/{key}"] for key in entry["tensors"]}, entry["values"]
    )
    return outputs, content["provenance"]["environment"]


def test_the_weighted_records_match_their_manifest() -> None:
    assert manifest.part_problems(procedures.HERE, MANIFEST) == []
    assert manifest.retirement_problems(MANIFEST) == []
    for part in MANIFEST["parts"]:
        content, tensors = _part(part["name"])
        entries = content["cases"]
        listed = [
            f"{case}/{key}" for case in entries for key in entries[case]["tensors"]
        ]
        assert sorted(listed) == sorted(tensors)
        assert [
            c for c, e in entries.items() if not e["tensors"] and not e["values"]
        ] == []


def test_every_case_has_a_weighted_record() -> None:
    assert sorted(CASES) == sorted(weighted.CASES)


def test_the_manifest_cannot_list_other_comparisons(tmp_path: Path) -> None:
    content = MANIFEST | {"comparisons": {}}
    (tmp_path / weighted.MANIFEST).write_text(json.dumps(content))
    with pytest.raises(ValueError, match="cannot list comparisons"):
        manifest.load(tmp_path, weighted.MANIFEST)


# --- the imports ------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
COMPOSED = re.compile(
    r"dlmkit\.models\.(diffusion_language_model|presets|conversion|_published)\b"
    r"|dlmkit\.models\.\w+\.published$"
    r"|dlmkit\.models\.(diffusion_gemma|dream|elf|flung|llada|nemotron_diffusion"
    r"|nemotron_sigma)\.(configuration|modeling)_"
)
"""The composed model, its presets and formats, and the networks and
configurations that the publisher-named classes replace."""


def _imports(source: str) -> set[str]:
    """What the source imports, inside functions too: each name as the module
    that defines it and its own name; and, the same way, what it reads as an
    attribute of a DLMKit module that an import statement binds."""
    found, bound = set(), {}
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
                first = alias.name.split(".")[0]
                bound[alias.asname or first] = alias.name if alias.asname else first
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None and node.level == 0
            for alias in node.names:
                name = f"{node.module}.{alias.name}"
                value = getattr(import_module(node.module), alias.name, None)
                home = getattr(value, "__module__", None)
                found |= {node.module, name, f"{home or node.module}.{alias.name}"}
                if isinstance(value, ModuleType):
                    bound[alias.asname or alias.name] = value.__name__
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            head, *path = ast.unparse(node).split(".")
            if bound.get(head, "").split(".")[0] == "dlmkit":
                value = import_module(bound[head])
                for part in path:
                    value = getattr(value, part, None)
                found.add(f"{getattr(value, '__module__', None)}.{path[-1]}")
    return found


def _reached(module: str) -> set[str]:
    """What ``module`` and the test modules it reaches import."""
    waiting, seen, found = [module], {module}, set()
    while waiting:
        path = ROOT.joinpath(*waiting.pop().split(".")).with_suffix(".py")
        imports = _imports(path.read_text())
        found |= imports
        for name in imports - seen:
            if name.startswith("tests.") and (
                ROOT.joinpath(*name.split(".")).with_suffix(".py").is_file()
            ):
                seen.add(name)
                waiting.append(name)
    return found


def _composed(names: set[str]) -> list[str]:
    old = ".DiffusionLanguageModule"
    return sorted(n for n in names if COMPOSED.match(n) or n.endswith(old))


def test_the_comparison_imports_nothing_of_the_composed_model() -> None:
    """Of the test modules only: DLMKit's own imports are not followed. A
    module named in a string, ``getattr`` and a module bound by an assignment
    are not seen."""
    reached = _reached(__name__)
    assert {f"{BASELINE}.{n}" for n in ("weighted", "procedures", "inputs")} <= reached
    assert _composed(reached) == []
    # The composed model's own records do need it.
    old = _composed(_reached(f"{BASELINE}.record"))
    assert any(name.endswith(".DiffusionLanguageModel") for name in old)
    assert any(name.endswith(".DiffusionLanguageModule") for name in old)


@pytest.mark.parametrize(
    "source",
    [
        "from dlmkit.models import DiffusionLanguageModel as M",
        "import dlmkit.models as models\nmodels.DiffusionLanguageModel",
        "import dlmkit.models\ndlmkit.models.DiffusionLanguageModel(None).eval()",
        "from dlmkit import models as m\ndef f():\n    return m.llada_config()",
        "from dlmkit import training\ntraining.DiffusionLanguageModule",
    ],
)
def test_the_walk_sees_a_composed_name(source: str) -> None:
    assert _composed(_imports(source))
    assert not _composed(_imports("import dlmkit.models as m\nm.TransformerConfig"))


# --- the comparison ---------------------------------------------------------------


def compare_with_record(case: str, compute: Callable[[], procedures.Outputs]) -> None:
    """The outputs that ``compute`` gives against the case's record: the same
    names, the bit patterns of every tensor, the values. It is not run, and the
    test is skipped, where the environment is not the recorded one. The other
    tests that compare with these records call this too."""
    expected, environment = _recorded(MANIFEST, case)
    with procedures.one_thread():
        here = procedures.environment()
    differences = [
        f"{name}: recorded {environment.get(name)!r}, here {here.get(name)!r}"
        for name in sorted(set(environment) | set(here))
        if environment.get(name) != here.get(name)
    ]
    if differences:
        pytest.skip(
            "not run: the environment differs from the recorded one ("
            + "; ".join(differences)
            + ")"
        )
    outputs = compute()
    assert sorted(outputs.tensors) == sorted(expected.tensors)
    unequal = {
        key: found
        for key, value in outputs.tensors.items()
        if (found := bit_differences(value, expected.tensors[key])) is not None
    }
    assert not unequal, f"tensors that differ from the record: {unequal}"
    assert same_values(outputs.values, expected.values)


@pytest.mark.recorded_environment
@pytest.mark.parametrize("case", CASES)
def test_the_outputs_match_the_weighted_baseline(case: str, tmp_path: Path) -> None:
    compare_with_record(case, lambda: weighted.run(case, tmp_path))


# --- the same records by other paths ----------------------------------------------

STEP_FORMS = {
    "transformer_mdlm_sampler": MaskedAncestralSampler,
    "llada_sampler": LLaDASampler,
    "llada_sampler_more": LLaDASampler,
}


@pytest.mark.recorded_environment
@pytest.mark.parametrize("case", list(STEP_FORMS))
def test_the_step_form_matches_the_weighted_baseline(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The case with every sample drawn through the step form of its sampler,
    against the record of the sampler's own loop."""
    calls = []

    def sample(self: Any, model: Any, **options: Any) -> Any:
        calls.append(self)
        return StepSampler(self.scheduler(model)).sample(model, **options)

    def compute() -> procedures.Outputs:
        monkeypatch.setattr(STEP_FORMS[case], "sample", sample)
        outputs = weighted.run(case, tmp_path)
        assert calls
        return outputs

    compare_with_record(case, compute)


CHECKPOINTED = ("llada_block", "nemotron_block", "nemotron_block_causal")


@pytest.mark.recorded_environment
@pytest.mark.parametrize("case", CHECKPOINTED)
def test_the_checkpointed_losses_match_the_weighted_baseline(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The case with gradient checkpointing enabled for the losses and the
    gradients, against the record, which was made without it."""
    enabled = []
    add_training = procedures.add_training

    def checkpointed(outputs: Any, prefix: str, model: Any, *rest: Any, **named: Any):
        model.network.activation_checkpointing_enable()
        enabled.append(model.network.is_activation_checkpointing)
        add_training(outputs, prefix, model, *rest, **named)

    def compute() -> procedures.Outputs:
        monkeypatch.setattr(procedures, "add_training", checkpointed)
        outputs = weighted.run(case, tmp_path)
        assert enabled == [True]
        return outputs

    compare_with_record(case, compute)


def _sedd_in_bd3lms_layout(seed: int, graph: str) -> BoundMethod:
    """The baseline's SEDD with its weights in the layout of
    ``sedd-noeos-owt``: ``BD3LM`` with time conditioning and one block."""
    bound = weighted.sedd(seed, graph)
    config = BD3LMConfig(
        **weighted.DDIT_SIZES,
        time_conditioning=True,
        block_size=1024,
        cross_attn=False,
        var_min=False,
    )
    weights = bound.network.state_dict()
    network = BD3LM(config)
    network.load_state_dict({f"backbone.{name}": v for name, v in weights.items()})
    return bound.method.bind(network)


@pytest.mark.recorded_environment
@pytest.mark.parametrize("case", ["sedd", "sedd_sampler", "sedd_bound"])
def test_sedd_in_bd3lms_layout_matches_the_weighted_baseline(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``BD3LM`` with SEDD's method against the record of ``SEDD``, whose
    gradients have the same names without ``backbone.``."""
    built = []

    def build(seed: int, graph: str) -> BoundMethod:
        built.append(_sedd_in_bd3lms_layout(seed, graph))
        return built[-1]

    def compute() -> procedures.Outputs:
        monkeypatch.setitem(weighted.BUILDERS, "sedd", build)
        outputs = weighted.run(case, tmp_path)
        assert built
        tensors = {
            name.replace("backbone.", ""): value
            for name, value in outputs.tensors.items()
        }
        assert len(tensors) == len(outputs.tensors)
        assert (tensors.keys() != outputs.tensors.keys()) == (case == "sedd")
        return procedures.Outputs(tensors, outputs.values)

    compare_with_record(case, compute)
