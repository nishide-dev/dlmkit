#!/usr/bin/env bash
# Build the wheel, install it into a fresh environment and check it there. The
# project environment would hide an import of a library the package does not
# declare, and runs the tests against the source tree.
#
# Usage: bash scripts/check_wheel.sh [--python VERSION] [--lowest] [--tests]
#            [--workers N]
#
#   --python VERSION  the Python of the environment (default: .python-version)
#   --lowest          install the lower bound of every required dependency
#                     (and, with --tests, of every requirement of the extras
#                     installed)
#   --tests           install the extras TEST_EXTRAS and the test tools too,
#                     and run the tests of the models and methods and of the
#                     training collator (TESTS) against the installed
#                     wheel, instead of importing every module without
#                     extras
#   --workers N       pytest-xdist workers of the test run (default: 24)
#
# The test run deselects the tests marked `recorded_environment`, which
# compare bit for bit with outputs recorded in one environment (they describe
# that environment, not the declared range, and skip elsewhere): the
# models' comparisons with the baseline. It also deselects those marked
# `recorded_cpu`, which hold for one kind of CPU only. It fails if a selected
# test is skipped or none is selected.
#
# torch comes from PyTorch's CPU index. The work directory is created under
# DLMKIT_CHECK_WHEEL_DIR, TMPDIR or /tmp, in that order, and removed on exit,
# also after a failure or an interruption.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_version="$(cat -- "${repo_root}/.python-version")"
lowest=false
tests=false
workers=24
while [ "$#" -gt 0 ]; do
    case "$1" in
        --python) python_version="$2"; shift 2 ;;
        --lowest) lowest=true; shift ;;
        --tests) tests=true; shift ;;
        --workers) workers="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

# The extras that the tests of the models and methods use, and those tests: the
# models with a method outside them, their evaluation, their integrations
# with the extras (the DDP tests included), the reading of a stored float32
# scalar that BD3LM uses, the helper that gives each side of a
# comparison its own inputs, the order in which ELF's configuration checks
# its arguments, and the examples of their two
# documents (their blocks of the extras too); the registration with the Auto
# classes, which reads transformers' own tables, and the conversion of the
# published checkpoints; the methods and samplers of the documented table of
# published checkpoints; the training collator's tests, with rows of
# datasets.Dataset among them, which every training path shares; and the uses
# of a dependency that none of these has: the GPT-2 scorer (transformers' GPT-2,
# safetensors, the Hub download), also with accelerate's hooks, packing in
# Dataset.map, the initialisation of missing weights, a user's own network, the
# sharing of custom code, the setting of the attention implementation, an
# adapter's directory given to from_pretrained, and the evaluation callbacks and
# resumed runs of Trainer and Lightning. tests/test_installed_package.py
# checks where dlmkit is imported from, in the test process and in a child.
# Each entry must run at least one test.
TEST_EXTRAS="accelerate,datasets,lightning,lm-eval,peft"
TESTS=(
    tests/test_installed_package.py
    tests/baseline
    tests/methods
    tests/evaluation/test_model_entries.py
    tests/evaluation/test_task_registry_isolation.py
    tests/models/test_backbone_ends.py
    tests/models/test_bd3lm_config.py
    tests/models/test_bd3lm_loading.py
    tests/models/test_cache_under_checkpointing.py
    tests/models/test_ddit_body.py
    tests/models/test_diffusion_gemma_model.py
    tests/models/test_diffusion_gemma_network_call.py
    tests/models/test_diffusion_gemma_upstream.py
    tests/models/test_dream_config.py
    tests/models/test_dream_generate.py
    tests/models/test_dream_loading.py
    tests/models/test_elf_config.py
    tests/models/test_elf_loading.py
    tests/models/test_embedding_diffusion_config.py
    tests/models/test_embedding_diffusion_loading.py
    tests/models/test_flung_config.py
    tests/models/test_flung_generate.py
    tests/models/test_flung_loading.py
    tests/models/test_flung_network.py
    tests/models/test_llada_config.py
    tests/models/test_llada_generate.py
    tests/models/test_llada_loading.py
    tests/models/test_mdlm_config.py
    tests/models/test_mdlm_loading.py
    tests/models/test_mdlm_network.py
    tests/models/test_model_device.py
    tests/models/test_nemotron_config.py
    tests/models/test_nemotron_generate.py
    tests/models/test_nemotron_loading.py
    tests/models/test_registry_isolation.py
    tests/models/test_sedd_config.py
    tests/models/test_sedd_loading.py
    tests/models/test_sharded_save.py
    tests/models/test_sigma_config.py
    tests/models/test_sigma_generate.py
    tests/models/test_sigma_loading.py
    tests/models/test_sigma_network.py
    tests/models/test_udlm_duo_config.py
    tests/models/test_udlm_duo_loading.py
    tests/samplers/test_model_entries.py
    tests/samplers/test_sampler_contracts.py
    tests/test_shortest_decimal.py
    tests/test_copies.py
    tests/models/test_elf_configuration.py
    tests/models/test_registration.py
    tests/models/test_convert_checkpoint.py
    tests/models/test_published_checkpoints.py
    tests/models/test_custom_code_sharing.py
    tests/models/test_initialisation.py
    tests/models/test_network_contracts.py
    tests/models/test_user_network.py
    tests/data/test_collator.py
    tests/extras/datasets/test_collator_datasets.py
    tests/extras/datasets/test_datasets.py
    tests/evaluation/test_evaluation.py
    tests/evaluation/test_scorer.py
    tests/evaluation/test_text_features.py
    tests/extras/accelerate/test_device_map.py
    tests/extras/accelerate/test_ddit_device_map.py
    tests/extras/accelerate/test_diffusion_gemma_device_map.py
    "tests/extras/accelerate/test_documented_examples.py::test_the_pages_have_blocks_of_the_extra"
    "tests/extras/accelerate/test_documented_examples.py::test_the_blocks_of_the_extra_run[docs/concepts/methods.md]"
    "tests/extras/accelerate/test_documented_examples.py::test_the_blocks_of_the_extra_run[docs/guides/train-and-sample.md]"
    tests/extras/accelerate/test_evaluation_callback.py
    tests/extras/accelerate/test_rl_trainer.py
    tests/extras/accelerate/test_sigma_offload.py
    tests/extras/accelerate/test_trainer.py
    tests/extras/accelerate/test_evaluation_trainer_callback.py
    tests/extras/accelerate/test_offload.py
    tests/extras/accelerate/test_trainer_callbacks.py
    tests/extras/lightning/test_callback_types.py
    "tests/extras/lightning/test_documented_examples.py::test_the_pages_have_blocks_of_the_extra"
    "tests/extras/lightning/test_documented_examples.py::test_the_blocks_of_the_extra_run[docs/concepts/methods.md]"
    "tests/extras/lightning/test_documented_examples.py::test_the_blocks_of_the_extra_run[docs/guides/train-and-sample.md]"
    tests/extras/lightning/test_module.py
    tests/extras/lightning/test_weighted_method.py
    tests/extras/lightning/test_evaluation_callback.py
    tests/extras/lm-eval/test_harness.py
    tests/extras/peft/test_bound.py
    tests/extras/peft/test_ddit_adapters.py
    tests/extras/peft/test_diffusion_gemma_adapters.py
    tests/extras/peft/test_flung_adapters.py
    tests/extras/peft/test_lora.py
    tests/extras/peft/test_rl_trainer.py
    tests/extras/peft/test_sigma_adapters.py
    tests/extras/peft/test_published_adapters.py
    tests/models/ports/test_8b_validation.py
    "tests/test_docs.py::test_documented_examples_run[docs/concepts/methods.md]"
    "tests/test_docs.py::test_documented_examples_run[docs/guides/train-and-sample.md]"
    "tests/test_docs.py::test_documented_examples_run[docs/models/mdlm-and-sedd.md]"
    "tests/test_docs.py::test_documented_examples_run[docs/models/elf.md]"
    "tests/test_docs.py::test_documented_examples_run[docs/models/embedding-diffusion.md]"
    "tests/test_docs.py::test_documented_examples_run[docs/models/bd3lm.md]"
    "tests/test_docs.py::test_documented_examples_run[docs/models/udlm-and-duo.md]"
    "tests/test_docs.py::test_documented_examples_run[docs/models/flung.md]"
    "tests/test_docs.py::test_documented_examples_run[docs/models/nemotron-labs-diffusion.md]"
)
# The directories of tests/extras that hold some of TESTS: the root
# conftest.py fails the run if one of their tests is skipped or none ran.
GUARDED_EXTRAS="accelerate,datasets,lightning,lm-eval,peft"

parent="${DLMKIT_CHECK_WHEEL_DIR:-${TMPDIR:-/tmp}}"
work_dir="$(mktemp -d -- "${parent}/dlmkit-check-wheel.XXXXXX")"
# A test may leave a directory without write permission. Before the removal,
# it is restored on directories only, without following symbolic links: the
# installed files are hard links to uv's cache, whose modes must not change.
# An interruption exits, which runs the removal.
trap 'find "${work_dir}" -type d ! -perm -u=rwx -exec chmod u+rwx {} + 2>/dev/null || true; rm -rf -- "${work_dir}"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

uv build --quiet --wheel --out-dir "${work_dir}/dist" "${repo_root}"
uv venv --quiet --python "${python_version}" "${work_dir}/venv"
python="${work_dir}/venv/bin/python"

wheels=("${work_dir}"/dist/dlmkit_torch-*.whl)
if [ "${#wheels[@]}" -ne 1 ] || [ ! -f "${wheels[0]}" ]; then
    echo "expected one wheel in ${work_dir}/dist" >&2
    exit 1
fi
extras=""
if [ "${tests}" = true ]; then
    extras="${TEST_EXTRAS}"
fi

# The requirements besides the wheel: with --lowest, each required dependency
# `name>=bound`, and each requirement of the installed extras, becomes
# `name==bound`; with --tests, the test tools at their locked versions. A
# command substitution in an assignment, so that a failure of the parser
# stops the script (set -e).
parsed="$("${python}" -I - "${repo_root}" "${lowest}" "${extras}" <<'EOF'
import re
import sys
import tomllib
from pathlib import Path

root, lowest, extras = Path(sys.argv[1]), sys.argv[2] == "true", sys.argv[3]
with (root / "pyproject.toml").open("rb") as file:
    project = tomllib.load(file)["project"]
if lowest:
    requirements = list(project["dependencies"])
    for extra in filter(None, extras.split(",")):
        requirements += project["optional-dependencies"][extra]
    for requirement in requirements:
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)>=([^,;\s]+)", requirement)
        if match is None:
            sys.exit(f"no single lower bound in {requirement!r}")
        print(f"{match[1]}=={match[2]}")
if extras:
    with (root / "uv.lock").open("rb") as file:
        locked = {p["name"]: p["version"] for p in tomllib.load(file)["package"]}
    for tool in ("pytest", "pytest-xdist"):
        print(f"{tool}=={locked[tool]}")
EOF
)"
requirements=("${wheels[0]}${extras:+[${extras}]}")
if [ "${lowest}" = true ] || [ "${tests}" = true ]; then
    if [ -z "${parsed}" ]; then
        echo "no requirements read from pyproject.toml and uv.lock" >&2
        exit 1
    fi
    mapfile -t pinned <<< "${parsed}"
    requirements+=("${pinned[@]}")
fi

uv pip install --quiet --python "${python}" --torch-backend cpu "${requirements[@]}"

# Each pinned requirement must be the installed version, compared as versions
# (`2.7` is `2.7.0`) and without a local label (torch's `+cpu`).
if [ "${#requirements[@]}" -gt 1 ]; then
    "${python}" -I - "${requirements[@]:1}" <<'EOF'
import importlib.metadata
import sys

from packaging.version import Version

wrong = []
for requirement in sys.argv[1:]:
    name, pinned = requirement.split("==")
    installed = importlib.metadata.version(name)
    print(f"{name} {installed} (pinned {pinned})")
    if Version(Version(installed).public) != Version(pinned):
        wrong.append(f"{name}: pinned {pinned}, installed {installed}")
if wrong:
    sys.exit("installed versions differ from the pins: " + "; ".join(wrong))
EOF
fi

if [ "${tests}" = true ]; then
    # From the repository's root, for its pytest configuration and conftest
    # files; `-I` keeps the source tree (src/) and PYTHONPATH off the path of
    # the test process. The processes that tests start inherit the
    # environment, without `-I`: the variables that could put another dlmkit
    # on their path are removed. DLMKIT_TEST_INSTALLED_WHEEL=1 makes
    # tests/test_installed_package.py check that dlmkit comes from the
    # environment. The tests run offline and on the CPU.
    junit="${work_dir}/junit.xml"
    cd -- "${repo_root}"
    env -u PYTHONPATH -u PYTHONHOME -u PYTHONSTARTUP -u PYTHONUSERBASE \
        HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" DLMKIT_TEST_INSTALLED_WHEEL=1 \
        DLMKIT_TEST_EXTRAS="${GUARDED_EXTRAS}" \
        "${python}" -I -m pytest -n "${workers}" -m "not recorded_environment and not recorded_cpu" \
        -p no:cacheprovider --basetemp="${work_dir}/pytest" --junitxml="${junit}" \
        "${TESTS[@]}"
    # pytest fails on a failed test and when it collects none; the report
    # fails a skipped test, a run that selected none and an entry of TESTS
    # none of whose tests ran.
    "${python}" -I - "${junit}" "${TESTS[@]}" <<'EOF'
import sys
import xml.etree.ElementTree as ElementTree

root = ElementTree.parse(sys.argv[1]).getroot()
suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
count = {
    key: sum(int(suite.get(key, 0)) for suite in suites)
    for key in ("tests", "skipped", "failures", "errors")
}
print(f"JUnit: {count}")
if count["tests"] == 0:
    sys.exit("no test was selected")
if count["skipped"] or count["failures"] or count["errors"]:
    sys.exit("every selected test must run and pass")
ran = [
    (case.get("classname", ""), case.get("name", ""))
    for suite in suites
    for case in suite.iter("testcase")
]


def runs(entry: str, classname: str, name: str) -> bool:
    """Whether the test ``classname``, ``name`` of the report is one of the
    entry's (a directory, a module or one test of a module)."""
    path, _, test = entry.partition("::")
    module = path.removesuffix(".py").replace("/", ".")
    if test:
        return classname == module and name == test
    return classname == module or classname.startswith(module + ".")


missing = [entry for entry in sys.argv[2:] if not any(runs(entry, *c) for c in ran)]
if missing:
    sys.exit(f"no test ran for {missing}")
EOF
    exit 0
fi

# From the work directory, so that the source tree is not importable. Warnings
# are errors, except three: on Python 3.15 the compiled extension of `kernels`
# 0.19 (a dependency of transformers, imported with its model classes) declares
# a type slot twice in each of three types, which that Python deprecates when
# the module is imported. Each filter matches one full message, its category
# and the module the warning is attributed to.
ignored=()
for type_name in Backend BuildLayout DigestAlgorithm; do
    ignored+=(-W "ignore:type builtins.${type_name} has multiple Py_tp_repr (66) slots. This is deprecated.:DeprecationWarning:importlib._bootstrap")
done
cd -- "${work_dir}"
"${python}" -I -W error "${ignored[@]}" - <<'EOF'
import importlib
import importlib.metadata
import importlib.util
import pkgutil
import sys

import dlmkit

assert dlmkit.__version__ == importlib.metadata.version("dlmkit-torch")
assert "site-packages" in dlmkit.__file__, dlmkit.__file__
from dlmkit._optional import MODULES_WITH_EXTRAS  # noqa: E402
for info in pkgutil.walk_packages(dlmkit.__path__, "dlmkit."):
    if info.name not in MODULES_WITH_EXTRAS:
        importlib.import_module(info.name)
# A module that needs an extra names it when the extra is missing.
for name, extra in MODULES_WITH_EXTRAS.items():
    try:
        importlib.import_module(name)
    except ImportError as error:
        assert f"dlmkit-torch[{extra}]" in str(error), error
    else:
        raise AssertionError(f"{name} imported without the extra {extra}")
for name in ("accelerate", "lightning", "peft", "datasets"):
    assert importlib.util.find_spec(name) is None, f"{name} is installed"

from transformers import AutoModel, PreTrainedModel  # noqa: E402, F401

versions = {
    name: importlib.metadata.version(name)
    for name in ("dlmkit-torch", "torch", "transformers", "safetensors", "huggingface-hub")
}
print(f"Python {sys.version.split()[0]}: {versions}")
EOF
