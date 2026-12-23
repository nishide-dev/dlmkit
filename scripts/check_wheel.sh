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
#                     and run the tests of the plain models (TESTS) against
#                     the installed wheel, instead of importing every module
#                     without extras
#   --workers N       pytest-xdist workers of the test run (default: 24)
#
# The test run deselects the tests marked `recorded_environment`, which
# compare with outputs recorded in one environment (they describe that
# environment, not the declared range), and fails if a selected test is
# skipped or none is selected.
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

# The extras that the plain models' tests use, and those tests: the plain
# models with a method outside them, their evaluation, their integrations
# with the extras (the DDP tests included) and the examples of their two
# documents. The first test checks where dlmkit is imported from.
TEST_EXTRAS="accelerate,datasets,lightning,peft"
TESTS=(
    tests/test_installed_package.py
    tests/plain
    tests/evaluation/test_plain_evaluation.py
    tests/extras/accelerate/test_plain_device_map.py
    tests/extras/accelerate/test_plain_evaluation_callback.py
    tests/extras/accelerate/test_plain_trainer.py
    tests/extras/lightning/test_plain_callback_types.py
    tests/extras/lightning/test_plain_module.py
    tests/extras/peft/test_plain_bound.py
    tests/extras/peft/test_plain_lora.py
    "tests/test_docs.py::test_documented_examples_run[docs/concepts/plain-models.md]"
    "tests/test_docs.py::test_documented_examples_run[docs/guides/plain-models.md]"
)
# The directories of tests/extras that hold some of TESTS: the root
# conftest.py fails the run if one of their tests is skipped or none ran.
# (datasets has none: its tests here are in tests/extras/accelerate.)
GUARDED_EXTRAS="accelerate,lightning,peft"

parent="${DLMKIT_CHECK_WHEEL_DIR:-${TMPDIR:-/tmp}}"
work_dir="$(mktemp -d -- "${parent}/dlmkit-check-wheel.XXXXXX")"
# A test may leave a directory without write permission; it is restored
# before the removal. An interruption exits, which runs the removal.
trap 'chmod -R u+rwX -- "${work_dir}" 2>/dev/null || true; rm -rf -- "${work_dir}"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

uv build --quiet --wheel --out-dir "${work_dir}/dist" "${repo_root}"
uv venv --quiet --python "${python_version}" "${work_dir}/venv"
python="${work_dir}/venv/bin/python"

wheels=("${work_dir}"/dist/dlmkit-*.whl)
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

if [ "${tests}" = true ]; then
    "${python}" -I - <<'EOF'
import importlib.metadata

names = ["dlmkit", "torch", "transformers", "safetensors", "huggingface-hub"]
names += ["accelerate", "lightning", "peft", "datasets", "pytest", "pytest-xdist"]
print({name: importlib.metadata.version(name) for name in names})
EOF
    # From the repository's root, for its pytest configuration and conftest
    # files; `-I` keeps the source tree (src/) and PYTHONPATH off the path,
    # and DLMKIT_TEST_INSTALLED_WHEEL=1 makes the first test check that
    # dlmkit comes from the environment. The tests run offline and on the CPU.
    junit="${work_dir}/junit.xml"
    cd -- "${repo_root}"
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" DLMKIT_TEST_INSTALLED_WHEEL=1 \
        DLMKIT_TEST_EXTRAS="${GUARDED_EXTRAS}" \
        "${python}" -I -m pytest -n "${workers}" -m "not recorded_environment" \
        -p no:cacheprovider --basetemp="${work_dir}/pytest" --junitxml="${junit}" \
        "${TESTS[@]}"
    # pytest fails on a failed test and when it collects none; the counts
    # fail a skipped test and a run that selected none.
    "${python}" -I - "${junit}" <<'EOF'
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

assert dlmkit.__version__ == importlib.metadata.version("dlmkit")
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
        assert f"dlmkit[{extra}]" in str(error), error
    else:
        raise AssertionError(f"{name} imported without the extra {extra}")
for name in ("accelerate", "lightning", "diffusers", "peft", "datasets"):
    assert importlib.util.find_spec(name) is None, f"{name} is installed"

from transformers import AutoModel, PreTrainedModel  # noqa: E402, F401

versions = {
    name: importlib.metadata.version(name)
    for name in ("dlmkit", "torch", "transformers", "safetensors", "huggingface-hub")
}
print(f"Python {sys.version.split()[0]}: {versions}")
EOF
