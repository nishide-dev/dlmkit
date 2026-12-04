#!/usr/bin/env bash
# Build the wheel, install it without extras into a fresh environment and
# import every module of it there. The project environment would hide an
# import of a library the package does not declare.
#
# Usage: bash scripts/check_wheel.sh [--python VERSION] [--lowest]
#
#   --python VERSION  the Python of the environment (default: .python-version)
#   --lowest          install the lower bound of every required dependency
#
# torch comes from PyTorch's CPU index. The work directory is created under
# DLMKIT_CHECK_WHEEL_DIR, TMPDIR or /tmp, in that order, and removed on exit.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_version="$(cat -- "${repo_root}/.python-version")"
lowest=false
while [ "$#" -gt 0 ]; do
    case "$1" in
        --python) python_version="$2"; shift 2 ;;
        --lowest) lowest=true; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

parent="${DLMKIT_CHECK_WHEEL_DIR:-${TMPDIR:-/tmp}}"
work_dir="$(mktemp -d -- "${parent}/dlmkit-check-wheel.XXXXXX")"
trap 'rm -rf -- "${work_dir}"' EXIT

uv build --quiet --wheel --out-dir "${work_dir}/dist" "${repo_root}"
uv venv --quiet --python "${python_version}" "${work_dir}/venv"
python="${work_dir}/venv/bin/python"

requirements=("${work_dir}"/dist/dlmkit-*.whl)
if [ "${lowest}" = true ]; then
    # Each required dependency `name>=bound` becomes `name==bound`. A command
    # substitution in an assignment, so that a failure of the parser stops
    # the script (set -e).
    parsed="$("${python}" -I - "${repo_root}/pyproject.toml" <<'EOF'
import re
import sys
import tomllib

with open(sys.argv[1], "rb") as file:
    dependencies = tomllib.load(file)["project"]["dependencies"]
for dependency in dependencies:
    match = re.fullmatch(r"([A-Za-z0-9_.-]+)>=([^,;\s]+)", dependency)
    if match is None:
        sys.exit(f"no single lower bound in {dependency!r}")
    print(f"{match[1]}=={match[2]}")
EOF
    )"
    if [ -z "${parsed}" ]; then
        echo "no lower bounds found in pyproject.toml" >&2
        exit 1
    fi
    mapfile -t bounds <<< "${parsed}"
    requirements+=("${bounds[@]}")
fi

uv pip install --quiet --python "${python}" --torch-backend cpu "${requirements[@]}"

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
