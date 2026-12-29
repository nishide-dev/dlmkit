#!/usr/bin/env bash
# Install the project environment (.venv) with the CPU build of torch: every
# extra, the group dev and the dependencies at their locked versions, as
# `uv sync --locked --all-extras` installs them, but without the CUDA build of
# torch that PyPI has for Linux and the CUDA libraries it needs (several
# gigabytes). CI uses it. Afterwards run the tools with `uv run --no-sync`:
# without that option, uv puts the locked CUDA build back.
#
# Usage: bash scripts/install_cpu.sh [GROUP ...]
#
#   GROUP  a further dependency group, such as torchao
#
# uv.lock knows only PyPI's torch. Its versions are therefore exported as
# constraints, which bind the packages that are needed and install nothing by
# themselves; a package of PyPI is checked against its locked hash. torch and
# torchao have their locked versions, but come from PyTorch's CPU index, whose
# files have other hashes: no hash checks these two.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
work_dir="$(mktemp -d)"
constraints="${work_dir}/constraints.txt"

options=(--quiet --locked --all-extras --no-emit-project)
groups=(--group dev)
for group in "$@"; do
    options+=(--group "${group}")
    groups+=(--group "${group}")
done
uv export "${options[@]}" --no-emit-package torch --no-emit-package torchao \
    --output-file "${constraints}" > /dev/null
versions="$(uv export "${options[@]}" --no-hashes | grep -oE '^(torch|torchao)==[0-9.]+')"
mapfile -t pytorch <<< "${versions}"

[ -d .venv ] || uv venv --quiet
uv pip install --torch-backend cpu --constraints "${constraints}" \
    "${groups[@]}" --all-extras --requirements pyproject.toml \
    "${pytorch[@]}" --editable .
rm -- "${constraints}"
rmdir -- "${work_dir}"
