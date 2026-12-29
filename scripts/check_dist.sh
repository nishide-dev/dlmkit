#!/usr/bin/env bash
# Build the files that a release uploads to a package index, the source
# distribution and the wheel built from it, and check them: the metadata and
# the rendering of the long description (twine, warnings are errors), then
# each file installed into a fresh environment, where a tiny model takes a
# training step and is sampled. What the files contain is checked by
# tests/test_packaging.py, and the wheel's imports by scripts/check_wheel.sh.
#
# Usage: bash scripts/check_dist.sh WORK_DIR
#
#   WORK_DIR  a directory that does not exist yet. The script creates it and
#             leaves it in place: the files are in WORK_DIR/dist.
#
# Nothing is uploaded. torch comes from PyTorch's CPU index.
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: bash scripts/check_dist.sh WORK_DIR" >&2
    exit 2
fi
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -- "$1"
work_dir="$(cd -- "$1" && pwd)"
python_version="$(cat -- "${repo_root}/.python-version")"

# Without --sdist or --wheel, uv builds the wheel from the source
# distribution, so a file missing from the latter is missing from both.
uv build --quiet --out-dir "${work_dir}/dist" "${repo_root}"
files=("${work_dir}"/dist/*.whl "${work_dir}"/dist/*.tar.gz)
if [ "${#files[@]}" -ne 2 ] || [ ! -f "${files[0]}" ] || [ ! -f "${files[1]}" ]; then
    echo "expected one wheel and one source distribution in ${work_dir}/dist" >&2
    exit 1
fi

# From the work directory, so that the source tree is not importable.
cd -- "${work_dir}"
uvx --python "${python_version}" twine==7.0.0 check --strict "${files[@]}"

for file in "${files[@]}"; do
    case "${file}" in
        *.whl) venv="${work_dir}/venv-wheel" ;;
        *) venv="${work_dir}/venv-sdist" ;;
    esac
    uv venv --quiet --python "${python_version}" "${venv}"
    uv pip install --quiet --python "${venv}/bin/python" --torch-backend cpu "${file}"
    echo "Installed $(basename -- "${file}")"
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" "${venv}/bin/python" -I -W error - <<'EOF'
import importlib.metadata

import torch

import dlmkit
from dlmkit.methods import mdlm_method
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.samplers import ConfidenceUnmaskingSampler

assert "site-packages" in dlmkit.__file__, dlmkit.__file__
assert dlmkit.__version__ == importlib.metadata.version("dlmkit-torch")

config = MDLMConfig(
    vocab_size=64, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16, model_length=16
)
model = MDLM(config)
method = mdlm_method(mask_token_id=63)
generator = torch.Generator().manual_seed(0)
batch = {"input_ids": torch.randint(0, 63, (4, 16), generator=generator)}
loss = method.loss(model, batch, generator=generator).loss
loss.backward()
assert torch.isfinite(loss)

model.eval()
prompt = batch["input_ids"][:2, :4]
out = ConfidenceUnmaskingSampler(num_steps=8).sample(
    model, method=method, prompt_ids=prompt, seq_len=16, generator=generator
)
assert out.tokens.shape == (2, 16)
assert torch.equal(out.tokens[:, :4], prompt)
print(f"dlmkit {dlmkit.__version__}, torch {torch.__version__}: smoke test passed")
EOF
done
