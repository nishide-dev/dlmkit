# Golden outputs of the earlier implementation (v0.5.0)

DLMKit re-implements the methods of its earlier implementation, DLMKit v0.5.0
(tag `v0.5.0`, commit `b0ce3d40467efb9072f5d659728fcbd3796cb69a`), on a new
structure. That version is of an earlier code base with its own version
numbers. It is not release 0.5.0 of this repository: wherever the files here
say `v0.5.0`, they mean the earlier one. The files here are what that implementation computed for fixed
models, inputs and random generators. A re-implemented network, model or
sampler is exact when it reproduces them.

There are two families:

| Family | What | Where |
|---|---|---|
| `tiny` | Small models with seeded random weights; no download | `tiny/`, in git (about 4.5 MB) |
| `published` | The published weights of the validated presets | `published/manifest.json` in git; the tensors (about 260 MB) outside the repository |

`golden.py` reads both, and `test_golden_data.py` checks that the files are
intact. `generate_v0_5_0.py` is the script that wrote them; the test suite does
not run it.

## The tiny family

Every case is built by the earlier implementation's own factories or
components, at a tiny size: vocabulary 64 (ELF: 60, with a T5 vocabulary of
64), hidden size 32, 2 layers, 2 heads, DDiT `cond_dim` 16 (the MDLM and SEDD
presets keep their own 128), embedding width 8, sequences of 16. After the
model is built, every parameter is overwritten with `0.2 * N(0, 1)` from a
seeded generator: the zero-initialised layers (adaLN-Zero, the zero logit
heads) would otherwise make every output trivial. The weights are stored, so a
re-implementation loads them rather than reproducing the initialisation.

| Case | Process | Backbone | Parameterization | Losses recorded | Samplers recorded (NFE) |
|---|---|---|---|---|---|
| `mdlm_ddit` | absorbing | DDiT, no time | SUBS | model, mdlm, mdlm_strata, score_entropy | masked_reveal (8), mdlm_preset (9), masked_float64 (8), confidence (5), interpolating (8) |
| `mdlm_ddit_time` | absorbing | DDiT, time | SUBS | as above | as above |
| `mdlm_transformer` | absorbing | Transformer | SUBS | as above | as above |
| `absorbing_d3pm_transformer` | absorbing, eps 0 | Transformer | SUBS | model (D3PM), d3pm, mdlm, mdlm_strata, score_entropy | as above |
| `sedd_absorbing_ddit` | absorbing | DDiT, time (total noise) | log-score, scaled | model, score_entropy_log_score, score_entropy_independent | analytic_to_zero (8), sedd_preset (9), analytic_float64 (9) |
| `sedd_absorbing_transformer` | absorbing | Transformer (total noise) | log-score, scaled | as above | as above |
| `uniform_transformer` | uniform, eps 0 | Transformer | softmax | model, score_entropy, d3pm | interpolating (8) |
| `uniform_ddit_time` | uniform, eps 0 | DDiT, time | softmax | as above | as above |
| `sedd_uniform_ddit` | uniform, eps 1e-3 | DDiT, time (total noise) | log-score | model, score_entropy_log_score, score_entropy_independent | analytic_to_zero (8), sedd_preset (9), analytic_float64 (9) |
| `gaussian_transformer` | Gaussian, cosine | Transformer | x0 | model, x0, velocity, logit_normal | ancestral (8), ancestral_float64 (8), ode_euler (8), ode_heun (7) |
| `gaussian_velocity_ddit` | Gaussian, linear | DDiT, time | velocity | as above | as above |
| `elf` | Gaussian (ELF) | ELF | x0 | model (the preset's objective), padding_masked | elf_preset (5), elf_deterministic (4) |

The ELF case uses a tiny random T5 encoder (2 layers, width 16) in place of
T5-small, as the earlier implementation's own tests do. Every built-in
objective and sampler was tried on every case; `case.json` lists the ones the
earlier implementation rejected, with its message (`incompatible` or
`rejected`).

Each case directory holds three files:

- `state_dict.safetensors`: the model's state dict (a tied tensor is stored
  under each of its names).
- `tensors.safetensors`: the inputs and outputs, keyed by path:
  - `predict/{a,b,c}/state/...`: three fixed states (`a` without a padding
    mask, `b` with one; three rows with different times, masks at fixed
    positions for absorbing diffusion, ELF rows in both modes; `c` is `a` with
    its times permuted, so that a model that ignores or misuses the time
    cannot match both `a` and `c`).
  - `predict/{a,b,c}/backbone/input/<i>`, `.../backbone/output`: the backbone's
    positional inputs and output during `model.predict` (for SEDD, the total
    noise is the time input).
  - `predict/{a,b,c}/denoiser/input/...`, `.../denoiser/output`: the state the
    denoiser received (with `total_noise` filled where the denoiser asks for
    it) and its raw output.
  - `predict/{a,b,c}/prediction/<field>`: the fields of the `Prediction`.
  - `representation/...`: the representation's encoding and rounding of fixed
    inputs (Gaussian and ELF cases).
  - `batch/{plain,padded}/...` and `loss/<objective>/{plain,padded}/...`: the
    loss and every metric of `compute_loss` on two batches, with
    `torch.Generator().manual_seed(3)`, in train mode, and the generator's next
    four uniform and four normal draws afterwards (`generator_next`).
  - `sample/<sampler>/...`: `tokens`, the time of every model call
    (`call_times`, `[calls, batch]`), for continuous methods the state that
    was rounded to tokens (`final_state`: the input of
    `representation.decode` or `unembed`), and `generator_next`; batch 2,
    length 16, `torch.Generator().manual_seed(5)`.
- `case.json`: how the model was built (factory and arguments, component
  classes, `repr`), the state dict's names and shapes, the seeds, every loss
  and metric written exactly (`float.hex`), every sampler's NFE, the number of
  model calls and the SHA-256 of the generator state afterwards, and the
  shape, dtype and SHA-256 of every tensor in `tensors.safetensors`.

`tiny/manifest.json` records the environment and the SHA-256 of every file.

## The published family

The weights the earlier implementation validated, read with its own loaders
from files already on disk (nothing was downloaded):

| Model | Weights | Status |
|---|---|---|
| `mdlm-owt` | `kuleshov-group/mdlm-owt` at `d0958fa` | recorded |
| `sedd-small` | `louaaron/sedd-small` at `bf0d9f7` | recorded |
| `sedd-noeos-owt` | `kuleshov-group/sedd-noeos-owt` at `96e0118` | recorded |
| `elf-b` | `embedded-language-flows/ELF-B-owt-torch` at `146f841`, with the T5-small encoder of `google-t5/t5-small` at `df1b051` | recorded |
| SEDD medium | not on disk | not recorded |

For each model, on the CPU in float32: three sequences of 32 tokens (masks at
fixed positions; for ELF, fixed latents with two denoising rows and one
decoding row) at two times (0.3 and 0.8), with the backbone's and the
denoiser's outputs and the prediction (for ELF also the unembedding logits and
the T5 encoding of fixed tokens), and a sample of two sequences of 32 tokens
with the preset's sampler at 4 steps. `published/manifest.json` records the
source files (name, size, SHA-256, repository and revision), the input ids,
the output file's SHA-256 and every tensor's shape, dtype and SHA-256, the
argmax ids and a few values at fixed coordinates of each prediction, and the
sampled tokens. The weights and the large outputs are not distributed with
DLMKit.

Tests that compare with these files are marked `golden_published` and use the
`published_golden` fixture. They are skipped (with the reason in the summary)
unless the environment variable `DLMKIT_GOLDEN_PUBLISHED` names the directory
that holds the files:

```bash
DLMKIT_GOLDEN_PUBLISHED=<directory> uv run pytest -m golden_published
```

## The evaluation family

`evaluation/` holds what the earlier implementation's evaluation code computed
on fixed inputs, written by `generate_evaluation_v0_5_0.py` (run in the
earlier implementation's own environment, on the CPU, with one thread):

- `scorer/`: the three files of a tiny GPT-2-shaped scorer with seeded random
  weights and a byte-level tokenizer (the form of the earlier implementation's
  own tests of its evaluator); no GPT-2 Large weights.
- `tiny.json` and `tiny.safetensors`: the scores of fixed texts under that
  scorer (two `eos_targets`, two `max_length`), perplexities, entropies, the
  frequent-word share, Student's t quantiles, seed-cluster intervals and
  equivalence verdicts, and the sequences of the three packing rules of the
  earlier recipes. Floats in the JSON are written with `float.hex`.
- `gpt2_large.json` and `gpt2_large.safetensors`: the scores of three texts
  under the pinned GPT-2 Large. The test that compares with them is marked
  `scorer_weights` and is skipped unless `DLMKIT_SCORER_WEIGHTS` names a
  directory with the pinned `config.json`, `model.safetensors` and
  `tokenizer.json`.
- `manifest.json`: the environment and every file's SHA-256.

`golden.load_evaluation(name)` reads `tiny` or `gpt2_large` after checking the
hashes. The tensors are compared with `assert_matches` under the rule below.

To regenerate (the export and its environment as for the other families):

```bash
CUDA_VISIBLE_DEVICES="" uv run --project <export> --no-sync python \
    tests/golden/generate_evaluation_v0_5_0.py tiny \
    --export <export> --output tests/golden/evaluation
CUDA_VISIBLE_DEVICES="" uv run --project <export> --no-sync python \
    tests/golden/generate_evaluation_v0_5_0.py gpt2-large \
    --output tests/golden/evaluation --weights <directory of the pinned files>
```

## Using the goldens in a test

```python
def test_something(golden_case):
    case = golden_case("mdlm_ddit")  # checks the files' SHA-256 first
    model = ...  # build the same model, then model.load_state_dict(case.state_dict)
    expected = case.tensor("predict/a/prediction/log_probs")
    golden.assert_matches(actual, expected, what="mdlm_ddit log_probs")
```

The state dict's names are the earlier implementation's. `golden_method` in
`tests/support/golden_methods.py` gives the same case as a model bound to its
method, with the recorded weights under that model's names.

## Matching

A re-implementation matches when `golden.assert_matches` accepts every
tensor it is compared with. Shapes, dtypes and integer outputs (tokens, NFE)
are always compared exactly. Floating-point tensors are compared in one of two
modes, which the helper chooses and names in its failure message:

- `bitwise`, when the running torch release equals the recorded one (2.15.0,
  the version this repository's lock file installs; the local build suffix
  such as `+cu132` or `+cpu` is not compared, since CPU builds of one release
  share their CPU kernels) and torch uses one intra-op thread: every value
  equal bit for bit (so `-0.0` does not match `0.0`), except that a NaN
  matches a NaN at the same place whatever its payload.
- `tolerant`, otherwise: NaN and infinities at the same places with the same
  values, and every finite value within `1e-5` times the largest finite
  magnitude of the golden tensor. One large entry widens this tolerance for
  every entry of the tensor, so small entries can be off by much more than
  their own scale; a caller that needs them checked tightly passes `atol`, an
  absolute bound that applies in addition.

The CPU matters too, and the helper does not look at it: the kernels of torch and
MKL depend on the CPU's vector instructions and round differently. The goldens hold
bit for bit on the maintainers' CPU, which has AVX-512. On another CPU set `DLMKIT_GOLDEN_TOLERANT=1`, which selects
the tolerant mode, and deselect the marker `recorded_cpu`. CI does both, because its
machines have various CPUs. The marker is on the samples of the sampler
`confidence`, among others: which position it commits can depend on the last bits,
and tokens are compared exactly in both modes.

The fixtures `golden_case` and `published_golden` set one intra-op thread for
the test that uses them and restore the earlier count afterwards. (With 24
workers each already runs with one thread: the root `conftest.py` gives it
`24 // 24 = 1`.) An unknown case or model name raises `KeyError`
in both fixtures. A known published model whose file is not available skips
while `DLMKIT_GOLDEN_PUBLISHED` is unset (or the model was never generated);
once the variable is set, a missing file fails the test.

What was measured (all on x86-64 CPUs):

- Determinism: two runs of the generator in fresh processes wrote
  byte-identical files, for both families.
- The tiny family is bitwise identical when regenerated with this
  repository's locked environment (torch 2.15.0, transformers 5.26.0), with
  torch 2.14.1 and with torch 2.7.0 (CPU build), and with 8 threads instead
  of one.
- The published family is bitwise identical under this repository's locked
  environment. With 8 threads, or with torch 2.7.0, the floating-point outputs
  of the full-size networks differ in the last bits: at most 4.7e-6 of the
  tensor's largest magnitude (logits differ by up to 1.2e-4); the non-finite
  values and every sampled token were unchanged. ELF-B was unchanged under
  torch 2.7.0, but not with 8 threads.
- With torch and MKL restricted to AVX2 on the same CPU, the tiny family's
  comparisons fail bit for bit and pass within the tolerance, except the
  samples of `confidence`, whose tokens differ. CPUs that have no AVX-512, or are
  not Intel's, were not tried.

So a test runs with one thread and expects bitwise equality under the locked
torch. When the lock moves to another torch, the
tolerance above applies until the goldens are regenerated; a sampled token
that changes is investigated rather than tolerated.

## Regenerating

The generator needs the earlier implementation at its tag `v0.5.0` (a tag of
the earlier code base, not the one of the same name in this repository) and that
export's own locked environment:

```bash
git -C <earlier checkout> archive v0.5.0 | tar -x -C <export>
(cd <export> && uv sync --all-packages --locked)
uv run --project <export> --no-sync python tests/golden/generate_v0_5_0.py \
    tiny --output tests/golden/tiny
uv run --project <export> --no-sync python tests/golden/generate_v0_5_0.py \
    published --output <directory> --manifest tests/golden/published/manifest.json \
    --weights <earlier checkout>/data
```

The recorded environment was Python 3.11.17, torch 2.15.0+cu132,
transformers 5.24.1, safetensors 0.8.0 and numpy 2.4.6. Regenerating the tiny
family must reproduce the files byte for byte; `git diff` shows any change.
