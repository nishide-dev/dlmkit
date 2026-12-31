# Agreement with the publishers' code (UDLM, Duo, ReMDM)

The estimators of d1, wd1 and coupled-GRPO, recorded later, have [a section of their own](#the-estimators-of-d1-wd1-and-coupled-grpo); the rest of this page is not about them.

Scripts that run the publishers' own code beside DLMKit's on the same inputs, and the records of the runs that were made. They are not part of the package and not part of the test suite: each was run by hand, once for the records here. The repository's test `tests/test_publisher_agreement_results.py` checks the committed records (the publisher's scoring against DLMKit's, the decoding effect against the summary; when the per-sample records kept outside the repository are given, also the summaries and the decoding effect recomputed from the per-sample values and the hashes covering the chunks) and, against them, the follow-up's two tables on the benchmarks page and the figures of its three checks, of the decoding effect, of the agreement of the publisher's scoring and of its conclusions; the figures of the agreement checks for UDLM and Duo on their page (the differences, the p-values and the numbers of samples). The same figures repeated on other pages (the validation page, the samplers and mathematics pages, the release note, docstrings) are not checked. It runs none of these scripts. `tests/test_publisher_chain.py` does call the functions of `chain/dlmkit_chain.py`: it checks that its rule can fail, and its committed judgement. `tests/test_publisher_networks.py` does the same for `network/dlmkit_networks.py`.

What the records support is written in `docs/models/udlm-and-duo.md` ("Agreement with the publishers' code") and in `docs/concepts/evaluation/benchmarks.md` ("Follow-up: the publisher's code at the pinned revision"). The GPU part is an exploratory follow-up of the registered ReMDM comparison, made after its result had been read; it has no verdict and changes none of its statuses.

## What is needed

The publishers' code is not included. Clone it yourself at these revisions:

| Repository | Revision | Used by |
|---|---|---|
| `s-sahoo/duo` | `9604c0bbf4be87d2700f5165df973f4f987e7aca` (branch `ch-1`) | `chain/pub_duo.py`, `network/pub_net_duo.py`, `network/pub_networks.py`, `scoring/pub_score.py`, `duo_bound/cross_check.py` |
| `kuleshov-group/discrete-diffusion-guidance` (UDLM) | `edb0f8c28b7caeb4ea7a06a2fee8d74ab6da1661` | `chain/pub_udlm.py`, `network/pub_net_udlm.py`, `network/pub_networks.py` |
| `kuleshov-group/remdm` | `f830d659fb98d9b2c79ff71bfa12d578312b688a` | `nucleus/`, `gpu/`, `scoring/pub_score.py`, `scoring/pub_decode_g3.py` |
| `Dao-AILab/flash-attention` | tag `v2.7.4.post1` (only `flash_attn/layers/rotary.py`) | `shim/` |

Three environments were used, and for `network/pub_networks.py` a smaller one, given in [`network/registration.md`](network/registration.md) (its torch 2.3.1 is the package index's build, for CUDA 12.1, run on the CPU):

- DLMKit's side: this repository's environment (`uv sync --all-extras`). The CPU checks ran at commit `d138b12` with torch 2.15.0 and transformers 5.26.0.
- The publishers' side on the CPU: Python 3.11 with torch 2.3.1 (CPU build), transformers 4.38.2, lightning 2.2.1, torchmetrics 1.6.1, hydra-core 1.3.2, omegaconf 2.3.0, einops 0.7.0, timm, safetensors, `datasets` 2.15.0, numpy 1.26.4, `pyarrow` below 15 (for that numpy) and `setuptools` below 70 (for `pkg_resources`).
- The publishers' side on the GPU (`gpu/`): the same with torch 2.3.1 built for CUDA 12.1, triton 2.3.1, the flash-attn 2.7.4.post1 wheel for that torch and CUDA, timm 0.9.16, rich and `huggingface-hub` below 0.25. The publisher's `requirements.yml` pins transformers 4.38.2, lightning 2.2.1 and CUDA 12.1 but not torch. Triton must find the CUDA driver library `libcuda.so`. Where the system has only a versioned file (`libcuda.so.1`), make a directory holding a link named `libcuda.so` to it and set `TRITON_LIBCUDA_PATH` to that directory.

The publishers' scripts run offline (`HF_HUB_OFFLINE=1`) from the Hugging Face cache, which must hold `kuleshov-group/mdlm-owt` at `d0958fa851335ece6c15260ce0025f030673c0fb` (its `model.safetensors` is checked by SHA-256), `openai-community/gpt2`, and `openai-community/gpt2-large` at `32b71b12589c2f8d625668d2335a01cac3249519`. The Duo and UDLM checks read the published `s-sahoo/duo` and `kuleshov-group/udlm-lm1b` files at the revisions in `docs/models/udlm-and-duo.md`.

Environment variables the scripts read: `REMDM_CODE` (the ReMDM clone; `gpu/`), `FLASH_ATTN_ROTARY` (flash-attn's `flash_attn/layers/rotary.py` at `v2.7.4.post1`; `shim/`), for `scoring/pub_score.py` also `DUO_CODE` and `SCORER_PATH` (a local copy of the pinned `gpt2-large`), and `DUO_CODE` for `duo_bound/cross_check.py`. Every Python run that is meant for the CPU was made with `CUDA_VISIBLE_DEVICES=""`.

## The scripts

| Script | What it does | Runs in |
|---|---|---|
| `shim/flash_attn/`, `shim/kernels.py` | A CPU stand-in for flash-attn: flash-attn's own rotary file is loaded unedited; its Triton rotary kernel and its variable-length attention raise, and `kernels.py` replaces them with flash-attn's pure-PyTorch rotary function and PyTorch's scaled dot-product attention (rows of equal length, no dropout). Put `shim/` first on `PYTHONPATH` | Publishers' (CPU) |
| `network/make_inputs.py` | Two rows of 128 random token ids (seed 0) and the time inputs 0.25 and 3.0 | Either |
| `network/pub_net_duo.py`, `network/pub_net_udlm.py` | The publishers' DiT with the published weights, on the CPU in float32, on those inputs | Publishers' (CPU), with the shim |
| `network/dlmkit_net.py` | The published checkpoint read into `DUO` or `UDLM`, on the same inputs, compared with the publisher's output | DLMKit |
| `network/registered_inputs.py`, `network/pub_networks.py`, `network/dlmkit_networks.py` | The networks again, for `udlm-lm1b`, `duo` and `duo-distilled`: the inputs, the publishers' DiT, and `UDLM` and `DUO` bound to their methods against its outputs, by the rule of [`network/registration.md`](network/registration.md), with the hashes in `network/registration.json`. All three passed (`network/results/judgement.json`). The publishers' outputs are kept outside the repository | DLMKit / Publishers' (CPU), with the shim / DLMKit |
| `chain/stub_net.py` | A deterministic stand-in network (no weights, no random numbers) that both sides share | Both |
| `chain/pub_duo.py`, `chain/pub_udlm.py` | The publishers' sampling loops on the stand-in network: a short trace with the distribution of every draw recorded, and 200,000 end-to-end samples of a vocabulary of 5 | Publishers' (CPU) |
| `chain/dlmkit_net.py`, `chain/dlmkit_chain.py` | The current methods and samplers on the same network, against the publishers' recorded files: each step on the publisher's recorded states, and the end-to-end distribution with a two-sample chi-square test, by the rule of [`chain/registration.md`](chain/registration.md), with the numbers in `chain/registration.json` | DLMKit |
| `scoring/decode_probe.py` | Whether the publishers' decoding (transformers 4.38.2) gives the raw decoding's text | Publishers' (CPU) |
| `scoring/pub_score.py`, `scoring/dlmkit_score.py` | Gen PPL and entropy of 16 registered MDLM† samples by the publishers' scoring code (ReMDM's and Duo's) and by DLMKit's registered scoring, separating the decoding from the rest | Publishers' (CPU) / DLMKit |
| `nucleus/nucleus_bf16.py` | An exploration that motivated the GPU checks, not a run of the publisher's step: a local reconstruction of the publisher's nucleus rule applied to its network output on ten masked states of two registered samples, in float64, in bfloat16 with the CPU's cumulative sum, and in bfloat16 with a CPU emulation of PyTorch's GPU kernel for it. `gpu/g2_step.py` is the check that calls the publisher's own step | Publishers' (CPU) |
| `gpu/make_inputs.py` | The ten states of `nucleus_bf16.py` and their float32 probabilities from the float32 network (about 2 GB in `outputs/publisher_agreement/gpu/inputs/`) | Publishers' (CPU) |
| `gpu/publisher_model.py` | Builds the publisher's sampler from its public script `scripts/mdlm.sh` (or `scripts/remdm-cap.sh`) with Table 1's settings (128 steps) and the stated substitutions (the Hub weights among them), without asserting how the paper's numbers were produced; its docstring lists how this differs from running the script | — |
| `gpu/g1_cumsum.py` | `torch.cumsum` of the sorted bfloat16 probabilities on the GPU, against the CPU emulation, float32 and float64 | Publishers' (GPU) |
| `gpu/g2_step.py` | One step of the publisher's sampler on the GPU, its own code path recorded, against the publisher's filter in float64 | Publishers' (GPU) |
| `gpu/g3_sample.py` | 500 samples of a row of ReMDM's Table 1 from the publisher's code, `published` or `fp64-nucleus` (the network's output cast to float64 at the start of `_subs_parameterization`), in resumable chunks of 8. Two further variants each change one more thing, to look at what remained between `fp64-nucleus` and DLMKit's registered run: `fp64-nucleus-fp32-network` (the network in float32 as well) and `fp64-nucleus-inclusive` (DLMKit's nucleus rule, which also keeps the entry that crosses `nucleus_p`) | Publishers' (GPU) |
| `gpu/g3_score.py`, `gpu/g3_summary.py` | The samples scored by DLMKit's registered scoring (`experiments/remdm/run.py`), and the summary: Gen PPL with its relative standard error, the mean entropy, and the paired comparison of each variant with `fp64-nucleus` (scored chunks are reused, so the summary is recomputed without a GPU once every chunk is scored; the reuse does not check the token records' digests, so when token records are written again, remove their `chunk-<k>.dlmkit.json` first) | DLMKit (GPU) |
| `gpu/g3_pub_score.py` | The same samples scored by the publisher's own decoding and `compute_generative_perplexity` (run on `published` and `fp64-nucleus` only) | Publishers' (GPU) |
| `duo_bound/cross_check.py` | The Duo likelihood bound of the registered comparison `experiments/duo_owt_bound/`: the publisher's loss methods, compiled from the pinned revision's git tree in the clone (`git show`, so working-copy edits are not used; the record keeps the blob ids) and called on a stub, beside DLMKit's `score_entropy_nelbo` on a few validation rows: on identical inputs, the whole loss path on a fixed and on a shuffled batch, and the per-row spread at `K` = 1, 2, 4 (its docstring gives the inputs, seeds and repetitions). First made from a working copy before the pilot; the committed record is of a run of the script as first committed, after the pilot (the working copy was restructured, so it was run again), which uses no value of the pilot. Since then the script loads the network through `DUO`; the whole script has not been run in that form. Written for the API of DLMKit 0.4.0; it does not run with later versions ([below](#scripts-written-for-dlmkit-040)) | DLMKit (CPU; the publisher's methods need only torch) |
| `scoring/pub_decode_g3.py`, `scoring/decode_effect_g3.py` | Which samples the publisher's decoding changes, and the effect of that on Gen PPL under DLMKit's scorer | Publishers' (CPU) / DLMKit (CPU) |

The GPU scripts write to `outputs/publisher_agreement/gpu/` (git-ignored). The other scripts take their inputs and outputs as arguments (their docstrings give the usage). The runs recorded here were made from a working copy of these scripts that kept its outputs beside the scripts; the scripts as first committed (last at commit `5b33251`) differ from it only in where they read and write, in their formatting and lint fixes, and in the clone and the flash-attn file being given by environment variables.

The scripts here are not all the ones that made the records of `results/`. The two scripts that made `results/chain/` were replaced by `chain/dlmkit_chain.py`; their last versions, at the tag `v0.4.0`, give the values of those records when run on the publishers' recorded files. `network/dlmkit_net.py` and `duo_bound/cross_check.py` were later moved from DLMKit's earlier model to the publisher-named models and `method.bind`, and `gpu/g3_score.py` loads `experiments/remdm/run.py`, whose model loading was moved too. The records were not made again. What was compared for the moved scripts, on the CPU:

- `network/dlmkit_net.py`: the logits of both networks on the recorded inputs equal those of the earlier script's network, bit for bit. They were not compared with the publishers' outputs again.
- `duo_bound/cross_check.py`: only its network's predictions on one input were compared with the earlier network's, and are equal bit for bit. The script was not run end to end.

### Scripts written for DLMKit 0.4.0

| Script | Written for | To run it |
|---|---|---|
| `duo_bound/cross_check.py` | DLMKit 0.4.0: `score_entropy_nelbo` takes the bound model | A checkout of the tag `v0.4.0` |

It is kept as the record of a finished check and was not changed for the later API. The other scripts of DLMKit's side call none of the entries that changed.

## Commands

The GPU part, from `experiments/publisher_agreement/gpu/` (one GPU, chosen with `CUDA_VISIBLE_DEVICES`):

```bash
# CPU, publishers' environment: the inputs of g1 and g2 (needs a registered MDLM chunk's tokens file);
# the CPU stand-in for flash-attn comes first on PYTHONPATH
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONPATH=../shim FLASH_ATTN_ROTARY=<flash-attn v2.7.4.post1>/flash_attn/layers/rotary.py <publishers' python> make_inputs.py <remdm clone> <mdlm-owt model.safetensors> <chunk-0 tokens file>
# GPU, publishers' environment
REMDM_CODE=<remdm clone> TRITON_LIBCUDA_PATH=<directory> <publishers' CUDA python> g1_cumsum.py
REMDM_CODE=<remdm clone> TRITON_LIBCUDA_PATH=<directory> <publishers' CUDA python> g2_step.py
REMDM_CODE=<remdm clone> TRITON_LIBCUDA_PATH=<directory> <publishers' CUDA python> g3_sample.py --row mdlm --variant published --num-samples 500 --seed 1
REMDM_CODE=<remdm clone> TRITON_LIBCUDA_PATH=<directory> <publishers' CUDA python> g3_sample.py --row mdlm --variant fp64-nucleus --num-samples 500 --seed 1
REMDM_CODE=<remdm clone> TRITON_LIBCUDA_PATH=<directory> <publishers' CUDA python> g3_sample.py --row mdlm --variant fp64-nucleus-inclusive --num-samples 500 --seed 1
REMDM_CODE=<remdm clone> TRITON_LIBCUDA_PATH=<directory> <publishers' CUDA python> g3_sample.py --row mdlm --variant fp64-nucleus-fp32-network --num-samples 500 --seed 1
# GPU, this repository's environment, then the publishers'
uv run python g3_score.py --row mdlm
REMDM_CODE=<remdm clone> <publishers' CUDA python> g3_pub_score.py --row mdlm
```

`--row remdm` does the same for the ReMDM† row (`sampling.sampler=remdm-cap`, `sampling.eta=0.04`), into separate directories and result files.

## What was run, and the records

Every script above was run once, as described; the records are committed in `results/`, except the per-sample records of G3, which are kept outside the repository (below):

- `results/network/`: `duo_network.json`, `udlm_network.json` (largest differences of logits, log-probabilities and probabilities; argmax agreement).
- `results/chain/`: the trace and the end-to-end distribution of each chain, with DLMKit's earlier model.
- `chain/results/`: the registered comparison with the current methods and samplers. `judgement.json` is the report of its one run as the script wrote it: the measured values, the verdicts (all passed), the commit and the environment. `chain/registration.json` lists the four recorded files it read with their SHA-256 and size; the files are kept outside the repository (made from a working copy of `chain/pub_duo.py` and `chain/pub_udlm.py`, before these were committed); `tests/test_publisher_chain.py` checks the verdicts against the rule and, when the files are given, compares the traces again.
- `results/scoring/`: `pub_score_16.json` (with the 16 decoded texts), `dlmkit_score_16.json`, `decode_effect_g3.json` (with the values of each changed sample). `pub_decode_g3.json`, the decoded texts of all G3 samples (about 5 MB), is not committed; `scoring/pub_decode_g3.py` writes it again from the samples.
- `results/nucleus/nucleus_bf16.json`.
- `results/duo_bound/cross_check.json`: the settings, seeds and times, the blob ids of the publisher files used, the SHA-256 of the checkpoint, of all the rows and of the rows used, every per-pass or per-replicate value and the summaries of `duo_bound/cross_check.py` (a rerun needs the rows and the checkpoint, identified by those hashes); `tests/test_duo_owt_bound_registered.py` recomputes its summaries, differences and `z` values and checks the figures quoted on the benchmarks page ("CPU checks against the publisher's loss code").
- `results/gpu/`: `g1_cumsum.json`, `g2_step.json`, `g3_score.json` and `g3_pub_score.json` (the MDLM† row), `g3_score-remdm.json` and `g3_pub_score-remdm.json` (the ReMDM† row), The two summaries were written last by `g3_score.py` from the per-sample values alone, once all four variants had been scored; the publisher's scoring covers `published` and `fp64-nucleus`.
- Kept outside the repository, in the maintainers' records (in the repository's history up to commit `6b5c371`; `experiments/README.md`, "Records kept outside the repository"): in `g3-samples/<variant>/` and `g3-samples-remdm/<variant>/`, the per-sample values of each chunk of 8 (`chunk-<k>.dlmkit.json`, as `g3_score.py` wrote them) with the SHA-256 of each chunk's token record (`chunk-records-sha256.json`). `results/records-manifest.json` lists the SHA-256 and size of each of these files, and so pins the files that hold the token records' hashes, not the token records themselves; the tests that recompute the two summaries and the decoding effect from them run only when they are given.

Not committed, as for the registered run: the token records of the G3 samples (each chunk's token ids and the publisher's per-sample entropies; their SHA-256 are in the `chunk-records-sha256.json` files kept outside the repository, above, and in the repository's history at commit `6b5c371`), the inputs of `gpu/` (about 2 GB, written again by `gpu/make_inputs.py`), the network inputs and outputs (`.pt` files, written again by the scripts), and the registered tokens files the scoring and nucleus checks read.

## The estimators of d1, wd1 and coupled-GRPO

`rl/` records what the published estimators and losses of three methods for reward-based training give on a small random network. DLMKit's side is not a script here but a test in the suite, `tests/rl/test_recorded_estimators.py`, which reads the records in `tests/rl/recorded/`. What they support is written in `docs/validation/training.md` ("Estimates for reward-based training").

| Script | What it does | Runs in |
|---|---|---|
| `rl/tiny_network.py` | The network both sides evaluate (plain torch), and the reading and writing of the records | Any |
| `rl/make_inputs.py` | Writes `inputs.json`: the weights of three policies, token ids, rewards and mask seeds | Any with torch |
| `rl/record.py` | Imports a publisher's trainer file unedited, and records its log-probabilities, masks, advantages, losses and gradients | That publisher's |

| Repository | Revision | File | Licence |
|---|---|---|---|
| `dllm-reasoning/d1` | `faf85d6dcea40477c722c467023c73b08a46cb82` | `diffu-grpo/diffu_grpo_trainer.py` | Apache-2.0 |
| `xiaohangt/wd1` | `1a2e254fa8d258822a63942fd7eac680100b1789` | `wd1/trainers/rev_grpo_trainer.py` | Apache-2.0 |
| `apple-aiml-research/ml-diffucoder` | `9f3451068adb7569e5bb34cd116a9b6100d9aa37` | `src/open_r1/coupled_grpo.py` | Apple's own terms |

No code of the three is included. `record.py` makes the trainer object without calling its `__init__` and gives it only the attributes that `forward_process`, `get_logits`, `_get_per_token_logps` and `compute_loss` read; `forward_process` is wrapped to keep a copy of what it returns. The advantages are computed in the middle of the publishers' `_generate_and_score_completions`, which also generates and scores: it is not called, and its consecutive statements that compute the advantages are compiled from the file and executed on the recorded rewards. DiffuCoder's hard-coded CUDA autocast turns itself off without a GPU, with a warning, so its values are in float32 as well.

Two environments with Python 3.10, from the package index:

- d1 and wd1: torch 2.6.0, transformers 4.49.0, accelerate 1.4.0, peft 0.15.1, trl 0.16.0, datasets 3.3.2, numpy 1.25.0, wandb 0.15.3, `sentry-sdk` below 2 (for that wandb), `setuptools` below 70.
- DiffuCoder: torch 2.6.0, transformers 4.51.3, accelerate 1.4.0, peft 0.15.1, trl 0.17.0, datasets 3.3.2, numpy 1.26.4, wandb 0.32.0, `setuptools` below 70.

The publishers pin commits of TRL (`0f88c17` and `1bca495`) and, for DiffuCoder, of transformers; the releases above are the nearest on the index. The functions that were run take from TRL only a profiling decorator and, for DiffuCoder's metrics, two helpers.

```bash
# In rl/, with no network, no GPU, a clean environment and an empty home directory
RUN='unshare -rn env -i PATH=/usr/bin:/bin HOME=<empty directory> CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1'
OUT=../../../tests/rl/recorded
$RUN <d1 python> make_inputs.py --output $OUT/inputs.json
$RUN <d1 python> record.py --method d1 --source <d1 clone>/diffu-grpo --inputs $OUT/inputs.json --output $OUT/d1.json
$RUN <d1 python> record.py --method wd1 --source <wd1 clone>/wd1/trainers --inputs $OUT/inputs.json --output $OUT/wd1.json
$RUN <DiffuCoder python> record.py --method coupled_grpo --source <ml-diffucoder clone>/src/open_r1 --inputs $OUT/inputs.json --output $OUT/coupled_grpo.json
```
