# The comparisons registered for 0.5.0

Status: **run on 29 December 2026; every registered comparison passed** ([The results](#the-results)). The page from the next paragraph to the results is as it was registered, before any of it was run.

This page fixes what will be compared on the published weights for 0.5.0, with which reference, by which rule and with which command, before any of it is run. The results will be written in [the evidence of each checkpoint](published-ports.md#the-known-checkpoints-status-and-evidence), not here.

0.5.0 changed how the samplers take a model and its method, and gave five classes a `generate`. The statuses of the table are results of 0.4.0 and are not carried over: a checkpoint stays `validated` only if every comparison registered for it here passes on the candidate.

The other side of every comparison of outputs is the publisher's: its recorded outputs, or its code run beside DLMKit (G). DLMKit's own earlier outputs are not a reference here.

## The rules

1. **One candidate.** The candidate is one commit of `main`, the same for every run, checked out with an unmodified tree. If anything under `src/`, the declared dependencies, `uv.lock`, a reference or a comparison tool changes after it, the changed commit is a new candidate and every comparison is made again.
2. **Repeats.** A comparison may be made again when a run was interrupted, when it failed for a reason outside DLMKit (memory, a killed process, a missing file, a problem of the environment), or when the operator judges a repeat informative.
3. **Every attempt is kept and reported**: its log, what it judged, and why it was repeated.

    *F, G and H* write `<output>.progress.jsonl`: the start with the commit, the references, the planned items, the command and the environment; each verdict, written by the process that computed it before it does anything else; and each error. Started again with the same `--output`, they begin afresh, keep the earlier report and log with a number at the end of their names, and list in the new report what each earlier attempt judged.

    *The tests (A, B, C, E) and D* have no such log. Their output is kept for each attempt (`2>&1 | tee <log>`), and an attempt has its own file names for it, for the `--junitxml` report and for the output directory of D. `pytest -v` names a test when it starts, so a test without an outcome in the log was interrupted, and may have compared some of its inputs. The tests of A and B that go through several inputs or runs print each mismatch when they find it (`mismatch: ...`; `-s` lets it through to the log), so those of an interrupted test are in the log; those of C and E end at the first.

4. **A mismatch is never dropped.** An item that was judged `fail` is reported with its counts, and the later attempts and candidates beside it. The status follows the evidence as a whole: a mismatch that a repeat does not reproduce is described as such and looked into, and is not replaced by the pass.
5. **Not run is not passed.** A skipped test, an item not reached, an inconclusive item, and a tool that refuses to start all count as not run. Not run is not neutral: what it was to show is not confirmed, and the status follows the table below as for a failure.

    *When DLMKit's own code raises* (a loading, `predict`, a sampler, `generate`), the tools of F, G and H also say `not_run`, because nothing was compared, and D ends without a report. The evidence then names each such item and the kind of the error, and calls it an error of DLMKit, not a missing run. A test of A, B, C or E that raises is a failed test.

6. **No change of the rule after a result.** Items, inputs and criteria are those of this page and of the tools at the candidate.

**What follows for the table.**

| Outcome | Status |
|---|---|
| Every comparison of A, B, C or D that names the checkpoint passes | stays `validated` |
| One of them fails or is not run, and the files were read into the class with nothing missing, unexpected or mismatched | `loading checked`, with the failure in the evidence |
| A checkpoint of E, F or G passes its loading | stays `loading checked`, whatever its other items give; their outcome is written in the evidence |
| The loading fails or is not run | `not verified` |

The `generate` comparisons (H) decide nothing about the status. Their outcome is written on its own line of the evidence: passed, failed, not run, or not run because of an error of DLMKit, with the items named.

## Conditions

- Python 3.11, and torch 2.15.0, transformers 5.26.0, safetensors 0.8.0 and tokenizers 0.23.3, the releases of `uv.lock`; the environment is made by `uv sync --locked --all-extras`.
- **GPU**: one NVIDIA RTX 6000 Ada Generation (48 GiB) with CUDA 13.2 and cuDNN 9.26.0, those of the references, and bfloat16. One GPU at a time, one comparison at a time.
- **CPU**: GPUs hidden with `CUDA_VISIBLE_DEVICES=""`; float32 and one intra-op thread unless a row says otherwise.
- `HF_HUB_OFFLINE=1` everywhere; no token is needed or set. The files are local copies at the pinned revisions.
- Bit for bit means equal shape, dtype and SHA-256 of the bytes, or equal bit patterns.

The tests of A, B, C and E do not check the state of the tree or the GPU's model. Whoever runs them records the commit, an empty `git status --porcelain`, the releases, the GPU model, CUDA and cuDNN beside the report. The tools of D, F, G and H check and record these themselves. Reports can hold a machine's name and paths, so they are kept outside this repository; the evidence gives the counts and the SHA-256 of each report.

**Which digests are checked, and by what.** The weights: by the tests of C and E and the tools of D, F, G and H (`flung`, `sigma`), before loading. The files of A, B and the recorded part of H are not hashed by the commands. That their logits are the publisher's bit for bit shows that the loaded model gives the recorded outputs on the registered inputs; it does not establish that the files are, byte for byte, the publisher's. The committed references are fixed by the candidate. Two references are outside the repository: the full logits of C, checked by its test, and the records of the publishers' code of D and H (`flung`, `sigma`), read once by the tools, which compare with the bytes they checked against the committed manifests.

## The comparisons

Revisions are those of [the known checkpoints](../models/loading.md#known-checkpoints).

| | Checkpoint | Revision |
|---|---|---|
| A, B | `llada-8b-base` (`GSAI-ML/LLaDA-8B-Base`) | `0f2787f2d87eac5eed8a087d5ecd24277e6255b2` |
| A, B, H | `llada-8b-instruct` (`GSAI-ML/LLaDA-8B-Instruct`) | `08b83a6feb34df1a6011b80c3c00c7563e963b07` |
| A, B | `llada-1.5` (`GSAI-ML/LLaDA-1.5`) | `84346fd91ba60252d260022201ad6fc5a3468fb2` |
| A, B | `dream-v0-base-7b` (`Dream-org/Dream-v0-Base-7B`) | `6572adb5535263e4d1a337b56942ba48b6dee2a9` |
| A, B, H | `dream-v0-instruct-7b` (`Dream-org/Dream-v0-Instruct-7B`) | `05334cb9faaf763692dcf9d8737c642be2b2a6ae` |
| A, B, H | `diffucoder-7b-cpgrpo` (`apple/DiffuCoder-7B-cpGRPO`) | `98bc42bfd871eeec92fd0a8439ab34f75b405204` |
| C | `bd3lm-owt-block-size4` (`kuleshov-group/bd3lm-owt-block_size4`) | `6c644588fb54b81052e5bb9f059408a16d6d63ec` |
| C | `bd3lm-owt-block-size8` (`kuleshov-group/bd3lm-owt-block_size8`) | `a3a72f0c67993b60a53fd09e85374b777b409f98` |
| C | `bd3lm-owt-block-size16` (`kuleshov-group/bd3lm-owt-block_size16`) | `70129eacd09fe73158c81e46e9f4041d1c521ef6` |
| C | `bd3lm-owt-block-size1024-pretrain` (`kuleshov-group/bd3lm-owt-block_size1024-pretrain`) | `745abdce30b29e338dc50467422cf70a4e69cfd0` |
| D, H | `flung-8b` (`black-forest-labs/flung-8b`) | `38e2406e4850e04e78f2032a7ad4c07e57ce81fe` |
| D, H | `nemotron-labs-sigma-8b-instruct` (`nvidia/Nemotron-Labs-Sigma-8B-instruct`) | `cd032e1bb5e3890d285b0e30ea189ebd1f889f12` |
| D, H | `nemotron-labs-sigma-distill-8b-nfe4` (`nvidia/Nemotron-Labs-Sigma-distill-8B-nfe4`) | `a0d7c889d6087e293857748b5a18c7ce37ed2f10` |
| E | `mdlm-owt` (`kuleshov-group/mdlm-owt`) | `d0958fa851335ece6c15260ce0025f030673c0fb` |
| E | `sedd-small` (`louaaron/sedd-small`) | `bf0d9f70a1617e52b452d181f6734cd7ecffc20b` |
| E | `sedd-noeos-owt` (`kuleshov-group/sedd-noeos-owt`) | `96e01180f8b5eb37515bc052911f0c05dd7e54f4` |
| E | `udlm-lm1b` (`kuleshov-group/udlm-lm1b`) | `00dfee2a0578719ea93739884173d4393906a8fd` |
| E | `duo` (`s-sahoo/duo`) | `ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd` |
| E | `duo-distilled` (`s-sahoo/duo-distilled`) | `08ee71faabfc0e2eaaa6cb1833ed3a486931ef2b` |
| E | `elf-b` (`embedded-language-flows/ELF-B-owt-torch`) | `146f84133c1389bfd4ef47f14ec7a955da22faa7` |
| F, H | `nemotron-labs-diffusion-8b-instruct` (`nvidia/Nemotron-Labs-Diffusion-8B`) | `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc` |
| G | `diffusiongemma-26b-a4b-it` (`google/diffusiongemma-26B-A4B-it`) | `f7f5b7f5fa82ffc52addd066915886d497f5517b` |

### A. LLaDA, Dream and DiffuCoder on one GPU

- **Entries.** The network's call; `sampler.sample(model, method=...)`; and, for the step form, `StepSampler(sampler.scheduler(model, method=...)).sample(model, method=...)`.
- **Reference.** `tests/models/ports/references/<checkpoint>.gpu.json` and `<checkpoint>.generation.json`, recorded from the publishers' networks and routines ([how](published-ports.md#the-references-and-tests-of-the-llada-and-dream-ports)). Inputs, settings and seeds are in these files.
- **Criterion.** The logits of the seven recorded inputs bit for bit; every token of the recorded generation runs, eight for each checkpoint and nine for DiffuCoder, in the loop and in the step form.
- **Expected.** 6 and 12 tests passed, none skipped. A checkpoint passes with its three tests.

```bash
CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 DLMKIT_PORT_WEIGHTS=<directory> \
    uv run --locked --all-extras pytest -v -s --junitxml=outputs/registered/a-logits.xml \
    tests/models/ports/test_published_ports.py::test_bf16_logits_on_the_gpu_match_the_publishers
CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 DLMKIT_PORT_WEIGHTS=<directory> \
    uv run --locked --all-extras pytest -v -s --junitxml=outputs/registered/a-generation.xml \
    tests/models/ports/test_published_generation.py::test_the_samplers_give_the_routines_tokens
```

`DLMKIT_PORT_WEIGHTS` names a directory with one subdirectory per checkpoint name. The output of every `pytest` command is written to a file as it appears (`2>&1 | tee <log>`) and kept.

### B. The same six on the CPU

- **Entries.** The network's call; the tokenizer class of transformers with the published chat template.
- **Reference.** `<checkpoint>.cpu.json`; for the chat, the ids in `<checkpoint>.gpu.json`.
- **Criterion.** The logits of the three recorded inputs in float32 bit for bit; the token ids of the recorded chats.
- **Expected.** 12 tests passed, none skipped, two for each checkpoint.

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 DLMKIT_PORT_WEIGHTS=<directory> \
    uv run --locked --all-extras pytest -v -s --junitxml=outputs/registered/b.xml \
    tests/models/ports/test_published_ports.py::test_float32_logits_on_the_cpu_match_the_publishers \
    tests/models/ports/test_published_ports.py::test_the_tokenizer_class_and_chat_template_give_the_publishers_ids
```

### C. BD3-LM on the CPU

- **Entry.** `method.bind(model).predict(state)`. No sampler is part of the criterion.
- **Reference.** `<checkpoint>.cpu.json`, and the publishers' full logits `<checkpoint>.cpu.pt`, which are not in the repository. The test compares the shape, dtype and SHA-256 of each of their tensors with those in `<checkpoint>.cpu.json` and refuses others.
- **Criterion.** On the three recorded inputs, the same argmax at every position and a largest absolute difference of at most `1e-4`: the criterion registered [for the original comparison](bd3lm.md). The tests ask for more, the publishers' bit patterns, which the earlier runs gave.
- **Expected.** 8 tests passed, none skipped, two for each checkpoint. If a test fails, the checkpoint loses `validated` even if the difference is within `1e-4`: the tolerance is not used to excuse a change of bits after the fact.

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 DLMKIT_PORT_WEIGHTS=<directory> \
    DLMKIT_BD3LM_PUBLISHER_LOGITS=<directory of the full logits> \
    uv run --locked --all-extras pytest -v --junitxml=outputs/registered/c.xml \
    tests/models/ports/test_published_ddit.py::test_bd3lms_argmax_and_recorded_subset_are_the_publishers \
    tests/models/ports/test_published_ddit.py::test_bd3lm_meets_the_registered_criterion_over_the_full_logits
```

### D. FLUNG 8B and two Nemotron-Labs-Sigma 8B checkpoints on one GPU

- **Entries.** `method.bind(model).predict(...)` with the cache, and `sampler.sample(model, method=...)`.
- **Reference.** The publishers' outputs recorded earlier, identified by the hash in a committed manifest. The publishers' code is not run again: it runs without DLMKit, so which commit of DLMKit drove the recording is irrelevant to the publishers' side.

    | | Manifest in `tests/models/ports/references/` | SHA-256 of `reference.json` | Size |
    |---|---|---|---|
    | FLUNG | `plain-flung-8b.records-manifest.json` | `d9ba44f6df43aeca44743b45ae35333688f38bd65a32090b2f0318d0478f5f73` | 7,305,325 |
    | Sigma | `plain-nemotron-labs-sigma-8b.records-manifest.json` | `fc18d4d5d105537cc64f94b70d34d33bcafdc28b473d7f248b5c2231e64e4d00` | 2,913,571 |

- **Which records.** Two recordings of each exist. These are the later ones, made at commit `0dd9abe`: the comparison they were made for is that of the publisher-named classes, whose status is confirmed here, and all their library releases are those of `uv.lock`. The earlier ones (`flung-8b.records-manifest.json`, `nemotron-labs-sigma-8b-validation.records-manifest.json`) hold the same outputs and differ in the commit, in the release of huggingface_hub (for Sigma also kernels), which takes no part in the computation, and, for FLUNG, in the peak memory. The tools refuse them.
- **Where they are.** In the maintainers' internal records, with the records of the plain-model comparisons, under the paths the manifests give. They are not public; a reader without access can check the hashes in the reports against the manifests only.
- **What the tools require.** The record's size and SHA-256 are the manifest's. DLMKit's side runs from an unmodified tree, and its commit, the candidate, is written in the report. The environment equals the record's: the releases of Python, torch, transformers, safetensors and tokenizers (for Sigma also jinja2), the GPU's model, CUDA, cuDNN, the CPU capability and torch's settings.
- **If the environment differs.** The tool refuses to start, nothing is judged, and D counts as not run. The command may be started again in the record's environment. If there is none, D stays not run, and so do the FLUNG and Sigma parts of H, which make the same check. No other comparison here loads these three checkpoints, so they become `not verified`. The requirement is not relaxed, and a new recording would need a new registration.
- **Items, inputs, settings and seeds.** Those registered for [FLUNG](published-ports.md#flung-8b-against-the-publishers-code-on-the-published-weights) and [Sigma](published-ports.md#nemotron-labs-sigma-8b-against-the-publishers-code-on-the-published-weights), unchanged.
- **Criterion.** Every judged item by equality: 189 for FLUNG with 3 about the loading; 39 for the two Sigma checkpoints together with 6 about the loading. The numbers are the earlier ones. One item of each changed what it asks, `checks/clean_code`: that the record is the registered one and the report names DLMKit's commit, where it asked that both sides ran at one commit. The verdict must be `pass`. The two Sigma checkpoints are one comparison, so both lose `validated` if it does not pass.

```bash
CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \
    tests/models/ports/compare_8b.py flung \
    --reference <the FLUNG record> --output outputs/flung-8b/publisher-named
CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \
    tests/models/ports/compare_8b.py sigma \
    --reference <the Sigma record> \
    --output outputs/nemotron-labs-sigma-8b/publisher-named
```

### E. Loading MDLM, SEDD, UDLM, Duo and ELF on the CPU

- **Entry.** `AutoModel.from_pretrained`, or `convert_checkpoint` for `sedd-small` and `elf-b`.
- **Reference.** The published files themselves. No output of a publisher is compared, so a pass cannot give `validated`.
- **Criterion.** The files have the pinned SHA-256; nothing is missing, unexpected or mismatched; every tensor keeps its bits (two matrices of ELF-B are transposed); a save reads back the same.
- **Expected.** 7 tests passed, none skipped, one for each checkpoint.

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 DLMKIT_GOLDEN_PUBLISHED=<directory> \
    DLMKIT_PUBLISHED_WEIGHTS=<directory> DLMKIT_PUBLISHED_FILES=<directory> \
    uv run --locked --all-extras pytest -v --junitxml=outputs/registered/e.xml \
    "tests/models/ports/test_published_ddit.py::test_the_file_is_read_and_saved_as_it_is[mdlm-owt]" \
    tests/models/ports/test_published_score_ddit.py::test_the_file_is_read_and_saved_as_it_is \
    tests/models/ports/test_published_elf.py::test_the_checkpoint_is_converted_saved_and_read_back
```

`DLMKIT_GOLDEN_PUBLISHED` only switches the tests on here; these seven compare nothing with the outputs of DLMKit's earlier implementation that it holds.

### F. Nemotron-Labs-Diffusion 8B Instruct on the CPU

- **Entries.** The network's call, the sampler on the bound model in both forms, and `model.generate`.
- **Reference.** `nemotron-labs-diffusion-8b-instruct.cpu.json` and `.generation.cpu-2.json`, recorded from the publisher's code.
- **Criterion.** The loading; the four recorded network inputs and the chat ids; for each of the 16 runs of the second CPU set the ids and the number of calls, and the set's strict rule as [that comparison](published-ports.md#the-publisher-named-models-on-the-published-weights) applied it. `generate` is judged on the same 16 runs: the ids up to and including the first EOS, and `nfe` against the publisher's count corrected by the documented rule. The tool's verdict must be `pass`.
- **What it cannot give.** `validated`: the tool applies the registered rule to new runs and is not a rerun of the registered comparison.

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --locked python \
    tests/models/ports/published_gate_families.py \
    --checkpoint nemotron-labs-diffusion-8b-instruct --model <directory of its files> \
    --revision 16c67f0560b912e93e0cabb6e0c4f5c3086d95fc --workers 16 \
    --output outputs/published-gate/nemotron-labs-diffusion-8b-instruct.cpu.json
```

### G. DiffusionGemma on the CPU in bfloat16

The weights (about 52 GB in bfloat16) do not fit one GPU of 48 GiB, so this comparison is new and small.

- **Entries.** `DiffusionGemmaForBlockDiffusion.from_pretrained`, `predict` on the bound model, `sampler.sample(model, method=...)` and the class's `generate`.
- **Reference.** transformers' own class of that name, the publisher's implementation, run in the same process before DLMKit's class is loaded.
- **Inputs.** The logits cases `chat` and `p1025` (one inside the attention window of 1,024 positions, one beyond it) and the generation run `sky-0`, of one canvas, with their settings and seeds in `diffusion_gemma_validation.py`. 16 intra-op threads on both sides.
- **Criterion.** 45 items, all by equality: the loading (1); the sampler preset against the checkpoint's generation configuration (1); 20 outputs and forms for each case, bit for bit (40); the tokens and the decoder calls of the sampler, cached and uncached (2); and the tokens, their number and the decoder calls of `generate` (1). The verdict must be `pass`. Forms that are another computation than transformers' are recorded and not judged.

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --locked python \
    tests/models/ports/published_gate_diffusion_gemma_cpu.py \
    --output outputs/published-gate/diffusiongemma-26b-a4b-it.cpu.json
```

### H. `generate` on one GPU

No comparison of the present `generate` with a publisher has been made. These are registered here for the first time.

| Checkpoint | Reference | Items |
|---|---|---|
| `llada-8b-instruct`, `dream-v0-instruct-7b` | `<checkpoint>.generation.json` | 9 each: the logits of the recorded input `s16`, and 8 runs |
| `diffucoder-7b-cpgrpo` | the same | 10: the same input, and 9 runs |
| `flung-8b` | the generation runs in the record of D | 8 runs |
| `nemotron-labs-sigma-8b-instruct` | the same | 4 runs: G1 and G2, `chat` and `code` |
| `nemotron-labs-sigma-distill-8b-nfe4` | the same | 2 runs: G3, `chat` and `code` |
| `nemotron-labs-diffusion-8b-instruct` | in F, on the CPU | 16 runs |

- **Arguments.** Those the publisher's routine was given, under the names `generate` has for them. Every recorded option has such a name, so no run is left out. `eps`, which Dream and DiffuCoder require, is that of the checkpoint's row (`1e-3` and `1e-12`).
- **Criterion.** Every token equal. For the recorded runs also the number of mask tokens left; for FLUNG also the length and `nfe`, the publisher's number of calls; for Sigma also `nfe`, the publisher's number of calls and one write per block. The logits of `s16` must be the publisher's bit for bit, or nothing is generated and the comparison fails.
- **Sigma** is one command for two checkpoints; each is reported by its own runs. If one cannot be loaded, its runs are `not_run` and those of the other are kept.

```bash
for name in llada-8b-instruct dream-v0-instruct-7b diffucoder-7b-cpgrpo; do
    CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \
        tests/models/ports/compare_generate.py recorded \
        --checkpoint "$name" --weights <directory of its files> \
        --output "outputs/generate/$name.json"
done
CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \
    tests/models/ports/compare_generate.py flung \
    --reference <the FLUNG record> --output outputs/generate/flung-8b.json
CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \
    tests/models/ports/compare_generate.py sigma \
    --reference <the Sigma record> \
    --output outputs/generate/nemotron-labs-sigma-8b.json
```

## The order

The short comparisons on the CPU come first, because a defect in `src/` makes a new candidate and everything is repeated: C, E, B; then on the GPU A, H for the three recorded checkpoints, D and H for FLUNG, D and H for Sigma; then F and G. A failure does not stop the others, unless it is decided to make a new candidate.

After the runs, only documentation and the status and evidence fields of `tests/models/published_checkpoints.json` may change without a new candidate.

## What will not be run

| Not run | Why | What is written |
|---|---|---|
| The 17 checkpoints [without a run](published-ports.md#evidence-checkpoints-without-a-run) | no reference of the publishers' outputs is recorded | `not verified`, as now |
| `generate` of `llada-8b-base`, `llada-1.5`, `dream-v0-base-7b` and those 17 | not registered; the sampler comparisons of A cover the first three | "not compared with the publisher" |
| `evaluate` on published weights | no evaluation by a publisher is recorded that it could be compared with | not verified on published weights |
| Outputs of MDLM, SEDD, UDLM, Duo and ELF against their publishers | no such reference is registered for the present classes | `loading checked` at most |
| The outputs of DLMKit's earlier implementation on published weights | they are not a publisher's | nothing; they decide no status |
| Nemotron-Labs-Diffusion on a GPU (the confirmation set) | its status does not rest on it | the earlier result keeps its commit |
| DiffusionGemma on two GPUs (255 comparisons) | one GPU at a time | the earlier result stays evidence for the removed wrapper only |
| Training losses, other GPU models, other releases, larger batches | no reference | not verified |

## What changed in the tools

The items, the inputs and the judgement of A to F are those of the earlier comparisons, but for the item `checks/clean_code` of D. The calls were changed to the entries of 0.5.0:

- `test_published_generation.py`, `compare_flung_8b.py`, `compare_sigma_8b.py`, `published_gate.py` and `compare_diffusion_gemma.py` call `sampler.sample(model, method=...)`, and the first and the fourth `sampler.scheduler(model, method=...)`, where they gave the sampler a bound model through an internal entry. The FLUNG and Sigma tools record the calls of `predict` on the class of the bound model, since the sampler now binds the model itself, and refuse a call on another network.
- `published_gate_families.py` compares `generate` through the public entry. Its sampler runs still use the internal entry on a bound model, because the recorder of the generation set observes that object. For Nemotron-Labs-Diffusion on the CPU (F) it logs each verdict from the process that computed it.
- `compare_8b.py`, `compare_flung_8b.py` and `compare_sigma_8b.py` identify the publishers' record by the committed manifest (`registered_records.py`). They required a record made at the current commit, on which the publishers' outputs do not depend.
- `compare_generate.py` (H) and `published_gate_diffusion_gemma_cpu.py` (G) are new.

That the tools can fail is tested on tiny models, without published weights: `test_compare_generate.py` and `test_gate_diffusion_gemma_cpu.py` change a token, a length, a count, a logit or the loading and require the comparison to fail; `test_flung_8b_validation.py`, `test_sigma_8b_validation.py`, `test_8b_validation.py`, `test_gate.py` and `test_gate_families.py` do so for the older tools. `test_progress.py` kills a process and requires that what it judged is kept and listed by the next attempt, `test_gate_families.py` kills the comparison of F when only a worker knows a verdict and requires the same, `test_published_ddit.py` requires that substituted publisher logits are refused, and `test_8b_validation.py` and `test_compare_generate.py` that a record other than the manifest's is.

## The results

The candidate was commit `805d988dce4b9797adc0dafe58ec15848661212d`. Each comparison was run once, from its unmodified tree, and passed. There was no second attempt, no failure, no error, no skipped test and no item that was not run. What each checkpoint's status rests on is in [the evidence](published-ports.md#the-known-checkpoints-status-and-evidence).

| | Compared | Result |
|---|---|---|
| A | six checkpoints on one GPU: the logits; the samplers' tokens | 6 of 6 tests; 12 of 12 |
| B | the same six on the CPU: the logits and the token ids | 12 of 12 tests |
| C | four BD3-LM checkpoints on the CPU | 8 of 8 tests |
| D | FLUNG 8B | 189 of 189 registered items, 3 of 3 about the loading; 8 observations, not judged |
| D | the two Nemotron-Labs-Sigma checkpoints | 39 of 39 registered items, 6 of 6 about the loading; 1 observation, not judged |
| E | the loading of seven checkpoints on the CPU | 7 of 7 tests |
| F | Nemotron-Labs-Diffusion 8B Instruct on the CPU | 88 of 88 comparisons, 16 of them of `generate` |
| G | DiffusionGemma on the CPU | 45 of 45 items, 1 of them of `generate`; 4 recorded and not judged |
| H | `generate` of LLaDA-8B-Instruct, Dream-v0-Instruct-7B and DiffuCoder-7B-cpGRPO | 9 of 9 items, 9 of 9 and 10 of 10 |
| H | `generate` of FLUNG 8B | 8 of 8 items |
| H | `generate` of the two Nemotron-Labs-Sigma checkpoints | 6 of 6 items |

**What follows for the table.** No status changes: 13 checkpoints stay `validated`, 9 `loading checked` and 17 `not verified`.

**What was not judged.** In G, four outputs in the uncached form differ from transformers', as [the evidence](published-ports.md#evidence-diffusiongemma) describes. The report of F also repeats the verdict of an earlier record, the first CPU set of the generation routine: fail, with two of its 16 runs not passed. That set was not run here, and its fail stands.

**The environment** was the registered one: Python 3.11.17, torch 2.15.0 (built for CUDA 13.2), transformers 5.26.0, safetensors 0.8.0 and tokenizers 0.23.3; for A, D and H one NVIDIA RTX 6000 Ada Generation with cuDNN 9.26.0.

**The commands** were those above but for three things: the reports were written to other paths; the names of the logs, of the tests' reports and of the output directories of D have the number of the attempt; and a wrapper script set the variables with the input paths, those for offline use and those that keep a token from being read, and kept the output.

**The records** are kept outside this repository. [`registration-0.5.0.records-manifest.json`](registration-0.5.0.records-manifest.json) lists each with its SHA-256 and size, and holds the counts above. It hashes the stored copies: the reports in JSON are what the tools wrote, byte for byte, and in the other files placeholders stand for what names the machine and for times.
