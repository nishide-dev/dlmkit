# The networks of ELF-B and SEDD against recorded publishers' outputs

Status: registered, then run once per target and judged; the result is in [Result of the registered run](#result-of-the-registered-run), added after the run. Apart from this status line and that section, this file is the registration as committed at `fa851ee`, the commit of the run.

This file, `config.json`, `rule.py` and `run.py` are the registration. They are committed before any output of DLMKit's present classes was compared with the recorded outputs.

## What is compared

DLMKit's predecessor ran the networks of three publishers on the CPU in float32 on fixed inputs, with the published weights, and recorded their outputs. It compared them with its own networks, which are no longer in DLMKit. Here the same recorded outputs are compared with the classes that DLMKit has now. No publisher's code is run.

| Target | Class and method | The publisher's network | Cases | Compared in each case |
|---|---|---|---|---|
| `elf-b` | `ELF` (`convert_checkpoint("elf-b", ...)`), `elf_method()` | `lillian039/ELF`, branch `pytorch_elf`, at `b29d883` | 16: 12 denoising (`t` = 0.75, 0.5, 0.25; guidance scale 1 and 3; self-conditioning zero and random) and 4 decoding (`t` = 0) | the estimate of the clean states, `[2, 1024, 512]`; for decoding the logits, `[2, 1024, 32100]` |
| `sedd-small` | `SEDD` (`convert_checkpoint("sedd-small", ...)`), `sedd_method(mask_token_id=50257, time_range=None)` | `louaaron/Score-Entropy-Discrete-Diffusion` at `0605786` | 33: WikiText rows at six times from 0.001 to 1, an unmasked and a fully masked row, two synthetic rows, a batch of two, a row of 128 tokens, a repeated case | the embedding, the time condition, the 12 blocks and the input of the last projection at every position; the logits, and the log-scores scaled by the method, at 64 recorded positions |
| `sedd-noeos-owt` | `BD3LM` (`from_pretrained`), `sedd_method(mask_token_id=50257, time_range=model.time_range())` | the code published with `kuleshov-group/sedd-noeos-owt` at `96e0118` | 33, the same with OpenWebText rows | the same without the scaled log-scores, which were not recorded |

The scaled log-scores are compared at the masked positions among the 64, without the mask token's column; a case without such a position has none.

`config.json` names every case, and the SHA-256 of the recorded files, of the predecessor's protocols (which hold the inputs) and of the weights. A file with another SHA-256 is refused. All SHA-256 of the recorded files are the ones that the predecessor's documents state. The recorded files are kept by the maintainers and are not distributed.

A condition of the outputs recorded for `sedd-small`: the publisher's attention calls flash-attn, which the predecessor replaced by a float32 function of its own, written with the same reading of the attention as its network. So for this target the attention itself is not an independent reference. The rest of that network, its rotary embedding included, is the publisher's.

## The inputs

- **ELF.** The recorded state and self-conditioning arrays. The publisher's time runs from noise to data, so its `tau` is DLMKit's `t = 1 - tau`; every value is exact in float32.
- **SEDD.** The tokens, the masked positions and the time `t` of the protocol. The publishers' networks were given the total noise as a float32 value that the protocol records by its bits. DLMKit's method computes its own from `t`. A case in which its bits are not the recorded ones is another input, and makes the target `invalid`. (Checked before the registration, on the times alone: the bits are equal at all six times, for both targets.)

## The rule

For each case and boundary, with `r` the recorded values, `a` DLMKit's and `s = max(RMS(r), 2^-10)`, in float64:

- an element passes when `|a - r| <= 2^-10 s + 2^-10 |r|`, and fails when `|a - r| > 2^-4 s + 2^-4 |r|`;
- a boundary is `pass` when every element passes, `fail` when one fails, and `inconclusive` otherwise.

A target is `pass` when every boundary of every case is, `fail` when one is, and `inconclusive` otherwise. It is `invalid` when a case is missing, when an input was not the recorded one, or when the comparison does not tell an altered network apart: the query and key rows exchanged in every block (with ELF, also the two norms) must be `fail` on the logits of `seq0-t0.5` (SEDD) or on the estimate of `denoise-tau0.25-omega3-random-sc` (ELF). There is one verdict per target and none over the three.

A `pass` says that every compared element is within this tolerance on these inputs. It does not say that the outputs are equal, nor anything about channels that are small against `s`.

## What was known when the rule was chosen

The rule is the predecessor's rule for ELF-B and `sedd-small`, with its constants. Its results, with the predecessor's networks, were known:

| Target | The predecessor's rule | Its result |
|---|---|---|
| `elf-b` | the rule above | pass |
| `sedd-small` | the rule above, and the total noise within `2^-20` relative to it | inconclusive: every element of the network passed, and the total noise at `t = 1` differed by 1.9e-6 |
| `sedd-noeos-owt` | an older one: `max |a - r| / s` at most `2^-10`, or about 0.00146 for blocks 9 to 12 | inconclusive: blocks 9 to 12 were over the limit in three cases, at most 5.8e-3 |

Two things differ from the predecessor, both chosen with knowledge of these results:

1. **The total noise is not part of the verdict of `sedd-small`.** The verdict is about the network and the scaling of its output, given the same noise. The recorded noise is the output of the publisher's schedule in float32 and was not given to the network. The two noises are already known, and so is the outcome under the earlier limit: inconclusive at `t = 1`. It is computed again and reported beside the verdict, under the earlier limit.
2. **`sedd-noeos-owt` is judged by the same rule as the other two.** The older rule bounds every element by the RMS of the whole boundary. The elements over its limits were in a few channels of blocks 9 to 12 whose values are much larger than the rest, and the largest relative difference of an element there was small (for example 3.1e-4 in block 12 of `y1-t0.1`); the cause was not established. A float32 rounding error grows with the value, and the term `2^-10 |r|` allows for that. The predecessor adopted the present rule after this result, knowing it, and for later comparisons only: it did not judge this target again. This comparison does, with another network. The rule is weaker where values are large, and what was known makes a pass likely. So the outcome under the older rule and its limits is computed and reported beside the verdict.

Whatever these two reports say, they do not change the verdicts, and the verdicts do not replace them.

## The run

One run per target, on the CPU in float32, with the number of threads that the publisher's network had (4, 4 and 8), at one commit with an unmodified tree:

```bash
RUN="uv run --locked --all-extras python experiments/recorded_publisher_outputs/run.py"
for target in elf-b sedd-small sedd-noeos-owt; do
    CUDA_VISIBLE_DEVICES="" $RUN compare $target --references <recorded files> --weights <weights>
done
CUDA_VISIBLE_DEVICES="" $RUN judge
```

A run is made again only when it stopped with an error, or when a tool of the comparison is found to be wrong; then the reason is stated. Every attempt is kept and reported. The rule and the cases do not change after a result. A target that does not pass is reported as it is.

The script computes one element with `exp` first, on one thread: the first call of Intel MKL's vector functions in a process can be less accurate when several threads make it at once ([Appendix A of the mathematics of discrete diffusion](../../docs/discrete-diffusion.md#appendix-a-numerical-checks)).

## What this cannot show

- Anything beyond these inputs, float32, the CPU and the releases of the run: sampling, training, generated text, padding, bfloat16, a GPU.
- ELF's encoder (T5-small), which these inputs do not use. The predecessor also recorded one stochastic sampler step of ELF; it is not compared here.
- That the publishers' code gives these outputs today or elsewhere: it was run by the predecessor, in the environments of its records, and is not run again.

## Result of the registered run

One attempt per target, at commit `fa851eecd1c2fb376e4621d527092c9b46867334` from an unmodified tree, on the CPU in float32, with Python 3.11.17, torch 2.15.0 and transformers 5.26.0. The judgement is `results/judgement.json`.

| Target | Verdict | Compared | Largest `max |a - r| / s` | Beside the verdict |
|---|---|---|---|---|
| `elf-b` | **pass** | 16 arrays, 275,546,112 elements | 6.8e-5 | the most likely token is the recorded one at all 8,192 decoded positions |
| `sedd-small` | **pass** | 556 arrays, 523,576,745 elements | 1.9e-3 (block 10) | the total noise under the earlier limit: inconclusive, 1.9e-6 at `t = 1` against 9.5e-7, as before |
| `sedd-noeos-owt` | **pass** | 528 arrays, 474,073,600 elements | 0 | the older rule and its limits: pass |

The altered network was told apart for each target, and DLMKit's total noise had the recorded bits in every SEDD case.

**After the result, and not registered**, two things were looked at, with a script kept with the records. They change no verdict.

- For `sedd-noeos-owt` every element has the bits of the recorded one. For `sedd-small` 79,410,032 of the 523,576,745 have; where the rest of the difference comes from was not examined.
- The predecessor's network computed the rotary frequencies as `10000^(-2j / d)`, and `BD3LM` computes them as `1 / 10000^(2j / d)`, as the publisher does. With the first expression put into `BD3LM`, the difference from the recorded outputs of `sedd-noeos-owt` is again at most 5.8e-3 in blocks 9 to 12, the size that made the predecessor's result inconclusive. So on these inputs that expression accounts for that difference.

**What `compare` prints was changed after the run.** At `fa851ee` it printed the verdict alone; now it prints what is reported beside the verdict as well, as `judge` writes it. The computation, the records and the judgement are unchanged.

The records of the run are kept by the maintainers; `results/records-manifest.json` lists them.
