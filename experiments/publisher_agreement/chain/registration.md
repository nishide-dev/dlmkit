# Registration: the samplers of UDLM and Duo against the publishers' recorded loops

This page and `registration.json` fix what is compared and by which rule. They are committed, with the script `dlmkit_chain.py`, before that script is run on the recorded files.

## What was known before

The same recorded files were compared once with DLMKit's earlier model (`../results/chain/`), and those values were known when the bounds below were chosen: at most 5.0e-7 in a step's probability and 1.3e-5 in the time input, and p-values of 0.13 and 0.63. The samplers' computation has changed little since. A pass is therefore expected; what is new is that the methods, the samplers and the entry of the current version are the ones that run. The current version had not been run on the recorded files when this was written.

## The publishers' side

Recorded by `pub_duo.py` and `pub_udlm.py` in the publishers' environment on the CPU (torch 2.3.1; the README lists the rest). It is not run again.

- Duo: `s-sahoo/duo` at `9604c0bbf4be87d2700f5165df973f4f987e7aca`, `generate_samples` in float64 with `noise_removal` `ancestral` and `greedy`.
- UDLM: `kuleshov-group/discrete-diffusion-guidance` at `edb0f8c28b7caeb4ea7a06a2fee8d74ab6da1661`, `_diffusion_sample` in float32.
- Network: the function `stub_logits` of `stub_net.py`, which has no trained weights. It is neither publisher's network.
- Random numbers: the publishers' own draws from torch's global generator, seeded once with 0 for the traces (Duo's two traces follow each other on it) and once with 1 for the distributions. Nothing was injected; the draws were recorded.
- Files: four `.pt` files, kept outside the repository and identified by the SHA-256 in `registration.json`. The hashes were taken for this registration, not when the files were written. What ties the files to the recorded runs: the scripts of the tag `v0.4.0`, run on them, give the four committed files of `../results/chain/` byte for byte.

## DLMKit's side

`udlm_method` with `udlm_sampler`, `duo_method` with `duo_sampler` (against `ancestral`) and with `duo_distilled_sampler` (against `greedy`), each through `sampler.sample(model, method=...)` on the same stand-in network. Only the number of steps differs from the presets: 8 for the traces and 4 for the distributions, those of the records. On the CPU, with one thread.

## Traces

A vocabulary of 11, 4 rows of 6 tokens. The prior and each draw are replaced by the publisher's recorded states, so each step is compared on the state the publisher had. Three cases: `duo_ancestral`, `duo_greedy`, `udlm`. A case passes when all of these hold:

| Verdict | Rule |
|---|---|
| `network_calls` | the calls of the network and the reported `nfe` equal the publisher's number of calls |
| `draws` | as many draws as the publisher made |
| `time_input` | the largest absolute difference of the network's time input (the total noise) is at most 2^-14 (6.1e-5) |
| `step_probability` | the largest absolute difference of a probability a draw is made from is at most 1e-6, after the publisher's weights are normalized |
| `final_tokens` (`duo_greedy` only) | the tokens of the last step, which draws nothing, equal the publisher's |

The bound of the time input is the size of float32 rounding where it matters most: at `t = 1`, `alpha` is 1e-3 and is computed as one minus a number near one, so a rounding of 2^-24 changes `-log(alpha)` by about 6e-5. The bound of the probabilities is about eight times the spacing of float32 numbers at 1, a choice. Relative differences are recorded and not judged: at the smallest time, `1 - alpha` is about 1e-5 and holds few correct digits in float32.

## Distributions

A vocabulary of 5, 3 positions, 4 steps, 200,000 samples on each side; nothing is replaced. The counts of the 125 sequences are compared by a two-sample chi-square test. Two cases, `duo_ancestral` and `udlm`; each passes when p >= 0.01. DLMKit's seed is 2, which has not been used for this comparison (the earlier one used 1). Two samplers with the same distribution fail a case with probability about 1%. A pass means that this test does not separate the two; it does not bound a difference it cannot see.

## Outcome

One run, from an unmodified tree of the commit that holds this registration. Every attempt is reported. A failed case is reported as failed, and is not repeated with another seed or bound. An error is reported as an error, not as a pass.

## What this cannot show

Anything about the published weights or the publishers' networks, other numbers of steps, lengths or vocabularies, a GPU, bfloat16, or sample quality.

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --locked python \
    experiments/publisher_agreement/chain/dlmkit_chain.py \
    --traces <directory of the recorded files> \
    --output outputs/publisher_agreement/chain/report.json
```
