# Registration: the networks `UDLM` and `DUO` against the publishers' networks

This page, `registration.json`, the scripts `registered_inputs.py`, `pub_networks.py` and `dlmkit_networks.py`, and the rule in [`../../recorded_publisher_outputs/rule.py`](../../recorded_publisher_outputs/rule.py) fix what is compared and how. They are committed before the publishers' networks are run. The SHA-256 of the publishers' outputs is then added to `registration.json`, in a commit of its own, before DLMKit's networks are compared with them.

## What is compared

| Target | DLMKit's class and method | The publisher's network | Cases |
|---|---|---|---|
| `udlm-lm1b` | `UDLM`, `udlm_method(vocab_size=30522)` | `kuleshov-group/discrete-diffusion-guidance` at `edb0f8c28b7caeb4ea7a06a2fee8d74ab6da1661` | 4 |
| `duo` | `DUO`, `duo_method(vocab_size=50258)` | `s-sahoo/duo` at `9604c0bbf4be87d2700f5165df973f4f987e7aca` | 5 |
| `duo-distilled` | the same | the same | 5 |

The class reads the published files with `from_pretrained`, nothing missing, unexpected or mismatched, and is called through the method (`method.bind(model).predict(state)`). Two quantities are compared in each case, at every position and for every token: the logits, and their log-softmax, which is what both publishers take as the prediction `log x_theta`. The log-softmax of the publisher's side is computed here from the publisher's logits.

**The cases.** Two rows each, with a time per row:

- 128 tokens of text at the times (0.001, 1), (0.25, 0.75) and (0.5, 0.9), and 128 uniform random ids at (0.25, 0.75);
- for the two Duo targets also 1,024 tokens of text, the full context, at (0.25, 0.75). For UDLM 128 is the full context.

The text is this repository's `LICENSE`, its white space reduced to single spaces, read by the checkpoint's tokenizer. Each token is replaced by a uniform random id with probability `1 - alpha(t)`. The network's time input, the total noise, is the one that DLMKit's method gives, and the publisher's network is given the same float32 value. So the publishers' schedules are not part of this comparison (the [comparison of the sampling chains](../chain/registration.md) covers the time inputs of their loops).

## The publishers' side

`models/dit.py` of each clone, unedited, with the published weights, all of whose tensors must fit. On the CPU, in float32, with one thread, in an environment of its own: Python 3.11, torch 2.3.1, einops 0.7.0, omegaconf 2.3.0, safetensors 0.4.5, huggingface-hub 0.24.7 and numpy 1.26.4, from the package index. `pub_networks.py` refuses another commit, a changed clone and files with other hashes.

flash-attn needs a GPU, so the stand-in `../shim/` takes its place, and what it replaces is not the publisher's computation:

- for Duo, the rotary function is flash-attn's own pure-PyTorch one (its file at v2.7.4.post1, unedited), which is the one the publisher's code calls; the attention is the publisher's call of PyTorch's scaled dot-product attention;
- for UDLM, the Triton rotary kernel is replaced by that same function, and flash-attn's variable-length attention by PyTorch's scaled dot-product attention. For this target the attention is therefore not an independent reference.

## The rule

The rule and constants of [the comparison with recorded publishers' outputs](../../recorded_publisher_outputs/README.md#the-rule). For each case and quantity, with `r` the publisher's values, `a` DLMKit's and `s = max(RMS(r), 2^-10)`, in float64:

- an element passes when `|a - r| <= 2^-10 s + 2^-10 |r|`, and fails when `|a - r| > 2^-4 s + 2^-4 |r|`;
- a target is `pass` when every element of every case and quantity passes, `fail` when one fails, and `inconclusive` otherwise.

A target is `invalid` when a case is missing, when the network received another time input than the one in the file, or when the comparison does not tell two altered computations apart in the case `text-0.25-0.75`: with the query and key rows exchanged in every block the logits must be `fail`, and with the times of the two rows exchanged they must not be `pass`. A value that is not finite is an error, not a pass. There is one verdict per target and none over the three.

Reported and not judged: the largest absolute differences, and the number of positions where the most likely token differs.

## What was known when the rule was chosen

An earlier comparison of `duo` and `udlm-lm1b`, with DLMKit's earlier model and other inputs, gave largest logit differences of 1.2e-4 (logits up to 35) and 1.5e-5 (up to 29); its publishers' outputs were not kept, which is why the publishers' networks are run again. The present classes were compared with that earlier model and gave the same values. The rule is much wider than those differences, so a pass is expected for these two. It was taken over unchanged from a comparison of other models and not chosen for this one. `duo-distilled` had not been compared with the publisher's network; it has the layout of `duo`.

## The run

One run over the three targets, on the CPU in float32 with one thread, from an unmodified tree of the commit that holds the hashes of the outputs. Every attempt is reported; the rule, the cases and the inputs do not change after a result. A run is made again only when it stopped with an error or a tool is found to be wrong, and the reason is then stated.

```bash
# each target: DLMKit's environment, then the publishers'
python registered_inputs.py <target> <tokenizer.json> <records>/<target>.inputs.safetensors
PYTHONPATH=../shim FLASH_ATTN_ROTARY=<flash-attn's flash_attn/layers/rotary.py> \
    <publishers' python> pub_networks.py <target> <clone> <model.safetensors> \
    <records>/<target>.inputs.safetensors <records>/<target>.outputs.safetensors
# from the repository root
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --locked --all-extras python \
    experiments/publisher_agreement/network/dlmkit_networks.py \
    --records <records> --weights <weights> \
    --output outputs/publisher_agreement/network/report.json
```

## What this cannot show

Anything beyond these inputs, float32, the CPU and the releases of the run: a GPU, bfloat16, flash-attn's GPU kernels, padding, other lengths, the losses, sampling with the published weights, the quality of samples, any published number. Nor does it show that the published weights are the ones behind the papers.
