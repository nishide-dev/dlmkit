# MDLM and SEDD

This page covers the published MDLM and SEDD models: their classes, how the files are read, their methods and samplers, and the rules that they share with BD3-LM, UDLM and Duo, whose networks are the same DDiT.

Status: implemented. The classes `MDLM`, `SEDD` and `BD3LM`, and the methods outside the model, since 0.4.0; 0.3.0 converted the same checkpoints into a `DiffusionLanguageModel`, a class that 0.4.0 removed. For 0.5.0 the loading of `mdlm-owt`, `sedd-small` and `sedd-noeos-owt` was checked again (the evidence: [MDLM](../validation/published-ports.md#evidence-mdlm-udlm-and-duo), [SEDD](../validation/published-ports.md#evidence-elf-b-and-sedd)). After 0.5.0 the networks of `sedd-small` and `sedd-noeos-owt` were compared with outputs recorded from their publishers' networks, in float32 on the CPU, and the two have the status validated on that basis; the value of the noise schedule is outside the verdict on `sedd-small`, and at `t = 1` it is still inconclusive under the earlier limit (1.9e-6 against 9.5e-7). `mdlm-owt` is loading checked; the other results on published weights on this page are from the code of 0.4.0 or earlier and were not repeated.

- **MDLM** (Sahoo et al., 2024): `MDLM` reads `kuleshov-group/mdlm-owt` with `from_pretrained`. Its method is `mdlm_method(mask_token_id=50257)`, its sampler `mdlm_sampler()`. [The guide](../guides/train-and-sample.md#12-mdlm) has an example.
- **SEDD** (Lou et al., 2024): `SEDD` reads `louaaron/sedd-small` after a conversion made once, and `BD3LM` reads `kuleshov-group/sedd-noeos-owt` with `from_pretrained` ([SEDD](#sedd)).

The repositories, pinned revisions and presets are in [Known checkpoints](loading.md#known-checkpoints), and what was compared on the files in [The published weights](../validation/models-and-methods.md#the-published-weights).

## The shared configuration and loading rules

Five classes of `dlmkit.models` hold the DDiT network with the publishers' configuration fields and parameter names. The computation is that of DLMKit's own `DDiTModel`, in one shared copy.

| Model and configuration | `model_type` | Reads |
|---|---|---|
| `MDLM`, `MDLMConfig` | `"mdlm"` | the layout of `mdlm-owt`, as it is |
| `BD3LM`, `BD3LMConfig` | `"bd3lm"` | the layouts of the four BD3-LM checkpoints and of `sedd-noeos-owt`, as they are |
| `SEDD`, `SEDDConfig` | `"sedd"` (DLMKit's name) | `sedd-small`, through a conversion made once ([SEDD](#sedd)) |
| `UDLM`, `UDLMConfig` | `"udlm"` | the layout of `udlm-lm1b`, as it is |
| `DUO`, `DUOConfig` | `"DUO"` (in capitals, as published) | the layouts of `duo` and `duo-distilled`, as they are |

"As it is" means with `from_pretrained`, without a conversion; `save_pretrained` writes the same names and values back.

- **The configuration.** The fields that give the network are `vocab_size`, `hidden_dim`, `n_blocks`, `n_heads`, `cond_dim`, `dropout` and `model_length`; transformers' standard names (`hidden_size`, `num_hidden_layers`, `num_attention_heads`, `max_position_embeddings`) read and write the same fields. Built in code, the defaults are the values of the published files, for BD3-LM those of the block-size-4 file. Tied embeddings, unknown fields and values that the class does not implement are refused with `ValueError`, also when the configuration is changed before a network is built from it. Those values are: for `MDLMConfig`, `time_conditioning` other than `False`; for `BD3LMConfig`, `time_conditioning=True` with more than one block ([SEDD](#sedd)), other values of `adaln` and `causal` than the published ones, and a `cross_attn` that does not match the block length; for `UDLMConfig` and `DUOConfig`, those of [UDLM and Duo](udlm-and-duo.md#the-model). `use_cache`, which transformers' `Trainer` writes, is kept and not read.
- **The rotary frequencies.** The files store them (`rotary_emb.inv_freq`), and the network computes its own from the formula. The stored values are read into a float32 buffer and saved again, and nothing computes with them. What `from_pretrained` does with values that deviate from the formula depends on the class. The networks that read the time (`SEDD`, `UDLM`, `DUO`, and `BD3LM` with `time_conditioning=True`) refuse a relative deviation above `2^-20` with `ValueError`; they also accept the formula rounded to bfloat16 or float16, which a model cast with `model.to(dtype)` saves. The others (`MDLM`, and `BD3LM` otherwise) load such a file without a message and predict as with values that do not deviate.
- **No gradient checkpointing** ([Known limitations](../concepts/methods.md#known-limitations)), and **no `generate`**: use a sampler.

## The length bound

The five configurations show `model_length`, the length the network was trained on (1024 by default, 128 for UDLM), as `max_position_embeddings`, which is where DLMKit looks for a length limit:

- A sampler refuses a longer canvas with `ValueError` before the network runs.
- The lm-evaluation-harness adapter takes it as its length limit. For generation it cuts a context that does not fit from the left and counts the cut, and refuses a request whose generated part alone is longer. For likelihood requests, with `MDLM` and `mdlm_method`, it cuts the context in the same way, and refuses a request whose scored part alone is longer and a longer text in `loglikelihood_rolling`. With `BD3LM` and `bd3lm_method` no likelihood request is scored: the adapter's bound has no block size, so `HarnessLM(..., likelihood_time_samples=...)` raises `IncompatibleComponentsError` when it is built, and without that argument it refuses every likelihood request. With `SEDD`, `UDLM` and `DUO` none is scored either: that bound needs an absorbing process and log-probabilities, which their methods do not have together, and building the adapter with `likelihood_time_samples` raises the same error.

It is the length of the training, not a limit of the architecture. `predict` takes longer inputs. The publisher's code does not check the length either: this rests on reading `modeling_mdlm.py` of `kuleshov-group/mdlm-owt` at revision `d0958fa851335ece6c15260ce0025f030673c0fb`, which never uses `model_length` and builds its rotary table for the length of the input; that code was not run for this.

## SEDD

- **`louaaron/sedd-small`** has no `config.json` that transformers reads, and its weights are a pickle. `convert_checkpoint("sedd-small", directory)` (in `dlmkit.models`) reads the two files once into `SEDD` (`model_type` `"sedd"`, DLMKit's name), and `save_pretrained` then writes a model that `from_pretrained` reads. The parameter names stay the published ones. The pickle is read with `weights_only=True`. The sizes come from the publisher's settings: `tokens`, and `hidden_size`, `n_blocks`, `n_heads`, `cond_dim`, `dropout` and `length` of the section `model`. The sections `model`, `graph` and `noise` are checked field by field: an unknown field is refused, and so is another value than the published one of `model.type`, `model.scale_by_sigma`, `graph.type` and `noise.type`; `model.name`, `graph.file`, `graph.report_all`, `noise.sigma_min` and `noise.sigma_max` are ignored. The sections `training`, `data`, `sampling`, `eval` and `optim`, and the fields `ngpus` and `work_dir`, are ignored whole, so an unknown setting inside them is not noticed. Any other top-level field is refused. In the publisher's source, which was read and not run, the network's code reads only `tokens`, `graph.type` and the section `model`.
- **`kuleshov-group/sedd-noeos-owt`** has BD3-LM's layout and `model_type`, with `time_conditioning` true. `BD3LM.from_pretrained` reads that layout as it is. `BD3LMConfig` accepts `time_conditioning=True` only with one block (`block_size` equal to `model_length`, `cross_attn` false).
- **The output** is the raw logits in both. The publisher's `sedd-small` network also scales its output by the noise; here that belongs to the method (`LogScoreParameterization(scale_by_noise=True)` in `sedd_method`).
- **No `generate`**: use a sampler.
- **The method.** For the two published models it is `sedd_method(mask_token_id=50257, time_range=...)`. A file in the layout of `sedd-noeos-owt` stores a range of times in the two scalars `sampling_eps_min` and `sampling_eps_max`, as BD3-LM's do: read it with `model.time_range()` ([when](bd3lm.md#the-model)) and pass it. For `SEDD`, which has no such tensors, pass `None`. Only the training loss reads the range; the prediction, the sampler and the likelihood bound do not. The weights of the published file store `(0.001, 1.0)`, which gives the times of `None`, uniform on `[0.001, 1]`; another range, such as the 0.001 and 0.999 of its `config.json`, gives another loss. `bd3lm_method` is refused for this network with `IncompatibleComponentsError`, since it reads one time per row.
- **Uniform diffusion.** `sedd_uniform_method` takes a `SEDD` network built from a `SEDDConfig`, whose `vocab_size` then counts no mask token. The conversion accepts only the published absorbing graph.
- **The rotary frequencies** are computed as `1 / 10000^(2j / d)` in float32, the expression in the source of both publishers' networks. That source was read, not run: the values were not compared with its output directly. (The networks' outputs [were](../validation/published-ports.md#the-elf-b-and-sedd-networks-against-the-publishers-recorded-outputs).) They are, bit for bit, the 32 frequencies that each of the two published files stores. DLMKit's own `DDiTModel` uses `10000^(-2j / d)` by default: the same numbers rounded differently, so its logits can differ in the last bits. The conversion refuses stored frequencies that deviate from the formula by more than a relative `2^-20`; for `from_pretrained` see [above](#the-shared-configuration-and-loading-rules).

```python
import torch

from dlmkit.methods import sedd_method, sedd_sampler
from dlmkit.models import SEDD, SEDDConfig
from dlmkit.samplers import AnalyticScoreSampler
from dlmkit.schedules import LinearTimeGrid

torch.manual_seed(0)
sedd = SEDD(
    SEDDConfig(
        vocab_size=64,
        hidden_dim=32,
        n_blocks=2,
        n_heads=4,
        cond_dim=16,
        model_length=16,
    )
)
method = sedd_method(mask_token_id=63, time_range=None)
batch = {"input_ids": torch.randint(0, 63, (2, 16))}
loss = method.loss(sedd, batch, generator=torch.Generator().manual_seed(0)).loss
assert loss.ndim == 0 and torch.isfinite(loss)

assert sedd_sampler().time_grid.num_steps == 1024
sampler = AnalyticScoreSampler(LinearTimeGrid(8, t_end=1e-5), final_step="denoise")
output = sampler.sample(
    sedd,
    method=method,
    batch_size=2,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert output.nfe == 9 and not (output.tokens == 63).any()
```
