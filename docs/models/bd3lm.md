# BD3-LMs

This page covers reading the published BD3-LM checkpoints: the repositories, the settings of the method stored in them, the tokenizer and the comparison with the publishers' network. It is for anyone who loads or fine-tunes these checkpoints.

Status: implemented (0.2.0): reading the four published OWT checkpoints. Compared with the publishers' network, they first missed the comparison's pre-registered criterion; after the port was corrected to compute the rotary frequencies with the publishers' float32 expression, the same comparison met it in every case ([the record](../validation/bd3lm.md)). It was met again by `BD3LM`, the class of this page, and the four have the status validated ([the evidence](../validation/published-ports.md#evidence-bd3-lm)). The results on published weights on this page are from the code of 0.4.0 or earlier and are not repeated yet for 0.5.0 ([what this means](../validation/published-ports.md#the-known-checkpoints-status-and-evidence)).

## The model

`BD3LM` and `BD3LMConfig` (`model_type` `"bd3lm"`), in `dlmkit.models`, read the published files with `from_pretrained` as they are, under the rules of [the DDiT classes](mdlm-and-sedd.md#the-shared-configuration-and-loading-rules), [the length bound](mdlm-and-sedd.md#the-length-bound) included. The method is `bd3lm_method(...)` and the sampler `bd3lm_sampler(block_size=...)`; [The guide](../guides/train-and-sample.md#13-bd3-lm) has a longer example than the one below.

Each of the four published BD3-LM checkpoints holds two values of its method. The network computes with neither, and the method and the sampler do not look for them: the caller reads them from the model and passes them to the presets.

- **No `generate`**: use a sampler.
- **The block length** is `model.config.block_size`.
- **The range of training times** is `model.time_range()`, the two stored float32 scalars `sampling_eps_min` and `sampling_eps_max`, each as the shortest decimal that rounds to it. It is `None` when `config.var_min` is `False`: the model then has no such scalars, and a file that holds them all the same is read with the two reported in `unexpected_keys`. The configuration's fields of the same names are not the range of a file that stores its own: they give the range of a new model.

```python
import torch

from dlmkit.methods import bd3lm_method, bd3lm_sampler
from dlmkit.models import BD3LM, BD3LMConfig

bd3lm = BD3LM(
    BD3LMConfig(
        vocab_size=64,
        hidden_dim=32,
        n_blocks=2,
        n_heads=4,
        cond_dim=16,
        model_length=16,
        block_size=8,
        sampling_eps_min=0.35,
        sampling_eps_max=0.85,
    )
)
time_range = bd3lm.time_range()  # before any cast
assert time_range == (0.35, 0.85)
method = bd3lm_method(
    mask_token_id=63, block_size=bd3lm.config.block_size, time_range=time_range
)
sampler = bd3lm_sampler(block_size=bd3lm.config.block_size)

# A known limit: a cast down and back rounds this range, unnoticed.
bd3lm.to(torch.bfloat16).to(torch.float32)
assert bd3lm.time_range() != time_range
```

Read the range before casting the model:

- `from_pretrained(..., dtype=torch.bfloat16)` keeps the two scalars in float32 with their stored values. `model.to(torch.bfloat16)` casts them with the weights, which can round them, so `time_range()` refuses with `ValueError` while they have any dtype but float32.
- A cast to a lower precision and back to float32 can round the scalars, and this is not detected: `time_range()` returns the values as they then are, and a save writes them.
- A file that lacks the scalars although its `var_min` is `True` still loads. `from_pretrained` reports them in `missing_keys` and initialises them from the configuration (0.001 and 0.999 by default; with one of them missing, the range mixes the stored bound and the configuration's), and `time_range()` returns that. For a checkpoint known to store the range, check that `missing_keys` is empty in the loading information (`from_pretrained(..., output_loading_info=True)`).
- Reading the range while Accelerate offloads the two scalars (to the disk or to CPU memory) is not verified.

The two scalars (present when `config.var_min` is `True`) belong to the model itself and not to a module, so a `device_map` over modules does not cover them. In tests on a small model, a written-out map over the CPU and the disk that leaves both out is refused by `from_pretrained` with `ValueError`; with both named, Accelerate warns that these names match no submodule, and the predictions are, bit for bit, those of the model read whole. With `var_min=False`, the map without the two names loads.

## The checkpoints

The publishers' repositories `kuleshov-group/bd3lm-owt-block_size4`, `_size8`, `_size16` and `_size1024-pretrain` hold a `config.json` with `model_type` `"bd3lm"` and `architectures` `["BD3LM"]`, the network code (not run by DLMKit) and one `model.safetensors` in float32 (about 170 million parameters). Their network is the DiT of MDLM without time conditioning, and `BD3LM` is that network under the published names; the method is `bd3lm_method` (["Block diffusion (BD3-LMs)"](../concepts/block-diffusion.md)).

| Name | Repository | Pinned revision | Block size | Stored time range |
|---|---|---|---|---|
| `bd3lm-owt-block-size4` | `kuleshov-group/bd3lm-owt-block_size4` | `6c644588fb54b81052e5bb9f059408a16d6d63ec` | 4 | `[0.45, 0.95]` |
| `bd3lm-owt-block-size8` | `kuleshov-group/bd3lm-owt-block_size8` | `a3a72f0c67993b60a53fd09e85374b777b409f98` | 8 | `[0.35, 0.85]` |
| `bd3lm-owt-block-size16` | `kuleshov-group/bd3lm-owt-block_size16` | `70129eacd09fe73158c81e46e9f4041d1c521ef6` | 16 | `[0.3, 0.8]` |
| `bd3lm-owt-block-size1024-pretrain` | `kuleshov-group/bd3lm-owt-block_size1024-pretrain` | `745abdce30b29e338dc50467422cf70a4e69cfd0` | 1024 (one block over the context) | `[0.001, 1]` |

How the files are read into `BD3LM` is in [The model](#the-model) and [the loading rules](mdlm-and-sedd.md#the-shared-configuration-and-loading-rules). What a file holds beside the network's weights:

- `backbone.rotary_emb.inv_freq`: the rotary frequencies, which the publishers' network computes as `1 / 10000^(2j / d)` in float32 and saves as a buffer. The publishers' stored values are within a relative `7e-8` of the formula in float64, and on the CPU they are equal bit for bit to the values DLMKit computes with the same float32 expression (measured for the four checkpoints). The other float32 expression, `10000^(-2j / d)`, differs from it by up to 1.5e-8, and in the comparison with the publishers' network that difference produced float32 logit differences above `1e-4` ([Validation](../validation/bd3lm.md)).
- `sampling_eps_min`, `sampling_eps_max`: the clipping range the publishers' training tuned (Sec. 5.3 of the paper), stored as float32 scalars. They are settings of the method, not weights: pass `model.time_range()` to `bd3lm_method`.

The pretrained model of one block has block size 1024, so its sampler takes canvases of 1024 positions.

The tokenizer. The checkpoints ship none: the publishers trained on OpenWebText tokenized with GPT-2's tokenizer (their data configuration names `gpt2`) and added the mask token as the next id, so the vocabulary has 50,258 ids and the mask is 50257. Read it with `GPT2TokenizerFast` from `openai-community/gpt2` (pin a revision; the one looked at is `607a30d783dfa663caf39e06633721c8d4cfcd7e`). The training text was packed without BOS tokens, and the publishers' training kept the first position of each row clean; in DLMKit that is a context position (`labels` of -100 at position 0). Their sampler fixed `<|endoftext|>` (50256) at position 0; pass it as a one-token prompt (["Sampling"](../concepts/block-diffusion.md#sampling)).

The comparison with the publishers' network was made with the `DiffusionLanguageModel` of the time, not with `BD3LM` ([what was compared with `BD3LM`](../validation/models-and-methods.md#the-published-weights)). Against the publishers' network (their training call against DLMKit's two-stream input, and their uncached sampling call against `BlockDiffusionSampler`'s call) in float32 on the CPU with one thread, DLMKit's logits are equal to the publishers' bit for bit in all twelve tested cases (four checkpoints, three calls each) with the publishers' expression of the rotary frequencies, which `BD3LM` computes too; before it was selected, the pre-registered criterion (the same argmax everywhere and a largest absolute difference of at most `1e-4` over the full logits tensors) was not met; the GPU, bfloat16 and generation against the publishers' sampler are not verified ([Validation](../validation/bd3lm.md#bd3-lms-a-missed-criterion-its-cause-and-a-re-run-that-met-it)).

The publishers' newer repositories `kuleshov-group/owt-bd3lm-s4`, `-s8`, `-s16` use another layout (a pickled `pytorch_model.bin` and other network code) and are not read.
