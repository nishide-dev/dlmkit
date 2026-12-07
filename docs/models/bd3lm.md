# BD3-LMs

This page covers reading the published BD3-LM checkpoints: the repositories, the settings of the method stored in them, the tokenizer and the comparison with the publishers' network. It is for anyone who loads or fine-tunes these checkpoints.

Status: implemented (0.2.0): reading the four published OWT checkpoints. Compared with the publishers' network, they first missed the comparison's pre-registered criterion; after the port was corrected to compute the rotary frequencies with the publishers' float32 expression, the same comparison met it in every case, and the four are marked output-validated (`docs/validation.md`).

The publishers' repositories `kuleshov-group/bd3lm-owt-block_size4`, `_size8`, `_size16` and `_size1024-pretrain` hold a `config.json` with `model_type` `"bd3lm"` and `architectures` `["BD3LM"]`, the network code (not run by DLMKit) and one `model.safetensors` in float32 (about 170 million parameters). Their network is the DiT of MDLM without time conditioning, so the format lives with DDiT (`dlmkit/models/ddit/published.py`) and reads it into `DDiTModel`; the method is `bd3lm_config` (["Block diffusion (BD3-LMs)"](../concepts/block-diffusion.md)).

| Name for `load_published` | Repository | Pinned revision | Block size | Stored time range |
|---|---|---|---|---|
| `bd3lm-owt-block-size4` | `kuleshov-group/bd3lm-owt-block_size4` | `6c644588fb54b81052e5bb9f059408a16d6d63ec` | 4 | `[0.45, 0.95]` |
| `bd3lm-owt-block-size8` | `kuleshov-group/bd3lm-owt-block_size8` | `a3a72f0c67993b60a53fd09e85374b777b409f98` | 8 | `[0.35, 0.85]` |
| `bd3lm-owt-block-size16` | `kuleshov-group/bd3lm-owt-block_size16` | `70129eacd09fe73158c81e46e9f4041d1c521ef6` | 16 | `[0.3, 0.8]` |
| `bd3lm-owt-block-size1024-pretrain` | `kuleshov-group/bd3lm-owt-block_size1024-pretrain` | `745abdce30b29e338dc50467422cf70a4e69cfd0` | 1024 (one block over the context) | `[0.001, 1]` |

The configuration. Every field of `config.json` is read, checked or ignored (`bd3lm_network_from_published`):

- `vocab_size`, `hidden_dim`, `n_blocks`, `n_heads`, `cond_dim`, `dropout` and `model_length` (the context, 1024, which becomes `max_position_embeddings`, the samplers' length bound) give the `DDiTConfig` with `time_conditioning=False`;
- `block_size` must divide `model_length`, and `cross_attn` (the two-stream training) must be True exactly when the block is smaller than the context;
- `adaln` (True), `causal` (False) and `time_conditioning` (False) are refused at other values;
- the rest is ignored as not part of the network (`attn_backend`, the kernel; `var_min`; the configuration's default `sampling_eps_min` and `sampling_eps_max`, which the stored tensors replace).

The tensors are renamed (`BD3LM_KEY_MAPPING`): `backbone.vocab_embed.embedding` becomes the DDiT's `embedding.weight`, `backbone.output_layer.linear.*` its `head.*`, and the other `backbone.*` keep their names under the DDiT's `backbone`.

What is ignored, and why each is safe (`ignored_keys`):

- `backbone.rotary_emb.inv_freq`: the rotary frequencies, which the publishers' network computes as `1 / 10000^(2j / d)` in float32 and saves as a buffer. The format builds the DDiT with `rotary_frequencies="reciprocal"`, so it computes its own with the same float32 expression. On every load (`check_checkpoint`) the stored values are compared with the formula in float64: a buffer that deviates from it by more than a relative `2^-20` is refused, and one within that tolerance is accepted and then not used. The publishers' stored float32 values are within it (about `7e-8` relative), and on the CPU they are equal bit for bit to the values the DDiT computes (measured for the four checkpoints). With the library's default expression, `10000^(-2j / d)`, the values differ by up to 1.5e-8, and in the comparison with the publishers' network that difference produced float32 logit differences above `1e-4` (`docs/validation.md`).
- `sampling_eps_min`, `sampling_eps_max`: the clipping range the publishers' training tuned (Sec. 5.3 of the paper) and stored as float32 scalars. They are settings of the method, read as such (below), not weights.

The method options read from the checkpoint (`checkpoint_tensors`, `method_options`): `block_size` from `config.json`, and, when the checkpoint stores its range, the time distribution `ClippedUniformTimeSampler(low, high)`, each stored float32 scalar read as the shortest decimal that rounds to it (`0.45`, not `0.449999988...`). A checkpoint without a stored range keeps the preset's time distribution, and one with a single bound is refused (by `check_checkpoint`, on every load). These options go to the format's preset (`bd3lm`, by name, by repository or as the default); a preset function of the caller's receives the network only. The default sampler is then `BlockDiffusionSampler(block_size)`. The pretrained model of one block has block size 1024, so its sampler takes canvases of 1024 positions.

The tokenizer. The checkpoints ship none: the publishers trained on OpenWebText tokenized with GPT-2's tokenizer (their data configuration names `gpt2`) and added the mask token as the next id, so the vocabulary has 50,258 ids and the mask is 50257. `tokenizer_class` is `GPT2TokenizerFast`; read it from `openai-community/gpt2` (pin a revision; the one looked at is `607a30d783dfa663caf39e06633721c8d4cfcd7e`). The training text was packed without BOS tokens, and the publishers' training kept the first position of each row clean; in DLMKit that is a context position (`labels` of -100 at position 0). Their sampler fixed `<|endoftext|>` (50256) at position 0; pass it as a one-token prompt (["Sampling"](../concepts/block-diffusion.md#sampling)).

The comparison with the publishers' network (`tests/models/ports/test_published_bd3lm.py`, references recorded with `generate_bd3lm_references.py` in the publishers' pinned environment, offline) covers their training call against DLMKit's two-stream input and their uncached sampling call against `BlockDiffusionSampler`'s call, in float32 on the CPU. The criterion was fixed beforehand: over the full logits tensors, the same argmax everywhere and a largest absolute difference of at most `1e-4`.

The format selects the publishers' expression of the rotary frequencies (`rotary_frequencies="reciprocal"`). With it, re-run with the same criterion, cases and publishers' references, in float32 on the CPU with one thread, DLMKit's logits were equal to the publishers' bit for bit in all twelve tested cases (four checkpoints, three calls each); the four checkpoints are marked output-validated (`docs/validation.md`).

Before that expression was selected, the criterion was not met: the argmax agreed everywhere, and the largest differences reached 7e-4. A float64 comparison added afterwards, with both networks modified locally to compute in float64, gave differences of at most 1.3e-12 on the twelve cases, and on those cases substituting the publishers' expression of the rotary frequencies in DLMKit's float32 run made its logits identical to the publishers' float32 logits bit for bit.

The publishers' newer repositories `kuleshov-group/owt-bd3lm-s4`, `-s8`, `-s16` use another layout (a pickled `pytorch_model.bin` and other network code) and are not read.

How such a format is added: the steps of ["Adding a port"](adding-a-port.md); a checkpoint that stores settings of the method next to the weights declares those tensors in `ignored_keys` (each with the reason it is safe to leave out), reads them in `checkpoint_tensors`, checks them in `check_checkpoint` (which runs on every load) where a check is possible, and turns them into preset arguments in `method_options`.
