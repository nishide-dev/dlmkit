# ELF

This page covers ELF (`embedded-language-flows/ELF-B-owt-torch`): the class, the conversion of the published checkpoint, the frozen T5 encoder, the method and the sampler. The mathematics is in [The mathematics of continuous diffusion](../continuous-diffusion.md).

Status: implemented. `ELFConfig` and `ELF` as described here, and the method outside the model, since 0.4.0; 0.3.0 converted the same checkpoint into a `DiffusionLanguageModel`, a class that 0.4.0 removed. For 0.5.0 the conversion, saving and reading back of ELF-B were checked again ([the evidence](../validation/published-ports.md#evidence-elf-b-and-sedd)). After 0.5.0 the network was compared with outputs recorded from the publisher's network, in float32 on the CPU, and `elf-b` has the status validated on that basis (same evidence); the other results on published weights on this page are from the code of 0.4.0 or earlier and were not repeated.

## The model

`ELFConfig` (`model_type` `"elf"`, DLMKit's name) and `ELF`, both in `dlmkit.models`, hold ELF's network, its frozen T5 encoder and its unembedding in one model. `elf_method()` and `elf_sampler()` return [its components and its sampler](../concepts/methods.md#the-presets).

- **The names.** 165 of the 167 tensors keep the publisher's names. `proj_kernel` and `unembed_kernel`, stored as `(in, out)`, become `decode_proj.weight` and `unembedding.weight`, transposed: the weights of two linear layers, which can take LoRA adapters. Their biases stay `proj_bias` and `unembed_bias`, parameters of the model itself, so the two layers have no bias of their own and are called with it.
- **The representation.** The model has `encode(input_ids, attention_mask)`, `unembed_logits` and `unembed`, and `token_representation` declares them, in a view of the model made at each access. That is what `ELFObjective` requires, so the model fits a method with it. `forward` runs the network only, not the encoder. The view has the `vocab_size` of the unembedding; the model itself has none (`config.vocab_size` states it).
- **The method.** `elf_method()` takes no value of the model: the objective encodes the tokens and reads the unembedding through the model's declaration. Its values are those of the published training. `config.yml` states most of them, and the model does not record them, so nothing compares them. The loss refuses a model without a representation that encodes with a mask and unembeds, one whose network reads another state than `ELFState`, and one that does not declare `self_condition`. Each row is decoded with probability 0.2 and otherwise denoised, and a denoised row is self-conditioned with probability 0.5: two passes without gradient on those rows come before the training pass. The padding mask reaches the encoder and the losses, not the network (`ELFObjective`'s own default is to pass it there too).
- **The sampler.** `elf_sampler()` takes 32 steps and one decoding call. The guidance scale is an input of every call of the network, which learned the guidance in training: there is no second call without it. The sampler takes no prompt.
- **No gradient checkpointing** ([Known limitations](../concepts/methods.md#known-limitations)), and **no `generate`**: use a sampler.
- **Reading in `float16`.** `from_pretrained(..., dtype=torch.float16)` gives the network's weights in `float16`.

The example is small and has random weights, a random encoder included:

```python
import torch

from dlmkit.methods import elf_method, elf_sampler
from dlmkit.models import ELF, ELFConfig
from dlmkit.samplers import ELFSampler

config = ELFConfig(  # small, with random weights: no file is read
    vocab_size=32,
    hidden_size=32,
    num_layers=2,
    num_heads=2,
    max_position_embeddings=16,
    bottleneck_dim=8,
    encoder={
        "vocab_size": 32,
        "d_model": 16,
        "d_kv": 4,
        "d_ff": 32,
        "num_layers": 1,
        "num_heads": 4,
    },
    allow_random_encoder=True,
)
torch.manual_seed(0)
model = ELF(config)
method = elf_method()

batch = {"input_ids": torch.randint(0, 32, (4, 8))}
output = method.loss(model, batch, generator=torch.Generator().manual_seed(0))
output.loss.backward()
print(output.metrics)  # each branch's own loss: velocity_mse and decode_ce
assert all(p.grad is None for p in model.encoder.parameters())  # frozen

assert elf_sampler().num_steps == 32
short = ELFSampler(4, gamma=1.5, guidance_scale=3.0)  # the preset's, at 4 steps
sample = short.sample(
    model,
    method=method,
    batch_size=2,
    seq_len=8,
    generator=torch.Generator().manual_seed(1),
)
assert sample.tokens.shape == (2, 8) and sample.nfe == 5
```

## The conversion

`embedded-language-flows/ELF-B-owt-torch` holds a training checkpoint and a dump of the training settings, so transformers cannot read it. `convert_checkpoint("elf-b", directory)` (in `dlmkit.models`) reads its two files once, and `save_pretrained` then writes a model that `from_pretrained` reads. Of `checkpoint_95085`, read with `weights_only=True`, it takes the moving average `ema_params1`; the whole file is loaded, and the other entries are not looked at.

These settings are read from `config.yml`: `model`, `encoder_model_name`, `max_length`, `bottleneck_dim`, `latent_mean` and `latent_std`. The file does not state the width, the layers, the heads and the unembedding's tokens, so `model` must be `ELF-B` and `encoder_model_name` `t5-small`, whose values DLMKit holds. Refused at another value than the published one: `num_time_tokens`, `num_self_cond_cfg_tokens`, `num_model_mode_tokens`, `denoiser_p_mean`, `denoiser_p_std`, `denoiser_noise_scale`, `t_eps`, `time_schedule`, `decoder_prob`, `decoder_noise_scale`, `decoder_p_mean`, `decoder_p_std` and `self_cond_prob`; all but the first three describe the method, and the model does not record them. Every one of these fields must be present. The settings of the run's data, optimization, logging and evaluation (23 fields in the published file) are ignored without a look at their values, and an unknown field is refused.

## The frozen encoder

The model holds the encoder as its child `encoder`. With `encoder_source` in the configuration (after a conversion, `google-t5/t5-small` at a pinned revision), a save has none of its weights, and `ELF.from_pretrained`, also through `AutoModel`, reads them from the source. The conversion reads them too, from a local copy when given one (`encoder=`). Without a source the encoder's weights are saved with the model. The encoder's parameters do not require gradients, and it stays in evaluation mode after `train()`. A model built from its configuration has a random encoder and refuses to encode with `RuntimeError` until `load_referenced_weights()` or `load_state_dict` has read the weights; `allow_random_encoder=True` lifts the refusal, for tests.

With `device_map`, keep an encoder that has a source on the device the model runs on, not on `"disk"`, nor on `"cpu"` when other modules are on a GPU: `from_pretrained` otherwise raises `IncompatibleComponentsError` ([Known limitations](../concepts/methods.md#known-limitations)).

A random encoder is not initialised the same way when built and when read from a checkpoint that lacks it. In the tests, with a tiny T5 configuration, reading an `ELF` model from an empty state dict left no NaN in any floating-point value of its state dict when uninitialised memory was filled with NaN, but the tested query projection of the encoder's attention followed T5's rule, `N(0, (d_model * d_kv)^-1)`, only when built; read from the empty state dict, its standard deviation was the generic spread of linear layers, the T5 configuration's `initializer_factor` (1.0), rather than T5's construction-time spread (`test_an_empty_checkpoint_gives_the_elf_encoder_another_spread`). As of transformers 5.26, T5's rules for its attention and feed-forward weights are written on parent modules without parameters of their own: the nested T5 model runs them when it initialises itself at construction, but at loading transformers initialises the whole model with the outer model's handling of code defined outside its package, which skips such modules ([Initialisation](../concepts/model.md#initialisation)). The weight comparison in `tests/models/test_initialisation.py` therefore leaves out the weights of the encoder's attention and feed-forward layers, which those parent rules write at construction; the other encoder values are compared and equal. The spread of the other excluded weights was not checked.
