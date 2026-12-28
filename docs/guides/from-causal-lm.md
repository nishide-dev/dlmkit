# Start from an autoregressive checkpoint

Dream was initialised from Qwen2.5, and Nemotron-Labs-Diffusion from
Ministral 3. DLMKit's classes for Dream, Nemotron-Labs-Diffusion and LLaDA
compute the network of transformers' Qwen2, Ministral 3 and Llama models
with other attention masks, so the weights of such an autoregressive causal
language model can be read into them with at most a renaming of the tensors.
This guide reads a causal language model into a DLMKit model with the public
API, for each of the three classes:

| DLMKit's class | Causal language model | Tensor names |
|---|---|---|
| `DreamModel` | `Qwen2ForCausalLM` | The same |
| `NemotronLabsDiffusionModel` | `Ministral3ForCausalLM` | Two prefixes differ |
| `LLaDAModelLM` | `LlamaForCausalLM` | LLaDA's own (OLMo's); mapped one by one |

The guide follows the same steps each time: map the configuration, read the
weights (with `key_mapping` where the names differ), check that nothing is missing or unexpected, and
check that the network called under a causal structure gives the causal
model's logits. The examples build tiny causal models with random weights
and save them to a temporary directory, so every block runs on the CPU and
nothing is downloaded. The test suite runs the blocks in order. With a real
checkpoint, pass its directory or Hub name instead. Real checkpoints and
tokenizers were not tried.

A model of another family (GPT-2, Gemma, Qwen3, ...) has no class here, so its
weights cannot be read this way. Write one first
([Adding a port](../models/adding-a-port.md)).

## Dream from a Qwen2 causal language model

`DreamConfig` subclasses `Qwen2Config`, so the causal model's configuration
maps to it field by field. Leave out the fields that name the class or the
file, and those in which transformers keeps the rotary embedding and the type
of each layer: `DreamConfig` has the publisher's `rope_theta` instead and
refuses the others. Add the mask token, and choose `shift_logits` (below).

```python
import tempfile
from pathlib import Path

import torch
from transformers import PreTrainedModel, Qwen2Config, Qwen2ForCausalLM

from dlmkit.methods import dream_method
from dlmkit.models import DreamConfig, DreamModel
from dlmkit.types import DiffusionState

VOCAB, MASK = 64, 63  # the tiny models' vocabulary; the last id is the mask token
NOT_NETWORK = ("model_type", "architectures", "transformers_version", "dtype")
ids = torch.randint(0, MASK, (2, 12), generator=torch.Generator().manual_seed(0))
workdir = tempfile.TemporaryDirectory()  # the causal checkpoints of this page

torch.manual_seed(0)
qwen = Qwen2ForCausalLM(
    Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,  # as Qwen2.5-7B; for True see below
    )
).eval()
qwen_dir = Path(workdir.name, "qwen")
qwen.save_pretrained(qwen_dir)


def dream_config(source: Qwen2Config) -> DreamConfig:
    """Dream's configuration for a Qwen2 model with plain rotary embeddings."""
    fields = {k: v for k, v in source.to_dict().items() if k not in NOT_NETWORK}
    rope = fields.pop("rope_parameters")
    assert rope["rope_type"] == "default"
    del fields["layer_types"]  # follows from the other fields
    fields["tie_word_embeddings"] = False  # the only value DreamConfig takes
    return DreamConfig(
        **fields,
        rope_theta=rope["rope_theta"],
        mask_token_id=MASK,
        shift_logits=False,
    )
```

`DreamModel` has the tensor names of `Qwen2ForCausalLM`, so `from_pretrained`
reads the directory as it is when it is given `config`.

```python
model, info = DreamModel.from_pretrained(
    qwen_dir, config=dream_config(qwen.config), output_loading_info=True
)
model.eval()
assert not info["missing_keys"] and not info["unexpected_keys"]
assert not info["mismatched_keys"]
```

Called under a causal structure, the network computes what the causal model
computes:

```python
def causal_logits(model: PreTrainedModel, ids: torch.Tensor) -> torch.Tensor:
    """The network's logits with every position attending to itself and the
    positions before it."""
    length = ids.shape[1]
    causal = torch.ones(length, length, dtype=torch.bool).tril()[None, None]
    state = DiffusionState(
        x=ids, t=torch.zeros(ids.shape[0]), attention_structure=causal
    )
    with torch.no_grad():
        return dream_method(mask_token_id=MASK).bind(model).predict(state).logits


with torch.no_grad():
    expected = qwen(input_ids=ids).logits
torch.testing.assert_close(causal_logits(model, ids), expected)
```

These checks run on the CPU in float32. With a real checkpoint, load the
causal model and the DLMKit model in the same dtype, chosen on purpose, put
the tokens and the structure on the model's device, and choose a tolerance
that suits the dtype.

> **Warning: a name that does not match gives random weights.** Given
> `config` and a checkpoint of other tensor names (the next two sections, read
> without `key_mapping`), every tensor of the checkpoint is unexpected and
> every weight of the model is missing, so transformers initialises them at
> random. Nothing raises: transformers logs its loading report by default and
> returns it with `output_loading_info=True`. Always read with
> `output_loading_info=True` and check that the lists are empty, as above.

**Tied embeddings.** The Qwen2.5 models up to 3B tie the output layer to the
input embedding, and transformers' `save_pretrained` then stores no
`lm_head.weight`. `DreamConfig` takes only `tie_word_embeddings=False`, as the
published models have, so for such a checkpoint the output layer would be
reported missing and initialised at random. Read the causal model with
transformers and pass its tensors with the output layer written out:

```python
torch.manual_seed(1)
tied = Qwen2ForCausalLM(
    Qwen2Config(**{**qwen.config.to_dict(), "tie_word_embeddings": True})
).eval()
tensors = {name: tensor.clone() for name, tensor in tied.state_dict().items()}
untied, info = DreamModel.from_pretrained(
    None,
    config=dream_config(tied.config),
    state_dict=tensors,
    output_loading_info=True,
)
untied.eval()
assert not info["missing_keys"] and not info["unexpected_keys"]
with torch.no_grad():
    expected = tied(input_ids=ids).logits
torch.testing.assert_close(causal_logits(untied, ids), expected)
```

The model read this way has two separate tensors, equal at first; training
moves them apart.

**`shift_logits`.** A causal model's output at position `i` predicts the token
at `i + 1`. With `shift_logits=True` (`DreamConfig`'s default, as published),
the network moves each output one position to the right, so the network keeps that
convention and attends bidirectionally. Dream was trained this way
([LLaDA and Dream](../models/llada-and-dream.md)). With the shift on, it
takes no structured mask, so neither the check above nor the objective with a
causal clean stream (below) can run on it. With `shift_logits=False`, the
output at `i` is read, and trained, as the prediction for position `i`. The
inherited weights still have the causal alignment at first (the output at `i`
predicts `i + 1`), so training has to move it. The LLaDA and
Nemotron-Labs-Diffusion networks have no shift, and the same holds for them.

## Nemotron-Labs-Diffusion from a Ministral 3 causal language model

`NemotronLabsDiffusionConfig` subclasses `Ministral3Config` and takes its
fields as they are, the rotary embedding included. The published model calls
the backbone `encoder` and the output layer `diffusion_head`, so `key_mapping`
renames the two prefixes:

```python
from transformers import Ministral3Config, Ministral3ForCausalLM

from dlmkit.models import NemotronLabsDiffusionConfig, NemotronLabsDiffusionModel

torch.manual_seed(0)
ministral = Ministral3ForCausalLM(
    Ministral3Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        pad_token_id=None,
    )
).eval()
ministral_dir = Path(workdir.name, "ministral")
ministral.save_pretrained(ministral_dir)

fields = {k: v for k, v in ministral.config.to_dict().items() if k not in NOT_NETWORK}
nemotron, info = NemotronLabsDiffusionModel.from_pretrained(
    ministral_dir,
    config=NemotronLabsDiffusionConfig(**fields, mask_token_id=MASK),
    key_mapping={r"^model\.": "encoder.", r"^lm_head\.": "diffusion_head."},
    output_loading_info=True,
)
nemotron.eval()
assert not info["missing_keys"] and not info["unexpected_keys"]
assert not info["mismatched_keys"]
with torch.no_grad():
    expected = ministral(input_ids=ids).logits
torch.testing.assert_close(causal_logits(nemotron, ids), expected)
```

## LLaDA from a Llama causal language model

`LLaDAConfig` is not a `LlamaConfig`, so write its fields one by one from the
causal model's configuration, under the publisher's names. The weights have
the same shapes and other names.

```python
from transformers import LlamaConfig, LlamaForCausalLM

from dlmkit.models import LLaDAConfig, LLaDAModelLM

torch.manual_seed(0)
llama = LlamaForCausalLM(
    LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
).eval()
llama_dir = Path(workdir.name, "llama")
llama.save_pretrained(llama_dir)

source = llama.config
# What LLaDA's network implements: plain rotary embeddings, no biases, SiLU,
# no dropout.
assert source.rope_parameters["rope_type"] == "default"
assert not source.attention_bias and not source.mlp_bias
assert source.attention_dropout == 0.0
assert source.hidden_act == "silu"
assert source.head_dim == source.hidden_size // source.num_attention_heads
assert not source.tie_word_embeddings  # LLaDAConfig takes no tied output layer
config = LLaDAConfig(
    vocab_size=source.vocab_size,
    embedding_size=source.vocab_size,
    d_model=source.hidden_size,
    mlp_hidden_size=source.intermediate_size,
    n_layers=source.num_hidden_layers,
    n_heads=source.num_attention_heads,
    n_kv_heads=source.num_key_value_heads,
    rms_norm_eps=source.rms_norm_eps,
    rope_theta=source.rope_parameters["rope_theta"],
    max_sequence_length=source.max_position_embeddings,
    pad_token_id=source.pad_token_id,
    eos_token_id=source.eos_token_id,
    mask_token_id=MASK,
)
BLOCK = r"^model\.layers\.(\d+)\."
TO_BLOCK = r"model.transformer.blocks.\1."
LLAMA_TO_LLADA = {
    r"^model\.embed_tokens\.": "model.transformer.wte.",
    r"^model\.norm\.": "model.transformer.ln_f.",
    r"^lm_head\.": "model.transformer.ff_out.",
    BLOCK + r"input_layernorm\.": TO_BLOCK + "attn_norm.",
    BLOCK + r"self_attn\.q_proj\.": TO_BLOCK + "q_proj.",
    BLOCK + r"self_attn\.k_proj\.": TO_BLOCK + "k_proj.",
    BLOCK + r"self_attn\.v_proj\.": TO_BLOCK + "v_proj.",
    BLOCK + r"self_attn\.o_proj\.": TO_BLOCK + "attn_out.",
    BLOCK + r"post_attention_layernorm\.": TO_BLOCK + "ff_norm.",
    BLOCK + r"mlp\.gate_proj\.": TO_BLOCK + "ff_proj.",
    BLOCK + r"mlp\.up_proj\.": TO_BLOCK + "up_proj.",
    BLOCK + r"mlp\.down_proj\.": TO_BLOCK + "ff_out.",
}
llada, info = LLaDAModelLM.from_pretrained(
    llama_dir,
    config=config,
    key_mapping=LLAMA_TO_LLADA,
    output_loading_info=True,
)
llada.eval()
assert not info["missing_keys"] and not info["unexpected_keys"]
assert not info["mismatched_keys"]
with torch.no_grad():
    expected = llama(input_ids=ids).logits
torch.testing.assert_close(causal_logits(llada, ids), expected)
```

> **Warning: LLaDA's rotary and other fields.** transformers keeps Llama's base
> frequency inside `rope_parameters`; `LLaDAConfig` has LLaDA's own
> `rope_theta` (500000) by default, so a base that is not passed on is wrong
> without an error. The LLaDA network implements
> only plain rotary embeddings, so a Llama 3 style scaling (`rope_type`
> `"llama3"`) cannot be carried over. The network has no biases, so a checkpoint with
> attention biases loads with those tensors unexpected (and unused). The
> network has no dropout either, so Llama's `attention_dropout` is not
> reproduced. The assertions above refuse these cases.

## Before training: save the converted model once

This concerns every model read with `key_mapping`, so both
Nemotron-Labs-Diffusion and LLaDA above (Dream was read without it).
transformers saves the tensors that the mapping renamed under their names in
the source checkpoint, and `Trainer` (`DiffusionTrainer` included) writes its
checkpoints this way too. Without the same `key_mapping` these tensors are not
matched when the files are read back: `from_pretrained` draws them anew, and a
run resumed from such a checkpoint keeps the values they had before resuming,
not the trained ones. Nothing is raised; there are only warnings. So before
training, save the converted model once with `save_original_format=False`,
which writes the model's own names, and go on with the model read back:

```python
from safetensors.torch import load_file


def under_its_own_names(converted, directory):
    converted.save_pretrained(directory, save_original_format=False)
    model, info = type(converted).from_pretrained(directory, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    # From here on, save_pretrained writes the model's own names.
    model.save_pretrained(directory / "again")
    saved = load_file(directory / "again" / "model.safetensors")
    assert saved.keys() == model.state_dict().keys()
    return model.eval()


nemotron = under_its_own_names(nemotron, Path(workdir.name, "nemotron"))
llada = under_its_own_names(llada, Path(workdir.name, "llada"))
```

A training checkpoint already written under the source's names holds the
trained weights. To resume from it, read the model from that checkpoint with
the same `key_mapping`, then train with `resume_from_checkpoint` set to it.
`Trainer` still logs its two warnings (`There were missing keys in the
checkpoint model loaded` and `There were unexpected keys ...`), but the model
already has the weights. This was tried on tiny models on the CPU in one
process only.

## The mask token

Masked diffusion needs a mask token id below the network's `vocab_size`. A
mask id outside the vocabulary is refused, either by the network's
configuration (`LLaDAConfig` raises `ValueError`) or when the method is bound
to the model (`IncompatibleComponentsError`). The method takes the id itself
(`dream_method(mask_token_id=...)`): give it the same one. The examples above take the last id of the
tiny vocabulary. With a real model:

- use an embedding row that no token of the tokenizer uses, if there is one.
  An embedding matrix may be larger than the tokenizer's vocabulary. Register
  the token in the tokenizer under that id, for example with
  `tokenizer.add_special_tokens({"mask_token": ...})` when the new token's id
  is that row;
- otherwise, enlarge the embeddings with transformers'
  `resize_token_embeddings`, of the causal model before reading it or of the
  DLMKit model afterwards (the three classes of this page resize).

Which ids are free depends on the tokenizer and checkpoint. This was not
checked on any real tokenizer or checkpoint.

## Training with a causal clean stream and an autoregressive term

`BlockDiffusionObjective(..., clean_stream="causal", ar_weight=...)` trains
the blocks of the noisy sequence given a clean sequence that attends causally,
and adds the next-token loss of the clean sequence in the same forward pass
([A causal clean stream and the autoregressive term](../concepts/block-diffusion.md#a-causal-clean-stream-and-the-autoregressive-term)).
It needs structured masks and position ids, so it runs on the LLaDA and
Nemotron-Labs-Diffusion networks, and on Dream only with
`shift_logits=False`. Its clean sequence is the causal model's call. In the
example below, before any training, its `ar_loss` equals the causal model's
next-token loss within `assert_close`'s tolerance. This holds for this
construction only: no padding, every position scored, eval mode. With padding
or context positions, the two losses count different positions; the concept
page linked above gives which positions the term counts and how it is
averaged.

```python
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.schedules import UniformTimeSampler

method = dream_method(mask_token_id=MASK).swap(
    objective=BlockDiffusionObjective(
        4,
        UniformTimeSampler(eps=1e-3, low_discrepancy=False),
        clean_stream="causal",
        ar_weight=1.0,
        diffusion_weight=0.3,
    )
)
with torch.no_grad():
    output = method.loss(
        model, {"input_ids": ids}, generator=torch.Generator().manual_seed(1)
    )
    causal_loss = qwen(input_ids=ids, labels=ids).loss
torch.testing.assert_close(output.metrics["ar_loss"], causal_loss)
```

`NemotronDiffusionSampler` computes the committed prefix causally, as this
clean stream does, and it runs on such a model (with or without
`use_cache=True`):

```python
from dlmkit.samplers import NemotronDiffusionSampler

out = NemotronDiffusionSampler(4).sample(
    model,
    method=method,
    prompt_ids=ids[:1, :4],
    seq_len=12,
    generator=torch.Generator().manual_seed(2),
)
assert out.tokens.shape == (1, 12)
```

What this page checks is only what its blocks run, on tiny random models: the
loading, the logits under a causal structure, the equality of `ar_loss` with
the causal model's loss at initialisation, and that the sampler runs. No model
was trained from an autoregressive checkpoint, and no published or other real
weights were read.
