# Start from an autoregressive checkpoint

Dream was initialised from Qwen2.5, and Nemotron-Labs-Diffusion from
Ministral 3. DLMKit's ports of Dream, Nemotron-Labs-Diffusion and LLaDA use
the tensor names and shapes of transformers' Qwen2, Ministral 3 and Llama
models, so the weights of such an autoregressive causal language model can be
read into a port without any conversion code. This guide reads a
causal language model into a DLMKit model with the public API, for each of the
three ports:

| Port | Causal language model |
|---|---|
| `DreamModel` | `Qwen2ForCausalLM` |
| `NemotronDiffusionModel` | `Ministral3ForCausalLM` |
| `LLaDAModel` | `LlamaForCausalLM` |

The guide follows the same steps each time: map the configuration, read the
weights with `key_mapping`, check that nothing is missing or unexpected, and
check that the network called under a causal structure gives the causal
model's logits. The examples build tiny causal models with random weights
and save them to a temporary directory, so every block runs on the CPU and
nothing is downloaded. The test suite runs the blocks in order. With a real
checkpoint, pass its directory or Hub name instead. Real checkpoints and
tokenizers were not tried.

A model of another family (GPT-2, Gemma, Qwen3, ...) has no port, so its
weights cannot be read this way. Write a port first
([Adding a port](../models/adding-a-port.md)).

## Dream from a Qwen2 causal language model

`DreamConfig` subclasses `Qwen2Config`, so the causal model's configuration
maps to it field by field. Leave out the fields that name the class or the
file. Add the mask token, and choose `shift_logits` (below).

```python
import tempfile
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from dlmkit.models import DiffusionLanguageModel, DreamConfig, dream_config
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
        tie_word_embeddings=True,  # as the Qwen2.5 models up to 3B
    )
).eval()
qwen_dir = Path(workdir.name, "qwen")
qwen.save_pretrained(qwen_dir)

fields = {k: v for k, v in qwen.config.to_dict().items() if k not in NOT_NETWORK}
network = DreamConfig(**fields, mask_token_id=MASK, shift_logits=False)
```

`from_pretrained` reads a checkpoint of no published format with
transformers' own loading when it is given `config`. The causal model's
tensors are named `model.*` and `lm_head.*`; the composed model holds the
port as `network`, so `key_mapping` prefixes them.

```python
KEY_MAPPING = {r"^(model|lm_head)\.": r"network.\1."}

model, info = DiffusionLanguageModel.from_pretrained(
    qwen_dir,
    config=dream_config(network=network),
    key_mapping=KEY_MAPPING,
    output_loading_info=True,
)
model.eval()
assert not info["missing_keys"] and not info["unexpected_keys"]
assert not info["mismatched_keys"]
# The port ties its embeddings exactly when the causal model does.
tied = (
    model.network.get_output_embeddings().weight
    is model.network.get_input_embeddings().weight
)
assert tied == qwen.config.tie_word_embeddings
```

Called under a causal structure, the port computes what the causal model
computes:

```python
def causal_logits(model: DiffusionLanguageModel, ids: torch.Tensor) -> torch.Tensor:
    """The model's logits with every position attending to itself and the
    positions before it."""
    length = ids.shape[1]
    causal = torch.ones(length, length, dtype=torch.bool).tril()[None, None]
    state = DiffusionState(
        x=ids, t=torch.zeros(ids.shape[0]), attention_structure=causal
    )
    with torch.no_grad():
        return model.predict(state).logits


with torch.no_grad():
    expected = qwen(input_ids=ids).logits
torch.testing.assert_close(causal_logits(model, ids), expected)
```

These checks run on the CPU in float32. With a real checkpoint, load the
causal model and the DLMKit model in the same dtype, chosen on purpose, put
the tokens and the structure on the model's device, and choose a tolerance
that suits the dtype.

> **Warning: without `key_mapping` the weights are random.** Given `config`
> and no `key_mapping`, every tensor of the checkpoint is unexpected and every
> weight of the model is missing, so transformers initialises them at random.
> Nothing raises: transformers logs its loading report by default and
> returns it with `output_loading_info=True`. Always read with
> `output_loading_info=True` and check that the lists are empty, as above.

> **Warning: tied and untied embeddings.** The mapping above carries
> `tie_word_embeddings` over from the causal model, and a port with the flag
> set ties its output layer to the input embedding. A tied model saved with
> transformers' `save_pretrained`, as here, stores no `lm_head.weight`. If you
> set `tie_word_embeddings=False` for such a checkpoint, the output layer is
> reported missing and initialised at random. The caveats of the flag are
> under "Tied embeddings" in [Ports of published models](../models/index.md#what-a-port-is).

**`shift_logits`.** A causal model's output at position `i` predicts the token
at `i + 1`. With `shift_logits=True` (`DreamConfig`'s default, as published),
the port moves each output one position to the right, so the network keeps that
convention and attends bidirectionally. Dream was trained this way
([LLaDA and Dream](../models/llada-and-dream.md)). With the shift on, the port
takes no structured mask, so neither the check above nor the objective with a
causal clean stream (below) can run on it. With `shift_logits=False`, the
output at `i` is read, and trained, as the prediction for position `i`. The
inherited weights still have the causal alignment at first (the output at `i`
predicts `i + 1`), so training has to move it. The LLaDA and
Nemotron-Labs-Diffusion ports have no shift, and the same holds for them.

## Nemotron-Labs-Diffusion from a Ministral 3 causal language model

`NemotronDiffusionConfig` subclasses `Ministral3Config`, and the mapping is the
same:

```python
from transformers import Ministral3Config, Ministral3ForCausalLM

from dlmkit.models import NemotronDiffusionConfig, nemotron_diffusion_config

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
nemotron, info = DiffusionLanguageModel.from_pretrained(
    ministral_dir,
    config=nemotron_diffusion_config(
        network=NemotronDiffusionConfig(**fields, mask_token_id=MASK)
    ),
    key_mapping=KEY_MAPPING,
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
causal model's configuration. The weights have the same names and shapes.

```python
from transformers import LlamaConfig, LlamaForCausalLM

from dlmkit.models import LLaDAConfig, llada_config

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
network = LLaDAConfig(
    vocab_size=source.vocab_size,
    hidden_size=source.hidden_size,
    intermediate_size=source.intermediate_size,
    num_hidden_layers=source.num_hidden_layers,
    num_attention_heads=source.num_attention_heads,
    num_key_value_heads=source.num_key_value_heads,
    rms_norm_eps=source.rms_norm_eps,
    rope_theta=source.rope_parameters["rope_theta"],
    max_position_embeddings=source.max_position_embeddings,
    tie_word_embeddings=source.tie_word_embeddings,
    pad_token_id=source.pad_token_id,
    eos_token_id=source.eos_token_id,
    mask_token_id=MASK,
)
llada, info = DiffusionLanguageModel.from_pretrained(
    llama_dir,
    config=llada_config(network=network),
    key_mapping=KEY_MAPPING,
    output_loading_info=True,
)
llada.eval()
assert not info["missing_keys"] and not info["unexpected_keys"]
assert not info["mismatched_keys"]
with torch.no_grad():
    expected = llama(input_ids=ids).logits
torch.testing.assert_close(causal_logits(llada, ids), expected)
```

> **Warning: LLaDA's rotary and other fields.** Do not write `LLaDAConfig(**llama.config.to_dict())`.
> transformers keeps Llama's base frequency inside `rope_parameters`, which
> `LLaDAConfig` does not read. The configuration then keeps its own
> `rope_theta` (LLaDA's 500000) without an error. The LLaDA network implements
> only plain rotary embeddings, so a Llama 3 style scaling (`rope_type`
> `"llama3"`) is ignored. The network has no biases, so a checkpoint with
> attention biases loads with those tensors unexpected (and unused). The
> network has no dropout either, so Llama's `attention_dropout` is not
> reproduced. The assertions above refuse these cases.

## The mask token

Masked diffusion needs a mask token id below the network's `vocab_size`. A
mask id outside the vocabulary is refused, either by the network's
configuration (`LLaDAConfig` raises `ValueError`) or when the model is built
(`IncompatibleComponentsError`). The examples above take the last id of the
tiny vocabulary. With a real model:

- use an embedding row that no token of the tokenizer uses, if there is one.
  An embedding matrix may be larger than the tokenizer's vocabulary. Register
  the token in the tokenizer under that id, for example with
  `tokenizer.add_special_tokens({"mask_token": ...})` when the new token's id
  is that row;
- otherwise, enlarge the embeddings of the causal model before reading it
  (transformers' `resize_token_embeddings`). The composed model does not
  resize its vocabulary.

Which ids are free depends on the tokenizer and checkpoint. This was not
checked on any real tokenizer or checkpoint.

## Training with a causal clean stream and an autoregressive term

`BlockDiffusionObjective(..., clean_stream="causal", ar_weight=...)` trains
the blocks of the noisy sequence given a clean sequence that attends causally,
and adds the next-token loss of the clean sequence in the same forward pass
([A causal clean stream and the autoregressive term](../concepts/block-diffusion.md#a-causal-clean-stream-and-the-autoregressive-term)).
It needs structured masks and position ids, so it runs on the LLaDA and
Nemotron-Labs-Diffusion ports, and on the Dream port only with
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

model.swap(
    objective=BlockDiffusionObjective(
        4,
        UniformTimeSampler(eps=1e-3, low_discrepancy=False),
        clean_stream="causal",
        ar_weight=1.0,
        diffusion_weight=0.3,
    )
)
with torch.no_grad():
    output = model(input_ids=ids, generator=torch.Generator().manual_seed(1))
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
