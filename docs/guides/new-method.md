# Try a new method from training

This guide takes an idea for a new method to a training run and one
evaluation number, using only DLMKit's public API. You write the component
your idea changes, put it into a small model built from a preset, train it
on the CPU for a few seconds, save and reload it, generate from it and
compute a likelihood bound. Every code block on this page runs as written,
in order, like the cells of a notebook (the test-suite runs them).

The worked example changes the objective. Section 4 says what changes when
your idea is a sampler, a parameterization, a process, a schedule or a
network, and section 5 lists what you cannot do yet.

The page says how, not why. For the reasons behind the rules it follows, see
[Components](../concepts/index.md#components), [Registry](../concepts/registry.md)
and [Model structure](../concepts/model.md).

## 1. Decide which component your idea changes

A model is a forward process (with its schedule), a network, a
parameterization and an objective; samplers live outside the model. Find the
row that matches your idea. The base classes are public names; "declare"
lists the class attributes the model and the samplers check before anything
runs.

| Your idea changes | Subclass | You write | You declare |
|---|---|---|---|
| The training loss: a weighting, an estimator, what is noised | `Objective` (`dlmkit.objectives`) | `forward`, returning a `LossOutput` | `requires`, `requires_prediction`; optionally `requires_representation`, `requires_network`, `requires_process` |
| How times are drawn in training | `TimeSampler` (`dlmkit.schedules`) | `sample` | nothing |
| The noise schedule `alpha(t)` | `InterpolatingSchedule` (`dlmkit.schedules`) | `alpha`, `alpha_prime` | nothing |
| How sequences are generated | `Sampler` (`dlmkit.samplers`) | `generate`, returning a `SamplerOutput` | `requires`, `requires_prediction`, `supports_prompt`, `supports_padding`; optionally `requires_network`, `requires_process` |
| What the network's output means | `Parameterization` (`dlmkit.parameterizations`) | `forward`, returning a `Prediction` | `provides`, `requires`, `guarantees` |
| How data is corrupted | `GenerativeProcess` (`dlmkit.processes`) | `corrupt`, `sample_prior` | `capabilities`, and what the protocols your objective and sampler require ask for (such as `HasMaskingSchedule` in `dlmkit.protocols`) |
| The network | `DiffusionNetwork` (`dlmkit.models`) | a transformers model and its configuration | `reads_tokens`, `reads_time`, `vocab_size`, `capabilities` |

The base classes' docstrings give the methods' signatures; the examples
below show the objective's, the sampler's and the network's in full.

Everything else comes from a preset. `mdlm_config`, `sedd_config`,
`bd3lm_config`, `elf_config` and `llada_config` (in `dlmkit.models`) each
take the network's size as keywords and replace the network, the objective
or the default sampler as a whole (`network=`, `objective=`, `sampler=`);
`mdlm_config` and `sedd_config` also take `schedule=`. Start from the preset
closest to your method and replace one part.

Every weightless component you write is registered with
`@dlmkit.registry.register("name")`, and every constructor argument is stored
in an attribute of the same name as a JSON value (numbers, strings, lists,
dicts, `None`) or another registered component. That is how the model writes
it to `config.json` and builds it again ([Registry](../concepts/registry.md)
has the full contract). A component that breaks the contract is refused when
it enters the model, not when you save.

## 2. A worked example: a new objective

The idea used here: MDLM's loss weights each masked token's negative
log-likelihood by `-alpha'(t) / (1 - alpha(t))`, which grows like `1 / t` at
small `t`; cap that weight at a constant. This is an illustration chosen to
be short, not a published method, and it is no longer a bound on the
likelihood.

### Write the component

An objective draws times, corrupts the data with `model.process`, predicts
with `model.predict(state)` and returns a `LossOutput`. It never calls the
network. The helpers from `dlmkit.objectives` handle context positions (the
`target_mask`, False where the labels are `-100`) the way the built-in
objectives do, and the pure functions in `dlmkit.functional.masked` hold
MDLM's weight and masked negative log-likelihood.

```python
from typing import cast

import torch
from torch import Tensor

from dlmkit.functional.masked import masked_nll, mdlm_weight
from dlmkit.objectives import (
    DenoisingModel,
    Objective,
    check_target_mask,
    keep_context,
    scored_positions,
)
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.registry import register
from dlmkit.schedules import TimeSampler, UniformTimeSampler
from dlmkit.types import LossOutput


@register("capped_mdlm")
class CappedMDLMObjective(Objective):
    """MDLM's loss with the weight -alpha'(t) / (1 - alpha(t)) capped at
    max_weight. An illustration, not a published method."""

    # The process must mask tokens; the parameterization must give log_probs.
    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)

    def __init__(
        self, max_weight: float = 10.0, time_sampler: TimeSampler | None = None
    ) -> None:
        super().__init__()
        # Each argument is kept, as a JSON value or a registered component,
        # in an attribute of the same name.
        self.max_weight = float(max_weight)
        self.time_sampler: TimeSampler = (
            UniformTimeSampler() if time_sampler is None else time_sampler
        )

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        check_target_mask(target_mask, input_ids)
        process = cast(HasMaskingSchedule, model.process)
        scored = scored_positions(attention_mask, target_mask)
        num_tokens = input_ids.numel() if scored is None else int(scored.sum())
        t = self.time_sampler.sample(
            input_ids.shape[0], device=input_ids.device, generator=generator
        )
        state = model.process.corrupt(
            input_ids, t, attention_mask=attention_mask, generator=generator
        ).state
        state = keep_context(state, input_ids, target_mask)
        log_probs = model.predict(state).log_probs
        assert log_probs is not None  # guaranteed by requires_prediction
        schedule = process.schedule
        weight = mdlm_weight(schedule.alpha(t), schedule.alpha_prime(t))
        weight = weight.clamp(max=self.max_weight)
        nll = masked_nll(log_probs, input_ids, state.x, process.mask_token_id, scored)
        loss = (weight * nll).sum() / num_tokens
        return LossOutput(loss=loss, metrics={"diffusion_loss": loss.detach()})
```

`metrics` is free-form: Lightning logs each entry as `train/<name>`, and
`model(...).metrics` returns it in a plain loop. A real objective should also
refuse a batch with no scored token and a valid position that holds the mask
token, as `MDLMObjective` does.

### Put it into a model

Pass it to the preset. The model checks the combination when it is built (a
process without a mask token, for example, raises
`IncompatibleComponentsError`) and records the objective in its
configuration.

```python
from dlmkit.models import DiffusionLanguageModel, mdlm_config

LETTERS, LENGTH = 8, 16  # token ids 0..7; the mask token is id 8


def cyclic_letters(batch: int, generator: torch.Generator) -> Tensor:
    """Strings that cycle through the 8 letters from a random one."""
    start = torch.randint(0, LETTERS, (batch, 1), generator=generator)
    return (start + torch.arange(LENGTH)) % LETTERS


torch.manual_seed(0)  # the network's initial weights
model = DiffusionLanguageModel(
    mdlm_config(
        vocab_size=LETTERS + 1,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        cond_dim=32,
        dropout=0.0,
        objective=CappedMDLMObjective(max_weight=10.0),
    )
)
assert model.config.objective["type"] == "capped_mdlm"
```

### Train

The loss is computed inside `forward`, so a plain torch loop is enough. Pass
a `generator` so that the times and masks drawn are reproducible.

```python
data = torch.Generator().manual_seed(0)
draws = torch.Generator().manual_seed(1)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
losses = []
for step in range(100):
    output = model(input_ids=cyclic_letters(32, data), generator=draws)
    optimizer.zero_grad()
    output.loss.backward()
    optimizer.step()
    losses.append(output.loss.item())
assert sum(losses[-10:]) < sum(losses[:10])
```

The same model trains with transformers' `Trainer` or with Lightning without
changes; see [Train with Trainer or Lightning](#train-with-trainer-or-lightning).

### Swap a component

`model.swap(...)` replaces the process, the parameterization or the
objective in one line, keeping the weights. The new combination is checked
and written to the configuration; if either fails, nothing changes.

```python
model.swap(objective=CappedMDLMObjective(max_weight=5.0))
assert model.config.objective["max_weight"] == 5.0
```

### Save and reload

```python
import tempfile

with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    reloaded = DiffusionLanguageModel.from_pretrained(directory)
assert isinstance(reloaded.objective, CappedMDLMObjective)
assert reloaded.objective.max_weight == 5.0
```

`config.json` holds only the registered name and the arguments
(`{"type": "capped_mdlm", "max_weight": 5.0, ...}`), not your code. The
process that loads the model must have imported the module that registers
the class first; otherwise `from_pretrained` raises `ComponentConfigError`
("no Objective is registered as 'capped_mdlm' ...; import the module that
registers it first"). Here the class is defined in the same process. For a
model you load elsewhere, put your components in a module or package you can
import and import it before `from_pretrained`.

### Generate

Samplers live outside the model; `model.generate(...)` hands the call to
one. The MDLM preset's default sampler takes 1,001 model calls, so pass a
faster one here. A prompt keeps its tokens fixed.

```python
from dlmkit.samplers import ConfidenceUnmaskingSampler

out = reloaded.generate(
    sampler=ConfidenceUnmaskingSampler(num_steps=7),  # 14 free positions, 2 per step
    prompt_ids=torch.tensor([[3, 4]] * 8),
    seq_len=LENGTH,
    generator=torch.Generator().manual_seed(2),
)
assert out.tokens.shape == (8, LENGTH) and out.nfe == 7
assert bool((out.tokens[:, :2] == torch.tensor([3, 4])).all())
```

### Compute one number

The number available without downloads is the likelihood bound of absorbing
(masked) diffusion: the task `MaskedLikelihoodBound` estimates the negative
ELBO of held-out sequences through the model's own process and predictions,
whatever objective trained it. It needs a schedule with `alpha(1) = 0`, and
the MDLM preset's schedule stops at `1 - 1e-3`; this preset's network does
not read the time, so swap in the schedule with `eps=0.0` for the
evaluation.

```python
from dlmkit.evaluation import MaskedLikelihoodBound, evaluate
from dlmkit.processes import MaskedDiffusion
from dlmkit.schedules import LogLinearInterpolatingSchedule

reloaded.swap(process=MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), LETTERS))
held_out = cyclic_letters(32, torch.Generator().manual_seed(3)).tolist()
result = evaluate(
    reloaded,
    MaskedLikelihoodBound(held_out, num_time_samples=16, num_replicates=4),
    generator=torch.Generator().manual_seed(4),
)
nelbo = result.metrics["nelbo"]  # nats per token, an upper bound on -log p
assert nelbo >= 0
```

`result.metrics` also has `nelbo_standard_error`, `bits_per_token` and
`perplexity_bound`, and `result.to_json()` writes the number with the
conditions that produced it (the task, the model's configuration, the
generator's seed, the versions). The data here has an entropy of
`ln 8 / 16 ≈ 0.13` nats per token, the lower limit of any bound. The bound
and its assumptions are described in
[Likelihood bound](../concepts/evaluation/likelihood-bound.md); for other
processes, see [What is not there yet](#5-what-is-not-there-yet).

## 3. Working in a notebook

Re-running the cell that defines a registered class replaces its
registration: the name now builds the new class. A model built before still
holds a component of the old class, and the model refuses to write it, so
`save_pretrained` writes nothing and raises:

```text
ComponentConfigError: CappedMDLMObjective: __main__.CappedMDLMObjective was
redefined and the name 'capped_mdlm' now builds the new definition, so a
component of the old class is not written to a configuration (it would be
read back as the new class); build the component again from the current
class and pass it to model.swap(...), or rebuild the model
```

Do what it says: build the component again from the current class and swap
it in. The weights are kept.

```python
model.swap(objective=CappedMDLMObjective(max_weight=5.0))
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
```

A redefined sampler needs no swap: the model holds only its configuration
(`config.sampler`), which builds the current class.

## 4. Variations

### A new sampler

Subclass `dlmkit.samplers.Sampler` and write `generate(model, canvas, *,
generator)`. `sampler.sample(model, ...)` and `model.generate(...)` check the
arguments, the generator, your declarations and the canvas, switch the model
to evaluation mode without gradients, and then call `generate` with a
`Canvas`: `batch_size`, `seq_len`, `device`, and the prompt as
`prompt_ids` and `prompt_mask` (`[B, L]`, `None` without a prompt).
`canvas.place(x)` writes the prompt's tokens into `x`. Declare
`supports_prompt = True` only if your loop keeps those tokens; a sampler
without it refuses prompts. Draw every random number from `generator`.
Checks the declarations cannot express go in an override of `check(model)`
that calls `super().check(model)` first; read a parameterization's
guarantees with `dlmkit.protocols.declared_guarantees`.

This sampler reveals the masked positions in a random order, an equal share
per step, each drawn from the model's prediction (an illustration):

```python
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional import sample_categorical
from dlmkit.protocols import declared_guarantees
from dlmkit.registry import to_config
from dlmkit.samplers import Canvas, Sampler, SamplerOutput, SamplingModel
from dlmkit.types import DiffusionState


@register("random_order_unmasking")
class RandomOrderSampler(Sampler):
    """Reveal the masked positions in a random order, an equal share per
    step, each drawn from the prediction. An illustration."""

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    supports_prompt = True  # generate() keeps the prompt's tokens

    def __init__(self, num_steps: int = 8) -> None:
        self.num_steps = int(num_steps)

    def check(self, model: SamplingModel) -> None:
        super().check(model)
        # A revealed position must never receive the mask token.
        if "zero_mask_probability" not in declared_guarantees(model.parameterization):
            raise IncompatibleComponentsError(
                "RandomOrderSampler needs a parameterization that guarantees "
                "zero_mask_probability"
            )

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        mask_id = cast(HasMaskingSchedule, model.process).mask_token_id
        shape = (canvas.batch_size, canvas.seq_len)
        prior = model.process.sample_prior(
            shape, device=canvas.device, generator=generator
        )
        x = canvas.place(prior)
        free = (x == mask_id).sum(-1)  # positions to generate, per row
        for step in range(self.num_steps):
            masked = x == mask_id
            remaining = masked.sum(-1)
            # The state's time: the fraction of the free positions still masked.
            state = DiffusionState(x=x, t=remaining / free)
            log_probs = model.predict(state).log_probs
            assert log_probs is not None  # guaranteed by requires_prediction
            tokens = sample_categorical(log_probs, generator=generator)
            # Rank the masked positions at random; reveal the first ones.
            scores = torch.rand(shape, device=canvas.device, generator=generator)
            rank = scores.masked_fill(~masked, 2.0).argsort(-1).argsort(-1)
            count = torch.ceil(remaining / (self.num_steps - step))
            x = torch.where(masked & (rank < count[:, None]), tokens, x)
        return SamplerOutput(tokens=x, nfe=self.num_steps)


out = reloaded.generate(
    sampler=RandomOrderSampler(num_steps=8),
    prompt_ids=torch.tensor([[3, 4]] * 8),
    seq_len=LENGTH,
    generator=torch.Generator().manual_seed(5),
)
assert not bool((out.tokens == LETTERS).any())  # no mask token left

# Make it the model's default sampler; save_pretrained saves the choice.
reloaded.config.sampler = to_config(RandomOrderSampler(num_steps=8))
```

A sampler that also takes left-padded prompts declares
`supports_padding = True` and passes `canvas.attention_mask` in every state.
[Samplers](../concepts/samplers.md) describes the calling convention, the
prompt and padding rules, and the step-form protocol (`StepScheduler` and
`StepSampler`), which lets you write one step instead of the whole loop.

### A new parameterization

Subclass `dlmkit.parameterizations.Parameterization` and write
`forward(raw, state, *, process) -> Prediction`, where `raw` is the
network's output. List in `provides` the fields of `dlmkit.types.Prediction`
you fill (`log_probs`, `x0`, `log_score`, `logits`); objectives and samplers
are checked against it. List in `guarantees` the properties your prediction
has that consumers ask for (`"zero_mask_probability"`: no probability on the
mask token, which `ConfidenceUnmaskingSampler` requires). Put it in with
`model.swap(parameterization=...)`; a preset has no keyword for it.
[Model structure](../concepts/model.md#prediction-and-loss) says how
`predict` applies it.

### A new forward process or schedule

A schedule alone is the small change: subclass
`dlmkit.schedules.InterpolatingSchedule`, write `alpha(t)` and
`alpha_prime(t)`, register it, and pass it as `schedule=` to `mdlm_config` (or
`MaskedDiffusion(schedule, mask_token_id)` to `model.swap(process=...)`). The
built-in masked objectives and samplers then use it. The likelihood bound
also accepts it if `alpha(0) = 1` and `alpha(1) = 0`.

A new process is more work. Subclass `dlmkit.processes.GenerativeProcess`,
write `corrupt` (returning a `dlmkit.types.CorruptionOutput`) and
`sample_prior`, give it `vocab_size` and, for a masking process,
`mask_token_id`, and declare `capabilities`. The built-in objectives and
samplers are written for a family (they require protocols such as
`HasMaskingSchedule` or `HasInterpolatingMarginal` from `dlmkit.protocols`);
if your process does not satisfy one, expect to write the objective and the
sampler with it, and the evaluation (section 5).

### A new network

A network is a transformers `PreTrainedModel` with its configuration class.
Subclass `dlmkit.models.DiffusionNetwork`, take the common call
`(input_ids=None, timestep=None, attention_mask=None, *, latents=None, ...)`
and return a `dlmkit.models.NetworkOutput` whose `logits` are `[B, L, V]`.
Register the pair with transformers' `AutoConfig` and `AutoModel` (the
composed model builds its network with `AutoModel.from_config`), and pass the
configuration as `network=` to a preset:

```python
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.models import DiffusionNetwork, NetworkOutput


class PooledMLPConfig(PreTrainedConfig):
    model_type = "pooled_mlp"

    def __init__(self, vocab_size: int = 9, hidden_size: int = 32, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        super().__init__(**kwargs)


class PooledMLP(DiffusionNetwork):
    """Each position sees its own token and the mean over the valid
    positions. An illustration; it ignores the time."""

    config_class = PooledMLPConfig
    reads_time = False
    capabilities = ()

    def __init__(self, config: PooledMLPConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.mix = nn.Linear(config.hidden_size, config.hidden_size)
        self.head = nn.Linear(config.hidden_size, config.vocab_size)
        self.post_init()

    def forward(self, input_ids=None, timestep=None, attention_mask=None, **kwargs):
        h = self.embed(input_ids)
        valid = torch.ones_like(input_ids) if attention_mask is None else attention_mask
        weights = valid.to(h.dtype).unsqueeze(-1)
        pooled = (h * weights).sum(1, keepdim=True) / weights.sum(1, keepdim=True)
        return NetworkOutput(logits=self.head(torch.relu(h + self.mix(pooled))))


# exist_ok lets the cell run again.
AutoConfig.register("pooled_mlp", PooledMLPConfig, exist_ok=True)
AutoModel.register(PooledMLPConfig, PooledMLP, exist_ok=True)
small = DiffusionLanguageModel(
    mdlm_config(network=PooledMLPConfig(vocab_size=LETTERS + 1))
)
small(input_ids=cyclic_letters(4, data), generator=draws).loss.backward()
with tempfile.TemporaryDirectory() as directory:
    small.save_pretrained(directory)
    assert isinstance(
        DiffusionLanguageModel.from_pretrained(directory).network, PooledMLP
    )
```

The attributes the model checks are listed in
[Calling a network](../concepts/model.md#calling-a-network). Weights are
initialised by each module's own `reset_parameters`. To change the network
of an existing model, build a new model from a configuration with the new
`network`; `swap` does not take one.

### Attention structure and a time per position

An objective that builds states with a structured attention mask, explicit
position ids or a time per position (block diffusion, set orders) sets the
fields of `dlmkit.types.DiffusionState` and declares `requires_network`
(and `requires_process` for a time per position), so a network or process
that cannot take them is refused at assembly. See
[Attention structure and time](../concepts/attention-structure.md) and the
example `examples/set_diffusion.py` in the repository, a published method
written outside the library as a user objective and a user sampler.

### Train with Trainer or Lightning

The model built above is a transformers model with the loss inside
`forward`, so it trains with transformers' `Trainer` (extra `accelerate`)
and with Lightning's `dlmkit.training.DiffusionLanguageModule` (extra
`lightning`) as any preset does: build it with your component and pass it
in. The [README's quick start](https://github.com/nishide-dev/dlmkit#quick-start)
has both, with `DiffusionLanguageModelCollator`, the seeding callbacks and
the moving average of the weights; [Data and training](../concepts/data-and-training.md)
describes batches, context positions and randomness. With the Lightning
module, your objective's metrics are logged as `train/<name>` and
`val/<name>`, and the optimizer is `"adamw"` or `"muon"`; for another,
override `configure_optimizers` in a subclass.

## 5. What is not there yet

These are the limits you will meet, with what to do today.

- **An evaluation number for a process other than absorbing diffusion.** The
  likelihood bound covers only absorbing diffusion with `alpha(1) = 0`, and
  an objective cannot supply its own bound. Generative perplexity
  (`dlmkit.evaluation.generative_perplexity`) needs the GPT-2 Large scorer
  from the Hub. Today: report your objective's validation loss (computed on
  held-out data under a fixed generator), or write the bound for your
  process yourself. `UnconditionalGeneration(..., scorer=None)` runs with
  any sampler and gives only the unigram entropy of the samples, a check of
  diversity, not of quality ([Evaluation](../concepts/evaluation/index.md)).
- **Evaluation during training.** There is no callback that samples or
  computes the bound while training. Today: call `evaluate(...)` yourself
  every few steps in your loop, or in a Lightning or `Trainer` callback you
  write.
- **Training glue.** There is no resumable, deterministic batch order, and
  no ready training script with validation and records. Today: write the
  loop (section 2) or use `Trainer` or Lightning, and keep the data order
  yourself (Lightning resumes exactly only with a data loader that saves its
  position).
- **User networks.** Writing one works as shown in section 4, but the
  library has no helper for the transformers registration, and the layers
  the built-in networks share (`BackboneNetwork`'s embedding and output
  head) are private. Today: write the layers yourself with torch.
- **Closed sets of names.** The fields of `Prediction`, the network and
  process capabilities (`dlmkit.protocols.NETWORK_CAPABILITIES`,
  `PROCESS_CAPABILITIES`) and the guarantee names are fixed; an unknown name
  raises `ValueError`. Today: reuse an existing field (an objective may
  read `x0` or `logits` as it needs), or pass extra inputs through a
  subclass of `DiffusionState` with the network's `state_type` and
  `state_inputs`.
- **Sharing a model that holds your components.** `config.json` holds only
  the registered names, so whoever loads it needs your code installed and
  imported first, and the error does not say which module that is. Today:
  publish your components as a package and say in the model card which
  module to import.
- **`swap` scope.** `swap` replaces the process, the parameterization and
  the objective only. Today: change the default sampler with
  `model.config.sampler = to_config(sampler)` and the network or the
  representation by building a new model from an edited configuration.
