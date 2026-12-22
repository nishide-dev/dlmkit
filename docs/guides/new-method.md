# Try a new method from training

This guide takes an idea for a new method to a training run and one
evaluation number, using only DLMKit's public API. You write the component
your idea changes, put it into a small model built from a preset, train it
on the CPU for a few seconds, save and reload it, generate from it and
estimate its NELBO (negative evidence lower bound). Every code block on this page runs as written,
in order, like the cells of a notebook (the test-suite runs them).

The worked example changes the objective. Section 4 says what changes when
your idea is a sampler, a parameterization, a process, a schedule, a
network or an input besides the tokens, and what the closed sets of names
leave open; section 5 says how to share a model that holds your components,
and section 6 lists what you cannot do yet.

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
| The network | `DiffusionNetwork` (`dlmkit.models`) | a transformers model and its configuration | `reads_tokens`, `reads_time`, `vocab_size`, `capabilities`; optionally `state_type`, `state_inputs`, `cache_layer_types` |

The base classes' docstrings give the methods' signatures; the examples
below show the objective's, the sampler's and the network's in full.

Everything else comes from a preset. `mdlm_config`, `sedd_config`,
`udlm_config`, `duo_config`, `bd3lm_config`, `elf_config`, `flung_config`
and `llada_config` (in `dlmkit.models`) each take the network's size as keywords and replace
the network, the objective or the default sampler as a whole (`network=`,
`objective=`, `sampler=`); `mdlm_config`, `sedd_config`, `udlm_config` and
`duo_config` also take `schedule=`. Start from the preset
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
be short, not a published method; the capped loss is not the integrand of
MDLM's bound.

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
        if not max_weight > 0:
            raise ValueError(f"max_weight must be positive, got {max_weight!r}")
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
        if bool((t <= 0).any()):
            raise ValueError("the time sampler drew t <= 0; times must be positive")
        schedule = process.schedule
        alpha = schedule.alpha(t)
        # The weight divides by 1 - alpha(t), so it is undefined where alpha is 1.
        if bool((alpha >= 1).any()):
            raise ValueError(
                "alpha(t) >= 1 at a drawn time, where the weight "
                "-alpha'(t) / (1 - alpha(t)) is undefined"
            )
        state = model.process.corrupt(
            input_ids, t, attention_mask=attention_mask, generator=generator
        ).state
        state = keep_context(state, input_ids, target_mask)
        log_probs = model.predict(state).log_probs
        assert log_probs is not None  # guaranteed by requires_prediction
        weight = mdlm_weight(alpha, schedule.alpha_prime(t))
        weight = weight.clamp(max=self.max_weight)
        nll = masked_nll(log_probs, input_ids, state.x, process.mask_token_id, scored)
        loss = (weight * nll).sum() / num_tokens
        return LossOutput(loss=loss, metrics={"diffusion_loss": loss.detach()})
```

`metrics` is free-form: Lightning logs each entry as `train/<name>`, and
`model(...).metrics` returns it in a plain loop. The example checks its
argument (`max_weight > 0`) and the times drawn, with two separate checks.
Times at or below zero are refused, as `MDLMObjective` refuses them (a
`TimeSampler` you write may draw them). And `mdlm_weight` divides by
`1 - alpha(t)`, so the weight is undefined where `alpha(t) = 1`; a time
with `alpha(t) >= 1` (possible with a schedule you write) is refused too. A
real
objective should also refuse a batch with no scored token (the division
would give `nan`) and a valid position that holds the mask token, as
`MDLMObjective` does.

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
a `generator` so that the times and masks drawn are reproducible. The
assertion at the end is a smoke test, not a measure of quality: with five
seeds the mean loss of the last ten steps was 0.17 to 0.30 times that of the
first ten, and the test asks only for less than 0.75 times.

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
assert sum(losses[-10:]) < 0.75 * sum(losses[:10])  # a loose smoke test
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
registers it first, or share the model together with that module ...").
Here the class is defined in the same process. For a model you load
elsewhere, see [section 5](#5-share-a-model-that-holds-your-components).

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

The number available without downloads is an estimate of the NELBO of
absorbing (masked) diffusion: the task `MaskedLikelihoodBound` estimates, by
Monte Carlo over times and masks, the negative ELBO of held-out sequences
through the model's process and predictions, whatever objective trained it.
The NELBO itself is an upper bound on `-log p`; one estimate of it is not,
since it carries Monte Carlo error.

The model whose NELBO is estimated is the one that starts from all masks at
`t = 1` and reveals tokens by the continuous-time ancestral process of its
schedule, the network reading the model's own time. The number is not a
bound on the likelihood of a finite-step sampler, such as the
`ConfidenceUnmaskingSampler` above. The estimator needs a schedule with
`alpha(0) = 1` and `alpha(1) < 1`, and evaluates the model as trained. The
MDLM preset's schedule has `alpha(1) = 1e-3` (its `eps`): a token may then
stay clean at `t = 1` in the forward process, while every sampler starts
from all masks, so the estimator draws its masks from the forward process
conditioned on every position being masked at `t = 1`. The record keeps that
value as the metric `alpha_one`.

```python
from dlmkit.evaluation import MaskedLikelihoodBound, evaluate

held_out = cyclic_letters(32, torch.Generator().manual_seed(3)).tolist()
result = evaluate(
    reloaded,
    MaskedLikelihoodBound(held_out, num_time_samples=16, num_replicates=4),
    generator=torch.Generator().manual_seed(4),
)
# The NELBO estimate in nats per token, and the standard error of its
# replicates.
estimate = result.metrics["nelbo"]
standard_error = result.metrics["nelbo_standard_error"]
assert estimate >= 0 and standard_error >= 0
assert abs(result.metrics["alpha_one"] - 1e-3) < 1e-12
```

`nelbo_standard_error` is the spread of the `num_replicates` independent
replicates divided by their square root; each replicate draws
`num_time_samples` stratified times per sequence. The estimator is
heavy-tailed at small `t`, so the standard error describes the replicates
drawn, not a confidence interval; raise both counts (and the number of
held-out sequences) for a steadier number, and report them with it. With
`t_min > 0` the task estimates a truncated integral instead, reported as
`truncated_nelbo` (the truncated NELBO estimate), which is not a bound. The
data here has an entropy of `ln 8 / 16 ≈ 0.13` nats per token, so for any
model the expectation of this estimate, taken over the Monte Carlo draws and
over independently drawn held-out sequences, is at least that; on one fixed
set of sequences it need not be. The
estimator and its assumptions are described in
[Likelihood bound](../concepts/evaluation/likelihood-bound.md); for other
processes, see [What is not there yet](#6-what-is-not-there-yet).

A bound is a property of a generative model, not of the objective that
trained it, so the choice depends on the model you will sample from. The
task `DiscreteTimeLikelihoodBound` estimates the bound of the `T`-step chain
of an `InterpolatingAncestralSampler` with a given grid, for absorbing and
uniform diffusion. The sampler you pass defines what is estimated; the task
never generates with it, and generating with another sampler or grid draws
from another model. Its number is not comparable with `nelbo` (another
model) or across grids:

```python
from dlmkit.evaluation import DiscreteTimeLikelihoodBound
from dlmkit.samplers import InterpolatingAncestralSampler
from dlmkit.schedules import LinearTimeGrid

chain = InterpolatingAncestralSampler(LinearTimeGrid(16, t_end=0))
discrete = evaluate(
    reloaded,
    DiscreteTimeLikelihoodBound(
        held_out, sampler=chain, num_step_samples=4, num_replicates=2
    ),
    generator=torch.Generator().manual_seed(6),
)
# The estimate and its three terms, in nats per token; the prior term is 0
# under absorbing diffusion.
terms = ("prior", "diffusion", "reconstruction")
total = sum(discrete.metrics[f"discrete_time_nelbo/{term}"] for term in terms)
assert abs(total - discrete.metrics["discrete_time_nelbo"]) < 1e-9
assert discrete.metrics["num_steps"] == 16
```

Which number for which family:

| Model | Bound | Of which generative model |
|---|---|---|
| Absorbing diffusion with `log_probs` (MDLM, LLaDA, Dream) | `MaskedLikelihoodBound` (`nelbo`) | The continuous-time model from all masks |
| The same | `DiscreteTimeLikelihoodBound` (`discrete_time_nelbo`) | The chain of `InterpolatingAncestralSampler` on its grid |
| Block diffusion (BD3-LMs) | `MaskedLikelihoodBound(..., block_size=...)` | The block-by-block continuous-time model |
| Uniform diffusion with `log_probs` (D3PM, score entropy with a derived score) | `DiscreteTimeLikelihoodBound` | The chain of `InterpolatingAncestralSampler` on its grid (no continuous-time bound: it can be infinite) |
| A score network (SEDD), absorbing or uniform diffusion | `ScoreEntropyLikelihoodBound` (`score_entropy_nelbo`) | The continuous-time chain whose rates are the score, from the prior (what `AnalyticScoreSampler(final_step="to_zero")` approximates; not a finite grid or `final_step="denoise"`) |
| Gaussian embedding diffusion, ELF | None provided | Use `HeldOutBatchOneLoss` (below) and the generation metrics |

Each row is a bound on the likelihood of its own generative model. `nelbo`,
`discrete_time_nelbo` and `score_entropy_nelbo` are different quantities,
even for one network: compare a number only with the same metric of the
same estimator (and, for `discrete_time_nelbo`, the same grid), never across
rows. A truncated estimate (`t_min > 0`, the names starting with
`truncated_`) is not a bound and is compared with nothing above.

For any objective, including one with no likelihood estimate (a model the
table gives no bound for, or an objective that is not a bound), the
task `HeldOutBatchOneLoss` reports the objective itself on held-out
sequences: each sequence alone, as a batch of one, in evaluation mode,
`num_replicates` times with its own generators. It is not a likelihood, and
it is comparable only between models with the same objective configuration
on the same sequences in the same order. Here it reports the capped
objective of the reloaded model:

```python
from dlmkit.evaluation import HeldOutBatchOneLoss

loss = evaluate(
    reloaded,
    HeldOutBatchOneLoss(held_out, num_replicates=2),
    generator=torch.Generator().manual_seed(5),
)
# Weighted by each sequence's scored tokens; all sequences here have 16.
value = loss.metrics["batch_one_loss_token_weighted_mean"]
assert value >= 0 and loss.metrics["scored_tokens"] == 32 * LENGTH
assert loss.conditions["model"]["components"]["objective"]["config"] == {
    "type": "capped_mdlm",
    "max_weight": 5.0,
    "time_sampler": {
        "type": "uniform",
        "eps": 0.001,
        "low_discrepancy": True,
        "independent_strata": False,
    },
}
```

It costs one model call per sequence and replicate (64 here), whatever
`batch_size`; time a few calls before a large run. The definition, the two
weightings and what the number is not are in
[Evaluation](../concepts/evaluation/index.md#the-held-out-batch-one-loss).

To keep the number, write the record to a file. `result.to_json()` returns a
JSON string with the metrics and the conditions: the task and its arguments,
a hash of the in-memory examples, the generator's seed and a hash of its
state, the model's class, its number of parameters, a hash of its
configuration, its process, parameterization and objective in clear (their
registry configurations, the objective's time sampler included), the number
of parameter and buffer elements of each dtype, and the versions. By default
it does not identify the weights: pass `weights_sha256=True` to `evaluate`
to record a hash of the state dict, and save the checkpoint itself with
`save_pretrained`. The block below only shows the serialisation: it writes
into a temporary directory, which is deleted at the end of the block. In a
real run, write to a path of your own, next to the saved checkpoint.

```python
from pathlib import Path

with tempfile.TemporaryDirectory() as directory:
    Path(directory, "nelbo.json").write_text(result.to_json(), encoding="utf-8")
```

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

This sampler reveals the positions to generate in a random order, an equal
share per step, each drawn from the model's prediction (an illustration). It
takes prompts and left padding: both are fixed positions (`canvas.prompt_mask`
is True there), which it never writes, and it passes `canvas.attention_mask`
in every state so that padding is not attended to.

```python
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional import sample_categorical
from dlmkit.protocols import declared_guarantees
from dlmkit.registry import to_config
from dlmkit.samplers import Canvas, Sampler, SamplerOutput, SamplingModel
from dlmkit.types import DiffusionState


@register("random_order_unmasking")
class RandomOrderSampler(Sampler):
    """Reveal the positions to generate in a random order, an equal share
    per step, each drawn from the prediction. An illustration."""

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    supports_prompt = True  # generate() never writes a fixed position
    supports_padding = True  # ... and passes the canvas's attention mask

    def __init__(self, num_steps: int = 8) -> None:
        if isinstance(num_steps, bool) or not isinstance(num_steps, int):
            raise TypeError(f"num_steps must be an integer, got {num_steps!r}")
        if num_steps < 1:
            raise ValueError(f"num_steps must be at least 1, got {num_steps}")
        self.num_steps = num_steps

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
        process = cast(HasMaskingSchedule, model.process)
        shape = (canvas.batch_size, canvas.seq_len)
        x = canvas.place(
            model.process.sample_prior(shape, device=canvas.device, generator=generator)
        )
        # The positions to generate: all but the fixed ones (prompt, padding).
        masked = (
            torch.ones(shape, dtype=torch.bool, device=canvas.device)
            if canvas.prompt_mask is None
            else ~canvas.prompt_mask
        )
        free = masked.sum(-1)
        for step in range(self.num_steps):
            remaining = masked.sum(-1)
            # The time at which training masked this fraction of the positions.
            t = process.schedule.time_at_masked_fraction(remaining / free)
            state = DiffusionState(x=x, t=t, attention_mask=canvas.attention_mask)
            log_probs = model.predict(state).log_probs
            assert log_probs is not None  # guaranteed by requires_prediction
            # Draw only at masked positions, where zero_mask_probability holds.
            draws = x.clone()
            draws[masked] = sample_categorical(log_probs[masked], generator=generator)
            # Rank the masked positions at random; reveal the first ones.
            scores = torch.rand(shape, device=canvas.device, generator=generator)
            rank = scores.masked_fill(~masked, 2.0).argsort(-1).argsort(-1)
            count = torch.ceil(remaining / (self.num_steps - step))
            reveal = masked & (rank < count[:, None])
            x = torch.where(reveal, draws, x)
            masked = masked & ~reveal
        return SamplerOutput(tokens=x, nfe=self.num_steps)


# Two prompts of different lengths, left-padded with token 0.
prompts = torch.tensor([[0, 3, 4], [5, 6, 7]])
out = reloaded.generate(
    sampler=RandomOrderSampler(num_steps=8),
    prompt_ids=prompts,
    attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
    seq_len=LENGTH,
    generator=torch.Generator().manual_seed(5),
)
assert torch.equal(out.tokens[:, :3], prompts)  # prompt and padding kept
assert not bool((out.tokens == LETTERS).any())  # no mask token left

# Make it the model's default sampler; save_pretrained saves the choice.
reloaded.config.sampler = to_config(RandomOrderSampler(num_steps=8))
```

The library's checks before `generate` refuse what this sampler cannot
take: padding whose token is the mask token, a prompt token out of the
vocabulary, a parameterization without the guarantee. A sampler that does
not handle fixed positions leaves `supports_prompt` and `supports_padding`
False, and the calls with a prompt or padding are refused.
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
mask token, which `ConfidenceUnmaskingSampler` requires; `"positionwise"`:
each position predicted from itself alone, which the cache of a clean prefix
requires, and which a subclass that overrides `forward` must declare again). Put it in with
`model.swap(parameterization=...)`; a preset has no keyword for it
([Preset keywords](../concepts/model.md#preset-keywords) lists the keywords
each preset takes).
[Model structure](../concepts/model.md#prediction-and-loss) says how
`predict` applies it.

### A new forward process or schedule

A schedule alone is the small change: subclass
`dlmkit.schedules.InterpolatingSchedule`, write `alpha(t)` and
`alpha_prime(t)`, register it, and pass it as `schedule=` to `mdlm_config` (or
`MaskedDiffusion(schedule, mask_token_id)` to `model.swap(process=...)`).
Write `alpha` continuous and non-increasing on `[0, 1]`: samplers find the
time of a partly masked state with its inverse, `time_at_masked_fraction`.
Keep `alpha(t) < 1` at every time the objective draws in training: MDLM's
weight divides by `1 - alpha(t)` and is undefined where `alpha(t) = 1`, as
at a positive time where a schedule stays at 1 (`MDLMObjective` refuses
only `t <= 0`; the objective in section 2 refuses `t <= 0` and, separately,
`alpha(t) >= 1`).
The consumers that take any masking schedule then use it:
`MDLMObjective`, `BlockDiffusionObjective`, `MaskedAncestralSampler`,
`ConfidenceUnmaskingSampler`, `BlockDiffusionSampler` and the likelihood
estimator (which also needs `alpha(0) = 1` and `alpha(1) < 1`). The
components of the discrete family that rely on the log-linear schedule's
closed forms refuse it at assembly or when sampling starts:
`D3PMObjective`, `ScoreEntropyObjective`, `InterpolatingAncestralSampler`
and `AnalyticScoreSampler`. With a SEDD- or D3PM-style method, replace the
objective and the sampler as well.

A new process is more work. Subclass `dlmkit.processes.GenerativeProcess`,
write `corrupt` (returning a `dlmkit.types.CorruptionOutput`) and
`sample_prior`, give it `vocab_size` and, for a masking process,
`mask_token_id`, and declare `capabilities`. The built-in objectives and
samplers are written for a family (they require protocols such as
`HasMaskingSchedule` or `HasInterpolatingMarginal` from `dlmkit.protocols`);
if your process does not satisfy one, expect to write the objective and the
sampler with it, and the evaluation (section 6).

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
[Calling a network](../concepts/model.md#calling-a-network). The inherited
`_init_weights` calls a module's own `reset_parameters`; when transformers
calls it, during construction and loading, follows its initialisation flags
(the same page describes the check). What that method writes is up to you. Call the initialisation functions on the parameters
themselves, as `nn.init.<name>(self.weight, ...)` or
`transformers.initialization.<name>(self.weight, ...)`: when the method runs
at loading and writes a weight the checkpoint did provide, a direct in-place
write, or an init function imported by name into your module, overwrites it.
In the ordinary `from_pretrained` path, a weight the checkpoint lacks holds
uninitialised memory unless a rule called at loading writes it. For a
parameter that no `reset_parameters` writes (one registered on the network
itself, or on a module without that method), follow transformers'
convention: override `_init_weights`, call `super()._init_weights(module)`
first so that the call of `reset_parameters` stays, and write the parameter
with a function of `transformers.initialization` in a branch keyed on the
module that registers it (not on a parent without parameters of its own,
whose rule is not called); write a non-persistent buffer there too. The same
page shows an example, says what was checked, and describes the two
comparisons of transformers' common model tests, which the built-in models
pass (apart from the attention and feed-forward weights of ELF's nested T5
encoder) and which can be run
on your network.
To change the network of an existing model, build a new model from a configuration with the new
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

### A method without a time

A state always carries a time: `DiffusionState.t` must be a tensor of one of
the accepted shapes (a single time, one per row, or one per position),
otherwise it raises `TypeError` or `ValueError`. A method that draws no time
(every scored position fully masked, as in set diffusion) passes 1 for each
row; this is a convention, which nothing enforces. Such a method is meant
for a network that does not read the time, one whose `reads_time` is False
(the LLaDA, Dream and Nemotron-Labs-Diffusion ports, and a DDiT without time
conditioning). A time-conditioned network sees that fixed time, which makes
it a model at `t = 1`, not a network without time conditioning. An
objective's `check` receives only the process, the representation and the
parameterization, so it cannot see the network; a sampler can refuse such a
network in an override of `Sampler.check(model)` that calls
`super().check(model)` and raises `IncompatibleComponentsError` when
`model.network.reads_time` is True. `examples/set_diffusion.py` follows the
convention and states what it assumes about the time.

### An input besides the tokens

A method conditioned on something per row (a class label, a guidance
signal) passes it to the network in a subclass of `DiffusionState`: the
network and the objective name that class as `state_type`, and the network's
`state_inputs` maps a network argument to a state field. In training, the
model's `forward` passes a keyword it does not name itself (`label=...`) to
the objective, whose `forward` names it as a parameter; a keyword the
objective does not name is refused with `TypeError`. So the batch key reaches
the objective through `Trainer` and the Lightning module too.
[Train a conditional method](conditioning.md) is a worked class-conditional
example: the four parts, training with a plain loop, `Trainer` and
Lightning, prediction, a sampler, and saving.

Self-conditioning (the network's previous estimate of the clean data, one
entry per position) does not need a state subclass: `DiffusionState` has the
field `self_condition` (`[B, L, ...]`, `None` when there is no previous
estimate), and `predict` passes it as the keyword `self_condition` to a
network that declares the capability `"self_condition"` on the class that
defines `forward`, and refuses it for any other network. The trailing shape
and meaning are the network's. The objective makes the first pass that gives
the estimate, and the sampler keeps the previous call's estimate in its own
run state (within the call of a loop, or in a step form's state that
`set_timesteps` resets). ELF works this way.

A network that takes a second time (a flow map, which jumps from the
state's time to a target time) reads it from the field `target_time` in the
same way: `predict` passes it as the keyword `target_time` to a network that
declares the capability `"target_time"`. The field has a meaning only at the
positions whose time is positive, and the declaring network must depend on
nothing of it at the positions of time 0
([The target time](../concepts/attention-structure.md#the-target-time)).
A network over a continuous state that also reads the token ids of its
clean positions, or that is conditioned on the log signal-to-noise ratio
instead of the time, reads them from the fields `clean_tokens` and
`log_snr` with the capabilities of the same names. The first has a meaning
only at the positions whose time is 0, the second only at those whose time
is positive, and the network must depend on nothing of either elsewhere
([The clean tokens and the log-SNR](../concepts/attention-structure.md#the-clean-tokens-and-the-log-snr)).

### Extension points

The names that declarations use are closed sets: the fields of
`dlmkit.types.Prediction` (`log_probs`, `x0`, `log_score`, `logits`), the
capabilities (`dlmkit.protocols.NETWORK_CAPABILITIES` and
`PROCESS_CAPABILITIES`) and the guarantees (`"zero_mask_probability"`,
`"positionwise"`). An
unknown name raises `ValueError`. They stay closed because the library acts
on each name: a capability decides what `predict` passes to the network and
what `corrupt` receives, and a field or a guarantee is what the checks at
assembly compare. So the model can refuse an incompatible combination when
it is assembled, and a misspelt name (`requires_prediction = ("log_prob",)`)
is refused there instead of failing later. What a method needs beyond these
names goes through four extension points that work today:

- **A protocol of your own in `requires`.** An objective's (or a
  parameterization's, or a sampler's) `requires` takes any protocol class,
  not only those of `dlmkit.protocols`. The process is checked against its
  methods and annotated attributes at assembly, and one that lacks them is
  refused with `IncompatibleComponentsError` naming the protocol and what is
  missing. This is how to require something new of a process (an insertion
  rate, say): a new capability name is refused at assembly, whatever the
  objective ([Attention structure and time](../concepts/attention-structure.md)).
- **A state subclass for extra network inputs.** `state_type` and
  `state_inputs`, as in the previous section. The model checks at assembly
  that the network and the objective name the same class. The built-in
  objectives and samplers build plain `DiffusionState`s, so with such a
  network you write the objective and the sampler as well.
- **A subclass of `Prediction` for a further output.** A parameterization
  may return a subclass of `Prediction` with a further field (a planner's
  per-position logit, say); `predict` returns it as it is, `has` counts the
  field, and your objective and sampler read it. The network carries the
  further output as extra channels of `logits`: the model compares the
  network's `vocab_size` attribute with the process, not the width of the
  logits. The limits:
  - `predict` passes the parameterization the network output's `logits`
    only; other fields of a subclass of `NetworkOutput` do not reach it.
    That is why the further output is packed into `logits`, whose meaning
    then goes beyond vocabulary logits.
  - The field's name cannot be declared: in `provides` or
    `requires_prediction` it raises `ValueError` (the declared names stay
    those of the base class). So the declarations do not catch a
    parameterization that does not fill it: `model.swap(parameterization=
    SUBSParameterization())` on such a model is accepted, and the objective
    fails in training with `AttributeError` when it reads the field. This
    follows from carrying the output outside the declared names, not from
    `swap`; the next point is the remedy.
  - `forward(..., timestep=...)` returns the base fields only (its output
    class has no other), so read the further field with `model.predict`.
- **An override of `check`.** What the declarations cannot express goes in
  an override of the objective's `check(*, process, representation,
  parameterization)` that calls `super().check(...)` first and raises
  `IncompatibleComponentsError`. It runs at assembly and on every swap, and a
  refused swap changes nothing: an objective that reads a further field
  refuses any parameterization other than the one that returns it. A
  sampler's `check(model)` runs when sampling starts (the sampler above
  checks a guarantee this way). A property that no guarantee name expresses
  is checked the same way, since an unknown guarantee name is refused.

### Train with Trainer or Lightning

The model built above is a transformers model with the loss inside
`forward`, so it trains with transformers' `Trainer` (extra `accelerate`)
and with Lightning's `dlmkit.training.DiffusionLanguageModule` (extra
`lightning`) as any preset does: build it with your component and pass it
in. [Data and training](../concepts/data-and-training.md) has an example of
each, with `DiffusionLanguageModelCollator`, the seeding callbacks and the
moving average of the weights
([`Trainer`](../concepts/data-and-training.md#batches-and-the-collator),
[Lightning](../concepts/data-and-training.md#lightning-extra-lightning)),
and describes batches, context positions and randomness. With the Lightning
module, your objective's metrics are logged as `train/<name>` and
`val/<name>`, and the optimizer is `"adamw"` or `"muon"`; for another,
override `configure_optimizers` in a subclass. To run evaluation tasks
(such as `HeldOutBatchOneLoss` or a likelihood bound) on a schedule while
training, add `dlmkit.training.EvaluationCallback` (Lightning) or
`EvaluationTrainerCallback` (`Trainer`); see
[Evaluation during training](../concepts/evaluation/index.md#evaluation-during-training).

## 5. Share a model that holds your components

`config.json` holds your components' registered names and arguments and
your network's `model_type`, not their code. A process that loads the model
must know the classes first. There are two supported ways:

- **Import your module first.** Put your components and your network in a
  package that whoever loads the model installs, and import it before
  `DiffusionLanguageModel.from_pretrained` (as in
  [Save and reload](#save-and-reload)). Say in the model card which module
  to import. Nothing is copied with the checkpoint, and no code runs from it.
- **Ship the code with the checkpoint**, with transformers' own custom-code
  mechanism, used as it is. Your module subclasses the composed model and
  its configuration and registers both for transformers' Auto classes;
  `save_pretrained` then copies the module next to the weights and writes
  `auto_map` in `config.json`, and another process loads the model with
  `AutoModel.from_pretrained(directory, trust_remote_code=True)` without
  installing or importing anything of yours. DLMKit adds nothing to this
  mechanism. The rest of this section shows it.

Everything that the copied code must define goes into one module: your
components, your network with its registration, and the two subclasses. The
configuration subclass gets its own `model_type` and an explicit `__init__`
that calls the parent's. Here the module is written to a temporary
directory so that the example runs as it is; yours is an ordinary file.

```python
import os
import pathlib

MODULE = '''\
"""A user's method, shared with transformers' custom-code mechanism."""

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.models import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    DiffusionNetwork,
    NetworkOutput,
)
from dlmkit.objectives import MDLMObjective
from dlmkit.registry import register


class MixerConfig(PreTrainedConfig):
    model_type = "shared_mixer"

    def __init__(self, vocab_size: int = 9, hidden_size: int = 32, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        super().__init__(**kwargs)


class Mixer(DiffusionNetwork):
    config_class = MixerConfig
    reads_time = False
    capabilities = ()

    def __init__(self, config: MixerConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.mix = nn.Linear(config.hidden_size, config.hidden_size)
        self.head = nn.Linear(config.hidden_size, config.vocab_size)
        self.post_init()

    def forward(self, input_ids=None, timestep=None, attention_mask=None, **kwargs):
        h = self.embed(input_ids)
        pooled = h.mean(1, keepdim=True)
        return NetworkOutput(logits=self.head(torch.relu(h + self.mix(pooled))))


AutoConfig.register("shared_mixer", MixerConfig, exist_ok=True)
AutoModel.register(MixerConfig, Mixer, exist_ok=True)


@register("shared_scaled_mdlm")
class ScaledMDLMObjective(MDLMObjective):
    """MDLM's loss multiplied by a constant."""

    def __init__(self, scale: float = 1.0, normalization: str = "token") -> None:
        super().__init__(normalization=normalization)
        self.scale = scale

    def forward(self, model, input_ids, attention_mask=None, **kwargs):
        out = super().forward(model, input_ids, attention_mask, **kwargs)
        out.loss = out.loss * self.scale
        return out


class SharedDLMConfig(DiffusionLanguageModelConfig):
    model_type = "shared_dlm"

    def __init__(self, **kwargs):
        # Without an __init__ of its own, transformers turns the subclass
        # into a dataclass that skips the parent's __init__.
        super().__init__(**kwargs)


class SharedDLM(DiffusionLanguageModel):
    config_class = SharedDLMConfig


SharedDLMConfig.register_for_auto_class()
SharedDLM.register_for_auto_class("AutoModel")
'''

workspace = tempfile.TemporaryDirectory()
code = pathlib.Path(workspace.name, "code")
code.mkdir()
(code / "shared_method.py").write_text(MODULE)
```

Save the model in a process that imports your module: build it from a
preset's configuration, as before, and call `save_pretrained`. Load it in
another process that does not: `AutoModel.from_pretrained` reads `auto_map`
and imports the copied file. Both scripts print a generation under the same
fixed generator. Here they run as subprocesses of this page, so that the
page itself imports and registers nothing of the module; in practice they
are two separate programs, often on different machines.

```python
import subprocess
import sys

SAVE = """
import sys

import torch

import shared_method
from dlmkit.models import mdlm_config

base = mdlm_config(
    network=shared_method.MixerConfig(vocab_size=9),
    objective=shared_method.ScaledMDLMObjective(scale=0.5),
)
torch.manual_seed(0)
model = shared_method.SharedDLM(shared_method.SharedDLMConfig(**base.to_dict()))
model.save_pretrained(sys.argv[1])
"""

LOAD = """
import sys

from transformers import AutoModel

model = AutoModel.from_pretrained(sys.argv[1], trust_remote_code=True)
"""

GENERATE = """
import torch

from dlmkit.samplers import ConfidenceUnmaskingSampler

out = model.generate(
    sampler=ConfidenceUnmaskingSampler(num_steps=4),
    batch_size=2,
    seq_len=8,
    generator=torch.Generator().manual_seed(0),
)
print(type(model).__name__, type(model.objective).__name__, out.tokens.tolist())
"""

checkpoint = pathlib.Path(workspace.name, "checkpoint")
environment = {
    **os.environ,
    # The saving process finds the module as an installed one would be found.
    "PYTHONPATH": str(code),
    # transformers copies the module into its module cache to import it.
    "HF_MODULES_CACHE": str(pathlib.Path(workspace.name, "modules")),
}
saved = subprocess.run(
    [sys.executable, "-c", SAVE + GENERATE, str(checkpoint)],
    env=environment, capture_output=True, text=True, check=True,
)  # fmt: skip
assert sorted(os.listdir(checkpoint)) == [
    "config.json",
    "model.safetensors",
    "shared_method.py",
]

del environment["PYTHONPATH"]  # the loading process cannot import it
loaded = subprocess.run(
    [sys.executable, "-c", LOAD + GENERATE, str(checkpoint)],
    env=environment, capture_output=True, text=True, check=True,
)  # fmt: skip
assert loaded.stdout.startswith("SharedDLM ScaledMDLMObjective ")
assert loaded.stdout == saved.stdout
workspace.cleanup()
```

`config.json` now also holds
`"auto_map": {"AutoConfig": "shared_method.SharedDLMConfig", "AutoModel": "shared_method.SharedDLM"}`.
transformers copies the module into its module cache (`HF_MODULES_CACHE`,
under `HF_HOME` by default) and imports it from there; the example points
the cache into the temporary directory so that it leaves nothing behind.
The loaded model is a `SharedDLM` whose classes come from the copied file;
in the tests its weights, its `predict` output and a generation under a
fixed generator are bit-for-bit those of the saving process, and a model
loaded this way saves and loads again in the same way.

**Trust.** This uses transformers' trust boundary unchanged. When custom
code is needed, transformers can execute it if the caller passes
`trust_remote_code=True`, or if the caller leaves the argument unset and
approves the interactive prompt. Inspect the code before allowing it to
run. `DiffusionLanguageModel.from_pretrained` itself never follows
`auto_map` and runs no code from a checkpoint
([Loading](../models/loading.md#reading-a-publishers-checkpoint-with-from_pretrained));
loading with the custom code is transformers' `AutoModel.from_pretrained`.

What the tests observed with transformers 5.26.0 (the version in the lock),
each in a fresh process that had not imported the user's module:

- **`trust_remote_code` left unset**: transformers asks "Do you wish to run
  the custom code? [y/N]", reading the answer from standard input, twice in
  one `AutoModel.from_pretrained` (once for the configuration class, once
  for the model class). With both answered `y`, the code runs and the model
  loads as above. With an answer `n`, or when no answer can be read (standard
  input closed), it raises `ValueError` ("... contains custom code which
  must be executed to correctly load the model ... Please pass the argument
  `trust_remote_code=True` to allow custom code to be run."). The tests
  answer through standard input, not a terminal.
- **`trust_remote_code=False`**: the same `ValueError`, without asking.
- **`DiffusionLanguageModel.from_pretrained(checkpoint)`** raises
  `ValueError` ("config.json has model_type 'shared_dlm' ..., which DLMKit
  does not read"), with or without `trust_remote_code=True`. Load with
  `AutoModel`, or, in a process that has imported your module, with
  `SharedDLM.from_pretrained(checkpoint)` (a subclass reads checkpoints of
  its own configuration's `model_type`).
- **Keep a `model_type` of your own.** A configuration subclass that keeps
  DLMKit's `model_type` is saved with `auto_map` too, but transformers
  prefers a class registered locally for a `model_type` over `auto_map`:
  once `dlmkit.models` has been imported, DLMKit's class is used, the copied
  module is never imported, and loading fails at your network with
  `ValueError` ("the network configuration has model_type ..., for which no
  configuration class is registered with transformers' AutoConfig ...").
- **Write the configuration's `__init__`.** Without one, the nested network
  configuration stays a dict and building the model raises `ValueError`
  ("Unrecognized configuration class <class 'dict'> for this kind of
  AutoModel").
- **Do not import your original module after loading the copy** in the same
  process: both register the same component names from different modules,
  and the import raises `ValueError` ("the Objective name '...' is already
  registered for transformers_modules....").
- **Registering only the network** for the Auto classes copies nothing:
  transformers copies the code of the model being saved, not of the models
  nested in it. The checkpoint holds `config.json` and `model.safetensors`
  only, and loading raises the `ValueError` about the network's
  `model_type` above.
- **Classes defined in `__main__`** (a notebook, or a script run directly)
  are not copied: transformers logs "We can't save the code defining ... as
  it's been defined in `__main__`", writes no `auto_map`, and loading raises
  `ValueError` ("The checkpoint you are trying to load has model type ...
  but Transformers does not recognize this architecture.").
- Saving a model loaded this way also writes a `generation_config.json`
  (the reason was not looked into).

Not verified: loading custom code from a Hub repository (only local
directories were tried, offline), other transformers versions than 5.26.0,
and a module that imports sibling files (only one file was tried).

## 6. What is not there yet

These are the limits you will meet, with what to do today.

- **An evaluation number for a model without a bound.** The bounds cover
  absorbing diffusion (`MaskedLikelihoodBound`, `DiscreteTimeLikelihoodBound`),
  uniform diffusion with `log_probs` (`DiscreteTimeLikelihoodBound`) and
  score networks (`ScoreEntropyLikelihoodBound`, the continuous-time chain of
  the score); Gaussian embedding diffusion and ELF have none here, and
  an objective cannot supply its own bound. Generative
  perplexity (`dlmkit.evaluation.generative_perplexity`) needs a loaded,
  pinned scorer (`load_scorer`; the default pin is GPT-2 Large, read from
  the Hub cache or from a local directory holding the pinned files). Today:
  report your objective itself on held-out data with `HeldOutBatchOneLoss`
  (not a likelihood; see [Compute one number](#compute-one-number)), or
  write the NELBO estimator for your process yourself. `UnconditionalGeneration(..., scorer=None)` runs with
  any sampler and gives only the unigram entropy of the samples, a check of
  diversity, not of quality ([Evaluation](../concepts/evaluation/index.md)).
- **Training glue.** There is no ready training script with validation and
  records. Today: write the loop (section 2) or use `Trainer` or Lightning.
  For a run that resumes exactly, `Trainer` needs nothing more; with
  Lightning, pass `dlmkit.data.ShuffledBatches` as the training loader
  ([Resumable training](../concepts/data-and-training.md#resumable-training)).
- **User networks.** Writing one works as shown in section 4, but the
  library has no helper for the transformers registration, and the layers
  the built-in networks share (`BackboneNetwork`'s embedding and output
  head) are private. Today: write the layers yourself with torch.
- **Closed sets of names.** The fields of `Prediction`, the network and
  process capabilities (`dlmkit.protocols.NETWORK_CAPABILITIES`,
  `PROCESS_CAPABILITIES`) and the guarantee names are fixed; an unknown name
  raises `ValueError`. Today: use the extension points of section 4 (a
  protocol of your own, a state subclass, a subclass of `Prediction`
  carried in `logits`, an override of `check`), with the limits listed
  there.
- **Naming the module to import.** `config.json` holds only the
  registered names, so the error for an unknown name or network
  `model_type` does not say which module defines it. Today: name the module
  in the model card, or ship the code with the checkpoint
  ([section 5](#5-share-a-model-that-holds-your-components)).
- **`swap` scope.** `swap` replaces the process, the parameterization and
  the objective only. Today: change the default sampler with
  `model.config.sampler = to_config(sampler)` and the network or the
  representation by building a new model from an edited configuration.
