# Try a new method from training

This guide takes an idea for a new method to a training run and one
evaluation number, using only DLMKit's public API. You write the component
your idea changes, put it into a method built from a preset, train a small
network with it on the CPU for a few seconds, save and reload the network, generate from it and
estimate its NELBO (negative evidence lower bound). Every code block on this page runs as written,
in order, like the cells of a notebook (the test-suite runs them).

The worked example changes the objective. Section 4 says what changes when
your idea is a sampler, a parameterization, a process, a schedule, a
network or an input besides the tokens, and what the closed sets of names
leave open; section 5 says how to share a model that holds your components,
and section 6 lists what you cannot do yet.

The page says how, not why. For the reasons behind the rules it follows, see
[Components](../concepts/index.md#components), [Registry](../concepts/registry.md)
and [Models and methods](../concepts/methods.md).

## 1. Decide which component your idea changes

The model is a network. Outside it, the method is a forward process (with its
schedule), a parameterization and an objective, and a sampler generates. Find the
row that matches your idea. The base classes are public names; "declare"
lists the class attributes the method, its binding to the network and the
samplers check before anything runs.

| Your idea changes | Subclass | You write | You declare |
|---|---|---|---|
| The training loss: a weighting, an estimator, what is noised | `Objective` (`dlmkit.objectives`) | `forward`, returning a `LossOutput` | `requires`, `requires_prediction`; optionally `requires_representation`, `requires_network`, `requires_process` |
| How times are drawn in training | `TimeSampler` (`dlmkit.schedules`) | `sample` | nothing |
| The noise schedule `alpha(t)` | `InterpolatingSchedule` (`dlmkit.schedules`) | `alpha`, `alpha_prime` | nothing |
| How sequences are generated | `Sampler` (`dlmkit.samplers`) | `generate`, returning a `SamplerOutput` | `requires`, `requires_prediction`, `supports_prompt`, `supports_padding`; optionally `requires_network`, `requires_process` |
| What the network's output means | `Parameterization` (`dlmkit.parameterizations`) | `forward`, returning a `Prediction` | `provides`, `requires`, `guarantees` |
| How data is corrupted | `GenerativeProcess` (`dlmkit.processes`) | `corrupt`, `sample_prior` | `capabilities`, and what the protocols your objective and sampler require ask for (such as `HasMaskingSchedule` in `dlmkit.protocols`) |
| The network | `DiffusionPreTrainedModel` (`dlmkit.models`) | a transformers model and its configuration | `reads_tokens`, `reads_time`, `vocab_size`, `capabilities`; optionally `state_type`, `state_inputs`, `cache_layer_types` |

The base classes' docstrings give the methods' signatures; the examples
below show the objective's, the sampler's and the network's in full.

Everything else comes from a preset: a function of `dlmkit.methods` that
returns the method of a published model family
([The presets](../concepts/methods.md#the-presets)). Several take a component
as a keyword (`objective=` in `mdlm_method`, `llada_method`, `elf_method` and
others; `schedule=` in `mdlm_method`, `sedd_method`, `udlm_method` and
`duo_method`), and `method.swap(...)` replaces the process, the
parameterization or the objective of any of them. Start from the preset
closest to your method and replace one part.

Register each component you write with
`@dlmkit.registry.register("name")`, and store every constructor argument
in an attribute of the same name as a JSON value (numbers, strings, lists,
dicts, `None`) or another registered component. Then `dlmkit.registry.to_config`
writes it as its name and arguments and `from_config` builds it again
([Registry](../concepts/registry.md) has the full contract), and evaluation
records hold that form. A method also takes a component that is not
registered; the record then names its class only, without its arguments.

## 2. A worked example: a new objective

The idea used here: MDLM's loss weights each masked token's negative
log-likelihood by `-alpha'(t) / (1 - alpha(t))`, which grows like `1 / t` at
small `t`; cap that weight at a constant. This is an illustration chosen to
be short, not a published method; the capped loss is not the integrand of
MDLM's bound.

### Write the component

An objective draws times, corrupts the data with `model.process`, predicts
with `model.predict(state)` and returns a `LossOutput`. The `model` it receives
is the network bound to the method. It never calls the
network itself. The helpers from `dlmkit.objectives` handle context positions (the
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
`method.loss(...).metrics` returns it in a plain loop. The example checks its
argument (`max_weight > 0`) and the times drawn, with two separate checks.
Times at or below zero are refused, as `MDLMObjective` refuses them (a
`TimeSampler` you write may draw them). And `mdlm_weight` divides by
`1 - alpha(t)`, so the weight is undefined where `alpha(t) = 1`; a time
with `alpha(t) >= 1` (possible with a schedule you write) is refused too. A
real
objective should also refuse a batch with no scored token (the division
would give `nan`) and a valid position that holds the mask token, as
`MDLMObjective` does.

<a id="put-it-into-a-model"></a>

### Put it into a method

Pass it to the preset. The method checks its components when it is built (a
process without a mask token, for example, raises
`IncompatibleComponentsError`), and `method.bind(model)` checks them against
the network, as does every loss.

```python
from dlmkit.methods import mdlm_method
from dlmkit.models import MDLM, MDLMConfig

LETTERS, LENGTH = 8, 16  # token ids 0..7; the mask token is id 8


def cyclic_letters(batch: int, generator: torch.Generator) -> Tensor:
    """Strings that cycle through the 8 letters from a random one."""
    start = torch.randint(0, LETTERS, (batch, 1), generator=generator)
    return (start + torch.arange(LENGTH)) % LETTERS


torch.manual_seed(0)  # the network's initial weights
model = MDLM(
    MDLMConfig(
        vocab_size=LETTERS + 1,
        hidden_dim=64,
        n_blocks=2,
        n_heads=4,
        cond_dim=32,
        model_length=LENGTH,
        dropout=0.0,
    )
)
method = mdlm_method(
    mask_token_id=LETTERS, objective=CappedMDLMObjective(max_weight=10.0)
)
```

### Train

`method.loss(model, batch)` computes the loss, so a plain torch loop is enough. Pass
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
    batch = {"input_ids": cyclic_letters(32, data)}
    output = method.loss(model, batch, generator=draws)
    optimizer.zero_grad()
    output.loss.backward()
    optimizer.step()
    losses.append(output.loss.item())
assert sum(losses[-10:]) < 0.75 * sum(losses[:10])  # a loose smoke test
```

The same model and method train without changes with `DiffusionTrainer`,
DLMKit's subclass of transformers' `Trainer`, or with Lightning
(`DiffusionModule`). transformers' own `Trainer` does not train them: the
model's `forward` does not compute the diffusion loss, the method does. See [Train with Trainer or Lightning](#train-with-trainer-or-lightning).

### Swap a component

`method.swap(...)` returns a new method with another process, parameterization
or objective. The new combination is checked; if it does not fit, no method is
returned. The network keeps its weights, and is used with either method.

```python
method = method.swap(objective=CappedMDLMObjective(max_weight=5.0))
assert method.objective.max_weight == 5.0
```

### Save and reload

```python
import tempfile

with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    reloaded = MDLM.from_pretrained(directory)
probe = {"input_ids": cyclic_letters(4, torch.Generator().manual_seed(7))}
assert torch.equal(
    method.loss(reloaded, probe, generator=torch.Generator().manual_seed(8)).loss,
    method.loss(model, probe, generator=torch.Generator().manual_seed(8)).loss,
)
```

`save_pretrained` writes the network's configuration and weights and nothing
of the method: the process that loads the model builds the method again with
your code. To keep the components' names and arguments beside the weights,
write them yourself:

```python
from dlmkit.registry import from_config, to_config

written = to_config(method.objective)
assert written["type"] == "capped_mdlm" and written["max_weight"] == 5.0
assert isinstance(from_config(written), CappedMDLMObjective)
```

`from_config` needs the module that registers the class imported first;
otherwise it raises `ComponentConfigError`. To give a network of your own and
its method to someone else, see
[section 5](#5-share-a-model-that-holds-your-components).

### Generate

`sampler.sample(model, method=method, ...)` takes the model and the method, and
binds them. The sampler of MDLM's preset,
`mdlm_sampler()`, takes 1,001 model calls, so use a faster one here. A prompt
keeps its tokens fixed.

```python
from dlmkit.samplers import ConfidenceUnmaskingSampler

sampler = ConfidenceUnmaskingSampler(num_steps=7)  # 14 free positions, 2 per step
out = sampler.sample(
    reloaded,
    method=method,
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
through the method's process and the model's predictions, whatever
objective trained the network.
The NELBO itself is an upper bound on `-log p`; one estimate of it is not,
since it carries Monte Carlo error.

The model whose NELBO is estimated is the one that starts from all masks at
`t = 1` and reveals tokens by the continuous-time ancestral process of its
schedule, the network reading the model's own time. The number is not a
bound on the likelihood of a finite-step sampler, such as the
`ConfidenceUnmaskingSampler` above. The estimator needs a schedule with
`alpha(0) = 1` and `alpha(1) < 1`, and evaluates the model as trained. The
schedule of `mdlm_method` has `alpha(1) = 1e-3` (its `eps`): a token may then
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
    method=method,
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
    method=method,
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
    method=method,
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
registration: the name now builds the new class. A method built before still
holds a component of the old class. It goes on working with the old code, but
`to_config` refuses to write that component, since it would be read back as
the new class (`ComponentConfigError`, "... was redefined and the name
'capped_mdlm' now builds the new definition ..."), and an evaluation record
names its class without its arguments. Build the component again from the
current class and swap it in; the network and its weights are not touched.

```python
method = method.swap(objective=CappedMDLMObjective(max_weight=5.0))
```

## 4. Variations

### A new sampler

Subclass `dlmkit.samplers.Sampler` and write `generate(model, canvas, *,
generator)`, whose `model` is the bound model. `sampler.sample(model,
method=method, ...)` binds the two, checks the arguments, the generator, your
declarations and the canvas, switches the model and the method to evaluation mode
without gradients, and then calls `generate` with a `Canvas`: `batch_size`,
`seq_len`, `device`, and the prompt as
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
out = RandomOrderSampler(num_steps=8).sample(
    reloaded,
    method=method,
    prompt_ids=prompts,
    attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
    seq_len=LENGTH,
    generator=torch.Generator().manual_seed(5),
)
assert torch.equal(out.tokens[:, :3], prompts)  # prompt and padding kept
assert not bool((out.tokens == LETTERS).any())  # no mask token left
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
`method.swap(parameterization=...)`; a preset has no keyword for it.
[The networks](../concepts/model.md#prediction-and-loss) says how
`predict` applies it.

### A new forward process or schedule

A schedule alone is the small change: subclass
`dlmkit.schedules.InterpolatingSchedule`, write `alpha(t)` and
`alpha_prime(t)`, register it, and pass it as `schedule=` to `mdlm_method` (or
`MaskedDiffusion(schedule, mask_token_id)` to `method.swap(process=...)`).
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
closed forms refuse it when the method is built or when sampling starts:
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
Subclass `dlmkit.models.DiffusionPreTrainedModel`, take the common call
`(input_ids=None, timestep=None, attention_mask=None, *, latents=None, ...)`
and return a `dlmkit.models.DiffusionModelOutput` whose `logits` are `[B, L, V]`.
Bind any method that fits to it. Registering the pair with transformers'
`AutoConfig` and `AutoModel` lets `AutoModel.from_pretrained` read it:

```python
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.models import DiffusionModelOutput, DiffusionPreTrainedModel


class PooledMLPConfig(PreTrainedConfig):
    model_type = "pooled_mlp"

    def __init__(self, vocab_size: int = 9, hidden_size: int = 32, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        super().__init__(**kwargs)


class PooledMLP(DiffusionPreTrainedModel):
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
        return DiffusionModelOutput(logits=self.head(torch.relu(h + self.mix(pooled))))


# exist_ok lets the cell run again.
AutoConfig.register("pooled_mlp", PooledMLPConfig, exist_ok=True)
AutoModel.register(PooledMLPConfig, PooledMLP, exist_ok=True)
small = PooledMLP(PooledMLPConfig(vocab_size=LETTERS + 1))
batch = {"input_ids": cyclic_letters(4, data)}
method.loss(small, batch, generator=draws).loss.backward()
with tempfile.TemporaryDirectory() as directory:
    small.save_pretrained(directory)
    assert isinstance(AutoModel.from_pretrained(directory), PooledMLP)
```

The attributes that are checked are listed in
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
To use another network, bind the method to it; `swap` does not take one.

### Attention structure and a time per position

An objective that builds states with a structured attention mask, explicit
position ids or a time per position (block diffusion, set orders) sets the
fields of `dlmkit.types.DiffusionState` and declares `requires_network`
(and `requires_process` for a time per position), so a network or process
that cannot take them is refused when the method is bound. See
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
(the LLaDA, Dream and Nemotron-Labs-Diffusion networks, and a DDiT without time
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
`state_inputs` maps a network argument to a state field. In training,
`method.loss` passes a key of the batch it does not name itself (`label`) to
the objective, whose `forward` names it as a parameter; a key the
objective does not name is refused with `TypeError`. So the batch key reaches
the objective through `DiffusionTrainer` and the Lightning module too.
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
what `corrupt` receives, and a field or a guarantee is what the checks of a
method compare. So an incompatible combination can be refused before anything
runs, and a misspelt name (`requires_prediction = ("log_prob",)`)
is refused there instead of failing later. What a method needs beyond these
names goes through four extension points that work today:

- **A protocol of your own in `requires`.** An objective's (or a
  parameterization's, or a sampler's) `requires` takes any protocol class,
  not only those of `dlmkit.protocols`. The process is checked against its
  methods and annotated attributes when the method is built, and one that lacks them is
  refused with `IncompatibleComponentsError` naming the protocol and what is
  missing. This is how to require something new of a process (an insertion
  rate, say): a new capability name is refused, whatever the
  objective ([Attention structure and time](../concepts/attention-structure.md)).
- **A state subclass for extra network inputs.** `state_type` and
  `state_inputs`, as in the previous section. Binding checks
  that the network and the objective name the same class. The built-in
  objectives and samplers build plain `DiffusionState`s, so with such a
  network you write the objective and the sampler as well.
- **A subclass of `Prediction` for a further output.** A parameterization
  may return a subclass of `Prediction` with a further field (a planner's
  per-position logit, say); `predict` returns it as it is, `has` counts the
  field, and your objective and sampler read it. The network carries the
  further output as extra channels of `logits`: binding compares the
  network's `vocab_size` attribute with the process, not the width of the
  logits. The limits:
  - `predict` passes the parameterization the network output's `logits`
    only; other fields of a subclass of `DiffusionModelOutput` do not reach it.
    That is why the further output is packed into `logits`, whose meaning
    then goes beyond vocabulary logits.
  - The field's name cannot be declared: in `provides` or
    `requires_prediction` it raises `ValueError` (the declared names stay
    those of the base class). So the declarations do not catch a
    parameterization that does not fill it: `method.swap(parameterization=
    SUBSParameterization())` on such a method is accepted, and the objective
    fails in training with `AttributeError` when it reads the field. This
    follows from carrying the output outside the declared names, not from
    `swap`; the next point is the remedy.
- **An override of `check`.** What the declarations cannot express goes in
  an override of the objective's `check(*, process, representation,
  parameterization)` that calls `super().check(...)` first and raises
  `IncompatibleComponentsError`. It runs when a method is built, by a swap
  too: an objective that reads a further field
  refuses any parameterization other than the one that returns it. A
  sampler's `check(model)` runs when sampling starts (the sampler above
  checks a guarantee this way). A property that no guarantee name expresses
  is checked the same way, since an unknown guarantee name is refused.

### Train with Trainer or Lightning

The model and the method train with `dlmkit.training.DiffusionTrainer`, a
subclass of transformers' `Trainer` (extra `accelerate`), and with Lightning's
`dlmkit.training.DiffusionModule` (extra `lightning`), as any preset does: pass
the two in.
[Data and training](../concepts/data-and-training.md) has an example of
each, with `DiffusionCollator`, the seeding callbacks and the
moving average of the weights
([`Trainer`](../concepts/data-and-training.md#batches-and-the-collator),
[Lightning](../concepts/data-and-training.md#lightning-extra-lightning)),
and describes batches, context positions and randomness. With the Lightning
module, your objective's metrics are logged as `train/<name>` and
`val/<name>`, and the optimizer is `"adamw"` or `"muon"`; for another,
override `configure_optimizers` in a subclass. To run evaluation tasks
(such as `HeldOutBatchOneLoss` or a likelihood bound) on a schedule while
training, add `dlmkit.training.EvaluationCallback` (Lightning) or
`EvaluationTrainerCallback` (`DiffusionTrainer`); see
[Evaluation during training](../concepts/evaluation/index.md#evaluation-during-training).

## 5. Share a model that holds your components

A saved model holds your network's `model_type`, configuration and weights.
It holds neither the network's code nor anything of the method. Whoever loads
the model needs both. There are two supported ways:

- **Import your module first.** Put your network, your components and a
  function that builds the method in a package that whoever loads the model
  installs, and import it before `AutoModel.from_pretrained`. Say in the model
  card which module to import and which function builds the method. Nothing is
  copied with the checkpoint, and no code runs from it.
- **Ship the code with the checkpoint**, with transformers' own custom-code
  mechanism, used as it is. Your module registers the network and its
  configuration for transformers' Auto classes;
  `save_pretrained` then copies the module next to the weights and writes
  `auto_map` in `config.json`, and another process loads the network with
  `AutoModel.from_pretrained(directory, trust_remote_code=True)` without
  installing or importing anything of yours. The method is built with the
  function in the copied module. DLMKit adds nothing to this
  mechanism. The rest of this section shows it.

Everything that the copied code must define goes into one module: your
network and its configuration, your components, and the function that builds the
method. The configuration has its own `model_type` and an explicit `__init__`
that calls the parent's.
Here the module is written to a temporary
directory so that the example runs as it is; yours is an ordinary file.

```python
import os
import pathlib

MODULE = '''\
"""A user's method, shared with transformers' custom-code mechanism."""

import torch
from torch import nn
from transformers import PreTrainedConfig

from dlmkit.methods import mdlm_method
from dlmkit.models import DiffusionModelOutput, DiffusionPreTrainedModel
from dlmkit.objectives import MDLMObjective
from dlmkit.registry import register


class MixerConfig(PreTrainedConfig):
    model_type = "shared_mixer"

    def __init__(self, vocab_size: int = 9, hidden_size: int = 32, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        super().__init__(**kwargs)


class Mixer(DiffusionPreTrainedModel):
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
        return DiffusionModelOutput(logits=self.head(torch.relu(h + self.mix(pooled))))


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


def shared_method():
    """The method the network was trained with."""
    return mdlm_method(mask_token_id=8, objective=ScaledMDLMObjective(scale=0.5))


MixerConfig.register_for_auto_class()
Mixer.register_for_auto_class("AutoModel")
'''

workspace = tempfile.TemporaryDirectory()
code = pathlib.Path(workspace.name, "code")
code.mkdir()
(code / "shared_method.py").write_text(MODULE)
```

Save the model in a process that imports your module, with `save_pretrained`.
Load it in another process that does not: `AutoModel.from_pretrained` reads
`auto_map` and imports the copied file, and the class of the loaded model leads
to the module, and so to the function that builds the method.
Both scripts print a generation under the same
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

torch.manual_seed(0)
model = shared_method.Mixer(shared_method.MixerConfig(vocab_size=9))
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

method = sys.modules[type(model).__module__].shared_method()
out = ConfidenceUnmaskingSampler(num_steps=4).sample(
    model,
    method=method,
    batch_size=2,
    seq_len=8,
    generator=torch.Generator().manual_seed(0),
)
print(type(model).__name__, type(method.objective).__name__, out.tokens.tolist())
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
assert loaded.stdout.startswith("Mixer ScaledMDLMObjective ")
assert loaded.stdout == saved.stdout
workspace.cleanup()
```

`config.json` now also holds
`"auto_map": {"AutoConfig": "shared_method.MixerConfig", "AutoModel": "shared_method.Mixer"}`.
transformers copies the module into its module cache (`HF_MODULES_CACHE`,
under `HF_HOME` by default) and imports it from there; the example points
the cache into the temporary directory so that it leaves nothing behind.
The loaded model is a `Mixer` whose class comes from the copied file, as do the
components of the method; in the tests its weights, the bound model's `predict`
output and a generation under a fixed generator are bit-for-bit those of the saving process, and a model
loaded this way saves and loads again in the same way.

**Trust.** This uses transformers' trust boundary unchanged. When custom
code is needed, transformers can execute it if the caller passes
`trust_remote_code=True`, or if the caller leaves the argument unset and
approves the interactive prompt. Inspect the code before allowing it to
run. The `from_pretrained` of a model class, your own included, does not follow
`auto_map`; loading with the custom code is transformers'
`AutoModel.from_pretrained`.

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
- **The class itself.** In a process that has imported your module,
  `Mixer.from_pretrained(checkpoint)` loads the model without the copied file.
- **Keep a `model_type` of your own.** transformers prefers a class registered
  locally for a `model_type` over `auto_map`. A subclass of one of DLMKit's
  networks whose configuration keeps DLMKit's `model_type` is saved with
  `auto_map` too, but once `dlmkit.models` has been imported, DLMKit's class
  reads the checkpoint and the copied module is never imported. Nothing is
  raised: the model is of DLMKit's class, not of yours.
- **Do not import your original module after loading the copy** in the same
  process: both register the same component names from different modules,
  and the import raises `ValueError` ("the Objective name '...' is already
  registered for transformers_modules....").
- **Classes defined in `__main__`** (a notebook, or a script run directly)
  are not copied: transformers logs "We can't save the code defining ... as
  it's been defined in `__main__`", writes no `auto_map`, and loading raises
  `ValueError` ("The checkpoint you are trying to load has model type ...
  but Transformers does not recognize this architecture.").
- A model loaded this way can be saved again: the module and `auto_map` are
  written once more, and a third process reads it as above.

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
  records. Today: write the loop (section 2) or use `DiffusionTrainer` or Lightning.
  To continue an interrupted run, `DiffusionTrainer` resumes from
  `Trainer`'s checkpoints, which hold the model, the optimizer, the random
  states and the step (the batches read before it are skipped), but nothing
  of the method: build it with the same method again, and restore any state of the method yourself
  (its buffers, if they changed; another method is not detected). With
  Lightning, pass `dlmkit.data.ShuffledBatches` as the training loader. The
  resumed run equals the uninterrupted one only if reading the data, collating
  and the computation are deterministic too
  ([Resumable training](../concepts/data-and-training.md#resumable-training)).
- **User networks.** Writing one works as shown in section 4, but the
  library has no helper for the transformers registration, and the layers
  the built-in networks share (the embedding and output head of `DDiTModel`
  and `TransformerModel`) are private. Today: write the layers yourself with torch.
- **Closed sets of names.** The fields of `Prediction`, the network and
  process capabilities (`dlmkit.protocols.NETWORK_CAPABILITIES`,
  `PROCESS_CAPABILITIES`) and the guarantee names are fixed; an unknown name
  raises `ValueError`. Today: use the extension points of section 4 (a
  protocol of your own, a state subclass, a subclass of `Prediction`
  carried in `logits`, an override of `check`), with the limits listed
  there.
- **Naming the module and the method.** `config.json` holds the network's
  `model_type` only, so a saved model does not say which module defines it
  nor which method it was trained with. Today: name both in the model card, or
  ship the code with the checkpoint
  ([section 5](#5-share-a-model-that-holds-your-components)).
- **`swap` scope.** `swap` replaces the process, the parameterization and
  the objective only. Today: build another sampler, build a new
  `DiffusionMethod` for another `time_input`, and bind the method to another
  model for another network or embedding table.
