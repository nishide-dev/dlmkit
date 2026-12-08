# Swap one component

This guide changes one part of a method while everything else stays fixed:
build a model from a preset, replace its process, its parameterization or
its objective with `model.swap(...)`, read the error of a combination that
does not fit, save the result, and compare two variants fairly. It uses only
built-in components; to write your own, see
[Try a new method from training](new-method.md). Every code block on this
page runs as written, in order, like the cells of a notebook (the test-suite
runs them), on the CPU and without downloads.

## 1. Start from a preset

A preset returns the configuration of a published method; the model built
from it holds the four components and a network with random weights. This
one is MDLM at a tiny size: masked diffusion with a log-linear schedule, the
SUBS parameterization and the MDLM objective.

```python
import tempfile

import torch

from dlmkit.models import DiffusionLanguageModel, mdlm_config

LETTERS, LENGTH = 8, 16  # token ids 0..7; the preset makes id 8 the mask token


def build(**preset) -> DiffusionLanguageModel:
    """The tiny MDLM model, with the same initial weights on every call."""
    torch.manual_seed(0)
    return DiffusionLanguageModel(
        mdlm_config(
            vocab_size=LETTERS + 1,
            hidden_size=32,
            num_layers=2,
            num_heads=2,
            cond_dim=16,
            dropout=0.0,
            **preset,
        )
    )


batch = torch.randint(
    0, LETTERS, (4, LENGTH), generator=torch.Generator().manual_seed(0)
)


def loss_of(model: DiffusionLanguageModel) -> torch.Tensor:
    """The training loss on a fixed batch, with fixed draws."""
    return model(input_ids=batch, generator=torch.Generator().manual_seed(1)).loss


model = build()
assert model.config.process["type"] == "masked"
assert model.config.process["schedule"] == {"type": "log_linear", "eps": 0.001}
assert model.config.parameterization == {"type": "subs"}
assert model.config.objective["type"] == "mdlm"
```

`model.config` holds each weightless component as its registered name and
arguments; that is what `save_pretrained` writes to `config.json`.

## 2. Swap one component

`model.swap(...)` takes the keywords `process`, `parameterization` and
`objective`, each a component or its registered configuration (a dict). It
keeps the network and its weights, checks the new combination as the model
did when it was built, and records the new component in `model.config`.

### The parameterization

`SoftmaxParameterization` is the parameterization of the LLaDA and Dream
presets: a log-softmax over the whole vocabulary, which keeps probability on
the mask token, where SUBS sets it to zero and carries unmasked tokens over.
The MDLM objective accepts it.

```python
from dlmkit.parameterizations import SoftmaxParameterization

model = build()
weights = {name: p.detach().clone() for name, p in model.network.named_parameters()}
model.swap(parameterization=SoftmaxParameterization())
assert model.config.parameterization == {"type": "softmax"}
assert all(
    torch.equal(p, weights[name]) for name, p in model.network.named_parameters()
)
assert torch.isfinite(loss_of(model))
```

### The process

The MDLM preset's schedule has `eps=0.001`, so `alpha(1) = 0.001`: a token
survives to `t = 1` with that probability. The schedule with `eps=0.0`
reaches `alpha(1) = 0`, which the D3PM objective needs with an absorbing
process. A new schedule means a new process, built with the same mask token.
The swap changes the forward process that the objective trains on. For a
network whose prediction depends on the tokens and the time `t` (such as this
preset's DDiT), it does not change the model that starts from all masks at
`t = 1`, which the samplers run and the NELBO estimator bounds: conditioned
on every position being masked at `t = 1`, both log-linear schedules mask a
position with probability `t`, and their reverse steps unmask with the same
probability. A network that reads the total noise `-log alpha(t)` sees
another input after the swap, so for it the model changes (and `eps=0.0`
is refused for it at assembly).

```python
from dlmkit.processes import MaskedDiffusion
from dlmkit.schedules import LogLinearInterpolatingSchedule

model = build()
model.swap(process=MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), LETTERS))
assert model.config.process["schedule"]["eps"] == 0.0
assert torch.isfinite(loss_of(model))
```

### The objective

`D3PMObjective` trains on D3PM's discrete-time bound plus its auxiliary
cross-entropy, on a grid of `num_steps` times. With an absorbing process it
needs a schedule with `eps = 0`, so this model is built with the preset's
`schedule=` keyword; the next section shows what happens without it.

```python
from dlmkit.objectives import D3PMObjective

model = build(schedule=LogLinearInterpolatingSchedule(eps=0.0))
model.swap(objective=D3PMObjective(num_steps=100))
assert model.config.objective["type"] == "d3pm"
assert model.config.objective["num_steps"] == 100
output = model(input_ids=batch, generator=torch.Generator().manual_seed(1))
assert torch.isfinite(output.loss) and "nll_bound" in output.metrics
```

The objective's metrics change with it: D3PM reports `nll_bound`, `bpc` and
`aux_ce`, MDLM reports `diffusion_loss`.

### A swap that does not fit

The same objective swapped into the preset as it is, with `eps=0.001`:

```python
from dlmkit.exceptions import IncompatibleComponentsError

model = build()
try:
    model.swap(objective=D3PMObjective(num_steps=100))
except IncompatibleComponentsError as error:
    message = str(error)
else:
    raise AssertionError("the swap should have been refused")
assert "eps = 0" in message
assert model.config.objective["type"] == "mdlm"  # nothing changed
```

The message is:

```text
D3PMObjective with the absorbing process MaskedDiffusion requires a schedule
with eps = 0, but its LogLinearInterpolatingSchedule has eps = 0.001: the
prior term KL(q(x_1 | x_0) || pi) is infinite when x_0 survives to t = 1;
use LogLinearInterpolatingSchedule(eps=0)
```

Read it in three parts. Before "but": the component that refuses and what it
requires. Between "but" and the colon: what the model holds instead. After
the colon: why, and what to use. When a swap is refused, the model keeps all
its components and its configuration. Here the fix is to
change the process first, then the objective; the configuration form of a
component works too:

```python
model.swap(process=MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), LETTERS))
model.swap(objective={"type": "d3pm", "num_steps": 100})
assert isinstance(model.objective, D3PMObjective)
```

## 3. What `swap` checks

When a component is swapped in, the model checks, before anything changes:

- the keyword and the kind of the component (`TypeError` for another
  keyword or a component of the wrong kind);
- that the component can be written to a configuration: a class that is not
  registered raises `ComponentConfigError`, at the swap rather than when you
  save;
- the declarations: what the objective and the parameterization require of
  the process (such as `HasMaskingSchedule`), the prediction fields the
  objective requires and the parameterization provides, and the guarantees
  the components ask for;
- each component's own checks (the D3PM check above), the settings the
  network and the process share (`vocab_size`, the mask token), and the
  capabilities the objective requires of the network and the process.

Samplers live outside the model, so a sampler checks the model when
sampling starts, not at the swap. A model with the softmax parameterization trains,
but `ConfidenceUnmaskingSampler` refuses it, because the prediction may put
probability on the mask token:

```python
from dlmkit.samplers import ConfidenceUnmaskingSampler

model = build()
model.swap(parameterization=SoftmaxParameterization())
try:
    model.generate(
        sampler=ConfidenceUnmaskingSampler(num_steps=8),
        batch_size=2,
        seq_len=LENGTH,
        generator=torch.Generator().manual_seed(2),
    )
except IncompatibleComponentsError as error:
    assert "zero_mask_probability" in str(error)
else:
    raise AssertionError("the sampler should have refused the parameterization")
```

[Model structure](../concepts/model.md#swapping) and
[Components](../concepts/index.md#components) describe the checks in full.

## 4. Save and reload

`save_pretrained` writes the configuration as it stands after the last
swap, so the reloaded model has the swapped component and its arguments.

```python
model = build(schedule=LogLinearInterpolatingSchedule(eps=0.0))
model.swap(objective=D3PMObjective(num_steps=100))
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    reloaded = DiffusionLanguageModel.from_pretrained(directory)
assert isinstance(reloaded.objective, D3PMObjective)
assert reloaded.config.objective == model.config.objective
assert torch.equal(loss_of(reloaded), loss_of(model))
```

The configuration is recorded at the swap. Changing an attribute of a live
component afterwards is not tracked, and `model.objective = ...` raises an
`AttributeError` that points to `swap`; replace components with `swap`.

## 5. What `swap` does not cover

**The default sampler.** `model.generate(...)` without `sampler=` builds the
sampler named in `model.config.sampler`. Assign a new one through the
configuration, as a registered configuration; `save_pretrained` saves the
choice.

```python
from dlmkit.registry import to_config

model = build()
model.config.sampler = to_config(ConfidenceUnmaskingSampler(num_steps=7))
out = model.generate(
    batch_size=2, seq_len=LENGTH, generator=torch.Generator().manual_seed(2)
)
assert out.nfe == 7
```

**The network and the representation.** They hold weights, so there is
nothing to keep; `swap` refuses them with `TypeError`. Build a new model:
pass the new size keywords or `network=` to the preset, together with the
components you swapped (`schedule=`, `objective=`).

## 6. Compare two variants fairly

To learn what one component changes, keep everything else equal:

- **The same initial weights.** Build both variants from the same preset
  under the same seed (`build()` above calls `torch.manual_seed(0)`), then
  swap.
- **The same data, in the same order.** Draw the batches from a generator
  with the same seed for each variant.
- **Reproducible draws.** Give each variant a generator reset to the same
  seed. That makes each run reproducible, but it does not pair the draws
  across variants: objectives that sample times differently (continuous or
  discrete, stratified or not) consume the generator differently, so the
  times and masks of the two runs differ. Judge differences across several
  training seeds, not from one pair of runs.
- **The same network, optimizer, steps and evaluation.** Compare the
  variants on one evaluation with the same held-out data and the same
  generator, not on their training losses: different objectives report
  different quantities (MDLM's `diffusion_loss` is not D3PM's `nll_bound`).

Here MDLM and D3PM train for 30 steps on strings that cycle through the
letters, and the NELBO of the same held-out strings is estimated for both.
Both use the `eps=0.0` schedule, which the D3PM objective needs, so that the
two differ only in the objective.

```python
from dlmkit.evaluation import MaskedLikelihoodBound, evaluate


def cyclic_letters(size: int, generator: torch.Generator) -> torch.Tensor:
    """Strings that cycle through the 8 letters from a random one."""
    start = torch.randint(0, LETTERS, (size, 1), generator=generator)
    return (start + torch.arange(LENGTH)) % LETTERS


def train(model: DiffusionLanguageModel, steps: int = 30) -> DiffusionLanguageModel:
    data = torch.Generator().manual_seed(10)
    draws = torch.Generator().manual_seed(11)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        loss = model(input_ids=cyclic_letters(16, data), generator=draws).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


held_out = cyclic_letters(16, torch.Generator().manual_seed(12)).tolist()
NUM_TIME_SAMPLES, NUM_REPLICATES = 8, 4
variants = {
    "mdlm": build(schedule=LogLinearInterpolatingSchedule(eps=0.0)),
    "d3pm": build(schedule=LogLinearInterpolatingSchedule(eps=0.0)).swap(
        objective=D3PMObjective(num_steps=100)
    ),
}
nelbo = {}
for name, variant in variants.items():
    result = evaluate(
        train(variant),
        MaskedLikelihoodBound(
            held_out, num_time_samples=NUM_TIME_SAMPLES, num_replicates=NUM_REPLICATES
        ),
        generator=torch.Generator().manual_seed(13),
    )
    # Report the counts with the numbers: the standard error depends on them.
    nelbo[name] = {
        "nelbo": result.metrics["nelbo"],
        "standard_error": result.metrics["nelbo_standard_error"],
        "num_time_samples": NUM_TIME_SAMPLES,
        "num_replicates": NUM_REPLICATES,
        "held_out_sequences": len(held_out),
    }
assert all(row["nelbo"] >= 0 and row["standard_error"] >= 0 for row in nelbo.values())
```

One run of each, at this size, says nothing about which objective is better:
the estimates carry Monte Carlo error, and a different seed gives different
weights and data. The standard error in `nelbo` is the estimated standard
error of the mean across replicates (their sample standard deviation over the
square root of their number), not a confidence interval, and it can understate the error: the
estimator is heavy-tailed at small `t`
([Likelihood bound](../concepts/evaluation/likelihood-bound.md)). Report it
with the counts it was computed from (here 8 time samples per sequence, 4
replicates and 16 held-out sequences). For a
conclusion, repeat the comparison over several seeds and compare the
per-seed results with `seed_cluster_interval`
([Comparison rules](../concepts/evaluation/index.md#comparison-rules));
[Likelihood bound](../concepts/evaluation/likelihood-bound.md) describes the
estimator and its assumptions.
