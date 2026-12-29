# Swap one component

This guide changes one part of a method while everything else stays fixed:
build a method from a preset, replace its process, its parameterization or
its objective with `method.swap(...)`, read the error of a combination that
does not fit, keep a record of the result, and compare two variants fairly. It uses only
built-in components; to write your own, see
[Try a new method from training](new-method.md). Every code block on this
page runs as written, in order, like the cells of a notebook (the test-suite
runs them), on the CPU and without downloads.

## 1. Start from a preset

The model is a network with its weights; the method (the process, the
parameterization and the objective) is an object outside it
([Models and methods](../concepts/methods.md)). A preset returns the method of
a published model family. This one is MDLM: masked diffusion with a log-linear
schedule, the SUBS parameterization and the MDLM objective. The network is
MDLM's at a tiny size, with random weights.

```python
import tempfile

import torch

from dlmkit.methods import DiffusionMethod, mdlm_method
from dlmkit.models import MDLM, MDLMConfig

LETTERS, LENGTH = 8, 16  # token ids 0..7; id 8 is the mask token


def network() -> MDLM:
    """The tiny network, with the same initial weights on every call."""
    torch.manual_seed(0)
    return MDLM(
        MDLMConfig(
            vocab_size=LETTERS + 1,
            hidden_dim=32,
            n_blocks=2,
            n_heads=2,
            cond_dim=16,
            model_length=LENGTH,
            dropout=0.0,
        )
    )


batch = torch.randint(
    0, LETTERS, (4, LENGTH), generator=torch.Generator().manual_seed(0)
)


def loss_of(model: MDLM, method: DiffusionMethod) -> torch.Tensor:
    """The training loss on a fixed batch, with fixed draws."""
    draws = torch.Generator().manual_seed(1)
    return method.loss(model, {"input_ids": batch}, generator=draws).loss


model = network()
method = mdlm_method(mask_token_id=LETTERS)
assert type(method.process).__name__ == "MaskedDiffusion"
assert type(method.parameterization).__name__ == "SUBSParameterization"
assert type(method.objective).__name__ == "MDLMObjective"
assert torch.isfinite(loss_of(model, method))
```

## 2. Swap one component

`method.swap(...)` takes the keywords `process`, `parameterization` and
`objective`, each a component, and returns a new method. The new method holds
copies of all its components and is checked as any method is when it is built;
the method you started from does not change. The model is not involved: the
same network, with the same weights, is used with either method.

### The parameterization

`SoftmaxParameterization` is the parameterization of `llada_method` and
`dream_method`: a log-softmax over the whole vocabulary, which keeps probability on
the mask token, where SUBS sets it to zero and carries unmasked tokens over.
The MDLM objective accepts it.

```python
from dlmkit.parameterizations import SoftmaxParameterization

softmax = method.swap(parameterization=SoftmaxParameterization())
assert isinstance(softmax.parameterization, SoftmaxParameterization)
assert type(method.parameterization).__name__ == "SUBSParameterization"  # unchanged
assert torch.isfinite(loss_of(model, softmax))
```

### The process

The schedule of `mdlm_method` has `eps=0.001`, so `alpha(1) = 0.001`: a token
survives to `t = 1` with that probability. The schedule with `eps=0.0`
reaches `alpha(1) = 0`, which the D3PM objective needs with an absorbing
process. A new schedule means a new process, built with the same mask token.
The swap changes the forward process that the objective trains on. For a
network whose prediction depends on the tokens alone (as MDLM's, which does not
read the time) or on the tokens and the time `t`, it does not change the model that starts from all masks at
`t = 1`, which the samplers run and the NELBO estimator bounds: conditioned
on every position being masked at `t = 1`, both log-linear schedules mask a
position with probability `t`, and their reverse steps unmask with the same
probability. A network that reads the total noise `-log alpha(t)` sees
another input after the swap, so for it the model changes (and a method with
`time_input="total_noise"` refuses `eps=0.0` when it is built).

```python
from dlmkit.processes import MaskedDiffusion
from dlmkit.schedules import LogLinearInterpolatingSchedule

without_eps = method.swap(
    process=MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), LETTERS)
)
assert without_eps.process.schedule.eps == 0.0
assert torch.isfinite(loss_of(model, without_eps))
```

### The objective

`D3PMObjective` trains on D3PM's discrete-time bound plus its auxiliary
cross-entropy, on a grid of `num_steps` times. With an absorbing process it
needs a schedule with `eps = 0`, so this starts from a method built with the
preset's `schedule=` keyword; the next section shows what happens without it.

```python
from dlmkit.objectives import D3PMObjective

base = mdlm_method(
    mask_token_id=LETTERS, schedule=LogLinearInterpolatingSchedule(eps=0.0)
)
d3pm = base.swap(objective=D3PMObjective(num_steps=100))
output = d3pm.loss(
    model, {"input_ids": batch}, generator=torch.Generator().manual_seed(1)
)
assert torch.isfinite(output.loss) and "nll_bound" in output.metrics
```

The objective's metrics change with it: D3PM reports `nll_bound`, `bpc` and
`aux_ce`, MDLM reports `diffusion_loss`.

### A swap that does not fit

The same objective swapped into the first method, with `eps=0.001`:

```python
from dlmkit.exceptions import IncompatibleComponentsError

try:
    method.swap(objective=D3PMObjective(num_steps=100))
except IncompatibleComponentsError as error:
    message = str(error)
else:
    raise AssertionError("the swap should have been refused")
assert "eps = 0" in message
```

The message is:

```text
D3PMObjective with the absorbing process MaskedDiffusion requires a schedule
with eps = 0, but its LogLinearInterpolatingSchedule has eps = 0.001: the
prior term KL(q(x_1 | x_0) || pi) is infinite when x_0 survives to t = 1;
use LogLinearInterpolatingSchedule(eps=0)
```

Read it in three parts. Before "but": the component that refuses and what it
requires. Between "but" and the colon: what the method holds instead. After
the colon: why, and what to use. When a swap is refused, no method is
returned, and the one you started from is as it was. Here the fix is to give
both components in one swap:

```python
both = method.swap(
    process=MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), LETTERS),
    objective=D3PMObjective(num_steps=100),
)
assert isinstance(both.objective, D3PMObjective)
```

<a id="3-what-swap-checks"></a>

## 3. What is checked, and when

At the swap, before a method is returned:

- the keyword and the kind of the component (`TypeError` for another
  keyword or a component of the wrong kind);
- the declarations: what the objective and the parameterization require of
  the process (such as `HasMaskingSchedule`), the prediction fields the
  objective requires and the parameterization provides, and the guarantees
  the components ask for;
- each component's own checks (the D3PM check above).

When the method meets the model, at every loss, every evaluation and every
run of a sampler: the settings the network and the process share (`vocab_size`, the
mask token), and the capabilities the objective requires of the network and
the process.

A sampler checks the model and the method when sampling starts, not at the swap. A
model trains with the softmax parameterization,
but `ConfidenceUnmaskingSampler` refuses it, because the prediction may put
probability on the mask token:

```python
from dlmkit.samplers import ConfidenceUnmaskingSampler

try:
    ConfidenceUnmaskingSampler(num_steps=8).sample(
        model,
        method=softmax,
        batch_size=2,
        seq_len=LENGTH,
        generator=torch.Generator().manual_seed(2),
    )
except IncompatibleComponentsError as error:
    assert "zero_mask_probability" in str(error)
else:
    raise AssertionError("the sampler should have refused the parameterization")
```

[Swapping](../concepts/methods.md#swapping),
[Binding](../concepts/methods.md#binding) and
[Components](../concepts/index.md#components) describe the checks in full.

<a id="4-save-and-reload"></a>

## 4. Save, reload and record

`save_pretrained` writes the model: its configuration and weights, and
nothing of the method, whichever method it was trained with. Keep the code
that builds the method; the loading program builds it again.

```python
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    reloaded = MDLM.from_pretrained(directory)
assert torch.equal(loss_of(reloaded, d3pm), loss_of(model, d3pm))
```

Nothing compares a method with the one the weights were trained with: the
first method would be accepted with this model too, without an error. To write down
which components were used, turn each one into its registered name and
arguments; evaluation records hold the same
([Evaluation](../concepts/evaluation/index.md)).

```python
from dlmkit.registry import from_config, to_config

written = to_config(d3pm.objective)
assert written["type"] == "d3pm" and written["num_steps"] == 100
assert isinstance(from_config(written), D3PMObjective)
```

A method is read-only: `method.objective = ...` raises an `AttributeError`
that points to `swap`.

## 5. What `swap` does not cover

- **The sampler.** It is no part of the method: build another one and pass it
  the model and the method.
- **What the network is conditioned on** (`time_input`). Build a new
  `DiffusionMethod(process, parameterization, objective, time_input=...)`.
- **The network, and the embedding table or the encoder it holds.** They are
  the model: use the method with another one. `swap` refuses them with
  `TypeError`.

## 6. Compare two variants fairly

To learn what one component changes, keep everything else equal:

- **The same initial weights.** Build the network of each variant under the
  same seed (`network()` above calls `torch.manual_seed(0)`): two models, one
  per method.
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


def train(model: MDLM, method: DiffusionMethod, steps: int = 30) -> MDLM:
    data = torch.Generator().manual_seed(10)
    draws = torch.Generator().manual_seed(11)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        step_batch = {"input_ids": cyclic_letters(16, data)}
        loss = method.loss(model, step_batch, generator=draws).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


held_out = cyclic_letters(16, torch.Generator().manual_seed(12)).tolist()
NUM_TIME_SAMPLES, NUM_REPLICATES = 8, 4
variants = {"mdlm": base, "d3pm": base.swap(objective=D3PMObjective(num_steps=100))}
nelbo = {}
for name, variant in variants.items():
    result = evaluate(
        train(network(), variant),
        MaskedLikelihoodBound(
            held_out, num_time_samples=NUM_TIME_SAMPLES, num_replicates=NUM_REPLICATES
        ),
        method=variant,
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
