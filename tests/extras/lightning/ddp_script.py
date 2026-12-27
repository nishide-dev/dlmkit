"""Train a model of ``tests/support/bound_families.py`` with its method for three
steps with Lightning's DDP on the CPU (gloo, two processes) through
``DiffusionModule``, and save from each process what the test compares.

Usage: python plain_ddp_script.py OUTPUT_DIRECTORY KIND, with KIND a name of
``bound_families.FAMILIES``. Lightning starts the second process by running
this script again. Every process reads the same batches; the processes draw
different numbers because the rank is part of each step's seed.

Each process writes ``rank<r>.pt``:

- ``steps``: per optimizer step, the weights of the trained model before the
  step, its gradients (as DDP synchronised them) and the process's loss;
- ``weights``: the weights after the last step;
- ``wrapped``: whether Lightning's DDP wrapper holds the Lightning module,
  and the calls of the wrapper and of the network (counted with forward
  hooks; ``network_inside`` counts the network calls made while the wrapper
  runs);
- ``bound``: the trained network wrapped in a
  ``DistributedDataParallel`` of its own and bound to the method, a
  prediction through it and one of the bare network bound alike, and the
  calls of the wrapper and of the network inside during the prediction;
- with ``nemotron``, whose configuration's ``is_causal`` is
  true while a call with a causal structure runs: its value in the backbone's
  training calls (in ``wrapped``), and in ``bound`` the same prediction with
  a causal structure, with its value during and after the call.
"""

import copy
import dataclasses
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightning as L  # noqa: E402
import torch  # noqa: E402
from torch import Tensor, nn  # noqa: E402
from torch.nn.parallel import DistributedDataParallel  # noqa: E402

from dlmkit.methods import BoundMethod, DiffusionMethod  # noqa: E402
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (  # noqa: E402
    NemotronLabsDiffusionModel,
)
from dlmkit.training._lightning import DiffusionModule  # noqa: E402
from dlmkit.types import DiffusionState, Prediction  # noqa: E402
from tests.plain.baseline import inputs, procedures  # noqa: E402
from tests.support import bound_families as families  # noqa: E402
from tests.support.comparisons import FIELDS  # noqa: E402

SEED = 61
STEPS = 3


# The kinds whose bound prediction is made on a state of their family; the
# others' is made on one masked state.
OWN_STATE = ("sedd", "sedd_uniform", "udlm", "gaussian", "embedding_flow", "elf")


def build(kind: str) -> BoundMethod:
    return families.bound(kind, 3 if kind == "transformer" else 6, dropout=0.1)


def batch(step: int) -> dict[str, Tensor]:
    """The batch of an optimizer step (the same in every process), of
    ``inputs.examples``: a family's own replace them in this process by
    ``main``, and in the test's by its fixture."""
    return inputs.batches()[step % 2]


def state(kind: str = "transformer") -> DiffusionState:
    """The state that the bound prediction is made on."""
    if kind in OWN_STATE:
        return next(iter(families.FAMILIES[kind].states().values()))
    return inputs.masked_state(inputs.tokens(2, 6, seed=1), seed=2)


def causal_state() -> DiffusionState:
    """The same tokens and times, each position attending to itself and
    those before."""
    return dataclasses.replace(state(), attention_structure=inputs.causal(6))


class IsCausal:
    """The configuration's ``is_causal`` in each call of a
    Nemotron-Labs-Diffusion network's backbone."""

    def __init__(self, network: NemotronLabsDiffusionModel) -> None:
        self.values: list[bool] = []
        self._config = network.config
        # Read when a layer runs: transformers sets it inside the call.
        network.encoder.layers[0].register_forward_hook(self._read)

    def _read(self, module: nn.Module, args: Any, output: Any) -> None:
        self.values.append(self._config.is_causal)


def fields(prediction: Prediction) -> dict[str, Tensor]:
    """The fields that the prediction has."""
    values = {name: getattr(prediction, name) for name in FIELDS}
    return {name: value for name, value in values.items() if value is not None}


def snapshot(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


class Calls:
    """Counts the calls of ``network`` (forward hooks), in all and while
    ``wrapper`` runs."""

    def __init__(self, wrapper: nn.Module, network: nn.Module) -> None:
        self.wrapper = 0
        self.network = 0
        self.network_inside = 0
        self._inside = False
        wrapper.register_forward_pre_hook(self._enter)
        wrapper.register_forward_hook(self._leave)
        network.register_forward_hook(self._network)

    def _enter(self, module: nn.Module, args: Any) -> None:
        self._inside = True
        self.wrapper += 1

    def _leave(self, module: nn.Module, args: Any, output: Any) -> None:
        self._inside = False

    def _network(self, module: nn.Module, args: Any, output: Any) -> None:
        self.network += 1
        self.network_inside += int(self._inside)

    def counts(self) -> dict[str, int]:
        return {
            "wrapper": self.wrapper,
            "network": self.network,
            "network_inside": self.network_inside,
        }


class Record(L.Callback):
    def __init__(
        self,
        output: Path,
        kind: str,
        network: nn.Module,
        method: DiffusionMethod,
    ) -> None:
        self.kind = kind
        self.output = output
        self.network = network
        self.method = method
        self.steps: list[dict[str, Any]] = []
        self.calls: Calls | None = None
        self.is_causal: IsCausal | None = None
        self.wrapped: dict[str, Any] = {}

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        wrapper = trainer.strategy.model
        assert wrapper is not None
        self.wrapped["ddp"] = isinstance(wrapper, DistributedDataParallel)
        self.wrapped["holds_the_module"] = getattr(wrapper, "module", None) is pl_module
        self.calls = Calls(wrapper, self.network)
        if isinstance(self.network, NemotronLabsDiffusionModel):
            self.is_causal = IsCausal(self.network)

    def on_before_optimizer_step(
        self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: Any
    ) -> None:
        model = pl_module.get_submodule("model")
        self.steps.append(
            {
                "weights": snapshot(model),
                "grads": {
                    name: p.grad.clone()
                    for name, p in model.named_parameters()
                    if p.grad is not None
                },
                "loss": trainer.callback_metrics["train/loss"].clone(),
            }
        )

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        assert self.calls is not None
        out: dict[str, Any] = {
            "steps": self.steps,
            "weights": snapshot(pl_module.get_submodule("model")),
            "wrapped": {**self.wrapped, **self.calls.counts()},
        }
        if self.is_causal is not None:
            out["wrapped"]["is_causal"] = list(self.is_causal.values)
        out["bound"] = self._bound()
        out["averaged"] = averaged(trainer.global_rank)
        torch.save(out, self.output / f"rank{trainer.global_rank}.pt")

    def _bound(self) -> dict[str, Any]:
        """Bind the trained network, inside a DDP wrapper of its own, and
        predict through it; the bare network bound alike is the reference."""
        inner = copy.deepcopy(self.network)
        wrapper = DistributedDataParallel(inner)
        bound = self.method.bind(wrapper).eval()
        method = copy.deepcopy(self.method)
        bare = method.bind(copy.deepcopy(self.network)).eval()
        calls = Calls(wrapper, inner)
        with torch.no_grad():
            through = bound.predict(state(self.kind))
            expected = bare.predict(state(self.kind))
        counted = calls.counts()
        out: dict[str, Any] = {}
        if isinstance(inner, NemotronLabsDiffusionModel):
            seen = IsCausal(inner)
            with torch.no_grad():
                causal = bound.predict(causal_state())
                reference = bare.predict(causal_state())
            out["causal"] = {
                "during": seen.values,
                "after": inner.config.is_causal,
                "through": causal.log_probs,
                "bare": reference.log_probs,
            }
        return {
            **out,
            "model_is_the_wrapper": bound.model is wrapper,
            "network_is_the_inner_model": bound.network is inner,
            "calls": counted,
            "through": fields(through),
            "bare": fields(expected),
        }


class Given(nn.Module):
    """A parameter whose gradient is the input."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(3))

    def forward(self, gradient: Tensor) -> Tensor:
        return (self.weight * gradient).sum()


TINY = 2.0**-149
"""The smallest subnormal float32. Halving takes it to zero."""
GIVEN = ((TINY, 3e38, 1.0), (TINY, 3e38, 2.0))
"""Each process's gradient in :func:`averaged`: tiny values, large values whose
sum overflows, and values that differ, so that a gradient that was not
averaged shows."""


def averaged(rank: int) -> Tensor:
    """What DDP makes of :data:`GIVEN`."""
    model = Given()
    # Kept until the backward pass: without the wrapper nothing is averaged.
    wrapper = DistributedDataParallel(model)
    wrapper(torch.tensor(GIVEN[rank])).backward()
    assert model.weight.grad is not None
    return model.weight.grad.clone()


def main(output: Path, kind: str) -> None:
    families.give_its_inputs(kind, setattr)
    made = build(kind)
    module = DiffusionModule(made.network, made.method, seed=SEED, learning_rate=1e-2)
    recorder = Record(output, kind, made.network, made.method)
    trainer = L.Trainer(
        accelerator="cpu",
        devices=2,
        strategy="ddp",
        max_steps=STEPS,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[recorder],
        default_root_dir=output,
    )
    # The validation loader is not read (limit_val_batches=0); without one,
    # Lightning warns that the module's validation_step has no loader.
    trainer.fit(
        module,
        procedures._Loader([batch(step) for step in range(STEPS)]),
        procedures._Loader([batch(0)]),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
