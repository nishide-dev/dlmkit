"""Train the baseline's small Transformer with MDLM, or LLaDA, Dream,
Nemotron-Labs-Diffusion, MDLM, BD3-LM or a family of
``tests/support/score_and_embedding_families.py`` with their methods, for three
steps with Lightning's DDP on the CPU (gloo, two processes), through the
module that holds a plain model and a method (``plain``) or the module of the
composed model (``composed``), and save from each process what the test
compares.

Usage: python plain_ddp_script.py OUTPUT_DIRECTORY KIND ENTRY, with KIND
``transformer``, ``llada``, ``dream``, ``nemotron``, ``mdlm``, ``bd3lm`` or one
of that module's names, and ENTRY ``plain`` or ``composed``. Lightning starts
the second process by running this script again. Every process reads the same
batches; the processes draw different numbers because the rank is part of each
step's seed.

Each process writes ``rank<r>.pt``:

- ``steps``: per optimizer step, the weights of the trained model before the
  step, its gradients (as DDP synchronised them) and the process's loss;
- ``weights``: the weights after the last step;
- ``wrapped``: whether Lightning's DDP wrapper holds the Lightning module,
  and the calls of the wrapper and of the network (counted with forward
  hooks; ``network_inside`` counts the network calls made while the wrapper
  runs);
- with ``plain``, ``bound``: the trained network wrapped in a
  ``DistributedDataParallel`` of its own and bound to the method, a
  prediction through it and one of the bare network bound alike, and the
  calls of the wrapper and of the network inside during the prediction;
- with ``plain`` and ``nemotron``, whose configuration's ``is_causal`` is
  true while a call with a causal structure runs: its value in the backbone's
  training calls (in ``wrapped``), and in ``bound`` the same prediction with
  a causal structure, with its value during and after the call.
"""

import copy
import dataclasses
import sys
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightning as L  # noqa: E402
import torch  # noqa: E402
from torch import Tensor, nn  # noqa: E402
from torch.nn.parallel import DistributedDataParallel  # noqa: E402

from dlmkit._methods.method import DiffusionMethod  # noqa: E402
from dlmkit.models.nemotron_diffusion._plain_modeling import (  # noqa: E402
    NemotronLabsDiffusionModel,
)
from dlmkit.training import DiffusionLanguageModule  # noqa: E402
from dlmkit.training._lightning import DiffusionModule  # noqa: E402
from dlmkit.types import DiffusionState, Prediction  # noqa: E402
from tests.plain import test_dream_method as dream  # noqa: E402
from tests.plain import test_llada_method as llada  # noqa: E402
from tests.plain import test_mdlm_method as published_mdlm  # noqa: E402
from tests.plain import test_nemotron_method as nemotron  # noqa: E402
from tests.plain import test_transformer_mdlm as mdlm  # noqa: E402
from tests.plain.baseline import cases, inputs, record  # noqa: E402
from tests.support import published_families as families  # noqa: E402
from tests.support import (  # noqa: E402
    score_and_embedding_families as scored,
)

SEED = 61
STEPS = 3


def build(kind: str) -> tuple[nn.Module, nn.Module, DiffusionMethod]:
    """The composed model of the kind, and the plain network with the same
    weights and its method."""
    if kind == "transformer":
        composed, bound = mdlm.pair(seed=3, dropout=0.1)
    elif kind == "llada":
        composed, bound = llada.pair(seed=6)
    elif kind == "dream":
        composed, bound = dream.pair(seed=6)
    elif kind == "nemotron":
        composed, bound = nemotron.pair(seed=6)
    elif kind == "mdlm":
        composed, bound = published_mdlm.pair(seed=6, dropout=0.1)
    elif kind == "bd3lm":
        composed, bound = families.bd3lm_pair(seed=6, dropout=0.1)
    elif kind in scored.FAMILIES:
        composed, bound = scored.FAMILIES[kind].pair(seed=6, dropout=0.1)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return composed, bound.network, bound.method


def batch(step: int) -> dict[str, Tensor]:
    """The batch of an optimizer step (the same in every process), of
    ``cases.examples``: those of BD3-LM and of the families of
    ``score_and_embedding_families`` are replaced in this process by ``main``,
    and in the test's by its fixture."""
    return cases.batches()[step % 2]


def state(kind: str = "transformer") -> DiffusionState:
    """The state that the bound prediction is made on."""
    if kind in scored.FAMILIES:
        return next(iter(scored.FAMILIES[kind].states().values()))
    return cases.masked_state(cases.tokens(2, 6, seed=1), seed=2)


def causal_state() -> DiffusionState:
    """The same tokens and times, each position attending to itself and
    those before."""
    return dataclasses.replace(state(), attention_structure=cases.causal(6))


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
    values = {name: getattr(prediction, name) for name in mdlm.FIELDS}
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
        method: DiffusionMethod | None,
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
        if self.method is not None:
            out["bound"] = self._bound()
            out["averaged"] = averaged(trainer.global_rank)
        torch.save(out, self.output / f"rank{trainer.global_rank}.pt")

    def _bound(self) -> dict[str, Any]:
        """Bind the trained network, inside a DDP wrapper of its own, and
        predict through it; the bare network bound alike is the reference."""
        assert self.method is not None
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


def main(output: Path, kind: str, entry: str) -> None:
    if kind == "bd3lm":
        for holder in (cases, inputs):
            mock.patch.object(holder, "examples", families.block_examples).start()
    if kind in scored.FAMILIES:
        scored.give_its_inputs(kind, setattr)
    composed, network, method = build(kind)
    module: L.LightningModule
    if entry == "plain":
        module = DiffusionModule(network, method, seed=SEED, learning_rate=1e-2)
        recorder = Record(output, kind, network, method)
    elif entry == "composed":
        module = DiffusionLanguageModule(composed, seed=SEED, learning_rate=1e-2)
        recorder = Record(output, kind, composed.get_submodule("network"), None)
    else:
        raise ValueError(f"unknown entry {entry!r}")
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
        record._Loader([batch(step) for step in range(STEPS)]),
        record._Loader([batch(0)]),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
