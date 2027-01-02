"""Reward-based training of masked-diffusion models on transformers'
``Trainer`` (private).

This module imports transformers' ``Trainer``, which needs accelerate, when
it is imported; nothing imports it on ``import dlmkit.training``.
"""

# Imported through import_optional first, so that a missing accelerate names
# the extra to install.
from dlmkit._optional import import_optional

import_optional("accelerate")

import inspect  # noqa: E402
import math  # noqa: E402
from collections.abc import Callable, Iterator, Mapping, Sequence  # noqa: E402
from contextlib import nullcontext  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
from torch import Tensor, nn  # noqa: E402
from torch.utils.data import Sampler as IndexSampler  # noqa: E402
from transformers import TrainerCallback, TrainingArguments  # noqa: E402
from transformers.utils import is_peft_available  # noqa: E402

from dlmkit._family import satisfies  # noqa: E402
from dlmkit.exceptions import IncompatibleComponentsError  # noqa: E402
from dlmkit.functional.policy import group_advantages  # noqa: E402
from dlmkit.methods.method import DiffusionMethod  # noqa: E402
from dlmkit.protocols import HasMaskingSchedule  # noqa: E402
from dlmkit.rl._algorithms import Algorithm, Update  # noqa: E402
from dlmkit.rl._views import MaskedView, response_log_probs  # noqa: E402
from dlmkit.samplers.base import Sampler, sampling_mode  # noqa: E402
from dlmkit.training._diffusion_trainer import DiffusionTrainer  # noqa: E402
from dlmkit.training._seeds import derive_seed  # noqa: E402
from dlmkit.training._trainer import EMATrainerCallback  # noqa: E402
from dlmkit.types import LossOutput  # noqa: E402

RewardFunction = Callable[..., Sequence[float | None]]

REWARD_ARGUMENTS = ("prompts", "completions", "completion_ids")
"""What a reward function receives besides the dataset's columns."""


@dataclass
class DiffusionRLArguments(TrainingArguments):
    """The arguments of :class:`DiffusionRLTrainer`: transformers'
    ``TrainingArguments`` and the following.

    ``per_device_train_batch_size`` counts completions and is a multiple of
    ``num_generations``. ``max_steps``, ``save_steps``, ``logging_steps`` and
    the learning-rate schedule count optimizer steps, of which there are
    ``updates_per_rollout`` for each rollout; ``max_steps`` and ``save_steps``
    are multiples of it. Without ``max_steps``, ``num_train_epochs`` is a whole
    number: an epoch is made of whole rollouts, a part of one need not be. The
    optimizer's defaults are those of ``TrainingArguments``, not those of a
    published run.

    Args:
        num_generations: The number of completions of each prompt, at least 2.
        updates_per_rollout: The number of optimizer steps taken on each
            rollout.
        max_completion_length: The number of positions generated after each
            prompt.
        reward_weights: The weight of each reward function in the sum; by
            default 1 for each.
        remove_unused_columns: False, and only False is supported: the reward
            functions receive the dataset's columns.
        per_device_train_batch_size: 6 by default (``TrainingArguments`` has
            8), one prompt with the default ``num_generations``.
        save_steps: 480 by default (``TrainingArguments`` has 500), a multiple
            of the default ``updates_per_rollout``.

    Raises:
        ValueError: If ``num_generations``, ``updates_per_rollout`` or
            ``max_completion_length`` is too small.
    """

    num_generations: int = field(
        default=6, metadata={"help": "Number of completions of each prompt."}
    )
    updates_per_rollout: int = field(
        default=12, metadata={"help": "Number of optimizer steps on each rollout."}
    )
    max_completion_length: int = field(
        default=256,
        metadata={"help": "Number of positions generated after each prompt."},
    )
    reward_weights: list[float] | None = field(
        default=None,
        metadata={"help": "Weight of each reward function. Default: 1 for each."},
    )
    remove_unused_columns: bool = field(
        default=False,
        metadata={"help": "Must be False: reward functions receive the columns."},
    )
    per_device_train_batch_size: int = field(
        default=6,
        metadata={
            "help": "Number of completions in a micro-batch of each process, a "
            "multiple of num_generations."
        },
    )
    save_steps: float = field(
        default=480,
        metadata={
            "help": "Save a checkpoint every this many optimizer steps, a multiple "
            "of updates_per_rollout."
        },
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        for name, least in (
            ("num_generations", 2),
            ("updates_per_rollout", 1),
            ("max_completion_length", 1),
        ):
            value = getattr(self, name)
            if value < least:
                raise ValueError(f"{name} must be at least {least}, got {value}")


class RolloutOrder(IndexSampler[int]):
    """The dataset's indices in the order the trainer reads them.

    The shuffled prompts are cut into blocks, one for each rollout of all
    processes and accumulation steps together. Within a block each prompt is
    repeated ``num_generations`` times in a row, and the block is repeated
    ``updates`` times, so that the micro-batch at one place is the same in
    every update. Prompts that do not fill a block are left out of the epoch.
    """

    def __init__(
        self, length: int, block: int, num_generations: int, updates: int, seed: int
    ) -> None:
        self.length = length
        self.block = block
        self.num_generations = num_generations
        self.updates = updates
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        used = self.length // self.block * self.block
        return used * self.num_generations * self.updates

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(derive_seed("prompts", self.seed, self.epoch))
        order = torch.randperm(self.length, generator=generator).tolist()
        for start in range(0, self.length - self.block + 1, self.block):
            for _ in range(self.updates):
                for index in order[start : start + self.block]:
                    for _ in range(self.num_generations):
                        yield index


@dataclass(frozen=True)
class Rollout:
    """The completions of one micro-batch, and one view and :class:`Update`
    for each of its updates."""

    input_ids: Tensor
    views: tuple[Sequence[MaskedView], ...]
    updates: tuple[Update, ...]


def _rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The collator: the rows themselves, which the rollout and the reward
    functions read."""
    return rows


def _has_peft_adapter(model: nn.Module) -> bool:
    if not is_peft_available():
        return False
    from peft import PeftModel

    return isinstance(model, PeftModel)


def _reward_name(function: Any) -> str:
    return str(getattr(function, "__name__", type(function).__name__))


class DiffusionRLTrainer(DiffusionTrainer):
    """Reward-based training of a masked-diffusion model on transformers'
    ``Trainer``.

    Every ``updates_per_rollout`` optimizer steps, the trainer generates
    ``num_generations`` completions of each prompt with ``sampler``, scores
    them with the reward functions, and draws the views of that many updates.
    Each step evaluates the loss of ``algorithm``, a
    :class:`~dlmkit.rl.DiffuGRPO` (d1), :class:`~dlmkit.rl.WD1` or
    :class:`~dlmkit.rl.CoupledGRPO`, on the next of these views. The
    method's training objective is not used.

    **Data.** Each row has a ``prompt``: a string, encoded as it is (without
    adding special tokens), or a list of chat messages, to which the
    tokenizer's chat template is applied with the generation prompt. All other
    columns go to the reward functions. Prompts of different lengths are
    padded on the left, and the padding is not attended to. Prompts are not
    truncated. The order is shuffled in each epoch; prompts that do not fill a
    rollout of all processes and accumulation steps are left out of it.

    **Reward functions** are called with keyword arguments: ``prompts``,
    ``completions`` and ``completion_ids``, and each other column of the
    dataset as a list, all with one entry for each completion, those of a
    prompt in a row. They return one number for each, or ``None`` where the
    function does not apply. The reward is the sum weighted by
    ``reward_weights``, over the functions that apply. A completion is given
    as text, or as ``[{"role": "assistant", "content": text}]`` for a prompt
    of messages; its tokens and its text end with the first end-of-sequence
    token (the tokenizer's ``eos_token_id``), and the text has no special
    tokens. The loss counts the same tokens.

    **Policies.** Completions and the log-probabilities of the old policy and
    of the reference are computed in eval mode, without dropout; the
    current policy in training mode, as ``Trainer`` does. With dropout in the
    model (LoRA's included), the ratio to the old policy is therefore not 1 in
    the first update. The reference is the model with its PEFT adapter
    disabled.

    **Randomness.** Completions and views are drawn from generators seeded by
    ``seed``, the step, the process and the accumulation step. Dropout draws
    from torch's default generators.

    **Logged** besides ``Trainer``'s values, as means over the completions (or
    groups) of all processes since the last log: ``reward``; ``reward_std``,
    the standard deviation within the group of a prompt; ``zero_std_ratio``,
    the share of groups whose rewards are all equal, which give no gradient
    but the KL penalty's; ``completion_length``; ``rewards/<name>`` for each
    reward function, without its weight, where it applies. They are logged
    with the first log after the rollout. For ``DiffuGRPO`` and
    ``CoupledGRPO``, ``clip_ratio`` and ``kl`` are means over each
    micro-batch's counted tokens, as in the loss, and then over the
    micro-batches of all processes since the last log, each with equal
    weight.

    **Checkpoints** hold no rollout, so a run can be resumed only from a step
    that is a multiple of ``updates_per_rollout``.

    **Not supported**, and refused: evaluation through ``Trainer`` (use
    :class:`~dlmkit.training.EvaluationTrainerCallback`, in one process, or
    evaluate the saved model), DeepSpeed, FSDP,
    :class:`~dlmkit.training.EMATrainerCallback`, iterable datasets, and what
    :class:`DiffusionTrainer` refuses.

    Args:
        model: The model to train.
        method: The diffusion method of the model, with an absorbing process
            and a parameterization that gives log-probabilities
            (``llada_method()``, ``dream_method()``).
        algorithm: The algorithm and its settings.
        args: The arguments.
        sampler: What generates the completions, such as ``LLaDASampler`` or
            ``DreamSampler``, without an end-of-sequence rule. A
            ``temperature`` of 0 is refused, also for a sampler that draws
            the positions it reveals.
        reward_funcs: One reward function or several. Their names
            (``__name__``) must differ.
        train_dataset: The prompts.
        processing_class: The model's tokenizer, with ``pad_token_id`` and
            ``eos_token_id``.
        callbacks: ``Trainer``'s callbacks.
        optimizers: ``Trainer``'s optimizer and scheduler.

    Raises:
        TypeError: If ``algorithm``, ``args``, ``sampler`` or a reward function
            is not of the type above.
        IncompatibleComponentsError: If ``method``'s process does not mask
            tokens.
        ValueError: For a setting that is not supported.
    """

    args: DiffusionRLArguments

    def __init__(
        self,
        model: nn.Module,
        method: DiffusionMethod,
        algorithm: Algorithm,
        args: DiffusionRLArguments | None = None,
        *,
        sampler: Sampler,
        reward_funcs: RewardFunction | Sequence[RewardFunction],
        train_dataset: Any,
        processing_class: Any,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[Any, Any] = (None, None),
    ) -> None:
        args = DiffusionRLArguments() if args is None else args
        if not isinstance(algorithm, Algorithm):
            raise TypeError(
                "algorithm must be a DiffuGRPO, a WD1 or a CoupledGRPO, got "
                f"{type(algorithm).__name__}"
            )
        if not isinstance(args, DiffusionRLArguments):
            raise TypeError(
                f"args must be DiffusionRLArguments, got {type(args).__name__}"
            )
        if not isinstance(sampler, Sampler):
            raise TypeError(f"sampler must be a Sampler, got {type(sampler).__name__}")
        if getattr(sampler, "temperature", None) == 0:
            raise ValueError(
                "the sampler's temperature is 0, which DiffusionRLTrainer refuses: "
                "DLMKit's LLaDASampler and DreamSampler then take the most probable "
                "tokens, and where they do not draw the positions they reveal "
                "either, the completions of a prompt are equal and their rewards "
                "give no signal"
            )
        if algorithm._uses_reference and not _has_peft_adapter(model):
            raise ValueError(
                "kl_coef is not 0, and the reference policy of the KL penalty is the "
                "model with its PEFT adapter disabled, but the model is not a "
                "PeftModel: add an adapter (peft.get_peft_model) or set kl_coef=0"
            )
        if isinstance(method, DiffusionMethod) and not satisfies(
            method.process, HasMaskingSchedule
        ):
            raise IncompatibleComponentsError(
                "reward-based training estimates log-probabilities by masking, and "
                f"{type(method.process).__name__} does not mask tokens"
            )
        self._check_rl_arguments(args)
        self._reward_functions = self._named_rewards(reward_funcs, args)
        self._check_dataset(train_dataset)
        for name in ("pad_token_id", "eos_token_id"):
            if getattr(processing_class, name, None) is None:
                raise ValueError(f"the tokenizer (processing_class) has no {name}")
        self._algorithm = algorithm
        self._sampler = sampler
        self._tokenizer = processing_class
        self._clear_rollouts()
        super().__init__(
            model,
            method,
            args,
            train_dataset=train_dataset,
            processing_class=processing_class,
            data_collator=_rows,
            callbacks=callbacks,
            optimizers=optimizers,
        )
        if self.is_deepspeed_enabled or self.is_fsdp_enabled:
            raise ValueError("DiffusionRLTrainer does not support DeepSpeed or FSDP")
        prompts = self._prompts_per_rollout()
        if len(train_dataset) < prompts:
            raise ValueError(
                f"one rollout takes {prompts} prompts (over all processes and "
                f"accumulation steps), but the dataset has {len(train_dataset)}"
            )

    # --- checks ---------------------------------------------------------------

    @staticmethod
    def _check_rl_arguments(args: DiffusionRLArguments) -> None:
        if args.per_device_train_batch_size % args.num_generations:
            raise ValueError(
                "per_device_train_batch_size counts completions and must be a "
                f"multiple of num_generations={args.num_generations}, got "
                f"{args.per_device_train_batch_size}"
            )
        updates = args.updates_per_rollout
        if args.max_steps == 0 or (args.max_steps > 0 and args.max_steps % updates):
            raise ValueError(
                "max_steps counts optimizer steps and must be a positive multiple of "
                f"updates_per_rollout={updates}, got {args.max_steps}"
            )
        # Whole epochs are whole rollouts (RolloutOrder).
        if args.max_steps < 0 and args.num_train_epochs % 1:
            raise ValueError(
                "num_train_epochs must be a whole number, so that training ends "
                f"with a rollout, got {args.num_train_epochs}: set max_steps for "
                "another length"
            )
        if args.save_strategy == "steps" and args.save_steps % updates:
            raise ValueError(
                "a checkpoint holds no rollout, so save_steps must be a multiple of "
                f"updates_per_rollout={updates}, got {args.save_steps}"
            )
        # An AcceleratorConfig once the arguments are built, whatever was given.
        loading: Any = args.accelerator_config
        unsupported = {
            "remove_unused_columns=True": args.remove_unused_columns,
            "ignore_data_skip=True, with which a resumed run takes other prompts": (
                args.ignore_data_skip
            ),
            "auto_find_batch_size": args.auto_find_batch_size,
            f"eval_strategy={str(args.eval_strategy)!r}": args.eval_strategy != "no",
            "train_sampling_strategy other than 'random'": (
                args.train_sampling_strategy != "random"
            ),
            "accelerator_config's split_batches and dispatch_batches": (
                loading.split_batches or loading.dispatch_batches
            ),
        }
        for name, given in unsupported.items():
            if given:
                raise ValueError(f"DiffusionRLTrainer does not support {name}")

    @staticmethod
    def _named_rewards(
        functions: RewardFunction | Sequence[RewardFunction],
        args: DiffusionRLArguments,
    ) -> dict[str, tuple[RewardFunction, float]]:
        listed: list[Any] = [functions] if callable(functions) else list(functions)
        if not listed:
            raise ValueError("reward_funcs is empty")
        for function in listed:
            if not callable(function) or inspect.iscoroutinefunction(function):
                raise TypeError(
                    "a reward function must be a callable that is not async, got "
                    f"{function!r}"
                )
        weights = args.reward_weights
        if weights is None:
            weights = [1.0] * len(listed)
        if len(weights) != len(listed):
            raise ValueError(
                f"reward_weights has {len(weights)} weights for {len(listed)} "
                "reward functions"
            )
        if not all(math.isfinite(weight) for weight in weights):
            raise ValueError(f"reward_weights must be finite, got {weights}")
        names = [_reward_name(function) for function in listed]
        if len(set(names)) != len(names):
            raise ValueError(
                f"the reward functions' names must differ, got {', '.join(names)}"
            )
        return dict(zip(names, zip(listed, weights, strict=True), strict=True))

    @staticmethod
    def _check_dataset(dataset: Any) -> None:
        if not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__"):
            raise ValueError(
                "train_dataset must have a length and rows by index; iterable "
                "datasets are not supported"
            )
        if not len(dataset):
            raise ValueError("train_dataset is empty")
        columns = set(dataset[0])
        if "prompt" not in columns:
            raise ValueError(
                "train_dataset needs a column 'prompt', got "
                f"{', '.join(sorted(columns))}"
            )
        taken = sorted(columns & set(REWARD_ARGUMENTS))
        if taken:
            raise ValueError(
                f"the columns {', '.join(taken)} of train_dataset have names that "
                "the trainer gives to the reward functions itself: rename them"
            )

    def _check_callback(self, callback: Any) -> None:
        kind = callback if isinstance(callback, type) else type(callback)
        if issubclass(kind, EMATrainerCallback):
            raise ValueError("DiffusionRLTrainer does not support EMATrainerCallback")
        super()._check_callback(callback)

    # --- data -----------------------------------------------------------------

    def _prompts_per_rollout(self) -> int:
        args = self.args
        completions = (
            args.per_device_train_batch_size
            * args.gradient_accumulation_steps
            * args.world_size
        )
        return completions // args.num_generations

    def _get_train_sampler(self, train_dataset: Any = None) -> RolloutOrder:
        """The order of the rows (:class:`RolloutOrder`), in place of
        ``Trainer``'s; it builds the loader and shards it over the processes."""
        dataset: Any = self.train_dataset if train_dataset is None else train_dataset
        args = self.args
        return RolloutOrder(
            len(dataset),
            self._prompts_per_rollout(),
            args.num_generations,
            args.updates_per_rollout,
            args.seed if args.data_seed is None else args.data_seed,
        )

    # --- rollouts -------------------------------------------------------------

    def _clear_rollouts(self) -> None:
        self._rollouts: list[Rollout] = []
        self._at: tuple[int, int] | None = None
        """The optimizer step and the micro-batch in it of the last
        ``training_step``."""
        self._sums: dict[str, Tensor] = {}
        """For each logged value, its sum and its count since the last log."""

    def train(self, *args: Any, **kwargs: Any) -> Any:
        """``Trainer.train``, starting with a new rollout."""
        self._clear_rollouts()
        return super().train(*args, **kwargs)

    def training_step(
        self,
        model: nn.Module,
        inputs: Any,
        num_items_in_batch: Tensor | int | None = None,
    ) -> Tensor:
        """``Trainer.training_step`` on the micro-batch's rollout, which is
        made here in the first update on it."""
        step = self.state.global_step
        previous = self._at
        slot = previous[1] + 1 if previous is not None and previous[0] == step else 0
        self._at = (step, slot)
        update = step % self.args.updates_per_rollout
        if update == 0:
            # Before the first rollout too, as the step before leaves it: the
            # change of mode is when transformers chooses the implementation of
            # some layers (its Hub kernels) for the device the weights are on.
            model.train()
            if slot == 0:
                self._rollouts = []
            self._rollouts.append(self._roll_out(inputs, slot))
        elif slot >= len(self._rollouts):
            raise ValueError(
                f"optimizer step {step} is inside a rollout, which checkpoints do "
                "not hold: resume from a step that is a multiple of "
                f"updates_per_rollout={self.args.updates_per_rollout}"
            )
        return super().training_step(
            model,
            {"rollout": self._rollouts[slot], "update": update},
            num_items_in_batch,
        )

    def _generator(self, name: str, slot: int) -> torch.Generator:
        args = self.args
        seed = derive_seed(
            name, args.seed, self.state.global_step, args.process_index, slot
        )
        return torch.Generator(device=args.device).manual_seed(seed)

    def _encode(self, prompt: Any) -> list[int]:
        if not isinstance(prompt, str):
            prompt = self._tokenizer.apply_chat_template(
                prompt, add_generation_prompt=True, tokenize=False
            )
        ids = list(self._tokenizer.encode(prompt, add_special_tokens=False))
        if not ids:
            raise ValueError("a prompt encodes to no token")
        return ids

    def _roll_out(self, rows: list[dict[str, Any]], slot: int) -> Rollout:
        """Generate, score and prepare the updates of one micro-batch: one row
        for each completion."""
        args = self.args
        device = args.device
        prompts = [self._encode(row["prompt"]) for row in rows]
        width = max(map(len, prompts))
        pad = self._tokenizer.pad_token_id
        prompt_ids = torch.tensor(
            [[pad] * (width - len(ids)) + ids for ids in prompts], device=device
        )
        lengths = torch.tensor([len(ids) for ids in prompts], device=device)
        valid = torch.arange(width, device=device) >= (width - lengths).unsqueeze(1)
        padded = not bool(valid.all())
        model = self.model
        assert model is not None
        with sampling_mode(model), self.accelerator.autocast():
            output = self._sampler.sample(
                model,
                method=self._method,
                prompt_ids=prompt_ids,
                attention_mask=valid if padded else None,
                seq_len=width + args.max_completion_length,
                generator=self._generator("rollout", slot),
            )
        if output.lengths is not None:
            raise ValueError(
                f"{type(self._sampler).__name__} stopped at the end-of-sequence "
                "token; the log-probabilities are estimated for completions whose "
                "positions are all generated: use a sampler without that rule"
            )
        input_ids = output.tokens
        response = torch.ones_like(input_ids, dtype=torch.bool)
        response[:, :width] = False
        ends = response & (input_ids == self._tokenizer.eos_token_id)
        counted = response & (ends.cumsum(1) - ends.long() == 0)
        attention_mask = (
            torch.cat([valid, response[:, width:]], dim=1) if padded else None
        )
        rewards = self._score(rows, input_ids, counted)
        self._record("completion_length", counted.sum(1))

        update = Update(
            advantages=group_advantages(
                rewards, args.num_generations, baseline=self._algorithm._baseline
            ).float(),
            counted=counted,
            num_generations=args.num_generations,
        )
        generator = self._generator("views", slot)
        # An absorbing process, checked when the trainer was built.
        process: Any = self._method.process
        views = tuple(
            self._algorithm._views(
                input_ids,
                response,
                process,
                attention_mask=attention_mask,
                generator=generator,
            )
            for _ in range(args.updates_per_rollout)
        )
        updates = [update] * len(views)
        if self._algorithm._uses_old:
            old = self._fixed_log_probs(model, input_ids, views)
            updates = [replace(u, old=v) for u, v in zip(updates, old, strict=True)]
        if self._algorithm._uses_reference:
            reference = self._fixed_log_probs(model, input_ids, views, reference=True)
            updates = [
                replace(u, reference=v) for u, v in zip(updates, reference, strict=True)
            ]
        return Rollout(input_ids=input_ids, views=views, updates=tuple(updates))

    def _log_probs(
        self, model: nn.Module, input_ids: Tensor, views: Sequence[MaskedView]
    ) -> Tensor:
        """The estimate for every policy: computed in one way, so that two
        policies with equal weights give equal values."""
        with self.accelerator.autocast():
            values = response_log_probs(self._method.bind(model), input_ids, views)
        return values.float()

    def _fixed_log_probs(
        self,
        model: nn.Module,
        input_ids: Tensor,
        views: Sequence[Sequence[MaskedView]],
        *,
        reference: bool = False,
    ) -> list[Tensor]:
        """Those of the present weights, or of the model without its adapter,
        on the views of every update."""
        # A PeftModel, checked when the trainer was built.
        adapter: Any = model
        disabled = adapter.disable_adapter() if reference else nullcontext()
        with sampling_mode(model), disabled:
            return [self._log_probs(model, input_ids, each) for each in views]

    def _score(
        self, rows: list[dict[str, Any]], input_ids: Tensor, counted: Tensor
    ) -> Tensor:
        """The weighted reward of each row, ``[B]`` in float64."""
        ids = [
            tokens[keep].tolist()
            for tokens, keep in zip(input_ids, counted, strict=True)
        ]
        prompts = [row["prompt"] for row in rows]
        completions: list[Any] = []
        for prompt, each in zip(prompts, ids, strict=True):
            text = self._tokenizer.decode(each, skip_special_tokens=True)
            message = [{"role": "assistant", "content": text}]
            completions.append(text if isinstance(prompt, str) else message)
        columns = {
            name: [row[name] for row in rows] for name in rows[0] if name != "prompt"
        }
        scores = []
        weights = []
        for name, (function, weight) in self._reward_functions.items():
            given = function(
                prompts=prompts,
                completions=completions,
                completion_ids=ids,
                **columns,
            )
            values = [None if value is None else float(value) for value in given]
            if len(values) != len(rows):
                raise ValueError(
                    f"the reward function {name} gave {len(values)} values for "
                    f"{len(rows)} completions"
                )
            if any(value is not None and not math.isfinite(value) for value in values):
                raise ValueError(
                    f"the reward function {name} gave a value that is not finite"
                )
            scores.append([math.nan if value is None else value for value in values])
            weights.append(weight)
        table = torch.tensor(scores, dtype=torch.float64, device=input_ids.device)
        applies = ~table.isnan()
        if not bool(applies.any(0).all()):
            raise ValueError("every reward function gave None for a completion")
        for name, values, valid in zip(
            self._reward_functions, table, applies, strict=True
        ):
            self._record(f"rewards/{name}", values[valid])
        scale = torch.tensor(weights, dtype=torch.float64, device=table.device)
        rewards = (table * scale.unsqueeze(1)).nansum(0)
        deviation = rewards.view(-1, self.args.num_generations).std(dim=1)
        self._record("reward", rewards)
        self._record("reward_std", deviation)
        self._record("zero_std_ratio", deviation < 1e-6)
        return rewards

    # --- the loss -------------------------------------------------------------

    def compute_loss(
        self,
        model: nn.Module,
        inputs: Mapping[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Tensor | int | None = None,
    ) -> Tensor | tuple[Tensor, LossOutput]:
        """The algorithm's loss on one update of a rollout, with ``model`` in
        the mode it is in. ``inputs`` are those that ``training_step``
        makes."""
        del num_items_in_batch
        rollout: Rollout = inputs["rollout"]
        index: int = inputs["update"]
        update = rollout.updates[index]
        self._method.train(model.training)
        log_probs = self._log_probs(model, rollout.input_ids, rollout.views[index])
        loss = self._algorithm._loss(log_probs, update)
        if not bool(loss.isfinite()):
            raise FloatingPointError(
                f"the loss is {loss.item()} at optimizer step {self.state.global_step}"
            )
        metrics = self._algorithm._metrics(log_probs.detach(), update)
        for name, value in metrics.items():
            self._record(name, value)
        if return_outputs:
            return loss, LossOutput(loss=loss, metrics=metrics)
        return loss

    def prediction_step(self, *args: Any, **kwargs: Any) -> Any:
        """Refused: there is no loss of a dataset without rollouts."""
        raise NotImplementedError(
            "DiffusionRLTrainer does not evaluate or predict: use an "
            "EvaluationTrainerCallback, or dlmkit.evaluation.evaluate on the model"
        )

    # --- logging --------------------------------------------------------------

    def _record(self, name: str, values: Tensor) -> None:
        values = values.detach().double().reshape(-1)
        entry = torch.stack([values.sum(), values.new_tensor(float(values.numel()))])
        held = self._sums.get(name)
        self._sums[name] = entry if held is None else held + entry

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """``Trainer.log``, with the means of what was recorded since the last
        log, over all processes."""
        if self._sums:
            # Every process records the same names in the same order.
            names = list(self._sums)
            totals: Any = self.accelerator.reduce(
                torch.stack(list(self._sums.values())), reduction="sum"
            )
            self._sums = {}
            for name, (total, count) in zip(names, totals.tolist(), strict=True):
                if count:
                    logs[name] = total / count
        super().log(logs, start_time)
