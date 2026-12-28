"""Running a task with a model (and, for a generation task, a sampler), and
recording the conditions that produced its numbers."""

import hashlib
import importlib.metadata
import inspect
import json
import platform
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, cast

import torch
from torch import Tensor

from dlmkit.evaluation._records import (
    generator_state_sha256,
    to_json_value,
    weights_sha256,
)
from dlmkit.evaluation._tasks import (
    GenerationRequest,
    GenerationTask,
    ModelScoringTask,
    Task,
    TaskScores,
)

if TYPE_CHECKING:
    from torch import nn

    from dlmkit.methods.method import DiffusionMethod
    from dlmkit.samplers.base import SamplingModel


class _Sampler(Protocol):
    # ``attention_mask`` is passed only for a batch with padding.
    def sample_bound(
        self,
        bound: "SamplingModel",
        /,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        prompt_ids: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> Any: ...


@dataclass
class EvaluationResult:
    """The metrics of one run of a task, with the conditions of the run.

    Attributes:
        task: The task's registered name.
        metrics: The task's aggregated metrics.
        per_example: One mapping of metric names to numbers per example.
        conditions: How the numbers were produced:

            - ``task``: name, kind, arguments (``config()``) and ``data``,
              where the examples come from (``provenance()``: a Hub
              dataset's repository, revision, split and columns, or the
              SHA-256 of in-memory examples, and their number).
            - ``sampler`` (generation tasks): ``{"class": ..., "config":
              ...}``, the sampler's qualified class name and registry
              configuration, or ``{"class": ..., "config": None,
              "unavailable": ...}`` with the exception's type name when the
              configuration cannot be written (an unregistered sampler; no
              ``repr`` is recorded); ``nfe`` and
              ``nfe_per_batch``, the model calls, ``examples_per_batch``,
              and ``nfe_per_example``, the mean over the examples of the
              calls of their batch (the generation budget per example; a
              call evaluates every row of its batch); ``padding``, the
              ``pad_token_id`` given and the numbers of examples padded by
              the runner (``runner_padded_examples``) and by the task's
              requests (``task_padded_examples``).
            - ``device``: the device the evaluation ran on.
            - ``generator``: its device, ``initial_seed()`` and the SHA-256
              of its state when the run started (so that a generator that
              has already drawn is told apart from a fresh one).
            - ``model``: class, number of parameters and, for a transformers
              model, the configuration's ``name_or_path``, its Hub commit
              (``commit_hash``, read from the configuration's
              ``_commit_hash``) and the SHA-256 of the configuration's JSON.
              transformers does not keep that attribute on a loaded model,
              so ``commit_hash`` is ``None`` unless the caller has set
              ``model.config._commit_hash``. Without ``weights_sha256=True``,
              two checkpoints with the same configuration are
              indistinguishable in the record (``weights_sha256`` is then
              ``None``). ``components``: the model's ``process``,
              ``parameterization`` and ``objective`` as they are when the
              run starts, each as ``{"class": ..., "config": ...}`` (its
              qualified class name and registry configuration, nested
              components such as the time sampler included), as
              ``{"class": ..., "config": None, "unavailable": ...}`` when
              the configuration cannot be read (``unavailable`` is the
              exception's type name, such as ``"ComponentConfigError"`` for
              an unregistered class; no message and no ``repr`` are
              recorded), or ``None`` when the model has no such attribute.
              For a ``torch.nn.Module``, ``parameter_dtypes`` and
              ``buffer_dtypes``: the number of
              elements of each dtype. For a model bound to a
              diffusion method, ``class``, the configuration and
              ``weights_sha256`` are those of the model (without its
              training wrappers), ``components`` the method's, the
              counts cover both, and ``method`` has the method's
              ``time_input`` and, with ``weights_sha256=True``, the
              SHA-256 of its own state dict (``state_sha256``; ``None``
              for a method without tensors). These are aids for comparing records,
              not a proof that two records are comparable: the network's
              configuration, user code and changes made during the run are
              not covered by them.
            - ``batch_size``, ``num_examples`` and ``environment`` (the
              versions of Python, DLMKit, torch and transformers).
        tokens: The generated sequences, one list of token ids per example,
            when the run kept them (``keep_tokens=True``). Each has its
            request's own width (without the runner's padding); with
            ``lengths``, the positions from an example's length on hold the
            sampler's padding.
        lengths: When the sampler returned ``SamplerOutput.lengths`` (a
            sampler with an end-of-sequence rule), where each example's
            output ends, one per example, in the coordinates of ``tokens``
            (the request's canvas, without the runner's padding); kept
            whatever ``keep_tokens`` is. An example of a batch for which the
            sampler returned none has its request's full width. ``None``
            when no batch returned lengths.
    """

    task: str
    metrics: dict[str, float]
    per_example: list[dict[str, float]]
    conditions: dict[str, Any]
    tokens: list[list[int]] | None = field(default=None)
    lengths: list[int] | None = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        """The record as JSON values (``to_json_value``: non-finite numbers
        become strings, tensors and NumPy scalars their values). The entry
        ``lengths`` is present only when :attr:`lengths` is not ``None``.

        Raises:
            TypeError: For a value that is not a JSON value, naming its path.
        """
        record: dict[str, Any] = {
            "task": self.task,
            "metrics": self.metrics,
            "per_example": self.per_example,
            "conditions": self.conditions,
            "tokens": self.tokens,
        }
        # Only a run whose sampler returned lengths has the entry, so that
        # the record of a fixed-length run keeps its keys.
        if self.lengths is not None:
            record["lengths"] = self.lengths
        return to_json_value(record)

    def to_json(self, **kwargs: Any) -> str:
        """``json.dumps`` of :meth:`to_dict` (``kwargs`` are passed on)."""
        return json.dumps(self.to_dict(), allow_nan=False, **kwargs)


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _qualified(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _described(component: object) -> dict[str, Any]:
    """A component (a sampler, or a part of the model) for a record: its
    qualified class name and its registry configuration.

    Whatever goes wrong while writing the configuration is recorded, not
    raised: the configuration is then ``None`` and ``unavailable`` names the
    exception's type (``"ComponentConfigError"`` for an unregistered or
    redefined class). Neither the exception's message nor the component's
    ``repr`` is recorded: a default ``repr`` holds a memory address, which
    would make two records of the same run differ, and a custom one may hold
    paths or large text.
    """
    from dlmkit.registry import to_config

    record: dict[str, Any] = {"class": _qualified(type(component))}
    try:
        record["config"] = to_config(component)
    except Exception as error:  # any failure is recorded, not raised
        record["config"] = None
        record["unavailable"] = type(error).__name__
    return record


def _sampler_config(sampler: object) -> dict[str, Any]:
    return _described(sampler)


_COMPONENTS = ("process", "parameterization", "objective")
"""The components without weights of a method, recorded in clear."""


def _component(model: object, name: str) -> dict[str, Any] | None:
    """The live component ``name`` (not the configuration it was built from:
    what ran), as :func:`_described` writes it; ``None`` when the model has
    no such attribute. A failure to read the attribute is recorded too, so
    that a component no task uses cannot stop an evaluation."""
    try:
        component = getattr(model, name, None)
    except Exception as error:  # any failure is recorded, not raised
        return {"class": None, "config": None, "unavailable": type(error).__name__}
    if component is None:
        return None
    return _described(component)


def _dtypes(tensors: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tensor in tensors:
        key = str(tensor.dtype).removeprefix("torch.")
        counts[key] = counts.get(key, 0) + tensor.numel()
    return dict(sorted(counts.items()))


def _bound_parts(model: object) -> tuple[object, Any]:
    """For a model bound to a diffusion method, the model it holds (inside
    its wrappers) and the method; for any other model, itself and ``None``."""
    # A bound model exists only once its module is imported; nothing is
    # imported here.
    methods = sys.modules.get("dlmkit.methods.method")
    if methods is not None and isinstance(model, methods.BoundMethod):
        return model.network, model.method
    return model, None


def model_identity(model: object, *, hash_weights: bool = False) -> dict[str, Any]:
    """The model's identity for an evaluation record (see
    :class:`EvaluationResult`); ``hash_weights`` adds the SHA-256 of the
    state dict (``weights_sha256``), which reads every parameter once.

    For a model bound to a diffusion method, the class, the configuration
    and the weights are those of the model inside (without its training
    wrappers), the components are the method's, the parameters and buffers
    counted are those of both, and ``method`` holds what identifies the
    method beyond its components: its ``time_input`` and, with
    ``hash_weights``, the SHA-256 of its own state dict (``state_sha256``,
    in the format of ``weights_sha256``; ``None`` without ``hash_weights``
    or when the method holds no tensor). Other models' records have no
    ``method``."""
    inside, method = _bound_parts(model)
    identity: dict[str, Any] = {"class": _qualified(type(inside))}
    config = getattr(inside, "config", None)
    to_json_string = getattr(config, "to_json_string", None)
    if callable(to_json_string):
        text = to_json_string(use_diff=False)
        identity["name_or_path"] = getattr(config, "name_or_path", None) or None
        commit = getattr(config, "_commit_hash", None)
        identity["commit_hash"] = commit if isinstance(commit, str) else None
        identity["config_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    identity["components"] = {name: _component(model, name) for name in _COMPONENTS}
    if isinstance(model, torch.nn.Module):
        identity["num_parameters"] = sum(p.numel() for p in model.parameters())
        identity["parameter_dtypes"] = _dtypes(model.parameters())
        identity["buffer_dtypes"] = _dtypes(model.buffers())
        identity["weights_sha256"] = (
            weights_sha256(cast(torch.nn.Module, inside)) if hash_weights else None
        )
    elif hash_weights:
        raise TypeError("weights_sha256=True needs a torch.nn.Module")
    if method is not None:
        hashed = hash_weights and bool(method.state_dict())
        identity["method"] = {
            "time_input": method.time_input,
            "state_sha256": weights_sha256(method) if hashed else None,
        }
    return identity


def environment() -> dict[str, str | None]:
    """The versions of Python, DLMKit, torch and transformers."""
    import dlmkit

    return {
        "python": platform.python_version(),
        "dlmkit": dlmkit.__version__,
        "torch": torch.__version__,
        "transformers": _version("transformers"),
    }


def _batches(
    requests: Sequence[GenerationRequest], batch_size: int, pad: bool
) -> list[list[int]]:
    # Examples whose requests share the canvas length, the presence of a
    # prompt and the number of free positions are generated together (the
    # confidence unmasking sampler needs the same number of free positions
    # in every row), in chunks of batch_size, in the order of their first
    # example. With padding, prompted requests of different lengths share a
    # batch when they leave the same number of free positions.
    groups: dict[tuple[int | None, bool, int], list[int]] = {}
    for index, request in enumerate(requests):
        prompted = request.prompt_ids is not None
        length = None if pad and prompted else request.seq_len
        key = (length, prompted, request.num_free)
        groups.setdefault(key, []).append(index)
    batches: list[list[int]] = []
    for indices in groups.values():
        for start in range(0, len(indices), batch_size):
            batches.append(indices[start : start + batch_size])
    return batches


@dataclass(frozen=True)
class _Call:
    """The arguments of one ``sampler.sample_bound`` call, and the left padding the
    runner added to each of its rows."""

    indices: list[int]
    batch_size: int | None
    seq_len: int
    prompt_ids: Tensor | None
    prompt_mask: Tensor | None
    attention_mask: Tensor | None
    padding: list[int]

    def arguments(self) -> dict[str, Any]:
        """The keyword arguments of ``sample`` (``attention_mask`` only when
        a row has padding, so that a sampler without it is called as
        before)."""
        arguments: dict[str, Any] = {
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "prompt_ids": self.prompt_ids,
            "prompt_mask": self.prompt_mask,
        }
        if self.attention_mask is not None:
            arguments["attention_mask"] = self.attention_mask
        return arguments


def _calls(
    requests: Sequence[GenerationRequest],
    batch_size: int,
    target: torch.device,
    pad_token_id: int | None,
) -> list[_Call]:
    calls = []
    for indices in _batches(requests, batch_size, pad_token_id is not None):
        batch = [requests[i] for i in indices]
        first = batch[0]
        if first.prompt_ids is None:
            calls.append(
                _Call(
                    indices,
                    len(batch),
                    first.seq_len,
                    None,
                    None,
                    None,
                    [0] * len(batch),
                )
            )
            continue
        length = max(r.seq_len for r in batch)
        ids, fixed, valid, padding = [], [], [], []
        for request in batch:
            assert request.prompt_ids is not None and request.prompt_mask is not None
            extra = length - request.seq_len
            padding.append(extra)
            own = (
                torch.ones(request.seq_len, dtype=torch.bool)
                if request.attention_mask is None
                else request.attention_mask.cpu()
            )
            ids.append(
                torch.cat(
                    [
                        torch.full((extra,), pad_token_id or 0, dtype=torch.long),
                        request.prompt_ids.cpu().long(),
                    ]
                )
            )
            fixed.append(
                torch.cat(
                    [torch.ones(extra, dtype=torch.bool), request.prompt_mask.cpu()]
                )
            )
            valid.append(torch.cat([torch.zeros(extra, dtype=torch.bool), own]))
        mask = torch.stack(valid)
        calls.append(
            _Call(
                indices,
                None,
                length,
                torch.stack(ids).to(target),
                torch.stack(fixed).to(target),
                None if bool(mask.all()) else mask.to(target),
                padding,
            )
        )
    return calls


def _preflight(
    model: "SamplingModel",
    sampler: object,
    calls: Sequence[_Call],
    generator: torch.Generator,
    device: torch.device | str | None,
) -> None:
    # The checks that the samplers make at the start of `sample_bound`, made for
    # every call before the first one, so that an incompatible request fails
    # before anything is generated.
    from dlmkit.samplers.base import (
        check_generator,
        check_length,
        check_padding,
        check_prompt,
        make_canvas,
        sampling_device,
    )

    sampling = sampling_device(model, device)
    check_generator(generator, sampling)
    check = getattr(sampler, "check", None)
    if callable(check):
        check(model)
    check_canvas = getattr(sampler, "check_canvas", None)
    for call in calls:
        arguments = {"attention_mask": None, **call.arguments()}
        canvas = make_canvas(device=sampling, **arguments)
        if callable(check_canvas):
            check_canvas(model, canvas)
        else:
            # A sampler without the hook: the checks every sampler makes.
            check_length(model, canvas)
            check_prompt(sampler, model, canvas)
        # Whatever its own hook checks, padding needs the declared capability.
        check_padding(sampler, canvas)


def check_bound(model: object) -> None:
    """Refuse, for :func:`evaluate_bound`, a model that is not bound to a
    method, where the members of ``SamplingModel`` are read.

    Raises:
        TypeError: With the call that takes the model itself.
    """
    from dlmkit.samplers.base import check_sampling_model

    check_sampling_model(model, calls="evaluate(model, task, method=method)")


def _takes_lengths(task: GenerationTask) -> bool:
    """Whether the task's ``score`` names a ``lengths`` parameter."""
    parameter = inspect.signature(task.score).parameters.get("lengths")
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def evaluate(
    model: "nn.Module",
    task: Task,
    *,
    method: "DiffusionMethod | None" = None,
    sampler: _Sampler | None = None,
    generator: torch.Generator,
    batch_size: int = 32,
    device: torch.device | str | None = None,
    keep_tokens: bool = False,
    weights_sha256: bool = False,
    pad_token_id: int | None = None,
) -> EvaluationResult:
    """Run ``task`` and record the conditions that produced its numbers.

    ``model`` is bound to ``method`` once, however many batches the task has,
    and :func:`evaluate_bound` runs the task with the bound model.
    ``method`` and, for a generation task, ``sampler`` can be left out when the
    model's class declares a default (``default_method()``,
    ``default_sampler()``); what was used is in the record, as when it is
    given. A class that declares none is refused. Whether the weights were
    trained with the method cannot be checked.

    The runner dispatches on the task's kind:

    - :class:`GenerationTask`: every example's request is generated with
      ``sampler`` and ``model``, and the task scores the tokens.
      Requests are grouped by canvas length, prompt and number of free
      positions and generated in batches of at most ``batch_size``, in a
      fixed order. A request's padding (``GenerationRequest.attention_mask``)
      is passed to the sampler's ``attention_mask``; a sampler must declare
      ``supports_padding`` to take it (otherwise a padded batch fails the
      preflight with ``IncompatibleComponentsError``). With ``pad_token_id``
      and a sampler that declares ``supports_padding``, prompted
      requests of different lengths that leave the same number of free
      positions share a batch: the shorter ones are left-padded with
      ``pad_token_id`` (fixed, not attended to), and the task scores each
      request's own canvas without that padding. Left padding moves the
      positions of a request, so the sampled tokens can differ from those
      of the request alone. Before the first sample, every batch is checked
      as the samplers check their arguments (generator device and index,
      the sampler's ``check(model)``, then its ``check_canvas(model,
      canvas)``: the length bound of the model's network, prompt and padding
      support, and the sampler's own rules about the canvas): an
      incompatible request fails before anything is generated. A failure
      during sampling or scoring propagates and returns no partial result.
      A sampler whose rows end at different lengths (``variable_length``;
      ``SamplerOutput.lengths``) needs a task whose ``score`` names a
      ``lengths`` parameter, and the pair is refused before anything is
      generated otherwise. The runner passes ``lengths`` to ``score`` only
      when the sampler returned them and the task names the parameter, in
      each request's own coordinates (the runner's left padding taken off),
      and records them per example (:attr:`EvaluationResult.lengths`).
    - :class:`ModelScoringTask`: the task scores its examples with ``model``
      and ``generator``, in batches of at most ``batch_size``; no sampler and
      no ``pad_token_id`` (either given is an error).

    Every random number comes from ``generator``. Memory: the examples, the
    per-example scores and each batch's :class:`TaskScores` are kept until
    the end (they make the result); generated tokens are kept only with
    ``keep_tokens``, and each batch's tensors are released after scoring.
    To measure the trade-off between model calls and quality, run a
    generation task once per sampler setting and compare the records'
    ``nfe``.

    Args:
        model: The model, as ``method.bind`` takes it (a training wrapper
            included).
        task: The task.
        method: The method to evaluate the model with, used as given. When it
            is left out, the one that the model's class declares. A task that
            measures the method's objective
            (:class:`~dlmkit.evaluation.HeldOutBatchOneLoss`) then measures
            the default one's: pass the method of a model trained with
            another objective.
        sampler: For a generation task: anything with the samplers'
            ``sample_bound(...)`` call
            (:meth:`dlmkit.samplers.Sampler.sample_bound`). When it is left
            out, the one that the model's class declares, whatever the method
            is.
        generator: The generator of every random number, on ``device``; its
            device, initial seed and the hash of its state at the start are
            recorded.
        batch_size: The most examples at once.
        device: The device the evaluation runs on, for both kinds of task:
            by default the model's (``model.device``, else its first
            parameter's, else the CPU). The generator must be on it; a
            generation task samples on it, and a model-scoring task allocates
            on the generator's device, which is then this one. Recorded in
            the conditions.
        keep_tokens: Keep the generated tokens in the result.
        weights_sha256: Record the SHA-256 of the model's state dict (one
            read of every parameter; seconds to minutes for a large model).
        pad_token_id: For a generation task, the token that left-pads
            prompted requests of different lengths into one batch (see
            above); ``None`` (the default) generates requests of different
            lengths apart. Recorded in the conditions with the numbers of
            examples padded by the runner and by the task.

    Raises:
        ValueError: If the task has no example, ``batch_size`` is not
            positive, a model-scoring task is given a sampler or a
            ``pad_token_id``, the generator is not on
            ``device``, a preflight check fails, a ``variable_length``
            sampler is given a task whose ``score`` does not take
            ``lengths``, or a sampler returns lengths for such a task.
        TypeError: If the task is neither kind, ``pad_token_id`` is not an
            integer, the model is already bound to a method or made by hand
            (:func:`evaluate_bound` takes these), or ``method``, or for a
            generation task ``sampler``, is left out and the model's class
            declares no default.
        IncompatibleComponentsError: If the model and the method do not fit,
            or the sampler cannot take a request.
    """
    from dlmkit.methods._entry import bind_for, default_sampler_of

    bound = bind_for(model, method, entry="evaluate")
    if sampler is None and isinstance(task, GenerationTask):
        sampler = default_sampler_of(model, entry="evaluate")
    return evaluate_bound(
        bound,
        task,
        sampler=sampler,
        generator=generator,
        batch_size=batch_size,
        device=device,
        keep_tokens=keep_tokens,
        weights_sha256=weights_sha256,
        pad_token_id=pad_token_id,
    )


def evaluate_bound(
    bound: "SamplingModel",
    task: Task,
    *,
    sampler: _Sampler | None = None,
    generator: torch.Generator,
    batch_size: int = 32,
    device: torch.device | str | None = None,
    keep_tokens: bool = False,
    weights_sha256: bool = False,
    pad_token_id: int | None = None,
) -> EvaluationResult:
    """:func:`evaluate` for extensions: it takes a model bound to its method
    (``method.bind(model)``) or a :class:`~dlmkit.samplers.SamplingModel` made
    by hand, and chooses neither a method nor a sampler. The other arguments,
    the result and the exceptions are those of :func:`evaluate`, which calls
    this with the model it has bound.

    ``bound`` is handed on as it is: to ``sampler.sample_bound(bound, ...)``,
    and to a model-scoring task's ``score_with_model(bound, ...)``. What a
    scoring task reads of it is the task's own rule: the three likelihood
    bounds of DLMKit need the members of ``SamplingModel``, and
    ``HeldOutBatchOneLoss`` an ``objective`` and a call that returns the loss,
    which a bound model has.

    Raises:
        TypeError: As :func:`evaluate`, and if a model that is not bound is
            given with a generation task or one of the three likelihood
            bounds.
        ValueError: As :func:`evaluate`, and if a generation task has no
            sampler.
        IncompatibleComponentsError: As :func:`evaluate`.
    """
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if not isinstance(task, GenerationTask | ModelScoringTask):
        raise TypeError(
            f"{type(task).__name__} is neither a GenerationTask nor a "
            "ModelScoringTask, the kinds the runner knows"
        )
    label = task.name or type(task).__name__
    if isinstance(task, GenerationTask) and sampler is None:
        raise ValueError(f"the generation task {label} needs a sampler")
    if isinstance(task, ModelScoringTask) and sampler is not None:
        raise ValueError(
            f"the model-scoring task {label} scores with the model and takes no sampler"
        )
    if isinstance(task, ModelScoringTask) and pad_token_id is not None:
        raise ValueError(
            f"pad_token_id pads generation requests; the model-scoring task {label} "
            "pads its own batches"
        )
    if pad_token_id is not None and (
        isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int)
    ):
        raise TypeError(f"pad_token_id must be an integer, got {pad_token_id!r}")
    if isinstance(task, GenerationTask):
        check_bound(bound)
    from dlmkit.samplers.base import check_generator, sampling_device

    # One meaning of `device` for both kinds of task: the device the
    # evaluation runs on (by default the model's), which the generator must
    # be on; a model-scoring task allocates on the generator's device.
    running = sampling_device(bound, device)
    check_generator(generator, running)
    examples = list(task.examples())
    if not examples:
        raise ValueError(f"the task {label} has no example")
    conditions: dict[str, Any] = {
        "task": {
            "name": task.name,
            "kind": task.kind,
            "arguments": task.config(),
            "data": task.provenance(),
        },
        "generator": {
            "device": str(generator.device),
            "initial_seed": generator.initial_seed(),
            "state_sha256": generator_state_sha256(generator),
        },
        "device": str(running),
        "batch_size": batch_size,
        "num_examples": len(examples),
        "model": model_identity(bound, hash_weights=weights_sha256),
        "environment": environment(),
    }
    per_example: list[dict[str, float] | None] = [None] * len(examples)
    tokens: list[list[int] | None] | None = (
        [None] * len(examples) if keep_tokens else None
    )
    ends: list[int | None] = [None] * len(examples)
    returned_lengths = False
    scores: list[TaskScores] = []

    def record(indices: Sequence[int], batch_scores: TaskScores) -> None:
        if len(batch_scores.per_example) != len(indices):
            raise ValueError(
                f"the task scored {len(batch_scores.per_example)} examples of a "
                f"batch of {len(indices)}"
            )
        scores.append(batch_scores)
        for position, index in enumerate(indices):
            per_example[index] = batch_scores.per_example[position]

    if isinstance(task, ModelScoringTask):
        for begin in range(0, len(examples), batch_size):
            indices = list(range(begin, min(begin + batch_size, len(examples))))
            batch = [examples[i] for i in indices]
            record(indices, task.score_with_model(bound, batch, generator=generator))
    else:
        assert sampler is not None
        # The task's signature is read only when lengths are involved, so
        # that a fixed-length run does exactly what it did before.
        variable = bool(getattr(sampler, "variable_length", False))
        if variable and not _takes_lengths(task):
            raise ValueError(
                f"{type(sampler).__name__} ends rows at different lengths "
                f"(variable_length), but the task {label}'s score does not take "
                "lengths and would read past each row's end; give the task a "
                "score(examples, tokens, *, lengths=None)"
            )
        if variable:
            from dlmkit.evaluation.tasks.prompted import (
                PromptedTask,
                _check_answer_text,
            )

            # The prompted form's own score reads each answer through
            # answer_text; a subclass's one-argument answer_text is refused
            # here, before generating (a task's own score is checked when it
            # scores).
            if (
                isinstance(task, PromptedTask)
                and getattr(task.score, "__func__", None) is PromptedTask.score
            ):
                _check_answer_text(task)
        requests = [task.request(example) for example in examples]
        # Padding by the runner needs a sampler that declares padding support;
        # for any other, requests of different lengths are generated apart.
        pad = pad_token_id if getattr(sampler, "supports_padding", False) else None
        calls = _calls(requests, batch_size, generator.device, pad)
        _preflight(bound, sampler, calls, generator, device)
        nfe_per_batch: list[int | None] = []
        for call in calls:
            output = sampler.sample_bound(
                bound, **call.arguments(), generator=generator, device=device
            )
            generated = output.tokens.detach().to("cpu")
            nfe = getattr(output, "nfe", None)
            nfe_per_batch.append(None if nfe is None else int(nfe))
            found = getattr(output, "lengths", None)
            ended = None if found is None else found.detach().to("cpu").long()
            if ended is not None and not _takes_lengths(task):
                raise ValueError(
                    f"{type(sampler).__name__} returned lengths without declaring "
                    f"variable_length, and the task {label}'s score does not take "
                    "them; declare variable_length = True on the sampler so that "
                    "the pair is refused before generating"
                )
            # The task scores each request's own canvas, without the runner's
            # padding: rows of one length at a time.
            # ``lengths`` is an optional keyword of ``score``, outside the
            # abstract signature; it is passed only when the task names it.
            score = cast(Callable[..., TaskScores], task.score)
            widths: dict[int, list[int]] = {}
            for position, extra in enumerate(call.padding):
                widths.setdefault(extra, []).append(position)
            for extra, positions in widths.items():
                indices = [call.indices[p] for p in positions]
                rows = generated[positions, extra:]
                batch = [examples[i] for i in indices]
                if ended is None:
                    record(indices, task.score(batch, rows))
                    own = [rows.shape[1]] * len(indices)
                else:
                    # The ends in each request's own coordinates.
                    shifted = ended[positions] - extra
                    record(indices, score(batch, rows, lengths=shifted))
                    own = shifted.tolist()
                    returned_lengths = True
                for index, end in zip(indices, own, strict=True):
                    ends[index] = end
                if tokens is not None:
                    for row, index in zip(rows, indices, strict=True):
                        tokens[index] = row.tolist()
            del output, generated
        known = [n for n in nfe_per_batch if n is not None]
        complete = len(known) == len(nfe_per_batch)
        sizes = [len(call.indices) for call in calls]
        conditions["sampler"] = _sampler_config(sampler)
        conditions["nfe"] = sum(known) if complete else None
        conditions["nfe_per_batch"] = nfe_per_batch
        conditions["examples_per_batch"] = sizes
        # Each example sees every model call of its batch: the mean over the
        # examples of their batch's calls is the generation budget per
        # example.
        conditions["nfe_per_example"] = (
            sum(n * size for n, size in zip(known, sizes, strict=True)) / sum(sizes)
            if complete
            else None
        )
        conditions["padding"] = {
            "pad_token_id": pad_token_id,
            "runner_padded_examples": sum(
                1 for call in calls for extra in call.padding if extra > 0
            ),
            "task_padded_examples": sum(
                1
                for request in requests
                if request.attention_mask is not None
                and not bool(request.attention_mask.all())
            ),
        }
    return EvaluationResult(
        task=task.name,
        metrics=task.aggregate(scores),
        per_example=[row if row is not None else {} for row in per_example],
        conditions=conditions,
        tokens=None if tokens is None else [row for row in tokens if row is not None],
        lengths=[end for end in ends if end is not None] if returned_lengths else None,
    )
