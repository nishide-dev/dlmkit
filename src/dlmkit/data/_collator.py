"""Padding examples into a training batch of the composed model."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

IGNORE_INDEX = -100
"""The label of a position that the loss leaves out, as in transformers."""


def _ids(example: Mapping[str, Any], name: str, index: int) -> list[int]:
    value = example[name]
    if isinstance(value, Tensor):
        if value.ndim != 1:
            raise ValueError(f"{name} must be one sequence, got shape {value.shape}")
        value = value.tolist()
    try:
        return [int(token) for token in value]
    except (TypeError, ValueError, OverflowError) as error:
        # A None inside a sequence (a NaN under datasets' torch format) is
        # not an absent key: name the key rather than fail inside int().
        # Only what int() refuses is caught; a finite float is truncated.
        raise type(error)(
            f"{name} of example {index} must hold token ids: {error}"
        ) from error


class DiffusionLanguageModelCollator:
    """Pad examples into a batch of
    :class:`~dlmkit.models.DiffusionLanguageModel`'s training inputs.

    An example is a mapping with either

    - ``input_ids`` (a sequence of token ids) and optionally ``labels`` of the
      same length (``-100`` marks context: a valid position kept clean and
      not scored), or
    - ``prompt_ids`` and ``completion_ids``: the sequence is the prompt
      followed by the completion, and the prompt is context (its labels are
      ``-100``), the shape of prompt-completion fine-tuning.

    A key whose value is ``None`` counts as absent. A ``datasets.Dataset``
    that holds examples of several forms gives every row every column, with
    ``None`` where the example has none: its rows collate as the examples
    without those keys. An example that was refused, or failed, only because
    of a key given as ``None`` is read by its other keys; in particular,
    ``labels`` given as ``None`` do not restrict the loss: the example
    trains on all of its own tokens.

    The batch holds ``input_ids`` padded on the right with ``pad_token_id``,
    ``attention_mask`` (1 at the example's positions, 0 at padding, as
    transformers' tokenizers give it) and ``labels``: an example's own labels,
    ``-100`` over a prompt, or else its own tokens, padded with ``-100``.
    Other keys are dropped: to carry an input that the objective takes
    besides the tokens (a class label), wrap the collator and add the key to
    the batch it returns. Padding is neither attended to, noised nor
    scored, so the pad id only has to be a token of the vocabulary. Labels
    equal to the tokens (``-100`` only at padding) train exactly as a batch
    without labels: every valid position is a target.

    It is a plain callable: pass it to ``transformers.Trainer`` as
    ``data_collator`` or to a ``DataLoader`` as ``collate_fn``. ``Trainer``
    computes an evaluation loss (``eval_loss``) only for batches that hold
    every name of ``TrainingArguments.label_names`` (by default ``labels``),
    which is why the batch always has them. ``Trainer`` also drops the
    columns that the model's ``forward`` does not name, among them
    ``prompt_ids`` and ``completion_ids``: give it
    ``TrainingArguments(remove_unused_columns=False)`` for such examples.

    Args:
        pad_token_id: The token id written at padded positions.

    Raises:
        ValueError: For an empty list of examples, an example with neither
            ``input_ids`` nor both ``prompt_ids`` and ``completion_ids`` (one
            of the two alone, also beside ``input_ids``), or labels of
            another length than the input ids. The message of an example
            without token ids also names the keys given as ``None``.
        TypeError: For a value of a used key whose elements ``int()``
            refuses, such as a ``None`` inside a sequence (``ValueError``
            for a NaN, as datasets' torch format reads such a sequence, or
            for a string; ``OverflowError`` for an infinity). The message
            names the key and the example. Nothing else is validated: a
            finite float is truncated by ``int()``.
    """

    def __init__(self, pad_token_id: int) -> None:
        if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
            raise TypeError(f"pad_token_id must be an integer, got {pad_token_id!r}")
        if pad_token_id < 0:
            raise ValueError(f"pad_token_id must be non-negative, got {pad_token_id}")
        self.pad_token_id = pad_token_id

    def __call__(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, Tensor]:
        if not examples:
            raise ValueError("no examples to collate")
        rows: list[tuple[list[int], list[int] | None]] = []
        for index, example in enumerate(examples):
            # A key given as None is an absent key: a datasets.Dataset that
            # holds examples of several forms gives every row every column,
            # with None where the example has none.
            given = {key for key, value in example.items() if value is not None}
            if "prompt_ids" in given and "completion_ids" in given:
                prompt = _ids(example, "prompt_ids", index)
                completion = _ids(example, "completion_ids", index)
                rows.append(
                    (prompt + completion, [IGNORE_INDEX] * len(prompt) + completion)
                )
            elif "input_ids" in given and not (
                "prompt_ids" in given or "completion_ids" in given
            ):
                ids = _ids(example, "input_ids", index)
                labels = _ids(example, "labels", index) if "labels" in given else None
                if labels is not None and len(labels) != len(ids):
                    raise ValueError(
                        f"example {index} has {len(labels)} labels for "
                        f"{len(ids)} input ids"
                    )
                rows.append((ids, labels))
            else:
                none = sorted(key for key in example if key not in given)
                raise ValueError(
                    f"example {index} needs input_ids, or prompt_ids and "
                    f"completion_ids; got {sorted(given)}"
                    + (f"; None for {none}" if none else "")
                )
        length = max(len(ids) for ids, _ in rows)
        input_ids = torch.full((len(rows), length), self.pad_token_id)
        attention_mask = torch.zeros((len(rows), length), dtype=torch.long)
        labels_out = torch.full((len(rows), length), IGNORE_INDEX)
        for row, (ids, labels) in enumerate(rows):
            n = len(ids)
            input_ids[row, :n] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, :n] = 1
            labels_out[row, :n] = torch.tensor(
                ids if labels is None else labels, dtype=torch.long
            )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels_out,
        }
