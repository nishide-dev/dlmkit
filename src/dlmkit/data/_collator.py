"""Padding examples into a training batch of the composed model."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

IGNORE_INDEX = -100
"""The label of a position that the loss leaves out, as in transformers."""


def _ids(example: Mapping[str, Any], name: str) -> list[int]:
    value = example[name]
    if isinstance(value, Tensor):
        if value.ndim != 1:
            raise ValueError(f"{name} must be one sequence, got shape {value.shape}")
        return [int(token) for token in value.tolist()]
    return [int(token) for token in value]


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
            another length than the input ids.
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
            if "prompt_ids" in example and "completion_ids" in example:
                prompt = _ids(example, "prompt_ids")
                completion = _ids(example, "completion_ids")
                rows.append(
                    (prompt + completion, [IGNORE_INDEX] * len(prompt) + completion)
                )
            elif "input_ids" in example and not (
                "prompt_ids" in example or "completion_ids" in example
            ):
                ids = _ids(example, "input_ids")
                labels = _ids(example, "labels") if "labels" in example else None
                if labels is not None and len(labels) != len(ids):
                    raise ValueError(
                        f"example {index} has {len(labels)} labels for "
                        f"{len(ids)} input ids"
                    )
                rows.append((ids, labels))
            else:
                raise ValueError(
                    f"example {index} needs input_ids, or prompt_ids and "
                    f"completion_ids; got {sorted(example)}"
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
