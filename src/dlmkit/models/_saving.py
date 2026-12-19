"""Saving under the model's own parameter names (private)."""

import os
from typing import Any

from transformers import PreTrainedModel


class OwnNamesOnSave(PreTrainedModel):
    """A ``PreTrainedModel`` whose ``save_pretrained`` writes its own
    parameter names.

    transformers records the renaming a model was loaded with
    (``from_pretrained(..., key_mapping=...)``) and, by default
    (``save_original_format=True``), applies it in reverse when saving. A
    port loaded from a published checkpoint under other names would then be
    saved under the publisher's names, which ``from_pretrained`` without the
    mapping reads as missing weights (initialised at random, with only a
    warning). With this default, the saved names are the model's own, and a
    saved model is read back with ``from_pretrained`` alone. Passing
    ``save_original_format=True`` explicitly restores transformers' behaviour.
    """

    def save_pretrained(
        self,
        save_directory: str | os.PathLike,
        is_main_process: bool = True,
        state_dict: dict | None = None,
        push_to_hub: bool = False,
        max_shard_size: int | str = "50GB",
        variant: str | None = None,
        token: str | bool | None = None,
        save_peft_format: bool = True,
        save_original_format: bool = False,
        distributed_checkpoint: bool = False,
        **kwargs: Any,
    ) -> Any:
        """``PreTrainedModel.save_pretrained``, with the same parameters in the
        same order, and ``save_original_format`` False by default."""
        return super().save_pretrained(
            save_directory,
            is_main_process=is_main_process,
            state_dict=state_dict,
            push_to_hub=push_to_hub,
            max_shard_size=max_shard_size,
            variant=variant,
            token=token,
            save_peft_format=save_peft_format,
            save_original_format=save_original_format,
            distributed_checkpoint=distributed_checkpoint,
            **kwargs,
        )
