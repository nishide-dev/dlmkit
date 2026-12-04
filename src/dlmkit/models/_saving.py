"""Saving under the model's own parameter names (private)."""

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
        self, *args: Any, save_original_format: bool = False, **kwargs: Any
    ) -> Any:
        return super().save_pretrained(
            *args, save_original_format=save_original_format, **kwargs
        )
