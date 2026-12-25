"""TRIAL, not product code: the published DDiT layouts that have no class in
``src/`` yet, as thin classes over the shared body
(``dlmkit.models.ddit._plain_modeling``).

They exist to check that the body, unchanged, reads and writes these layouts
(BD3-LM, SEDD, UDLM, Duo) in both of its arrangements, with either
expression of the rotary frequencies and with or without time conditioning.
Nothing in ``src/`` uses them, nothing registers them on import, and their
names are not an interface: a class built for use replaces its trial here.
MDLM has one (``MDLM``), and so no trial.
"""

from typing import Any, ClassVar

import torch
from torch import Tensor, nn
from transformers import initialization as init

from dlmkit.models.ddit._plain_configuration import PublishedDDiTConfig
from dlmkit.models.ddit._plain_modeling import DDiTBody, DDiTWithBackbone

CLIPPING = ("sampling_eps_min", "sampling_eps_max")


class TrialDDiTConfig(PublishedDDiTConfig):
    """The shared fields, and two that no published file has:
    ``rotary_frequencies``, here a field so that a test can choose it, and
    ``stores_clipping`` (whether the file holds the two ``sampling_eps``
    scalars)."""

    model_type = "dlmkit_trial_ddit"
    _defaults: ClassVar[dict[str, Any]] = {
        **PublishedDDiTConfig._defaults,
        "time_conditioning": False,
        "rotary_frequencies": "negative_power",
        "stores_clipping": False,
        "sampling_eps_min": 1e-3,
        "sampling_eps_max": 0.999,
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class TrialPrefixedDDiTConfig(TrialDDiTConfig):
    """A file with the prefix and no thin class of its own here (UDLM, Duo,
    the SEDD file with the prefix)."""

    model_type = "dlmkit_trial_prefixed_ddit"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class TrialBD3LMConfig(TrialDDiTConfig):
    """The published ``model_type`` of BD3-LM: the reciprocal expression,
    and the clipping range when the file's ``var_min`` says it is stored."""

    model_type = "bd3lm"
    _defaults: ClassVar[dict[str, Any]] = {
        **TrialDDiTConfig._defaults,
        "rotary_frequencies": "reciprocal",
        "adaln": True,
        "attn_backend": "flex",
        "block_size": 4,
        "causal": False,
        "cross_attn": True,
        "var_min": True,
    }

    def __init__(self, **kwargs: Any) -> None:
        kwargs["stores_clipping"] = kwargs.get("var_min", True)
        super().__init__(**kwargs)


class TrialDDiT(DDiTBody):
    """The layout without the prefix."""

    config_class = TrialDDiTConfig


class TrialPrefixedDDiT(DDiTWithBackbone):
    """The layout with the prefix, and, when the configuration says that the
    file stores them, the two scalars ``sampling_eps_min`` and
    ``sampling_eps_max`` beside the body."""

    config_class = TrialPrefixedDDiTConfig
    _keep_in_fp32_modules_strict = ["inv_freq", *CLIPPING]  # noqa: RUF012 - transformers reads and replaces it
    sampling_eps_min: Tensor
    sampling_eps_max: Tensor

    def __init__(self, config: TrialDDiTConfig) -> None:
        super().__init__(config)
        if config.stores_clipping:
            for name in CLIPPING:
                value = torch.tensor(getattr(config, name), dtype=torch.float32)
                self.register_buffer(name, value)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        # The scalars are registered on the network itself.
        if isinstance(module, TrialPrefixedDDiT) and module.config.stores_clipping:
            for name in CLIPPING:
                init.constant_(getattr(module, name), getattr(module.config, name))


class TrialBD3LM(TrialPrefixedDDiT):
    config_class = TrialBD3LMConfig
