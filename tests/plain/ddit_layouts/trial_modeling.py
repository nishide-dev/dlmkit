"""TRIAL, not product code: published DDiT layouts as thin classes over the
shared body (``dlmkit.models.ddit.modeling_published_ddit``).

They exist to check that the body, unchanged, reads and writes these layouts
(SEDD, UDLM, Duo) in both of its arrangements, with either
expression of the rotary frequencies and with or without time conditioning.
The classes in use fix those settings: ``SEDD`` and ``BD3LM`` (for
``sedd-noeos-owt``) in ``dlmkit.models.ddit.modeling_published_ddit``, ``UDLM`` and
``DUO`` in ``dlmkit.models.ddit.modeling_udlm_duo``, with tests of their own
(``test_sedd_*.py``, ``test_udlm_duo_*.py``). Nothing in ``src/`` uses the
classes here, nothing registers them on import, and their names are not an
interface.
MDLM and BD3-LM have no trial.
"""

from typing import Any, ClassVar

import torch
from torch import Tensor, nn
from transformers import initialization as init

from dlmkit.models.ddit.configuration_published_ddit import PublishedDDiTConfig
from dlmkit.models.ddit.modeling_published_ddit import DDiTBody, DDiTWithBackbone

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
    """A file with the prefix, read here by a trial class (UDLM, Duo, the
    SEDD file with the prefix)."""

    model_type = "dlmkit_trial_prefixed_ddit"

    def __init__(self, **kwargs: Any) -> None:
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
