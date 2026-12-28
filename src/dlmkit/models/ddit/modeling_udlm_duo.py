"""UDLM's and Duo's networks under the publishers' names (private): the two
configurations and the two model classes, over the body that the published
DDiT networks share (``dlmkit.models.ddit.modeling_published_ddit``).
"""

from typing import Any, ClassVar

from dlmkit.models.ddit.configuration_published_ddit import PublishedDDiTConfig
from dlmkit.models.ddit.modeling_published_ddit import DDiTWithBackbone


class UDLMConfig(PublishedDDiTConfig):
    """The configuration of UDLM's DDiT (Schiff et al., 2025) under the
    publisher's field names (``model_type`` ``"udlm"``), as in the
    ``config.json`` of ``kuleshov-group/udlm-lm1b``. The defaults are that
    file's values.

    See :class:`PublishedDDiTConfig` for the shared fields and the checks. The
    others must have the published values:

    - ``time_conditioning`` (True): the network reads the total noise;
    - ``cfg`` (False) and ``cfg_num_classes`` (-1): a network trained for
      classifier-free guidance also has a label embedding, which this one does
      not implement and the published file does not hold.

    The rotary frequencies are computed as ``1 / 10000^(2j / d)`` in float32,
    the publisher's expression; the class fixes it.
    """

    model_type = "udlm"
    _defaults: ClassVar[dict[str, Any]] = {
        **PublishedDDiTConfig._defaults,
        "vocab_size": 30522,
        "model_length": 128,
    }
    _checked: ClassVar[dict[str, object]] = {
        **PublishedDDiTConfig._checked,
        "time_conditioning": True,
        "cfg": False,
        "cfg_num_classes": -1,
    }
    rotary_frequencies: ClassVar[str] = "reciprocal"

    # transformers would generate an __init__ that does not set the fields.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class DUOConfig(PublishedDDiTConfig):
    """The configuration of Duo's DDiT (Sahoo et al., 2025) under the
    publisher's field names (``model_type`` ``"DUO"``), as in the
    ``config.json`` of ``s-sahoo/duo`` and ``s-sahoo/duo-distilled``, which
    have the same fields. The defaults are those files' values.

    See :class:`PublishedDDiTConfig` for the shared fields and the checks. The
    others are:

    - ``causal``: must be False, the published value. The publisher's causal
      network is another one, without the time;
    - ``var_min``: kept and not read, whatever its value.

    The network always reads the time (the total noise). The published files
    have no field for it, so ``time_conditioning`` is the class's: it is not
    saved, and giving it is refused.

    The rotary frequencies are computed as ``1 / 10000^(2j / d)`` in float32,
    the publisher's expression; the class fixes it.
    """

    model_type = "DUO"
    _defaults: ClassVar[dict[str, Any]] = {
        **PublishedDDiTConfig._defaults,
        "var_min": True,
    }
    _checked: ClassVar[dict[str, object]] = {
        **PublishedDDiTConfig._checked,
        "causal": False,
    }
    time_conditioning: ClassVar[bool] = True
    rotary_frequencies: ClassVar[str] = "reciprocal"

    # transformers would generate an __init__ that does not set the fields.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class UDLM(DDiTWithBackbone):
    """UDLM's DDiT (Schiff et al., 2025) with the publisher's parameter names
    and configuration (:class:`UDLMConfig`, ``model_type`` ``"udlm"``).

    The published checkpoint's layout is read with ``from_pretrained`` as it
    is, and ``save_pretrained`` writes the same names. ``timestep`` is the
    total noise, ``[B]``, and the logits are the raw output of the last layer.

    The file's rotary frequencies (``backbone.rotary_emb.inv_freq``) are read
    into a buffer and saved again; the network computes its own from the
    formula. ``from_pretrained`` refuses stored values that deviate from it.

    The model does not generate (it has no ``generate``): sampling is a
    sampler's.
    """

    config_class = UDLMConfig


class DUO(DDiTWithBackbone):
    """Duo's DDiT (Sahoo et al., 2025) with the publisher's parameter names
    and configuration (:class:`DUOConfig`, ``model_type`` ``"DUO"``).

    ``s-sahoo/duo`` and ``s-sahoo/duo-distilled`` have the same layout and
    differ in the weights: both are read with this class. The rest is as for
    :class:`UDLM`.
    """

    config_class = DUOConfig
