"""The one-time conversion of SEDD's published checkpoint into the plain
:class:`~dlmkit.models.ddit.modeling_published_ddit.SEDD` (private).

``louaaron/sedd-small`` holds a dump of the training settings as
``config.json`` and a pickle, so transformers cannot read it as it is. The
parameter names are kept. The pickle is read with
``torch.load(weights_only=True)``, which rebuilds only tensors and plain
containers.
"""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from dlmkit._validation import positive_int
from dlmkit.models._config import check_published
from dlmkit.models._loading import _read
from dlmkit.models.ddit._network_call import _check_rotary
from dlmkit.models.ddit.configuration_published_ddit import SEDDConfig
from dlmkit.models.ddit.modeling_published_ddit import SEDD

_SECTIONS = ("graph", "noise", "model")
"""The sections whose fields are accounted for one by one."""

_READ = {
    "model.hidden_size": "hidden_dim",
    "model.n_blocks": "n_blocks",
    "model.n_heads": "n_heads",
    "model.cond_dim": "cond_dim",
    "model.dropout": "dropout",
    "model.length": "model_length",
}
"""The publisher's fields that give the network, and the configuration's."""

_REQUIRED: dict[str, object] = {
    "model.type": "ddit",
    # The plain model does not record these three; the method built for it
    # assumes them.
    "model.scale_by_sigma": True,
    "graph.type": "absorb",
    "noise.type": "loglinear",
}

_IGNORED = frozenset(
    {
        "model.name",
        "graph.file",
        "graph.report_all",
        # Read by the publisher's geometric noise only.
        "noise.sigma_min",
        "noise.sigma_max",
    }
)

_RUN = frozenset(
    {
        # The training run, its data, its evaluation and its sampling.
        "ngpus",
        "training",
        "data",
        "sampling",
        "eval",
        "optim",
        "work_dir",
    }
)
"""The top-level fields that are ignored whole: what they hold is not
checked. The publisher's network reads none of them."""


def sedd_config_from_published(config: Mapping[str, Any]) -> SEDDConfig:
    """The :class:`~dlmkit.models.ddit.configuration_published_ddit.SEDDConfig` of a
    ``config.json`` in the layout of ``louaaron/sedd-small`` (read as a dict).

    Every top-level field, and every field of ``model``, ``graph`` and
    ``noise``, is accounted for:

    - read: ``tokens`` (``vocab_size`` is one more, the mask token), and of
      ``model``: ``hidden_size``, ``n_blocks``, ``n_heads``, ``cond_dim``,
      ``dropout`` and ``length``. No size is fixed;
    - required at the published value: ``model.type`` (``"ddit"``),
      ``model.scale_by_sigma`` (True), ``graph.type`` (``"absorb"``) and
      ``noise.type`` (``"loglinear"``);
    - ignored: ``model.name``, the other fields of ``graph`` and ``noise``
      that the published file has, and the settings of the training run
      (``ngpus``, ``training``, ``data``, ``sampling``, ``eval``, ``optim``,
      ``work_dir``), whose contents are not checked.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a top-level field or a field of those three sections is
            unknown, a read or required field is absent or has a value the
            network does not implement, or one of the three is not a mapping.
    """
    # The top level first, on its own: a key "model.dropout" there is unknown,
    # and not the field of the section, which has that name below.
    check_published(config, frozenset({"tokens", *_SECTIONS}), {}, _RUN)
    fields: dict[str, Any] = {}
    for section in _SECTIONS:
        values = config.get(section, {})
        if not isinstance(values, Mapping):
            raise ValueError(f"the published {section} is {values!r}, not a mapping")
        fields |= {f"{section}.{name}": value for name, value in values.items()}
    absent = sorted({*_READ, *_REQUIRED} - set(fields))
    if "tokens" not in config:
        absent.append("tokens")
    if absent:
        raise ValueError(f"the published configuration has no {', '.join(absent)}")
    check_published(fields, frozenset(_READ), _REQUIRED, _IGNORED)
    return SEDDConfig(
        vocab_size=positive_int("tokens", config["tokens"]) + 1,
        **{name: fields[key] for key, name in _READ.items()},
    )


def convert_sedd_checkpoint(directory: str | os.PathLike[str]) -> SEDD:
    """Read a published SEDD checkpoint (``config.json`` and
    ``pytorch_model.bin`` in ``directory``, a snapshot of
    ``louaaron/sedd-small``) into the plain model.

    ``save_pretrained`` of the result writes a model that ``from_pretrained``
    and ``AutoModel.from_pretrained`` read. Every tensor keeps its published
    name and its bits, the rotary frequencies included. The size comes from
    ``config.json``; ``louaaron/sedd-medium``, whose files have the same
    layout at another size, is not verified.

    Returns:
        The model, in eval mode, on the CPU in float32.

    Raises:
        TypeError: As :func:`sedd_config_from_published`.
        ValueError: As :func:`sedd_config_from_published`; or if a tensor is
            missing, unknown, not float32 or of another shape, or the stored
            rotary frequencies deviate from ``1 / 10000^(2j / d)`` by more
            than a relative ``2^-20``.
    """
    source = Path(directory)
    config = sedd_config_from_published(
        json.loads((source / "config.json").read_text(encoding="utf-8"))
    )
    file = source / "pytorch_model.bin"
    tensors = _read(file)
    model = SEDD(config)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(tensors))
    unexpected = sorted(set(tensors) - set(expected))
    if missing or unexpected:
        raise ValueError(
            f"{file} does not fit SEDD: missing {missing}, unexpected {unexpected}"
        )
    for name, value in expected.items():
        found = tensors[name]
        if not isinstance(found, Tensor) or found.dtype != torch.float32:
            kind = found.dtype if isinstance(found, Tensor) else type(found).__name__
            raise ValueError(f"{file}: {name} is {kind}, expected torch.float32")
        if found.shape != value.shape:
            raise ValueError(
                f"{file}: {name} has shape {tuple(found.shape)}, the model's is "
                f"{tuple(value.shape)}"
            )
    frequencies = "rotary_emb.inv_freq"
    _check_rotary(
        frequencies, tensors[frequencies], config.hidden_dim // config.n_heads
    )
    model.load_state_dict(tensors)
    return model.eval()
