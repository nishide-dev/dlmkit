"""The configuration of the Nemotron-Labs-Sigma network."""

from dlmkit.models.nemotron_sigma._network_configuration import (
    NemotronSigmaNetworkConfig,
)


class NemotronSigmaConfig(NemotronSigmaNetworkConfig):
    """The configuration of :class:`~dlmkit.models.NemotronSigmaModel`, the
    network of the published Nemotron-Labs-Sigma weights (NVIDIA, 2026,
    "Large Language Continuous Diffusion Models", arXiv:2610.02665;
    ``nvidia/Nemotron-Labs-Sigma-*``).

    A ``Ministral3Config`` for the backbone (the published backbone is a
    Ministral 3 network run bidirectionally) with the width of the continuous
    token embedding. The defaults are the published 8B Base network
    (``nvidia/Nemotron-Labs-Sigma-8B``): 131,072 tokens, width 4096, MLP
    width 14336, 34 layers, 32 heads, 8 key-value heads of 128, 4096
    positions, an embedding width of 16. ``DiffusionLanguageModel.from_pretrained``
    builds this configuration from a published ``config.json``.

    Fields beyond ``Ministral3Config``:

    - ``embed_dim``: the width ``E`` of the continuous state (the published
      16).
    - ``native_family`` and ``native_nfe``: the distilled checkpoints'
      family (``"phased_dmd"``) and the number of steps their generation is
      trained for, or None (the default, a checkpoint that is not
      distilled). They do not change the network; the generation
      (:class:`~dlmkit.samplers.NemotronSigmaSampler`) reads them and
      refuses what the publisher's generation refuses: with a family,
      another number of steps; without one, the method ``"fresh_x0"``.
    - ``sampling_gamma_bounds``: the ends ``[clean, noisy]`` of the
      generation's grid of noise levels, or None (the default: the
      network's learned ends). A sampler given no ends of its own takes
      these, as the publisher's generation does.

    Fixed by the published network:

    - ``rope_parameters``: YaRN over 16384 original positions, with the
      scaling factor ``max_position_embeddings / 16384``
      (:func:`published_rope`, the default for the configuration's
      ``max_position_embeddings``); another kind, another factor, an
      ``attention_factor``, ``truncate`` false, or ``mscale`` different from
      ``mscale_all_dim`` is refused, and so is a ``max_position_embeddings``
      above ``original_max_position_embeddings`` (beyond the original
      context the published network scales each query by its slot in the
      cache, Ministral 3 by its position id). Each time such a configuration is
      built or loaded, transformers' logger (``transformers.modeling_rope_utils``,
      not Python's ``warnings``) prints "`rope_parameters`'s factor field
      must be a float or int >= 1, got 0.25" (0.5 for the Instruct models),
      as for the Nemotron-Labs-Diffusion Base models. The message is
      expected: the factor is the published network's, and the rotary
      frequencies computed with it are the publisher's.
    - ``is_causal`` is False: the backbone's attention is bidirectional
      unless the call's mask says otherwise. True is refused at
      construction (one set afterwards is not checked).
    - ``tie_word_embeddings`` is False and cannot be set: the published
      network's output layer is its own.

    ``pad_token_id`` defaults to None and ``eos_token_id`` to 2, as in the
    published configurations (``Ministral3Config``'s default padding, 11,
    is the Instruct models' end-of-turn token).

    Raises:
        TypeError: If ``embed_dim`` or ``native_nfe`` is not an integer, or
            ``sampling_gamma_bounds`` is not a pair.
        ValueError: If ``embed_dim`` is not positive, the generation
            settings are not as above, ``is_causal`` or
            ``tie_word_embeddings`` is true, or the rotary embedding is not
            the published network's.
    """
