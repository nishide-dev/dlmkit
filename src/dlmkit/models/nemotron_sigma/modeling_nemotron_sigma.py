"""DLMKit's port of the Nemotron-Labs-Sigma network (NVIDIA, 2026, "Large
Language Continuous Diffusion Models", arXiv:2610.02665;
``nvidia/Nemotron-Labs-Sigma-*``).

Nemotron-Labs-Sigma denoises, block by block, a Gaussian state in a
low-dimensional continuous space of token embeddings (``E`` = 16 wide),
with a Ministral 3 backbone that reads the clean tokens before the block
through a cache of their keys and values. The port holds transformers' own
``Ministral3Model`` (``model``, run with ``config.is_causal = False``) and
writes the layers around it: the projections of the noisy state, of the
self-conditioning input and of the noise level into the backbone, the
output layer (``lm_head``) and the output prior, and the two tensors the
publisher stores beside the network, the embedding table ``E``
(``replaid_embedding_matrix.matrix``, ``[V, E]``) and the learned ends of
the noise level (``gamma_bounds.endpoint_values``). No code of the
publisher is copied (``docs/licensing.md``); the computation below is
written from its description, with the publisher's order of operations and
casts.

Inputs. Each position is either clean (time 0) or noisy (a positive time):

- a clean position reads its token, ``clean_tokens``, through the
  backbone's token embedding; its state, log-SNR and self-conditioning
  input are not read;
- a noisy position reads its state ``z`` (``latents``, ``[B, L, E]``), its
  log signal-to-noise ratio ``log_snr = -gamma`` and its self-conditioning
  input; its token is not read.

The network chooses per position: the values at the positions where a field
has no meaning are first replaced (the token by 0, the noise level and the
state by 0, the self-conditioning input by 0), so that nothing computed
there depends on them (NaN, infinities and ids out of range included), and
the result of each kind of position is then taken with ``torch.where``. A
call whose positions are all of one kind (every call of the publisher's
generation) computes exactly the publisher's values; the ``where`` returns
them unchanged.

The input of a noisy position, with ``gamma = -log_snr`` in float64 (a
``log_snr`` of another dtype is made float64 first, which is exact):

- ``alpha^2 = sigmoid(-gamma)``, ``sigma^2 = sigmoid(gamma)``,
  ``alpha = sqrt(alpha^2)``, all float64;
- ``x = z / sqrt(alpha^2 / E + sigma^2)``, divided in the dtype of ``z``
  promoted with float64, then made float32;
- ``h = x W_in^T``, with the float32 copy of ``replaid_input_linear``'s
  weight;
- with a self-conditioning estimate ``s`` at the position: ``h = h + (4 s)
  W_sc^T``, ``s`` made float32 and multiplied by ``sqrt(E) = 4`` in
  float32, the float32 copy of ``replaid_selfcond_linear``'s weight;
- ``h = h + f(gamma) W_gamma^T``, with ``f(gamma)`` the 64 features
  ``[sin(gamma w), cos(gamma w)]`` of the float32 ``gamma`` at the 32
  frequencies ``w = exp(linspace(-5, 5, 32))`` (float32), and the float32
  copy of ``replaid_gamma_linear``'s weight;
- ``h`` is given the dtype of ``lm_head``'s weight.

Self-conditioning. ``self_condition`` (``[B, L, E]``) holds the previous
estimate of the clean embedding at each position. A position whose values
are all ``-inf`` has no estimate, and the projection is not added there (as
the publisher's first step of each block, which passes no estimate);
``None`` is the same as no estimate anywhere. At a noisy position the
values must be all ``-inf`` or all finite (``ValueError`` otherwise); at a
clean position they are not read. The projection is computed only when some
noisy position has an estimate, and added only there.

Output. Logits ``[B, L, V]`` in float32 at every position: ``lm_head`` of
the backbone's last hidden state, made float32; at a noisy position plus the
output prior ``((alpha / sigma^2) z) E_n^T``, with ``alpha / sigma^2``
divided in float64 and made float32, ``z`` made float32, and ``E_n`` the
table normalised as :meth:`NemotronSigmaModel.normalized_embedding_matrix`
gives it. A clean position's logits are ``lm_head``'s alone (the publisher
does not compute them).

Attention. The backbone's attention is a function registered with
transformers (``ATTENTION_IMPLEMENTATION``), the one implementation the
network takes. SDPA is called without grouped heads: each query head gets
its own copy of its group's key and value head (``repeat_interleave``,
which materialises a contiguous tensor),
with ``scale = head_dim^-0.5``, the mask given, and no causal flag. On CUDA
a masked call keeps away from cuDNN's SDPA kernel while that kernel is
enabled: it may use the memory-efficient and the math kernels that torch
has enabled, and the math kernel when neither is. That is what the
publisher's network does when its override variable is not set; DLMKit does
not read the variable. Masks: a call with a cache always passes a boolean
mask ``[B, 1, q, p + q]`` (every key allowed when the call gives no mask),
as the publisher's calls with its cache do; a call without a cache passes
none when every key is allowed to every query, and the boolean mask
otherwise. A padding mask ``[B, L]`` becomes the boolean mask of the valid
keys for every query.

Positions. The rotary embedding is transformers' YaRN with the scaling
factor ``max_position_embeddings / original_max_position_embeddings``
(16384 in the published networks), computed from the position ids as the
publisher's is, with no table bounded by ``max_position_embeddings``. Ministral
3 scales each query by
``1 + beta log(1 + floor(position / original_max_position_embeddings))``
of its position id, where the publisher's network takes the query's slot
in its cache. Both are 1 below the original context, and can differ above
it. So a call is refused (``ValueError``) when a position id lies outside
``0 .. original_max_position_embeddings - 1`` or the cache and the call
together hold more than ``original_max_position_embeddings`` positions.
Positions between ``max_position_embeddings`` and the original context are
taken: the publisher's generation denoises whole blocks and cuts the
returned tokens, so its last block can run past ``max_position_embeddings``.
The configuration refuses a ``max_position_embeddings`` above the original
context.

The computation is in ``dlmkit.models.nemotron_sigma._network_call``, which the
network class under the publisher's parameter names shares.
"""

from torch import nn
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)

from dlmkit.models._network import DiffusionNetwork
from dlmkit.models.nemotron_sigma._network_call import (
    ATTENTION_IMPLEMENTATION as ATTENTION_IMPLEMENTATION,
)
from dlmkit.models.nemotron_sigma._network_call import (
    NemotronSigmaNetworkCall,
)
from dlmkit.models.nemotron_sigma._network_call import (
    _kernels_for_masked_cuda_call as _kernels_for_masked_cuda_call,
)
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    NemotronSigmaConfig,
)


class NemotronSigmaModel(
    NemotronSigmaNetworkCall, DiffusionNetwork, Ministral3PreTrainedModel
):
    """DLMKit's port of the Nemotron-Labs-Sigma network, a ``PreTrainedModel``
    with the network call of :class:`~dlmkit.models.DiffusionNetwork` (the
    module's docstring gives the computation).

    It reads a continuous state ``[B, L, E]`` (``latents``) with a time per
    position, the clean tokens at the positions of time 0
    (``clean_tokens``), the log signal-to-noise ratio at the positions of
    positive time (``log_snr``) and a self-conditioning input, and returns
    logits over the vocabulary. It holds transformers' ``Ministral3Model``
    (``model``), the output layer (``lm_head``), the projections
    ``replaid_input_linear``, ``replaid_selfcond_linear`` and
    ``replaid_gamma_linear``, the embedding table
    (``replaid_embedding_matrix.matrix``) and the learned ends of the noise
    level (``gamma_bounds.endpoint_values``). The table and the ends are
    read through :meth:`normalized_embedding_matrix` and
    :meth:`gamma_endpoints`.

    The rules of the two fields: ``clean_tokens`` has a meaning only at the
    positions of time 0 and ``log_snr`` only at those of positive time;
    nothing the network computes depends on either elsewhere. A call with a
    position of time 0 and no ``clean_tokens``, or a positive time and no
    ``log_snr``, is refused, as are, at the positions where they have a
    meaning, an id outside ``0 .. V - 1`` and a log-SNR that is not finite.

    The attention is the function registered as
    ``ATTENTION_IMPLEMENTATION``, and no other implementation is taken
    (``ValueError`` when one is asked for at construction, at loading or
    with ``set_attn_implementation``). The initialisation of new weights is
    transformers' Ministral 3 rule for the backbone and the layers' own
    rules for the rest (the published weights replace them).
    """

    config_class = NemotronSigmaConfig
    _no_split_modules = ["Ministral3DecoderLayer"]  # noqa: RUF012 - transformers reads and replaces it

    def __init__(self, config: NemotronSigmaConfig) -> None:
        super().__init__(config)
        self.model = Ministral3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._add_state_layers(config)
        self.post_init()

    def _backbone_module(self) -> Ministral3Model:
        return self.model

    def _output_layer(self) -> nn.Linear:
        return self.lm_head

    # The call is shared with the other Nemotron-Labs-Sigma network class; it
    # is stated on this class, which declares the capabilities for its own
    # forward.
    capabilities = NemotronSigmaNetworkCall.capabilities
    forward = NemotronSigmaNetworkCall.forward
