"""The sampler of the published Nemotron-Labs-Sigma generation (NVIDIA, 2026,
"Large Language Continuous Diffusion Models", arXiv:2610.02665;
``nvidia/Nemotron-Labs-Sigma-*``): one row, generated block by block after a
cached clean prefix, each block denoised from Gaussian noise in the
network's 16-dimensional embedding space on a grid linear in the noise level
``gamma``, with an optional guidance in that space, and read out by the
argmax of the last step's logits.

The publisher's code is not used: the sampler is written from a description
of the routine, the order and precision of its arithmetic included. On the
CPU, in the runs recorded from the publisher's code
(``tests/models/ports/test_nemotron_sigma_generation.py``), its tokens,
states, calls and estimates equal the routine's bit for bit.
"""

import math
import operator
from collections.abc import Callable, Sequence
from typing import NamedTuple, Protocol, SupportsFloat, SupportsIndex, cast

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import DynamicCache

from dlmkit._validation import positive_int
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.protocols import declared_guarantees
from dlmkit.registry import register
from dlmkit.samplers.base import (
    Canvas,
    Sampler,
    SamplerOutput,
    SamplingModel,
    check_padding,
    predicted,
)
from dlmkit.samplers.block_diffusion import _PredictsWithCache
from dlmkit.samplers.steps import StepScheduler
from dlmkit.schedules.gaussian import CosineGaussianSchedule
from dlmkit.types import DiffusionState

METHODS = ("ddpm", "ddim", "fresh_x0")
"""The transitions between two noise levels: ancestral (``"ddpm"``),
deterministic (``"ddim"``), and the distilled checkpoints' re-noising of the
clean estimate with fresh noise (``"fresh_x0"``)."""
_FLOOR = 1e-8
"""The least value the divisions by ``sigma`` and ``alpha`` take."""

_REQUIRED_NETWORK = (
    "attention_structure",
    "clean_tokens",
    "log_snr",
    "position_ids",
    "positionwise_time",
    "prefix_cache",
    "self_condition",
)


class _SigmaConfig(Protocol):
    vocab_size: int
    embed_dim: int
    rope_parameters: dict[str, object]
    native_family: str | None
    native_nfe: int | None
    sampling_gamma_bounds: list[float] | None


class _SigmaNetwork(Protocol):
    """What the sampler reads of the network (a network class with the shared
    call ``NemotronSigmaNetworkCall``)."""

    config: _SigmaConfig

    def normalized_embedding_matrix(self) -> Tensor: ...

    def gamma_endpoints(self) -> tuple[Tensor, Tensor]: ...


def _network(model: SamplingModel) -> _SigmaNetwork:
    return cast(_SigmaNetwork, getattr(model, "network"))  # noqa: B009


# -- the arithmetic -------------------------------------------------------------


class _Level(NamedTuple):
    """A noise level ``gamma`` (``[1]`` float64) and what the update reads of
    it, each computed from ``gamma`` in float64: the signal variance
    ``sigmoid(-gamma)``, its square root ``alpha``, and the noise scale
    ``sigma = sqrt(sigmoid(gamma))``."""

    gamma: Tensor
    signal: Tensor
    alpha: Tensor
    sigma: Tensor


def _level(gamma: Tensor) -> _Level:
    signal = torch.sigmoid(-gamma)
    return _Level(gamma, signal, signal.sqrt(), torch.sigmoid(gamma).sqrt())


def _noise_levels(clean_end: Tensor, noisy_end: Tensor, steps: int) -> Tensor:
    """The ``steps + 1`` noise levels of a block, float64, linear from the
    noisy end to the clean end (``torch.linspace`` of the two float64 ends,
    on their device)."""
    return torch.linspace(
        noisy_end.double(),
        clean_end.double(),
        steps + 1,
        device=noisy_end.device,
        dtype=torch.float64,
    )


def _nominal_time(gamma: Tensor) -> Tensor:
    """The time of the nominal process (``GaussianDiffusion`` on the cosine
    schedule, where ``gamma = 2 log tan(pi t / 2)``) at the noise level
    ``gamma``: ``(2 / pi) atan(exp(gamma / 2))``, float64. The network reads
    it only to tell the noisy positions (positive time) from the clean
    ones."""
    return torch.atan(torch.exp(gamma.double() / 2)) * (2 / math.pi)


def _mean_embedding(logits: Tensor, table: Tensor) -> Tensor:
    """The expected embedding under the logits' softmax over the vocabulary:
    ``softmax(logits) @ table``."""
    return F.softmax(logits, dim=-1) @ table


def _guided(conditional: Tensor, unconditional: Tensor, scale: float) -> Tensor:
    """Guidance in the embedding space: the unconditional estimate moved
    ``scale`` times its difference with the conditional one."""
    return unconditional + scale * (conditional - unconditional)


def _clean_and_noise(
    z: Tensor, estimate: Tensor, now: _Level, score_temp: float
) -> tuple[Tensor, Tensor]:
    """The clean state and the noise behind ``z`` at the level ``now``, from
    the (float32) estimate of the clean embedding, in float64: the noise is
    ``(z - alpha x) / max(sigma, 1e-8)``; with a score temperature other than
    1 it is divided by it, and the clean state is then made again from ``z``
    and that noise, ``(z - sigma eps) / max(alpha, 1e-8)``."""
    clean = estimate.double()
    noise = (z - now.alpha * clean) / now.sigma.clamp(min=_FLOOR)
    if score_temp == 1.0:
        return clean, noise
    noise = noise / score_temp
    return (z - now.sigma * noise) / now.alpha.clamp(min=_FLOOR), noise


def _ancestral(
    z: Tensor, clean: Tensor, now: _Level, then: _Level, fresh: Tensor
) -> Tensor:
    """The ancestral step from ``now`` to the less noisy ``then``: with ``c =
    1 - exp(gamma_then - gamma_now)`` (``-expm1``), the posterior mean
    ``(1 - c) sqrt(signal_then / signal_now) z + c alpha_then x`` plus
    ``sqrt(max(c (1 - signal_then), 0))`` times the fresh noise, the products
    and the sum taken left to right."""
    c = -torch.expm1(then.gamma - now.gamma)
    kept = (1.0 - c) * (then.signal / now.signal).sqrt() * z
    moved = c * then.alpha * clean
    spread = (c * (1.0 - then.signal)).clamp(min=0).sqrt() * fresh
    return kept + moved + spread


def _renoised(clean: Tensor, then: _Level, noise: Tensor) -> Tensor:
    """The state at ``then`` around the clean state: ``alpha x + sigma
    noise`` (the noise estimated from ``z`` for ``"ddim"``, fresh noise for
    ``"fresh_x0"``)."""
    return then.alpha * clean + then.sigma * noise


# -- the arguments ----------------------------------------------------------------


def _int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return operator.index(value)


def _real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


def _bounds(value: object) -> list[float] | None:
    """``sampling_gamma_bounds`` as a list ``[clean end, noisy end]`` of two
    finite reals, the first below the second, or None."""
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(
            "sampling_gamma_bounds must be a pair (clean end, noisy end) or None, "
            f"got {value!r}"
        )
    if len(value) != 2:
        raise ValueError(
            "sampling_gamma_bounds must hold two values (clean end, noisy end), "
            f"got {len(value)}"
        )
    first = _real("sampling_gamma_bounds[0]", value[0])
    last = _real("sampling_gamma_bounds[1]", value[1])
    if not first < last:
        raise ValueError(
            "sampling_gamma_bounds must have the clean end below the noisy end, "
            f"got {[first, last]}"
        )
    return [first, last]


def _prompt_length(canvas: Canvas) -> int:
    """The length of the prompt of the one row.

    Raises:
        ValueError: For more than one row, no prompt or an empty one, or a
            prompt that is not a prefix.
    """
    name = NemotronSigmaSampler.__name__
    if canvas.batch_size != 1:
        raise ValueError(
            f"{name} generates one row; got {canvas.batch_size} rows (batches and "
            "their padding are not implemented)"
        )
    if canvas.prompt_mask is None:
        raise ValueError(
            f"{name} needs a prompt: the publisher's generation writes it to the "
            "cache before the first block (and fails on an empty one)"
        )
    fixed = canvas.prompt_mask[0]
    length = int(fixed.sum())
    if length == 0:
        raise ValueError(
            f"{name} needs a prompt of at least one token: the publisher's "
            "generation writes it to the cache before the first block (and fails "
            "on an empty one)"
        )
    if not bool(fixed[:length].all()):
        raise ValueError(
            f"{name} needs the prompt to be a prefix: the fixed positions must be "
            "the first ones"
        )
    return length


@register("nemotron_sigma")
class NemotronSigmaSampler(Sampler):
    """The generation of the published Nemotron-Labs-Sigma weights
    (``nvidia/Nemotron-Labs-Sigma-*``) on top of the cached ``model.predict``,
    for :func:`~dlmkit.methods.nemotron_sigma_method`
    (:func:`~dlmkit.methods.nemotron_sigma_sampler` returns it).

    One row: a prompt of ``P >= 1`` tokens and ``N = max_new_tokens`` new
    ones, so ``seq_len`` must be ``P + N``. The new tokens are made in ``n =
    ceil(N / block_length)`` blocks of ``block_length`` positions; the last
    block is denoised whole and cut, so the network sees positions up to
    ``P + n block_length - 1``. Neither these positions nor ``seq_len`` are
    bounded by ``max_position_embeddings`` (the publisher's routine has no
    such check); the network takes positions up to its YaRN's original
    context, and a run whose blocks reach past it is refused.

    Noise levels: with the clean end ``g0`` and the noisy end ``g1`` of
    ``gamma`` (the negative log signal-to-noise ratio), learned by the
    network (:meth:`~dlmkit.models.NemotronSigmaModel.gamma_endpoints`) or
    given as ``sampling_gamma_bounds`` (the sampler's, else the network
    configuration's), the grid is ``linspace(g1, g0, steps
    + 1)`` in float64, the same for every block. The network takes the noise
    level of a noisy position as the state's ``log_snr = -gamma``; the
    state's time there is ``(2 / pi) atan(exp(gamma / 2))`` (the time of the
    nominal cosine process at that level, in float64), which the network
    reads only to tell it from the clean positions' time 0.

    The calls, all through one cache of the clean prefix (a transformers
    ``DynamicCache``, made for the run), each on the state of the written
    tokens followed by the call's positions:

    - The prompt is written in one call: every position at time 0 with its
      token (``clean_tokens``), causal attention, committed.
    - Each block starts from ``z`` drawn from the standard normal (float64,
      ``[1, block_length, 16]``) and makes ``steps + 1`` conditional calls,
      one at each level of the grid: the block's positions see every written
      position and each other, its state is ``z``, its log-SNR
      ``-gamma``, and its self-conditioning input is the previous call's
      conditional estimate (none in the block's first call, marked by
      ``-inf`` at every value); nothing is committed. The conditional
      estimate is ``softmax(logits) @ E_n``, ``E_n`` the network's
      normalised embedding table
      (:meth:`~dlmkit.models.NemotronSigmaModel.normalized_embedding_matrix`,
      read once per run). With ``guidance_scale`` other than 1, each
      conditional call is followed by an unconditional one: the block alone
      at the same positions, without the cache, the self-conditioning input
      or a structure, and the guided estimate is ``x_u + w (x_c - x_u)``;
      otherwise the guided estimate is the conditional one. The last call's
      argmax is the block's tokens. After every other call the state moves
      to the next level ``s`` from the level ``t``, in float64: ``eps = (z -
      alpha_t x) / max(sigma_t, 1e-8)`` from the guided estimate ``x``; with
      ``score_temp`` other than 1, ``eps`` is divided by it and ``x = (z -
      sigma_t eps) / max(alpha_t, 1e-8)``; then ``"ddim"``: ``z = alpha_s x +
      sigma_s eps``; ``"fresh_x0"``: ``z = alpha_s x + sigma_s noise``;
      ``"ddpm"``: ``z = (1 - c) sqrt(alpha_s^2 / alpha_t^2) z + c alpha_s x +
      sqrt(max(c (1 - alpha_s^2), 0)) noise`` with ``c = -expm1(gamma_s -
      gamma_t)`` (``alpha^2 = sigmoid(-gamma)``, ``sigma =
      sqrt(sigmoid(gamma))``).
    - Every block but the last is then written as the prompt is (one call,
      the block's tokens at time 0, committed).

    Every call shows each cached position as it was written (the same
    tokens, time 0 in float64, a zero float64 state and the ``-inf``
    float32 marker as its self-conditioning input), as ``predict``'s cache
    requires. The attention structure of a call is made for that call's
    length only (a square boolean tensor, ``[1, 1, n, n]``; 256 MiB at the
    16384 positions of the original context).

    Random draws, all from ``generator`` on the sampling device, each a
    ``torch.randn`` of ``[1, block_length, 16]`` in float64: for each block
    its initial state, then, with ``"ddpm"`` and ``"fresh_x0"``, the noise of
    each transition (``steps`` per block), after that step's calls.
    ``"ddim"`` draws only the initial states.

    Output: ``tokens`` ``[1, P + N]`` holds the prompt and the blocks' tokens
    in order, cut after ``N``. There is no end-of-sequence rule (the
    publisher's routine has none), so ``lengths`` is None: every row is the
    whole width. ``nfe`` counts every ``model.predict`` call: the prompt's
    write, ``steps + 1`` conditional calls per block (twice as many with
    guidance), and ``n - 1`` block writes; that is the publisher's ``nfe``,
    which counts the denoising calls only, plus ``n``. ``final_state`` is
    ``None``.

    Agreement with the publisher's routine (its ``generate`` with
    ``time_schedule="log_snr"``, ``last_step_sampling="argmax"`` and the
    same settings, ``max_new_tokens = N``): on the CPU, for the
    configurations, weights, prompts and seeds recorded from its code
    (float32 and bf16 weights, one thread), the tokens, the state of every
    step, every call's backbone input and output and output-layer output,
    every step's conditional logits, guided and conditional estimates, and
    the keys and values after every write are equal bit for bit
    (``tests/models/ports/test_nemotron_sigma_generation.py``). Comparing
    with it needs a generator on the same device with the same seed. Not
    included: the publisher's other grid (``"edm_sigma"``), the softmax
    readout of the last step, stop strings, several rows and padding, and
    its self-speculative decoding. Without stop strings a run always
    generates its ``N`` tokens. The publisher, given stop strings, decodes
    the generated tokens (skipping special tokens) after each block and
    stops after the block in which a stop string first appears, without
    cutting at the string; its earlier blocks are the same as here. Against
    such a run this sampler returns more tokens, makes more calls and
    advances the generator further only when that block is not the last;
    cutting its text at the string does not give the publisher's tokens,
    and rebuilding the publisher's output block by block is not verified.
    The publisher returns the prompt for ``max_new_tokens <= 0``; here
    ``max_new_tokens`` must be at least 1.

    What it needs of the model, checked when sampling starts: a
    :class:`~dlmkit.models.NemotronLabsSigmaModel` network (which declares the
    capabilities the calls use), the nominal process
    ``GaussianDiffusion(CosineGaussianSchedule())``, a parameterization that
    fills ``logits`` (``SoftmaxParameterization`` keeps the network's) and
    guarantees ``"positionwise"``, finite noise-level ends with the clean end
    below the noisy one, and a grid whose times are all positive. As the
    publisher's routine does, it refuses by the network's configuration
    (:class:`~dlmkit.models.NemotronLabsSigmaConfig`, which a distilled
    checkpoint read with ``from_pretrained`` fills): for a distilled
    checkpoint (``native_family``), any ``steps`` other than its
    ``native_nfe``; for any other network, the method ``"fresh_x0"``. The
    sampler has no step form.

    Args:
        steps: Transitions per block, at least 0 (the block makes ``steps +
            1`` conditional calls). The publisher's default is 32.
        method: ``"ddpm"`` (the publisher's default), ``"ddim"`` or
            ``"fresh_x0"`` (the distilled checkpoints').
        block_length: Positions per block, at least 1 (the publisher's
            default 64; 32 for the distilled checkpoints).
        score_temp: The divisor of the noise estimate, positive and finite;
            1 leaves the estimate alone (the publisher's default 0.75; 1 for
            the distilled checkpoints).
        guidance_scale: The guidance ``w``, finite; 1 (the default) makes
            no unconditional call.
        sampling_gamma_bounds: The clean and the noisy end of the grid
            ``[g0, g1]``, finite with ``g0 < g1``; None (the default) takes
            the network configuration's ``sampling_gamma_bounds``, or, when
            that is None too, the network's learned ends.
        max_new_tokens: The number of new tokens ``N``, at least 1 (the
            publisher's default 128).

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For an argument out of range.
    """

    requires_prediction = ("logits",)
    requires_network = _REQUIRED_NETWORK
    supports_prompt = True
    supports_padding = False
    variable_length = False

    def __init__(
        self,
        steps: int = 32,
        *,
        method: str = "ddpm",
        block_length: int = 64,
        score_temp: float = 0.75,
        guidance_scale: float = 1.0,
        sampling_gamma_bounds: Sequence[float] | None = None,
        max_new_tokens: int = 128,
    ) -> None:
        self.steps = _int("steps", steps)
        if self.steps < 0:
            raise ValueError(f"steps must be at least 0, got {self.steps}")
        if method not in METHODS:
            raise ValueError(
                f"method must be one of {', '.join(map(repr, METHODS))}, got {method!r}"
            )
        self.method = method
        self.block_length = positive_int("block_length", block_length)
        self.score_temp = _real("score_temp", score_temp)
        if not self.score_temp > 0:
            raise ValueError(f"score_temp must be positive, got {self.score_temp}")
        self.guidance_scale = _real("guidance_scale", guidance_scale)
        self.sampling_gamma_bounds = _bounds(sampling_gamma_bounds)
        self.max_new_tokens = positive_int("max_new_tokens", max_new_tokens)

    def check(self, model: SamplingModel) -> None:
        """The declarations (:meth:`Sampler.check`), then a
        Nemotron-Labs-Sigma network (``NemotronSigmaModel``, or the class
        with the publisher's parameter names), the process
        ``GaussianDiffusion(CosineGaussianSchedule())``, a parameterization
        that guarantees ``"positionwise"``, and what the publisher's
        generation refuses by the network's configuration: for a distilled
        checkpoint (``native_family``), another number of steps than its
        ``native_nfe``; otherwise the method ``"fresh_x0"``.

        Raises:
            IncompatibleComponentsError: If the model's components do not
                provide what this sampler requires.
        """
        from dlmkit.models.nemotron_sigma._network_call import (
            NemotronSigmaNetworkCall,
        )

        super().check(model)
        name = type(self).__name__
        network = getattr(model, "network", None)
        if not isinstance(network, NemotronSigmaNetworkCall):
            raise IncompatibleComponentsError(
                f"{name} is the generation of the Nemotron-Labs-Sigma network and "
                "reads its embedding table and noise-level ends; the model's "
                f"network is {type(network).__name__}"
            )
        process = model.process
        if not (
            isinstance(process, GaussianDiffusion)
            and type(process.schedule) is CosineGaussianSchedule
        ):
            raise IncompatibleComponentsError(
                f"{name} writes the time of "
                "GaussianDiffusion(CosineGaussianSchedule()) at each noise level, "
                "but the model's process is "
                f"{type(process).__name__}"
                + (
                    f"({type(process.schedule).__name__}())"
                    if isinstance(process, GaussianDiffusion)
                    else ""
                )
            )
        if "positionwise" not in declared_guarantees(model.parameterization):
            raise IncompatibleComponentsError(
                f"{name} reads cached predictions, so it requires a "
                "parameterization that guarantees positionwise, but "
                f"{type(model.parameterization).__name__} does not"
            )
        config = network.config
        if config.native_family is not None and self.steps != config.native_nfe:
            raise IncompatibleComponentsError(
                f"the network is a distilled checkpoint ({config.native_family}) "
                f"trained for exactly {config.native_nfe} steps; {name} with steps "
                f"{self.steps} would evaluate an untrained phase endpoint"
            )
        if config.native_family is None and self.method == "fresh_x0":
            raise IncompatibleComponentsError(
                f"{name}(method='fresh_x0') is the generation of the distilled "
                "checkpoints (native_family 'phased_dmd'); the network's "
                "configuration has no native_family"
            )

    def check_canvas(self, model: SamplingModel, canvas: Canvas) -> None:
        """The refusal of padding of the base checks, then one row with a
        prompt of at least one token that is a prefix of ids of the
        network's vocabulary, ``seq_len`` equal to the prompt and
        ``max_new_tokens``, blocks that end within the network's original
        context (``max_position_embeddings`` does not bound them, as in the
        publisher's routine), and the noise levels: finite ends with the
        clean one below the noisy one, and a positive time at every level of
        the grid.

        Raises:
            ValueError: For more than one row, no or an empty prompt, a prompt that is
                not a prefix or holds an id outside the vocabulary, another
                ``seq_len``, blocks past the original context, or noise
                levels as above.
            IncompatibleComponentsError: For padding.
        """
        check_padding(self, canvas)
        name = type(self).__name__
        prompt = _prompt_length(canvas)
        network = _network(model)
        vocab = network.config.vocab_size
        ids = cast(Tensor, canvas.prompt_ids)[:, :prompt]
        if bool(((ids < 0) | (ids >= vocab)).any()):
            raise ValueError(
                f"the prompt holds a token outside the vocabulary [0, {vocab})"
            )
        if canvas.seq_len != prompt + self.max_new_tokens:
            raise ValueError(
                f"{name} fills the prompt and max_new_tokens positions after it: "
                f"give seq_len {prompt + self.max_new_tokens} for a prompt of "
                f"{prompt} tokens, got {canvas.seq_len}"
            )
        blocks = math.ceil(self.max_new_tokens / self.block_length)
        reach = prompt + blocks * self.block_length
        rope = network.config.rope_parameters
        original = rope.get("original_max_position_embeddings")
        if isinstance(original, int) and reach > original:
            raise ValueError(
                f"{name} denoises whole blocks: the prompt of {prompt} tokens and "
                f"{blocks} blocks of {self.block_length} reach position {reach - 1}, "
                f"past the network's original context of {original} positions"
            )
        clean_end, noisy_end = self._ends(network, canvas.device)
        if not bool(torch.isfinite(clean_end) & torch.isfinite(noisy_end)) or not (
            bool(clean_end < noisy_end)
        ):
            raise ValueError(
                f"{name} needs finite noise-level ends with the clean end below the "
                f"noisy one, got {[clean_end.item(), noisy_end.item()]}"
            )
        times = _nominal_time(_noise_levels(clean_end, noisy_end, self.steps))
        if not bool((times > 0).all()):
            raise ValueError(
                f"the clean end {clean_end.item()} of the noise level is too far "
                "below 0: its time (2 / pi) atan(exp(gamma / 2)) rounds to 0, the "
                "time of a clean position"
            )

    def _ends(
        self, network: _SigmaNetwork, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """The clean and the noisy end of the grid, float64 scalars on
        ``device``: the sampler's ``sampling_gamma_bounds`` when given, else
        the network configuration's, else the network's learned ends."""
        bounds = self.sampling_gamma_bounds
        if bounds is None:
            bounds = network.config.sampling_gamma_bounds
        if bounds is None:
            first, last = network.gamma_endpoints()
            return first.to(device), last.to(device)
        first, last = bounds
        return (
            torch.as_tensor(first, dtype=torch.float64, device=device),
            torch.as_tensor(last, dtype=torch.float64, device=device),
        )

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        return _Run(self, model, canvas, generator).generate()

    def scheduler(self, model: SamplingModel) -> StepScheduler:
        """There is no step form.

        Raises:
            ValueError: Always: each block's calls read and extend a cache of
                the written tokens; use :meth:`sample`.
        """
        raise ValueError(
            "NemotronSigmaSampler has no step form: each block's calls read and "
            "extend a cache of the written tokens; use sampler.sample(...)"
        )


_STATE = torch.float64
"""The dtype of the states: the routine's float64 states, and a zero state
of that dtype at the clean positions, which the network does not read."""
_ESTIMATE = torch.float32
"""The dtype of the self-conditioning input: the routine's float32 estimates,
and the ``-inf`` marker of that dtype where there is none."""


class _Run:
    """One run of :class:`NemotronSigmaSampler`: the cache, the tokens
    written so far, and the number of calls."""

    def __init__(
        self,
        sampler: NemotronSigmaSampler,
        model: SamplingModel,
        canvas: Canvas,
        generator: torch.Generator | None,
    ) -> None:
        self.sampler = sampler
        self.model = cast(_PredictsWithCache, model)
        network = _network(model)
        self.width = network.config.embed_dim
        self.generator = generator
        self.device = canvas.device
        self.prompt = cast(Tensor, canvas.prompt_ids)[:, : _prompt_length(canvas)]
        self.written = self.prompt[:, :0]
        self.table = network.normalized_embedding_matrix()
        clean_end, noisy_end = sampler._ends(network, self.device)
        self.levels = _noise_levels(clean_end, noisy_end, sampler.steps)
        self.cache = DynamicCache()
        self.calls = 0

    def generate(self) -> SamplerOutput:
        sampler = self.sampler
        end = self.prompt.shape[1] + sampler.max_new_tokens
        blocks = math.ceil(sampler.max_new_tokens / sampler.block_length)
        self._commit(self.prompt)
        for index in range(blocks):
            tokens = self._denoise()
            if index + 1 < blocks:
                self._commit(tokens)
            else:
                self.written = torch.cat([self.written, tokens], dim=1)
        return SamplerOutput(tokens=self.written[:, :end], nfe=self.calls)

    # -- the calls --------------------------------------------------------------

    def _predict(
        self,
        state: DiffusionState,
        cache: DynamicCache | None = None,
        commit_until: int | None = None,
    ) -> Tensor:
        prediction = self.model.predict(state, cache=cache, commit_until=commit_until)
        self.calls += 1
        return predicted(prediction, "logits")

    def _marker(self, count: int) -> Tensor:
        return torch.full(
            (1, count, self.width), -math.inf, dtype=_ESTIMATE, device=self.device
        )

    def _blank(self, count: int) -> Tensor:
        return torch.zeros(1, count, self.width, dtype=_STATE, device=self.device)

    def _clean_times(self, count: int) -> Tensor:
        return torch.zeros(1, count, dtype=_STATE, device=self.device)

    def _commit(self, tokens: Tensor) -> None:
        """Write ``tokens`` ``[1, n]`` after the written ones, attending
        causally."""
        ids = torch.cat([self.written, tokens], dim=1)
        total = ids.shape[1]
        state = DiffusionState(
            x=self._blank(total),
            t=self._clean_times(total),
            attention_structure=_causal(total, total, self.device),
            position_ids=torch.arange(total, device=self.device)[None],
            self_condition=self._marker(total),
            clean_tokens=ids,
        )
        self._predict(state, cache=self.cache, commit_until=total)
        self.written = ids

    def _conditional(self, z: Tensor, now: _Level, estimate: Tensor | None) -> Tensor:
        """The logits of the block's positions given the written tokens."""
        written, block = self.written.shape[1], z.shape[1]
        total = written + block
        times = self._clean_times(total)
        times[:, written:] = _nominal_time(now.gamma)
        state = DiffusionState(
            x=torch.cat([self._blank(written), z], dim=1),
            t=times,
            attention_structure=_causal(written, total, self.device),
            position_ids=torch.arange(total, device=self.device)[None],
            self_condition=torch.cat(
                [
                    self._marker(written),
                    self._marker(block) if estimate is None else estimate,
                ],
                dim=1,
            ),
            clean_tokens=torch.cat(
                [
                    self.written,
                    torch.zeros(1, block, dtype=self.written.dtype, device=self.device),
                ],
                dim=1,
            ),
            log_snr=-now.gamma,
        )
        return self._predict(state, cache=self.cache)

    def _unconditional(self, z: Tensor, now: _Level) -> Tensor:
        """The logits of the block alone at its positions: no written tokens,
        no self-conditioning input, every position seeing every other."""
        written, block = self.written.shape[1], z.shape[1]
        state = DiffusionState(
            x=z,
            t=_nominal_time(now.gamma).expand(1, block).clone(),
            position_ids=torch.arange(written, written + block, device=self.device)[
                None
            ],
            log_snr=-now.gamma,
        )
        return self._predict(state)

    # -- a block ----------------------------------------------------------------

    def _draw(self) -> Tensor:
        return torch.randn(
            1,
            self.sampler.block_length,
            self.width,
            generator=self.generator,
            device=self.device,
            dtype=_STATE,
        )

    def _estimates(
        self, z: Tensor, now: _Level, estimate: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """The conditional logits, and the conditional and guided estimates
        of the clean embedding, at the level ``now``."""
        scale = self.sampler.guidance_scale
        logits = self._conditional(z, now, estimate)
        conditional = _mean_embedding(logits, self.table)
        if scale == 1.0:
            return logits, conditional, conditional
        unconditional = _mean_embedding(self._unconditional(z, now), self.table)
        return logits, conditional, _guided(conditional, unconditional, scale)

    def _denoise(self) -> Tensor:
        """Denoise a block after the written tokens; its tokens ``[1,
        block_length]``."""
        sampler = self.sampler
        transition = _TRANSITIONS[sampler.method]
        z = self._draw()
        estimate: Tensor | None = None
        for step in range(sampler.steps + 1):
            now = _level(self.levels[step : step + 1])
            logits, conditional, guided = self._estimates(z, now, estimate)
            if step == sampler.steps:
                return logits.argmax(dim=-1)
            estimate = conditional.float()
            clean, noise = _clean_and_noise(z, guided, now, sampler.score_temp)
            then = _level(self.levels[step + 1 : step + 2])
            z = transition(z, clean, noise, now, then, self._draw)
        raise AssertionError("a block ends at its last step")


def _causal(written: int, total: int, device: torch.device) -> Tensor:
    """``[1, 1, total, total]``: the first ``written`` positions attend
    causally; the others to every position (all of them causally when
    ``written == total``)."""
    query = torch.arange(total, device=device)[:, None]
    key = torch.arange(total, device=device)[None, :]
    return ((query >= key) | (query >= written))[None, None]


_Transition = Callable[
    [Tensor, Tensor, Tensor, _Level, _Level, Callable[[], Tensor]], Tensor
]


def _ddpm(
    z: Tensor,
    clean: Tensor,
    noise: Tensor,
    now: _Level,
    then: _Level,
    draw: Callable[[], Tensor],
) -> Tensor:
    return _ancestral(z, clean, now, then, draw())


def _ddim(
    z: Tensor,
    clean: Tensor,
    noise: Tensor,
    now: _Level,
    then: _Level,
    draw: Callable[[], Tensor],
) -> Tensor:
    return _renoised(clean, then, noise)


def _fresh_x0(
    z: Tensor,
    clean: Tensor,
    noise: Tensor,
    now: _Level,
    then: _Level,
    draw: Callable[[], Tensor],
) -> Tensor:
    return _renoised(clean, then, draw())


_TRANSITIONS: dict[str, _Transition] = {
    "ddpm": _ddpm,
    "ddim": _ddim,
    "fresh_x0": _fresh_x0,
}
