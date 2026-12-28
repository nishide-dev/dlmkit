"""The sampler that reproduces Dream's published generation routine
(``diffusion_generate``).

It runs on absorbing diffusion and computes on the network's raw logits
(``Prediction.logits``, which the softmax parameterization provides) in the
network's dtype, as the routine does, so that on DLMKit's port it gives the
routine's tokens exactly (``docs/validation/published-ports.md``). The step
functions are in :mod:`dlmkit.functional.remasking`. It does not exclude the
mask token from the tokens it chooses: a position whose chosen token is the
mask token stays masked, as in the routine. It needs no guarantee of the
parameterization about the mask token, unlike ``ConfidenceUnmaskingSampler``.

It takes a prompt and its padding (``attention_mask``): padding is fixed, not
attended to and not generated, as the routine treats a left-padded batch of
prompts.
"""

from typing import Literal, cast

import torch
from torch import Tensor

from dlmkit._validation import positive_int
from dlmkit.functional.remasking import (
    dream_confidence_step,
    dream_origin_step,
    dream_transfer_count,
    writable_positions,
)
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.registry import register
from dlmkit.samplers._published_common import (
    check_fixed,
    free_positions,
    nonnegative,
)
from dlmkit.samplers.base import (
    Canvas,
    Sampler,
    SamplerOutput,
    SamplingModel,
    predicted,
)
from dlmkit.samplers.steps import BoundScheduler, StepOutput, step_output
from dlmkit.types import DiffusionState

_DREAM_ALGORITHMS = ("origin", "maskgit_plus", "topk_margin", "entropy")


@register("dream")
class DreamSampler(Sampler):
    """Dream's generation (Ye et al., 2025), as its published routine
    ``diffusion_generate`` does it.

    The steps run over the times ``linspace(1, eps, num_steps + 1)``; each
    calls the model once (at the step's first time) and, by ``algorithm``:

    - ``"origin"``: ancestral sampling of masked diffusion with ``alpha(t) =
      1 - t``. Each masked position is unmasked with probability ``1 - s /
      t`` (1 in the last step) and takes a token drawn from the filtered
      distribution
      (:func:`~dlmkit.functional.remasking.dream_origin_step`). This is the
      algorithm of ``MaskedAncestralSampler`` with that schedule, the grid
      above and ``final_step="reveal"``, but the tokens are drawn as the
      routine draws them (temperature, top-p, top-k, a softmax in the
      logits' dtype), so the two do not give the same tokens.
    - ``"maskgit_plus"``, ``"topk_margin"``, ``"entropy"``: every masked
      position gets a token and a confidence (its probability, the margin of
      the two largest probabilities, or the negative entropy), and each
      sequence reveals ``int(m (1 - s / t))`` positions (all in the last
      step), ``m`` the mean number of masked positions per sequence: the
      most confident, or with ``algorithm_temperature`` above 0 a draw by
      the softmax of the confidences
      (:func:`~dlmkit.functional.remasking.dream_confidence_step`).

    Tokens are drawn by :func:`~dlmkit.functional.remasking.dream_tokens`
    (temperature, then top-p, then top-k; at a temperature above 0 the
    routine falls back to the most probable tokens of the step whenever its
    categorical draw rejects the probabilities, which happens occasionally
    in bfloat16).

    The defaults are what ``diffusion_generate`` uses when it is given no
    generation configuration (as the publishers' examples call it): the
    routine builds one from the model's configuration, which under
    transformers 4.46.2 carries transformers' old generation defaults
    ``temperature=1.0``, ``top_k=50`` and ``top_p=1.0`` (no effect) besides
    its own ``steps=512``, ``eps=1e-3`` and ``alg="origin"``. Its own
    ``generation_config.json`` says ``top_k: null``, which the routine does
    not read. The defaults reproduce that effective configuration under the
    publishers' pinned transformers, which the published routine's tokens
    were checked against; they are not a recommendation of the settings
    that give the best samples.

    Mask tokens can remain in the output, as in the routine: a position
    whose chosen token is the mask token stays masked. The output's
    ``num_masked`` counts them per sequence. Positions are told fixed or
    free by position (``fixed_by_position``), so padding may hold the mask
    token's id; it is neither generated nor counted. Where the confidence
    algorithms' common count exceeds the masked positions a sequence has
    left (prompts of different lengths on a full canvas, or a chosen mask
    token), that sequence reveals what it has
    (:func:`~dlmkit.functional.remasking.dream_confidence_step`), where the
    routine would overwrite fixed positions with the mask token.

    The model's output at a position must be its prediction for that
    position (DLMKit's Dream port shifts the published network's output).

    Args:
        num_steps: Number of steps (model calls).
        eps: The last time of the grid, in ``(0, 1)``.
        algorithm: ``"origin"``, ``"maskgit_plus"``, ``"topk_margin"`` or
            ``"entropy"``.
        temperature: Sampling temperature, 0 for the most probable token.
        top_p: Nucleus filtering; ``None`` (or 1) for none.
        top_k: Keep the ``top_k`` largest logits; ``None`` for all.
        algorithm_temperature: For the confidence algorithms, draw the
            positions to reveal with this temperature instead of taking the
            most confident; ``None`` or 0 to take the most confident.

    Raises:
        TypeError, ValueError: For an option out of range.
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("logits",)
    supports_prompt = True
    supports_padding = True
    fixed_by_position = True

    def __init__(
        self,
        num_steps: int = 512,
        *,
        eps: float = 1e-3,
        algorithm: Literal["origin", "maskgit_plus", "topk_margin", "entropy"] = (
            "origin"
        ),
        temperature: float = 1.0,
        top_p: float | None = None,
        top_k: int | None = 50,
        algorithm_temperature: float | None = None,
    ) -> None:
        self.num_steps = positive_int("num_steps", num_steps)
        eps_value = nonnegative("eps", eps)
        if not 0 < eps_value < 1:
            raise ValueError(f"eps must be in (0, 1), got {eps!r}")
        self.eps = eps_value
        if algorithm not in _DREAM_ALGORITHMS:
            raise ValueError(
                f"algorithm must be one of {_DREAM_ALGORITHMS}, got {algorithm!r}"
            )
        self.algorithm: Literal["origin", "maskgit_plus", "topk_margin", "entropy"] = (
            algorithm
        )
        self.temperature = nonnegative("temperature", temperature)
        if top_p is not None:
            top_p = nonnegative("top_p", top_p)
            if not 0 < top_p <= 1:
                raise ValueError(f"top_p must be in (0, 1], got {top_p!r}")
        self.top_p = top_p
        self.top_k = None if top_k is None else positive_int("top_k", top_k)
        self.algorithm_temperature = (
            None
            if algorithm_temperature is None
            else nonnegative("algorithm_temperature", algorithm_temperature)
        )

    def _times(self, num_steps: int, device: torch.device) -> Tensor:
        """The grid ``linspace(1, eps, num_steps + 1)`` in float32."""
        return torch.linspace(
            1, self.eps, num_steps + 1, device=device, dtype=torch.float32
        )

    def _advance(
        self,
        logits: Tensor,
        x: Tensor,
        t: Tensor,
        s: Tensor,
        last: bool,
        mask_token_id: int,
        free: Tensor | None,
        generator: torch.Generator | None,
    ) -> Tensor:
        """One step from time ``t`` to ``s`` (shared by both forms)."""
        if self.algorithm == "origin":
            return dream_origin_step(
                logits,
                x,
                1 if last else 1 - s / t,
                mask_token_id,
                free=free,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                generator=generator,
            )
        count = dream_transfer_count(x, mask_token_id, t, s, last, free=free)
        return dream_confidence_step(
            logits,
            x,
            count,
            mask_token_id,
            free=free,
            confidence=self.algorithm,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            algorithm_temperature=self.algorithm_temperature,
            generator=generator,
        )

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        mask_token_id = cast(HasMaskingSchedule, model.process).mask_token_id
        x = canvas.place(
            model.process.sample_prior(
                (canvas.batch_size, canvas.seq_len),
                device=canvas.device,
                generator=generator,
            )
        )
        free = free_positions(canvas, x)
        times = self._times(self.num_steps, canvas.device)
        for i in range(self.num_steps):
            state = DiffusionState(
                x=x,
                t=times[i].expand(canvas.batch_size),
                attention_mask=canvas.attention_mask,
            )
            logits = predicted(model.predict(state), "logits")
            x = self._advance(
                logits,
                x,
                times[i],
                times[i + 1],
                i == self.num_steps - 1,
                mask_token_id,
                free,
                generator,
            )
        return SamplerOutput(
            tokens=x,
            nfe=self.num_steps,
            num_masked=writable_positions(x, mask_token_id, free).sum(-1),
        )

    def scheduler_bound(self, bound: SamplingModel) -> "DreamScheduler":
        """The step form for ``bound`` (see :class:`DreamScheduler`)."""
        self.check(bound)
        return DreamScheduler(self, bound)


class DreamScheduler(BoundScheduler):
    """The step form of :class:`DreamSampler`: ``timesteps`` are the grid's
    times but the last; ``set_timesteps(n)`` replaces the number of steps and
    takes the fixed positions (``fixed_positions``, the prompt and its
    padding; the generic loop passes them). Without them, the first step
    takes the positions that do not hold the mask token as fixed."""

    prediction = "logits"
    supports_prompt = True
    supports_padding = True
    fixed_by_position = True

    def __init__(self, sampler: DreamSampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self.settings = sampler
        self._times = torch.empty(0)
        self._given_fixed: Tensor | None = None
        self._free = torch.empty(0, dtype=torch.bool)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        *,
        fixed_positions: Tensor | None = None,
    ) -> None:
        model = self.begin()
        self._given_fixed = check_fixed(fixed_positions, None)
        self.mask_token_id = cast(HasMaskingSchedule, model.process).mask_token_id
        steps = (
            self.settings.num_steps
            if num_inference_steps is None
            else (positive_int("num_inference_steps", num_inference_steps))
        )
        self._times = self.settings._times(
            steps, torch.device("cpu" if device is None else device)
        )
        self.timesteps = self._times[:-1]
        self._index = 0

    def step(
        self,
        model_output: Tensor,
        timestep: Tensor,
        sample: Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> StepOutput | tuple[Tensor]:
        i = self._index
        self._index += 1
        if i == 0:
            self._free = (
                sample == self.mask_token_id
                if self._given_fixed is None
                else ~self._given_fixed.to(sample.device)
            )
        last = i == len(self.timesteps) - 1
        x = self.settings._advance(
            model_output,
            sample,
            self._times[i],
            self._times[i + 1],
            last,
            self.mask_token_id,
            self._free,
            generator,
        )
        return step_output(x, return_dict)

    def remaining_masks(self, sample: Tensor) -> Tensor:
        """The mask tokens left at free positions of each sequence, ``[B]``."""
        return writable_positions(sample, self.mask_token_id, self._free).sum(-1)
