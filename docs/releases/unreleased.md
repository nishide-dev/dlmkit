Changes on `main` since DLMKit 0.1.4 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- The core of block diffusion, usable by any method (`docs/architecture.md`, "Attention structure, position ids and a time per position"):
  - `DiffusionState` has two optional fields, `attention_structure` (`[B, 1, L, L]` or `[1, 1, L, L]` booleans, True where a query may attend to a key) and `position_ids` (`[B, L]` or `[1, L]` integers), and its `t` may be `[B, L]`, one time per position. The state checks their dtypes and shapes when it is built.
  - `model.predict` gives a network the structure as a `[B, 1, L, L]` boolean `attention_mask` combined with the padding of the keys (every query keeps its own key), the position ids as `position_ids`, and a time per position as `timestep`, only when the state has them.
  - Capabilities: networks and processes declare `capabilities`, objectives and samplers (and step-form schedulers) declare `requires_network` and `requires_process`, and `dlmkit.protocols.check_capabilities` refuses a missing one with `IncompatibleComponentsError` when the model is assembled, on `model.swap(...)`, and when sampling starts. The names are `dlmkit.protocols.NETWORK_CAPABILITIES` (`"attention_structure"`, `"position_ids"`, `"positionwise_time"`) and `dlmkit.protocols.PROCESS_CAPABILITIES` (`"positionwise_time"`).
  - `DDiTModel` and `TransformerModel` take a structured `attention_mask` and `position_ids`; `DDiTModel` without time conditioning also takes a `[B, L]` timestep. `NemotronDiffusionModel` takes `position_ids` besides its structured mask, and a `[B, L]` timestep (which it does not read). `LLaDAModel`, `DreamModel` and `ELFModel` declare nothing and are refused for components that need these inputs.
  - `MaskedDiffusion`, `UniformDiffusion` and `GaussianDiffusion` corrupt with a time per position and declare it; `mask_tokens`, `resample_tokens` and `gaussian_corrupt` take a per-position keep probability or coefficients. `LogScoreParameterization` and `VelocityParameterization` take a time per position.

## Changed

- `docs/validation.md` now states that the real-weight tests reported for 0.1.4 were run on commit `5480f09`, nine commits before the tag, and that the later commits changed provenance reporting, docstrings and documents only, not weight loading, the networks or the samplers.

## Fixed

- The intermittent failures of `test_float64_rounding_logits_keep_float64` and `test_the_rounding_cross_entropy_is_computed_in_float32` (listed under Known limitations in the 0.1.4 note) are explained and fixed; the library was not at fault. A test of the time grids restored torch's default device with `torch.set_default_device(torch.get_default_device())`, which leaves a `"cpu"` default, and the torch function mode behind it, active for the rest of the process. While a mode is active, `torch.nn.functional.cross_entropy` dispatches back through the module attribute, so the two tests, which replace that attribute to record its calls, saw each call twice. They failed only when pytest-xdist ran the time-grid test before them in the same worker; run in that order in one process, they failed every time. The time-grid test now uses the `torch.device` context manager, and a test that leaves a torch function mode active now errors at its teardown.

## Compatibility

- Every existing call computes as before: a state without the new fields and with a `[B]` time gives the networks exactly the call they had, and the golden values are bit for bit unchanged. A single time or coefficient, and one per row given as `[B]` followed by singleton dimensions (such as `[B, 1, 1]` for `gaussian_corrupt`), are read as before.
- `DiffusionState` has two more fields, keyword-only: the four positional arguments and the positional fields of a subclass keep their places. Building a state now raises `ValueError` for a `t` of two or more dimensions that is neither `[B, L]` for `x` nor `[B]` followed by singleton dimensions, and `TypeError` or `ValueError` for a malformed structure or position ids; times of zero or one dimension are not checked. A subclass that defines `__post_init__` should call `super().__post_init__()` (otherwise `predict` makes the check).
- Calls whose result changes, because a time or coefficient of these shapes used to broadcast into a result of the wrong shape (an extra dimension) and is now read as intended:
  - a `[B, L]` `keep_prob` of `mask_tokens` or `resample_tokens`, and a `[B, L]` `t` of `MaskedDiffusion` or `UniformDiffusion`, is now one value per position (before, with `B = L`, `B = 1` or `L = 1`, the result was `[B, B, L]`-like, for example `[1, 1, L]` for tokens `[1, L]`; with other sizes the call failed);
  - a `[B, 1]` `keep_prob` or `t` there is now one value per row (before, the result was `[B, B, L]`);
  - a `[1, L]` coefficient of `gaussian_corrupt`, or `t` of `GaussianDiffusion`, for states `[1, L, D]` is now one value per position (before, the result was `[L, L, D]`);
  - a `[B, 1]` `unmask_prob` of `ancestral_step` is now one value per row (before, the result was `[B, B, L]`);
  - a `[1, L]` `state.t` given to `VelocityParameterization` for states `[1, L, D]` is now one time per position (before, `[L, L, D]`).
- Inputs that are now refused with `ValueError` before anything is computed or drawn, all of which used to broadcast into a result of the wrong shape or to fail later:
  - a `t` of the built-in processes, a `keep_prob`, or a `gaussian_corrupt` coefficient that is none of the shapes above;
  - a coefficient of `ancestral_step` or `gaussian_posterior` that is one per position;
  - a `[B]` argument next to a `[B, L]` one in `mdlm_weight`, `unmask_probability` or `gaussian_corrupt` (it was broadcast by column, not by row);
  - a `transfer_probability` of `dream_origin_step` or a step time of `dream_transfer_count` with more than one element.
- A state with a time per position given through `predict` to a network that does not declare `"positionwise_time"` is now refused with `IncompatibleComponentsError`. For `LLaDAModel` and `DreamModel`, which do not read the time, such a call used to run; pass a time per row to them.
- `TransformerModel` and a time-conditioned `DDiTModel` raise `ValueError` for a `timestep` that is not `[B]`.
- A network whose `state_inputs` maps a state field to `input_ids`, `latents`, `timestep`, `attention_mask` or `position_ids` is refused when the model is assembled; no built-in network does so.
- User components: a process subclass written for 0.1 declares no capability and keeps working with every component that does not require one; to be used by a method that corrupts with a time per position, it implements `[B, L]` times in `corrupt` and declares `capabilities = ("positionwise_time",)`. The same holds for a user network (`capabilities`, the structured `attention_mask`, `position_ids`). User objectives and samplers require nothing unless they declare `requires_network` or `requires_process`. A subclass of `DDiTModel` or `TransformerModel` that overrides `run_ends(state, time, mask)`, and a user backbone of `BackboneNetwork` with the call `backbone(h, time, mask)`, keep their three-argument calls; position ids are passed as a fourth argument only when a state carries them.
