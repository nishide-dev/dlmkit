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

- Every existing call computes as before: a state without the new fields and with a `[B]` time gives the networks exactly the call they had, and the golden values are bit for bit unchanged.
- `DiffusionState` has two more fields after `total_noise`; positional construction is unchanged. Building a state now raises `TypeError` or `ValueError` for a two-dimensional `t` that is not `[B, L]` for `x`, and for a malformed structure or position ids (one-dimensional times are not checked).
- The built-in processes now raise `ValueError` for a `t` that is neither `[B]` nor `[B, L]` (such a time used to broadcast silently or fail later), and `mask_tokens` and `resample_tokens` for a `keep_prob` of another shape.
- `TransformerModel` and a time-conditioned `DDiTModel` raise `ValueError` for a `timestep` that is not `[B]`.
- User components: a process subclass written for 0.1 declares no capability and keeps working with every component that does not require one; to be used by a method that corrupts with a time per position, it implements `[B, L]` times in `corrupt` and declares `capabilities = ("positionwise_time",)`. The same holds for a user network (`capabilities`, the structured `attention_mask`, `position_ids`). User objectives and samplers require nothing unless they declare `requires_network` or `requires_process`.
- `BackboneNetwork.run_ends` passes the position ids to the backbone as a fourth argument, so a user backbone used with it takes `position_ids=None`.
