Changes on `main` since DLMKit 0.1.4 that no release contains yet. At the next release this file becomes the note of that version.

## Changed

- `docs/validation.md` now states that the real-weight tests reported for 0.1.4 were run on commit `5480f09`, nine commits before the tag, and that the later commits changed provenance reporting, docstrings and documents only, not weight loading, the networks or the samplers.

## Fixed

- The intermittent failures of `test_float64_rounding_logits_keep_float64` and `test_the_rounding_cross_entropy_is_computed_in_float32` (listed under Known limitations in the 0.1.4 note) are explained and fixed; the library was not at fault. A test of the time grids restored torch's default device with `torch.set_default_device(torch.get_default_device())`, which leaves a `"cpu"` default, and the torch function mode behind it, active for the rest of the process. While a mode is active, `torch.nn.functional.cross_entropy` dispatches back through the module attribute, so the two tests, which replace that attribute to record its calls, saw each call twice. They failed only when pytest-xdist ran the time-grid test before them in the same worker; run in that order in one process, they failed every time. The time-grid test now uses the `torch.device` context manager, and a test that leaves a torch function mode active now errors at its teardown.
