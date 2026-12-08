Changes on `main` since DLMKit 0.2.3 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- The model identity of every evaluation record (`conditions["model"]`, written by `evaluate` and by the lm-evaluation-harness bridge's `get_model_info`) holds the model's components without weights in clear, as `components`: `process`, `parameterization` and `objective`, each as its qualified class name and registry configuration (`{"class": ..., "config": ...}`, nested components such as the objective's time sampler included), as `{"class": ..., "config": null, "unavailable": "<exception type>"}` when the configuration cannot be read (an unregistered class, or any exception while reading it, which is recorded and does not stop the evaluation; no message and no `repr` are recorded), or as `null` when the model has no such attribute. For a `torch.nn.Module` it also holds `parameter_dtypes` and `buffer_dtypes`, the number of elements of each dtype. They are aids for comparing records, not a proof that two records are comparable.

## Compatibility

- Every evaluation record's `conditions["model"]` (and `get_model_info()["dlmkit"]["model"]` of the lm-evaluation-harness bridge) has the additional keys `components`, and, for a `torch.nn.Module`, `parameter_dtypes` and `buffer_dtypes`. Two complete records of the same run written before and after this change therefore differ in these keys; the metrics, the per-example values and `config_sha256` do not change. Code that compares whole records must allow for them.
