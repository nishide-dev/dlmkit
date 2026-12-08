Changes on `main` since DLMKit 0.2.4 that no release contains yet. At the next release this file becomes the note of that version.

## Changed

- **The descriptive strings of `HeldOutBatchOneLoss`'s record.** `definitions["summation"]` called the summation exact (`math.fsum`); when a partial sum overflows, the terms are halved first, which can lose a subnormal residual, and it now says so. `definitions["seeds"]` said that replicate `r` of every example does not depend on the number of replicates; it now says that the seed of replicate `r` does not, and that its value is the same with deterministic model execution and all randomness drawn from the generators the task supplies. This is what the task's docstring and the page "Evaluation" already said. No computation changed.

## Compatibility

- Records written by `HeldOutBatchOneLoss` have other text in `conditions["task"]["arguments"]["definitions"]` (`summation` and `seeds`) than records written by 0.2.4; the metrics, the per-example values and the seeds are the same. A comparison of records that includes the task's arguments sees the difference.
