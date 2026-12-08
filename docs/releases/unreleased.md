Changes on `main` since DLMKit 0.2.5 that no release contains yet. At the next release this file becomes the note of that version.

## Fixed

- The metric `generative_perplexity` of `UnconditionalGeneration` with `reduction="samples"` raised `ValueError` at the end of a finished run (from `aggregate`, so `evaluate` raised) where the perplexity is not finite: where the exponential overflows, or a sample's negative log-likelihood is `inf` or `nan`. It now reports `inf` (overflow, or an `inf` negative log-likelihood) or `nan` (a `nan` one), as `reduction="tokens"` already did and as the likelihood-bound perplexities do. Finite values are unchanged. The standalone functions `generative_perplexity()` and `perplexity_from_nll` still raise `ValueError` for a result that is not finite.

## Compatibility

Changes that affect moving from 0.2.5:

- **`UnconditionalGeneration` no longer raises for a non-finite sample-mean perplexity.** With `reduction="samples"`, `aggregate` (and so `evaluate`) returns the metric `generative_perplexity` as `inf` or `nan` where it raised `ValueError` ("the perplexity is not finite: the exponential overflows", or "a scored negative log-likelihood is not finite"). Code that caught that `ValueError` must test the metric for `inf` or `nan` instead. `reduction="tokens"`, finite values, `generative_perplexity()` and `perplexity_from_nll` are unchanged.
