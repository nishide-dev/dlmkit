# Examples

Short examples written with DLMKit's public API only: modules whose path has no part that starts with an underscore, and names that do not start with one. The examples are not part of the package. `tests/test_examples.py` runs every script with each warning turned into an error and checks its imports; an example's own exactness tests are in a file of their own.

| File | What it shows |
|---|---|
| `set_diffusion.py` | A method that was not designed into the core, set diffusion (SW-SetDLM), written as a user objective and a user sampler on `DiffusionState`'s `attention_structure` and `position_ids` |

## Running

Run from the repository root:

```bash
uv run python examples/set_diffusion.py
```

It trains a tiny model on the CPU on synthetic data generated with a fixed seed, so it needs no download and no GPU. Training and sampling took 2 to 3 seconds on the development machine (1 to 4 threads), after several seconds of importing torch and DLMKit.

## Set diffusion (`set_diffusion.py`)

Set diffusion (Arriola and Kuleshov, 2026, "Set Diffusion: Interpolating Token Orderings Between Autoregression and Diffusion for Fast and Flexible Decoding", arXiv:2607.01775) generates a sequence as an autoregressive sequence of token sets: an order splits the positions into sets, and each set is predicted from the clean tokens of the earlier sets. The example implements the variant the paper trains, SW-SetDLM (Sec. 5): orders drawn from the position-offset schedule (Sec. 4.2 and Suppl. H and J: `R^l = a^l + w u^(1/k)`, sorted), every set fully masked and predicted in one shot from the earlier sets (`T = 1`), and, with one position per set, the loss of eq. 9, `-E_sigma sum_n log p(x^{sigma_n} | x^{sigma_<n})`. Rounding the reveal times to a grid gives sets of several positions (Sec. 4.1).

What it is built from:

- `SetDiffusionObjective(window, shape=1.0, grid=None)`, a subclass of `dlmkit.objectives.Objective` registered as `set_diffusion`, so it is saved in a model's `config.json` and read back by `from_pretrained` once the module is imported. It draws an order per row and predicts every set in one call of `model.predict` on the noisy and the clean copy of the sequence, with the set-causal structure of the paper's Suppl. K as a per-row `attention_structure` (`[B, 1, 2L, 2L]`, `dlmkit.functional.block.two_stream_structure` with the ranks as groups) and both copies at the positions `0 .. L - 1` (`dlmkit.functional.block.two_stream_position_ids`). It declares `requires = (HasMaskingSchedule,)`, `requires_prediction = ("log_probs",)` and `requires_network = ("attention_structure", "position_ids")`, so a network that cannot take them (Dream with its published `shift_logits`, for example) is refused at assembly. It draws no time and needs no time per position: the state's time is 1 per row. Positions that are not scored (context and padding) are given to every set.
- `SetDiffusionSampler(window, shape=1.0, grid=None)`, a subclass of `dlmkit.samplers.Sampler` registered as `set_diffusion` in the sampler kind. It draws one order per row and, for each set in turn, calls the model on the committed tokens in commit order followed by the set, at their original positions (per-row, non-contiguous `position_ids`), and draws each position of the set independently. It has no key-value cache, and does not implement the paper's acceptance of part of a set by confidence or its stopping at an EOS token. It requires a parameterization that guarantees `zero_mask_probability` (SUBS does). Prompts and fixed positions anywhere are kept; padding is not taken. It refuses, before anything is drawn, a model whose current objective requires no attention structure (`dlmkit.protocols.requires_structure`; an `MDLMObjective` model, for example), whose predictions were not trained under set-causal, partly committed states. The rule reads the objective's declaration, which proves neither the training history nor this set factorization: a block-diffusion model passes it, and sampling it with set orders is an experiment, not the factorization it was trained on.
- Assumptions behind the agreement of a sampler call with training: the state carries time 1 everywhere, so with a time-conditioned network this is a model at a fixed time, not the paper's network without time conditioning; and a network's capabilities say that it accepts a structure and positions, not that its outputs do not depend on the layout (the order of the entries, entries no query may attend to, the sequence length). The agreement is tested only for DDiT without time conditioning.
- Because the objective requires an attention structure, the built-in consumers that predict without one (the built-in samplers, the likelihood bound) refuse the model; the script shows `MaskedAncestralSampler`'s refusal.

What is checked (`tests/test_set_diffusion_example.py`, on the CPU):

- The order distribution: for three positions, the frequencies of the six orders over 20,000 draws are within five standard deviations of their exact probabilities, computed independently by integrating the schedule's distribution functions; a window of at most `1 / L` gives the left-to-right order in every draw (Suppl. F); a window of 1 gives every order with probability `1 / 3!` (the any-order autoregressive case, Suppl. D); the grid's rounding follows `argmin_i |i / m - R|`.
- The objective, with a stand-in model that predicts the exact conditionals of a joint distribution `q` over `{0, 1, 2}^4` from what the state's structure and positions let each query see: with one position per set, the summed loss equals `-log q(x)` for every order drawn (and `-log q(targets | context)` with context and padding), to a relative `1e-12` (the computation is in float64); with a grid, it equals the closed form of the factorized sets, computed by marginalisation, to the same tolerance.
- The estimate over orders: with a small network and sequences of three positions, the mean loss over 4,000 orders is within five standard errors of its exact expectation over the six orders (each order's probability from the integration above, the standard error from the exact variance).
- The reduction to block diffusion: contiguous sets of `S` positions, left to right, give the state of `BlockDiffusionObjective(S, ClippedUniformTimeSampler(1.0, 1.0))` under `bd3lm_config`'s linear schedule (every scored position masked, weight 1) up to its time, which DDiT without time conditioning does not read. The predictions at the scored positions are equal bit for bit, with and without padding, for `S` = 1, 2, 4 and 8 over 8 positions, and the losses agree within `n` float32 roundings for `n` scored tokens (their sums are taken in different orders). With `S = 1` this is the autoregressive loss. Context positions are not part of the claim: set diffusion gives them to every set, while block diffusion keeps them in their block.
- Earlier sets do not see later ones: changing the tokens of later sets leaves the predictions of earlier sets bit for bit unchanged.
- The sampler: with the exact conditionals, the output follows `q` (also given a fixed position in the middle) within five standard deviations over 4,000 samples; each call holds the committed tokens in commit order and the next set under the set-causal structure; a set's prediction in a sampler call equals its prediction in the training state within float32 rounding (`5e-6`; equal bit for bit in the cases measured); every draw comes from the generator.

This is an example validated against exact computations on tiny cases. It is not a port validated against the publisher's network or weights: it does not read the published weights, whose model cards state no licence, and its network is DLMKit's DDiT, not the publisher's configuration. It was written from the paper's equations; no code of the publisher was copied.

Everything it uses is public: the sampler checks the parameterization's guarantees with `dlmkit.protocols.declared_guarantees`, as the built-in masked samplers do, and the objective handles the target mask with `dlmkit.objectives.check_target_mask` and `scored_positions`.
