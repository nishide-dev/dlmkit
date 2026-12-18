# Third-party notices

DLMKit is licensed under the Apache License, Version 2.0 (`LICENSE`). The distribution contains the third-party material below, listed with its source, licence and notice. Each file marks the material with a comment beginning "Third-party material:".

## d1

- **Source:** d1, "Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning" (Zhao et al., 2025), https://github.com/dllm-reasoning/d1, commit `faf85d6dcea40477c722c467023c73b08a46cb82`.
- **Licence:** Apache License, Version 2.0. Its text is the same as DLMKit's `LICENSE`, which this distribution includes.
- **Notice:** The d1 repository's `LICENSE` leaves its copyright line as the licence's unfilled template, and the repository has no `NOTICE` file and no copyright headers in the files used. The material is © the d1 authors.
- **Material and where it is:**
  - `src/dlmkit/evaluation/tasks/sudoku_4x4.py`: the 4 x 4 Sudoku instruction text (`SYSTEM_PROMPT`) and question format, copied verbatim from `eval/sudoku.py`; the five answer-extraction patterns, copied verbatim from `eval/parse_and_get_acc.py`.
  - `src/dlmkit/evaluation/tasks/countdown.py`: the Countdown instruction text (`SYSTEM_PROMPT`) and question format, copied verbatim from `eval/countdown.py`; the allowed-character, equation and answer patterns, taken from `eval/parse_and_get_acc.py` (without their anchors, and with the expression before `=` matched on its own).
- **Why copied:** the prompted tasks reproduce d1's evaluation convention, which is defined by these exact strings.

## ReMDM

- **Source:** ReMDM, the code of "Remasking Discrete Diffusion Models with Inference-Time Scaling" (Wang, Schiff, Sahoo and Kuleshov, 2025), https://github.com/kuleshov-group/remdm, commit `f830d659fb98d9b2c79ff71bfa12d578312b688a`.
- **Licence:** Apache License, Version 2.0. Its text is the same as DLMKit's `LICENSE`, which this distribution includes.
- **Notice:** The repository's `LICENSE` leaves its copyright line as the licence's unfilled template, and the repository has no `NOTICE` file and no copyright headers in the files used. The material is © the ReMDM authors.
- **Material and where it is** (experiment scripts, not part of the distribution):
  - `experiments/publisher_agreement/nucleus/nucleus_bf16.py` (`nucleus`) and `experiments/publisher_agreement/gpu/g2_step.py` (`reference_filter`): the nucleus lines of `Diffusion._ddpm_caching_update` in `diffusion.py` (sort, cumulative sum, the kept set and the renormalisation), adapted to take the cumulative sum as an argument or to run in float64.
  - `experiments/publisher_agreement/scoring/pub_score.py` (`remdm_decode_and_entropy`) and `experiments/publisher_agreement/gpu/g3_sample.py` (`publisher_entropy`): the per-row decode and entropy lines of `generate_samples` in `main.py`; `pub_score.py` also adapts the lines of `Diffusion.__init__` that give the scorer's tokenizer a padding token.
- **Why adapted:** the agreement checks run the publisher's sampling and scoring on given states or token ids, and these lines sit inside functions that also sample or build the whole model, so they cannot be called on their own.

## Score Entropy Discrete Diffusion

- **Source:** Score Entropy Discrete Diffusion, the code of "Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution" (Lou, Meng and Ermon, 2024), https://github.com/louaaron/Score-Entropy-Discrete-Diffusion, commit `0605786da5ccb5747545e26d66fdf477187598b6`.
- **Licence:** MIT License. Its text follows.
- **Notice:** Copyright (c) 2024 Aaron Lou.

  > Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
  >
  > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
- **Material and where it is:**
  - `experiments/sedd_zero_shot/detokenize.py` (an experiment script, not part of the distribution): the WikiText detokenization rules and their order (`_RULES`), adapted from `wt_detokenizer` in `data.py` and written as data.
  - `experiments/zero_shot/detokenize.py` (an experiment script, not part of the distribution): the PTB and LM1B detokenization rules and their order (`_PTB_RULES`, `_LM1B_RULES`), adapted from `ptb_detokenizer` and `lm1b_detokenizer` in `data.py` and written as data, and the LAMBADA rule (`_LAMBADA_QUOTES` and the framing in `lambada_detokenize`), adapted from `lambada_detokenizer`.
- **Why adapted:** the rules reproduce the pinned publisher preprocessing of the WikiText-103 rows, which the paper does not state; their use in the paper's reported zero-shot evaluation is not verified. The zero-shot suite's rows follow the BD3-LMs loader (`kuleshov-group/bd3lms`, commit `1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7`, `dataloader.py`), whose detokenizers are these rules unchanged.
