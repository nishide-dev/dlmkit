# Third-party notices

DLMKit is licensed under the Apache License, Version 2.0 (`LICENSE`). The third-party material below is listed with its source, licence and notice. Some of it is distributed with the package; the rest is only in the repository, and its entry says "not part of the distribution". Each Python file that holds such material marks it with a comment beginning "Third-party material:"; files copied whole and unchanged carry no such comment.

## d1

- **Source:** d1, "Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning" (Zhao et al., 2025), https://github.com/dllm-reasoning/d1, commit `faf85d6dcea40477c722c467023c73b08a46cb82`.
- **Licence:** Apache License, Version 2.0. Its text is the same as DLMKit's `LICENSE`, which this distribution includes.
- **Notice:** The d1 repository's `LICENSE` leaves its copyright line as the licence's unfilled template, and the repository has no `NOTICE` file and no copyright headers in the files used. The material is © the d1 authors.
- **Material and where it is:**
  - `src/dlmkit/evaluation/tasks/sudoku_4x4.py`: the 4 x 4 Sudoku instruction text (`SYSTEM_PROMPT`) and question format, copied verbatim from `eval/sudoku.py`; the five answer-extraction patterns, copied verbatim from `eval/parse_and_get_acc.py`.
  - `src/dlmkit/evaluation/tasks/countdown.py`: the Countdown instruction text (`SYSTEM_PROMPT`) and question format, copied verbatim from `eval/countdown.py`; the allowed-character, equation and answer patterns, taken from `eval/parse_and_get_acc.py` (without their anchors, and with the expression before `=` matched on its own).
- **Why copied:** the prompted tasks reproduce d1's evaluation convention, which is defined by these exact strings.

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

## Sumi

- **Source:** Sumi, https://github.com/nishide-dev/sumi-diagram, tag `v0.20.1`, commit `fa88e6bd034592271b3558de15911a6896b0c5fe`.
- **Licence:** MIT License. Its text is in `.claude/skills/sumi/LICENSE`, beside the files.
- **Notice:** Copyright (c) 2026 nishide-dev.
- **Material and where it is:** `.claude/skills/sumi/` (a skill for coding agents, not part of the distribution): the files of `skills/sumi/`, copied unchanged.
- **Why copied:** the figures of DLMKit's documents are drawn with Sumi, and the skill describes the version they are drawn with.
