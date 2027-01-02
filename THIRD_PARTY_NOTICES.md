# Third-party notices

DLMKit is licensed under the Apache License, Version 2.0 (`LICENSE`). The repository contains the third-party material below, listed with its source, licence and notice; an entry says so where its material is not part of the distribution. Each file marks the material with a comment beginning "Third-party material:".

## d1

- **Source:** d1, "Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning" (Zhao et al., 2025), https://github.com/dllm-reasoning/d1, commit `faf85d6dcea40477c722c467023c73b08a46cb82`.
- **Licence:** Apache License, Version 2.0. Its text is the same as DLMKit's `LICENSE`, which this distribution includes.
- **Notice:** The d1 repository's `LICENSE` leaves its copyright line as the licence's unfilled template, and the repository has no `NOTICE` file and no copyright headers in the files used. The material is © the d1 authors.
- **Material and where it is:**
  - `src/dlmkit/evaluation/tasks/sudoku_4x4.py`: the 4 x 4 Sudoku instruction text (`SYSTEM_PROMPT`) and question format, copied verbatim from `eval/sudoku.py`; the five answer-extraction patterns, copied verbatim from `eval/parse_and_get_acc.py`.
  - `src/dlmkit/evaluation/tasks/countdown.py`: the Countdown instruction text (`SYSTEM_PROMPT`) and question format, copied verbatim from `eval/countdown.py`; the allowed-character, equation and answer patterns, taken from `eval/parse_and_get_acc.py` (without their anchors, and with the expression before `=` matched on its own).
  - `experiments/rl_countdown/tasks.py` (an experiment script, not part of the distribution): the Countdown training prompt (`FORMAT` and the text in `question`), copied verbatim from `diffu-grpo/data_utils.py`; the values of the reward, its cases and the answer pattern, taken from `diffu-grpo/reward_func.py`.
- **Why copied:** the prompted tasks reproduce d1's evaluation convention, which is defined by these exact strings, and the experiment trains with d1's prompt and reward.

## Countdown-Tasks-3to4 (used by an experiment, not contained)

- **Source:** the dataset `Jiayi-Pan/Countdown-Tasks-3to4`, https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4, revision `408f70d177020686d34a56bba5952feb45aaaee4`. `experiments/rl_countdown/` trains on problems from a local copy; neither the repository nor the distribution contains the data.
- **Licence:** the dataset card of `Jiayi-Pan/Countdown-Tasks-3to4` specifies no licence. The publisher's project, TinyZero (https://github.com/Jiayi-Pan/TinyZero), whose preprocessing script loads the dataset, is licensed under the Apache License, Version 2.0. The data is used on that basis; this does not say that the dataset itself is under that licence.

## ESPO

- **Source:** ESPO, the code of "Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective" (Ou et al., 2025), https://github.com/ML-GSAI/ESPO, commit `b5f2dac4c54073a2f36c00bb28bc754a99730159`.
- **Licence:** Apache License, Version 2.0. Its text is the same as DLMKit's `LICENSE`, which this distribution includes.
- **Notice:** The ESPO repository's `LICENSE` leaves its copyright line as the licence's unfilled template, and the repository has no `NOTICE` file and no copyright headers in the files used. The material is © the ESPO authors.
- **Material and where it is:**
  - `experiments/espo_adapters/tasks.py` (an experiment script, not part of the distribution): the Countdown and 4 x 4 Sudoku instruction texts (`COUNTDOWN_FORMAT`, `SUDOKU_PROMPT` and the text in `EspoCountdown.examples`), copied verbatim from `eval/data_utils.py`; the answer and equation patterns and the order in which an answer is read (`countdown_expression`), taken from `eval/parse_and_get_acc.py` and `eval/parse_utils.py`.
- **Why copied:** ESPO's released evaluation is defined by these exact strings.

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

## Zensical UI

- **Source:** Zensical UI, the theme of Zensical (the generator of the documentation site), https://github.com/zensical/ui, tag `v0.0.44`, commit `1ecbfa152180b3943ff11f14a0d6fa1bf658ac71`; distributed as the package `zensical-ui` 0.0.44, which Zensical 0.1.5 installs.
- **Licence:** MIT License. Its text follows.
- **Notice:** Copyright (c) 2025-2026 Zensical and contributors.

  > Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
  >
  > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
- **Material and where it is:**
  - `overrides/partials/header.html` (a template of the documentation site, not part of the distribution): copied from `dist/partials/header.html`, with the site name in the header changed into a link that shows the logo, and the opening comment replaced.
- **Why copied:** the theme has no block or setting for this part of its header, so changing it means replacing the whole template.
