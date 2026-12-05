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
