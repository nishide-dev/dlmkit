# Benchmarks

This page sets out the conventions behind DLMKit's Sudoku, Countdown and code-infilling tasks, and the two perplexity protocols of small discrete-diffusion papers (["Zero-shot perplexity"](#zero-shot-perplexity) of models trained on OpenWebText, and ["LM1B"](#lm1b)), and how they relate to those in the literature, so that numbers are compared only with numbers of the same convention.

## Sudoku

Sudoku in the literature on diffusion language models has at least four conventions, which differ in board size, input form and metric. Numbers under different conventions cannot be compared. DLMKit's `sudoku_infilling` and `sudoku_4x4_prompted` each correspond to one convention in the table below. Neither is "the Sudoku benchmark of the literature" itself, and this table decides which convention's numbers each can be compared with.

| Convention | Board | Data and test size | Input form | Metric | Generation settings | Papers that report numbers | DLMKit |
|---|---|---|---|---|---|---|---|
| Ye et al. (2024), arXiv:2410.14157, section 4.2 (small models trained from scratch) | 9 × 9 | Trained on the first 100,000 puzzles of Kaggle's "1 million Sudoku games" (Park, 2016; columns `quizzes`, `solutions`), tested on the next 1,000. The licence is not verified | The 81-digit puzzle (`0` is empty) as the prompt, followed by the generation of the solution's 81 digits | The fraction of puzzles solved (whether this is an exact match with the solution or validity as a solution is not stated) | The paper's settings (not verified) | Ye et al. (2024) | The data form and the metric can be handled by `sudoku_infilling`. The request form (the prompt followed by the solution) is not implemented |
| The line of structured reasoning with small models: Sudoku-Extreme (Wang et al. (2025), "Hierarchical Reasoning Model", arXiv:2506.21734) and Sudoku-Shah (the data of Shah et al. (2024), used by Kim et al. (2025), arXiv:2502.06768) | 9 × 9 | Sudoku-Extreme: the Hub's `sapientinc/sudoku-extreme` (`train.csv` about 3.8 million puzzles, `test.csv` about 420,000, columns `source`, `question` (empty is `.`), `answer`, `rating`). The dataset card states no licence, and the licence is not verified (HRM's repository `sapientinc/HRM` is Apache-2.0, but that does not extend to the dataset). HRM and later papers train on 1,000 puzzles chosen from the training split and evaluate on a fixed part of the test split (the choice differs by paper) | The board itself is an 81-token canvas (vocabulary 10); the given digits are fixed and the empty cells are generated | The fraction of boards solved completely. NFE (and FLOPs) are reported as efficiency | Per paper | Wang et al. (2025), Kim et al. (2025), Helbling et al. (2026), "Flow Reasoning Models", arXiv:2606.29150 (reports MDLM 3.9 %, adaptive-order MDLM 19.1 % and others on Sudoku-Extreme; Table 1 and Appendix A.3 were read; the result of the comparison is in [validation.md](../../validation.md#sudoku-extreme-against-published-numbers)) | `sudoku_infilling` matches the input form and the metric. The user names the repository, commit and split of the data (for Sudoku-Extreme, `from_hub(..., puzzle_column="question", solution_column="answer", blank=".")`). DLMKit neither pins nor distributes the data |
| The planning task of Dream 7B (Ye et al. (2025), arXiv:2508.15487) (LLM-scale Base models, few-shot) | 4 × 4 | `eval/data/sudoku_4x4_10.jsonl` of Dream's repository (`DreamLM/Dream`, Apache-2.0) (boards with 10 given digits, 108 rows; the first 8 rows are the shots, and the remaining 100 puzzles are evaluated) | A raw string (no chat template) that puts the board of 4 rows of digits (`0` is empty) in the form `Input:` / `Output:` after a task description and 8 examples | The fraction that is correct as a solution (it keeps the given digits, and each row, column and 2 × 2 box holds each of 1–4 once) | 24 tokens, 24 steps, `entropy`, temperature 0, batch 1 (`eval/eval_dream_gen_planning.sh`) | The Dream 7B table (Dream-v0-Base-7B 81.0, LLaDA-8B-Base 46.0 and others; the paper's table was not read in DLMKit's work, and the values are not verified) | Not implemented. Needed: a few-shot task with raw prompts (the same form as `PromptedTask`, without the template), the answer parsing (take up to the first blank line, remove whitespace, cut to the board's length), and Base weights for checking (not at hand) |
| d1 (Zhao et al. (2025), arXiv:2504.12216; LLM-scale Instruct models, zero-shot) | 4 × 4 | 256 puzzles chosen from `dataset/4x4_test_sudoku.csv` (500 puzzles) of d1's repository (`dllm-reasoning/d1`, Apache-2.0) with the NumPy seed 42 of the evaluation script. The training (reinforcement learning) set is `dataset/4x4_sudoku_unique_puzzles.csv` of the same repository (1 million puzzles) | The 16-digit puzzle (`0` is empty) is put, with the instruction, in one turn of the chat template, and `gen_length` positions are generated after a `<reasoning>` prefix | The number of empty cells equal to the reference digit, summed over all puzzles and divided by the total number of empty cells (a percentage) | Lengths 128 / 256 / 512, half as many steps as the length (2 tokens per step), semi-autoregressive with blocks of 32, temperature 0 | Table 1 of d1 (LLaDA-8B-Instruct 11.7 / 6.7 / 5.5), and later papers that took over d1's procedure | `sudoku_4x4_prompted` |

`sudoku_infilling` (9 × 9 infilling). The board itself is the canvas; the given digits are fixed, and the empty cells are generated. This is the form and the metric of the line in the second row of the table above, and the natural data to combine with it are Sudoku-Extreme or Sudoku-Shah. It shares the data form (81 digits, `0` is empty, the column names `quizzes` and `solutions`) and the metric with Ye et al.'s convention, but the request form differs. The metrics are:

- `solved`: whether the board satisfies the rules of Sudoku and keeps the given digits (the fraction solved);
- `exact_match`: whether it is the same as the reference solution (the same as `solved` for puzzles with a unique solution);
- `cell_accuracy`: the fraction of the empty cells that equal the reference solution's digit.

The digit tokens are read through `digit_token_ids` (by default, a vocabulary in which the digits 1–9 are the ids 1–9). If there is a token that is not a digit, the board is considered unsolved.

Examples are built from a Hub dataset (`SudokuInfilling.from_hub(repo_id, revision=..., split=..., rows=..., dataset_options=...)`, extra `datasets`; `rows` is the rows to use and their order, and `dataset_options` is passed to `datasets.load_dataset`; for the Sudoku-Extreme CSV, the column types must be made strings with `features`, otherwise the 81-digit solutions are read as integers and overflow), from a table (`from_dataset`), from a sequence of strings, or by generation (`generate_sudoku(count, blanks=..., generator=...)`). The character for an empty cell in a table is set with `blank` (default `"0"`; `"."` for Sudoku-Extreme).

The data origin in the record holds, when read from the Hub, the repository, revision, split, columns, the empty-cell character and the number of rows read; when read from a table, the columns and the empty-cell character; and when `rows` is passed, the number of rows chosen and the SHA-256 of their JSON (the number of examples used and their SHA-256 are always written). Digit token ids must be integers (`1.0` and `"1"` raise `TypeError`).

DLMKit does not pin a 9 × 9 Sudoku dataset. The Kaggle set has no official copy on the Hub, and its licence could not be confirmed. Sudoku-Extreme states no licence. There is a Hub set that copies the form of Ye et al.'s distribution (`fhyfhy/diffusion-vs-ar-hard-sudoku`; its licence is "other", and it says the licence differs per original set), but neither its content nor its origin was checked. The user names the repository, commit and split, and checks the licence.

The result of training a masked diffusion model on Sudoku-Extreme and comparing it with the published numbers is in [validation.md](../../validation.md#sudoku-extreme-against-published-numbers) (the functions for the training data are `sudoku_symmetry`, `balanced_subset` and `SudokuCollator` of [Data](../data-and-training.md#data)).

`generate_sudoku` blanks the given number of cells from valid boards made by relabelling the digits of a basic pattern and permuting the rows within bands, the bands, the columns within stacks and the stacks. The solution is not necessarily unique, and it does not cover all Sudokus, so it is not a benchmark (it is for tests and small runs).

The tests check, with a stand-in model that knows the solution (it puts all probability on the solution consistent with the visible cells), through masked ancestral sampling and confidence unmasking, that every puzzle is solved, that the given digits are kept, and that the record can be made JSON. With a small random model too, they check that the flow runs and that the given digits stay fixed (the results are poor).

`sudoku_4x4_prompted` (the d1 convention). It was implemented by reading d1's evaluation code (`eval/sudoku.py`, `eval/parse_and_get_acc.py`, the prompt construction of `eval/gsm8k.py`, and `eval/eval.py`; pinned commit `faf85d6dcea40477c722c467023c73b08a46cb82`) and writing out its behaviour.

- Prompt: the user turn is d1's instruction (including the newlines before and after it; `SYSTEM_PROMPT` in `src/dlmkit/evaluation/tasks/sudoku_4x4.py`), `"\n\n"`, and the question `"Solve the following Sudoku puzzle: <16 digits>\n"`. The generation prompt is added with the chat template, and `"<reasoning>"` is put after it. d1 encodes this string with the tokenizer's default (adding special tokens). It was checked that the LLaDA and Dream tokenizers add no special tokens to this string, so DLMKit encodes it without adding them (which gives the same tokens).
- Answer parsing: the generated positions are turned into a string, keeping special tokens, and the following patterns are tried in order; the first one that gets a capture that is not blank is the answer (`.` also matches a newline): digits and whitespace enclosed in ```` ``` ```` after `<answer>`; from `<answer>` up to the first `</answer>`, `<|eot_id|>` or `<|endoftext|>`; from after `</answer>` up to one of those markers or the end; the 16 digits right before `</answer>`; 16 digits standing alone. Whitespace is removed from the answer. That the answer consists of digits is not checked.
- Scoring: if the answer is empty, the puzzle's number of correct cells is 0. Otherwise, an answer shorter than 16 characters is right-padded with `0`, a longer one is cut to 16 characters, and the characters equal to the reference solution at the positions of the empty cells are counted. The metric `cell_accuracy` is the total number of correct cells divided by the total number of empty cells (not the mean of the per-puzzle fractions). DLMKit also returns `solved`, the fraction of puzzles with every empty cell correct, and `answer_found`, the fraction for which a non-empty answer could be extracted (whether the extracted answer is 16 digits is not checked) (d1 does not report them).
- Training pairs: `training_pair(example)` returns the prompt string and the target completion (by default `"\n</reasoning>\n<answer>\n<solution>\n</answer>"`; the reasoning is empty). `training_pairs(exclude=test_task.puzzles)` excludes puzzles whose strings are the same as those of test puzzles (there are only 288 solution boards of 4 × 4, so overlap of solution boards cannot be avoided; what is excluded is the puzzle strings).
- Checking: rescoring with DLMKit's scoring the LLaDA-8B-Instruct generations d1 published (`eval/eval_baselines/`, 256 puzzles per length), the aggregate values for the three lengths matched the values of Table 1 when rounded to one decimal place (`docs/validation.md`). This is agreement of aggregate values; that the verdict on each answer is the same as d1's is not checked.

## Countdown

`countdown_prompted` is d1's Countdown (three numbers) convention. It was implemented after reading d1's `eval/countdown.py` and `eval/parse_and_get_acc.py` (the same commit as above). Earlier papers that used Countdown to evaluate diffusion language models are Ye et al. (2024) and Dream 7B (four numbers, 8 shots, raw prompts, sequences of equations in the form `a-b=c,...`; not implemented). d1's form is used because its problems and its answer checking are public, and there are zero-shot values for LLaDA-8B-Instruct (Table 1: 20.7 / 19.5 / 16.0 at lengths 128 / 256 / 512).

- Data: `dataset/countdown_cd3_test.jsonl` of d1's repository (256 rows, `{"input": "30,100,93", "output": "23"}`). d1's evaluation uses all 256 rows (it only reorders them). DLMKit does not pin the data (`from_rows`, `from_hub`).
- Prompt: d1's instruction (`SYSTEM_PROMPT` in `src/dlmkit/evaluation/tasks/countdown.py`, including the original's missing space before "Respond"), `"\n\n"`, and the question `"Numbers: [a, b, c]\nTarget: t"`. The rest is as for Sudoku.
- Expression parsing (`extract_countdown_expression`). d1's parsing is reproduced in its order. (1) If `\boxed ` (with a space) occurs anywhere in the string, from after its last occurrence up to the next `$` (this form takes priority over a `\boxed{...}` before or after it, as in d1). Otherwise, from the last `\boxed` (if there is none, the last `\fbox`) up to the matching closing brace: the contents for `\boxed{...}`, and the form as it is for `\fbox{...}`. If there is neither, the whole string. If the last group is not closed, the contents of the first `<answer>...</answer>` (with whitespace removed), or if there is none, the whole string. (2) `\div` becomes `/`, and `\times` and `\cdot` become `*`. (3) If there is a form `expression = number` (the first match of d1's regular expression `([0-9+\-*/() ]+)=[0-9. ]+`), its expression part is taken. DLMKit searches for the same match in linear time (the backtracking of the regular expression takes quadratic time on long runs of digits without `=`).
- Correctness (`check_countdown_answer`). d1's verdict is reproduced as it is, within a safe range. `uses_numbers`: the multiset of the integers formed by the consecutive runs of digits in the expression equals the multiset of the given numbers (as in d1, a decimal `1.2` counts as the integers 1 and 2). `correct`: in addition, the expression consists only of digits, `+ - * / ( ) .` and whitespace, can be evaluated as a Python arithmetic expression (integer and decimal constants, `+ - * / // **`, signs, parentheses), and differs from the target by less than `1e-5`. d1 evaluates with a restricted `eval`, and its allowed characters admit `**` and `//`, so DLMKit accepts them too (`2**3` and `8//3` can be correct). DLMKit does not use `eval`; it evaluates the syntax tree with these operations only. Division by 0, overflow and expressions that cannot be evaluated are incorrect, as in d1.

    The differences from d1 for safety (none raises an exception; each is treated as incorrect): expressions of more than 1,000 characters (not counted as using the numbers either), expressions with a run of digits longer than Python's limit on the length of integer strings (likewise), expressions whose syntax tree has more than 200 nodes or a depth of more than 50, expressions with an exponent whose absolute value exceeds 1024 or an integer power that exceeds 10,000 bits, and expressions whose value is complex (d1 compares the absolute value of the difference).

    In the 768 Countdown generations d1 published, no answer's verdict changed because of these differences (DLMKit's scoring before and after adding the safety limits was compared answer by answer).

- Checking: as with Sudoku, rescoring d1's published generations, the aggregate values for the three lengths matched Table 1 after rounding (agreement of aggregate values).

## Code infilling

`humaneval_infilling` is HumanEval single-line infilling. Section 4.1 of Fried et al. (2022), "InCoder", arXiv:2204.05999 defines the construction (each non-empty line of each function's canonical implementation is hidden in turn, and the line is filled given the code before and after it) and the metrics (functional pass rate and exact match), and Bavarian et al. (2022), arXiv:2207.14255 published a set of 1,033 examples (`HumanEval-SingleLineInfilling`). For diffusion language models, Gong et al. (2024) (DiffuLLaMA), arXiv:2410.17891, report pass rates.

- Data: `data/HumanEval-SingleLineInfilling.jsonl` of the Hub's `loubnabnl/humaneval_infilling` (MIT) at commit `ad46002f24b153968a3d0949e6fa9576780530ba` (`HUMANEVAL_INFILLING`, the default of `HumanEvalInfilling.from_hub()`). Its rows were checked to all equal the rows of `data/HumanEval-SingleLineInfilling.jsonl.gz` of GitHub's `openai/human-eval-infilling` (MIT) at commit `88062ff9859c875d04db115b698ed4b0f0395170` (1,033 rows). The Hub repository has a loading script, which current `datasets` does not run, so the file is read as JSON lines.
- Canvas: `leading_ids + encode(prefix) + [free] * n + encode(suffix)`. `n` is the number of tokens of the encoded reference line (this gives the correct length, because a diffusion model fills a canvas whose length is decided in advance; DiffuLLaMA does not say how it decides the length for diffusion models, and says it cuts autoregressive models at the correct length). The three parts are encoded separately, without adding special tokens. The tokenisation at the boundaries may differ from that of encoding the whole. The number of examples whose reference line does not come back from `decode(encode(line))` is recorded in `reference_roundtrip_failures` of the configuration.
- Metric: `exact_match` (the generated line equals the reference line, ignoring the trailing whitespace of each line and trailing blank lines; indentation is compared). InCoder's exact match does not state its normalisation. The pass rate requires running the generated code with tests, and DLMKit does not run generated code, so it is not computed (keeping the generations with `keep_tokens=True` lets a benchmark tool run them).
- Not covered: multi-line and arbitrary-span infilling (files of the same form can be read with `from_hub(data_file=...)`, but the metric names and the default set are the single-line ones). Variable-length infilling (DreamOn and others).

## Zero-shot perplexity

Status: the convention is documented here; DLMKit has no data functions for it, and no comparison under it has been run. The comparison rule below was fixed before any run.

Models trained on OpenWebText (GPT-2 tokenizer, length 1,024) are scored, without further training, on seven other corpora. MDLM (Sahoo et al., arXiv:2406.07524v2) introduced this seven-set suite: "the validation splits of Penn Tree Bank (PTB), Wikitext, LM1B, Lambada, AG News, and Scientific Papers (Pubmed and Arxiv subsets)" (section 5.1, p. 7). Its Suppl. D.5 (p. 32) adds: "We detokenize the datasets following Lou et al. For the AG News and Scientific Papers (Pubmed and Arxiv), we apply both the Wikitext and One Billion Words detokenizers. Since the zeroshot datasets have different conventions for sequence segmentation, we wrap sequences to 1024 and do not add eos tokens in between sequences." BD3-LMs (Arriola et al., arXiv:2503.09573v3, Suppl. C.4, p. 25) and Duo (Sahoo et al., arXiv:2506.10892v3, Suppl. C.6, p. 26) state the same rule.

The papers leave the details to code. What follows was read in the publishers' repositories at these commits (Apache-2.0 each; the detokenization rules come from SEDD's repository, MIT):

- MDLM `kuleshov-group/mdlm` at `22cd7e54c2f27c21971297ca6186c26896de8bb8`, whose `dataloader.py` has not changed since commit `e4e65e1d34` of 2024-06-27;
- BD3-LMs `kuleshov-group/bd3lms` at `1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7`, script `scripts/zs_ppl/ppl_zs_owt_mdlm.sh`;
- Duo `s-sahoo/duo` at `07d60ad7a9c0839de5c379a50c0240d9d86be208`, scripts `scripts/zero_shot_*.sh`;
- SEDD `louaaron/Score-Entropy-Discrete-Diffusion` at `0605786da5ccb5747545e26d66fdf477187598b6`, `data.py`.

This seven-set suite is not the five-set suite of SEDD (Lou et al., arXiv:2310.16834v3, Table 1: LAMBADA, WikiText2, PTB, WikiText103 and One Billion Words, all on their test splits except WikiText2, which is scored on its train split, Suppl. C.6, p. 16). The SEDD WikiText-103 comparison in [Validation](../../validation.md#sedd-small-absorbing-against-its-zero-shot-wikitext-103-value-descriptive-no-verdict) belongs to the five-set suite.

### Datasets

The publishers load three of the corpora with Hub loading scripts, which current `datasets` refuses to run (the default branches of `billion-word-benchmark/lm1b`, `ptb-text-only/ptb_text_only` and `armanc/scientific_papers` fail with `datasets` 5.2.0, the release in `uv.lock`). For these, the pinned source is the Hub's own parquet conversion of the same repository (branch `refs/convert/parquet`), at the commit given. Each source below was read with `datasets` 5.2.0 at its commit. The row counts are those of the parquet files (or JSON lines) at the commit.

| Column | Publisher's source and split (code) | Pinned source in DLMKit | Rows | Text field | Detokenizer (publishers' code) |
|---|---|---|---|---|---|
| PTB | `ptb_text_only` (loading script), validation | `ptb-text-only/ptb_text_only`, parquet conversion commit `6407078f2e6eef147f4a2f2a81ef599f24fc5dfb`, `penn_treebank/validation` | 3,370 | `sentence` | SEDD's PTB rules. Read only when enabled explicitly ([Licensing](../../licensing.md#datasets)) |
| Wikitext | `wikitext`, both `wikitext-2-raw-v1` and `wikitext-103-raw-v1` (the BD3-LMs and Duo scripts run both), validation | `Salesforce/wikitext` at `b08601e04326c79dfdd32d625aee71d232d685c3`, `wikitext-103-raw-v1`, validation | 3,760 | `text` | SEDD's WikiText rules |
| LM1B | `lm1b` (loading script) through the configuration `lm1b-gpt2`, **test** | `billion-word-benchmark/lm1b`, parquet conversion commit `8d52bfd3cc2819fc1166dbb8144c328e2690de3e`, `plain_text/test` | 306,688 | `text` | SEDD's LM1B rules |
| Lambada | OpenAI's `lambada_test.jsonl` (`https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl`), the whole file | `EleutherAI/lambada_openai` at `900124bf3b8235c6daf21033af9948b3f07346c4`, configuration `default`, test (its `data/lambada_test.jsonl` has the SHA-256 `4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226` of OpenAI's file) | 5,153 | `text` | SEDD's LAMBADA rule (curly double quotes made straight, the text stripped and preceded by a newline) |
| AG News | `ag_news`, **test** | `fancyzhx/ag_news` at `eb185aade064a813bc0b7f42de02595523103ca4`, test | 7,600 | `text` | **None in the code.** The papers say that the WikiText and LM1B rules are applied |
| Pubmed | `scientific_papers`, configuration `pubmed` (loading script), validation | `armanc/scientific_papers`, parquet conversion commit `7f5bfeb7a71b609db0e95221fde3a149a227dd11`, read with `data_dir="pubmed"`, validation | 6,633 | `article` | The WikiText rules, then the LM1B rules |
| Arxiv | as above, configuration `arxiv` | the same commit, read with `data_files={"validation": "arxiv/partial-validation/*.parquet"}` (the conversion names the split `partial-validation`; it has the 6,436 rows of the dataset card's validation split) | 6,436 | `article` | The WikiText rules, then the LM1B rules |

Notes:

- "The validation splits" of the papers holds for four of the seven columns: in the code, LM1B and AG News use their test splits, and LAMBADA has only a test set.
- The validation files of `wikitext-2-raw-v1` and `wikitext-103-raw-v1` at the pinned commit are the same file (SHA-256 `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c`), so the Wikitext column has one content whichever the papers meant.
- The LM1B column here is scored with the GPT-2 tokenizer and rows of 1,024; it is not the LM1B benchmark of the [next section](#lm1b).
- Whether the parquet conversions hold exactly the rows the loading scripts produced for the publishers is not verified; the row counts agree with the dataset cards.

### Tokens, rows and EOS

In the publishers' loaders (MDLM, BD3-LMs and Duo alike), each text is passed through the detokenizer of the table above where its column has one (AG News has none), then encoded with GPT-2's tokenizer without special tokens. The planned comparison follows the loader of the BD3-LMs script, whose rows are the registered target: the detokenizers as in the table above, and none for AG News, although the papers say the WikiText and LM1B rules are applied to it. The papers say that sequences are wrapped to 1,024 with no EOS between them. The code differs from the papers, and the code variants differ from each other:

| Variant | Between documents | Each row of 1,024 | Position 0 | The remainder | Written with DLMKit |
|---|---|---|---|---|---|
| The papers (MDLM D.5, BD3-LMs C.4, Duo C.6) | Nothing | "Wrapped to 1024"; framing not stated | Not stated | Not stated | — |
| MDLM's public code (`get_dataset` with `wrap=True`) | EOS (50256) after every document, which the papers say is not done | 1,022 tokens framed by 50256 on both sides | Scored | Dropped per batch of a batched `datasets.map` (1,000 documents by default) in each process; the number of processes is `len(os.sched_getaffinity(0))`, the default of `get_dataset`, which the validation loader does not override | `pack_documents(docs, 1024, separator_id=50256, bos_id=50256, eos_id=50256)` |
| The BD3-LMs script (`+data.insert_valid_eos=False`, checkpoint `kuleshov-group/mdlm-owt`) | Nothing | The same framing | Kept clean and not scored (`algo.ignore_bos`, default `True` for MDLM, not overridden by the script) | As MDLM's | `pack_documents(docs, 1024, bos_id=50256, eos_id=50256)`, with `target_mask` False at position 0 (a context position is not masked and not scored) |
| Duo's scripts (`data.insert_valid_eos=False`) | Nothing | The same framing | Scored | Dropped per batch of a batched `datasets.map` in each process; the loader passes `loader.num_workers` as the number of processes (its configured default is the processor count, and the scripts do not set it) | `pack_documents(docs, 1024, bos_id=50256, eos_id=50256)` |

Without EOS, consecutive documents are joined with nothing in between, so the whitespace between two documents is only what their texts carry. In each variant the remainders are dropped per batch of the grouping, so the rows depend on the number of processes that built them; for MDLM's and BD3-LMs's loaders that is the processor count of the machine, and for Duo's the configured number of workers. The configuration and the machine behind the published results are not known. DLMKit will cut one stream per dataset (dropping only the final remainder) and report the number of dropped tokens.

### The estimate

In MDLM's and Duo's code each row gets one diffusion time, the times of an evaluation batch are stratified over the unit interval (the low-discrepancy sampler of MDLM, Suppl. D.1 and D.3, p. 31), the times lie in `[1e-3, 1]` (`training.sampling_eps`), and the per-token negative log-likelihood is averaged over all scored tokens of the split and exponentiated. BD3-LMs describes the same single estimate with low-discrepancy times (Suppl. C.4, p. 24); its code's time range for this evaluation was not checked. The tables mark the diffusion values as upper bounds; with times in `[1e-3, 1]` the estimate leaves out the times below `1e-3`, as explained for the OpenWebText comparison in [Validation](../../validation.md#mdlm-against-the-bd3-lms-papers-table-4-the-whole-openwebtext-validation-split).

DLMKit's planned comparison uses the published MDLM OpenWebText checkpoint as converted by `convert_checkpoint("mdlm-owt", ...)` and reports the same quantity as that OpenWebText comparison: `MaskedLikelihoodBound` with `t_min = 1e-3`, turned into the paper-scale truncated estimate `exp(truncated_nelbo / 0.999)`, which is not an upper bound. How the value and its standard error are computed, and how the numbers of time samples and replicates are fixed, is part of [the comparison rule](#the-comparison-rule).

### Published numbers

All values are perplexities; the diffusion values are labelled upper bounds by the papers.

| Source | Row | PTB | Wikitext | LM1B | Lambada | AG News | Pubmed | Arxiv |
|---|---|---|---|---|---|---|---|---|
| MDLM, arXiv:2406.07524v2, Table 3 (p. 8), "models trained for 524B tokens on OWT" | AR (retrained) | 82.05 | 25.75 | 51.25 | 51.28 | 52.09 | 49.01 | 41.73 |
| | SEDD (retrained) | 100.09 | 34.28 | 68.20 | 49.86 | 62.09 | 44.53 | 38.48 |
| | MDLM | 95.26 | 32.83 | 67.01 | 47.52 | 61.15 | 41.89 | 37.37 |
| BD3-LMs, arXiv:2503.09573v3, Table 5 (p. 8), "models trained for 524B tokens on OWT" | AR | 81.07 | 25.32 | 51.14 | 52.13 | 52.11 | 48.59 | 41.22 |
| | SEDD | 96.33 | 35.98 | 68.14 | 48.93 | 67.82 | 45.39 | 40.03 |
| | MDLM | 90.96 | 33.22 | 64.94 | 48.29 | 62.78 | 43.13 | 37.89 |
| | BD3-LM L′ = 4 | 96.81 | 31.31 | 60.88 | 50.03 | 61.67 | 42.52 | 39.20 |

Duo (arXiv:2506.10892v3, Table 2, p. 9) copies the AR, SEDD and MDLM rows of MDLM's Table 3 (marked "Taken from Sahoo et al.") and adds retrained uniform-diffusion rows; its D3PM and Plaid rows are taken from SEDD's five-set suite, and its D3PM Wikitext value (50.86) equals the Plaid WikiText103 value of SEDD's Table 1 (SEDD's D3PM values are 77.28 for WikiText2 and 75.16 for WikiText103).

The two tables of the same publishers differ from each other, for rows under the same label "524B tokens". BD3-LMs Table 5 relative to MDLM Table 3:

| Row | PTB | Wikitext | LM1B | Lambada | AG News | Pubmed | Arxiv |
|---|---|---|---|---|---|---|---|
| AR | −1.2% | −1.7% | −0.2% | +1.7% | 0.0% | −0.9% | −1.2% |
| SEDD | −3.8% | +5.0% | −0.1% | −1.9% | +9.2% | +1.9% | +4.0% |
| MDLM | −4.5% | +1.2% | −3.1% | +1.6% | +2.7% | +3.0% | +1.4% |

Whether the two MDLM rows come from the same weights is not verified; the differences in rows (EOS between documents, position 0), in grouping and in Monte Carlo draws are candidate causes, none of them established. The spread shows that agreement with one table does not establish agreement with the other, and does not identify the reason for their difference. The target below is a numerical reference: the BD3-LMs script names the checkpoint DLMKit converts, but that the script produced Table 5 is not verified. A later "consistent" therefore does not mean that the published rows were reproduced exactly, since the publishers' grouping and the equivalence of the source rows are unresolved.

### The comparison rule

Fixed before any run:

- Target: the MDLM row of BD3-LMs Table 5, as a numerical reference. The BD3-LMs script evaluates the Hub checkpoint `kuleshov-group/mdlm-owt`, the checkpoint DLMKit converts; that the published row was produced by that script is not verified. The rows are built by the BD3-LMs script's variant above (no EOS between documents, framing EOS, position 0 as context), with that script's detokenizers (none for AG News), one stream per dataset.
- Budget: per dataset, a number of stratified time samples per row `K` and a number of replicate runs `R ≥ 2`. A pilot run fixes them before the registered run. The pilot is used only for this sizing and is reported as a pilot; its values are not part of any registered estimate. The registered run uses seeds fixed in advance and different from the pilot's. The budget is not increased after the registered results are seen.
- Estimate: for dataset rows `i` with `n_i` scored tokens and replicate runs `r = 1 … R`, let `Y_{i,r}` be row `i`'s truncated estimate in run `r`, in nats per token (`t_min = 1e-3`). Then `V = Σ_i n_i Ȳ_i / Σ_i n_i`, with `Ȳ_i` the mean of `Y_{i,r}` over the replicates, and the reported value is `P = exp(V / 0.999)`.
- Monte Carlo standard error: `SE_V² = Σ_i n_i² s_i² / (R (Σ_i n_i)²)`, with `s_i²` the sample variance of `Y_{i,r}` over the `R` replicates. It is conditional on the fixed rows, and it treats the rows' and replicates' random draws as independent. The relative standard error of `P` is `SE_V / 0.999` (first order in `SE_V`).
- Gate: a dataset gets **no verdict** if the relative standard error of `P` exceeds 0.5%, if the standard error is not available (fewer than two replicates) or not finite, or if `P` is not finite. A dataset that does not meet the gate within the fixed budget gets no verdict; it is not rerun with a larger budget.
- Categories, with `d = P / target − 1`: **consistent** if `|d| ≤ 2%`; **inconclusive** if `2% < |d| ≤ 5%`; **not reproduced** if `|d| > 5%`.
- Reporting: all seven datasets are always reported, each with its status (consistent, inconclusive, not reproduced, no verdict, or **not evaluated**, as for PTB when it is not enabled), `P`, `d`, the relative standard error, `K`, `R`, the number of rows, scored tokens and dropped tokens.
- No overall verdict and no pooled score. The only summary permitted has the form "Of n evaluated datasets, a are consistent, b inconclusive, c not reproduced and e without a verdict; m were not evaluated."
- MDLM's Table 3 row is shown beside it, with its distance and without a category; the rows of MDLM's public-code variant may be evaluated beside it descriptively.
- "Consistent" means numerical agreement under this protocol. It does not show that the same quantity, rows, code or weights produced the published number.

## LM1B

Status: the convention is documented here; DLMKit has no data functions for it and produces no LM1B number. A number will be produced only once a published LM1B checkpoint can be loaded (below).

The One Billion Word benchmark (Chelba et al., arXiv:1312.3005v3) as used by small discrete-diffusion papers: the bert-base-uncased tokenizer, length 128, perplexities on the test split (MDLM, arXiv:2406.07524v2, section 5.1, p. 6).

- Data: `billion-word-benchmark/lm1b`, parquet conversion commit `8d52bfd3cc2819fc1166dbb8144c328e2690de3e` (the default branch is a loading script that current `datasets` refuses), `plain_text`; test 306,688 sentences, train 30,301,028 (the dataset card's counts; the test parquet file has 306,688 rows). The test split is all 50 held-out partitions; the benchmark's paper used one partition as its test data and reserved the others (Chelba et al., p. 2). D3PM (Austin et al., arXiv:2107.03006v3, p. 25) gives the same 30,301,028 and 306,688 for the TFDS split.
- Detokenizer: SEDD's LM1B rules (MDLM, Suppl. D.4, p. 31, points to SEDD's `data.py`).
- Tokenizer: `google-bert/bert-base-uncased` (`[CLS]` = 101, `[SEP]` = 102, `[PAD]` = 0).
- Estimate: as for the zero-shot suite, one time per row with stratified times in each evaluation batch (MDLM, Suppl. D.1 and D.3, p. 31). MDLM's Table 8 (p. 9) reports its value as 27.04 ± .01 over 5 evaluation seeds.

### Two conventions

| Convention | Rows | Scored | Written with DLMKit |
|---|---|---|---|
| Padded, one sentence per row (MDLM, Suppl. D.4, p. 31: "We pad and truncate sequences to a length of 128") | In the MDLM code (`data=lm1b`, `wrap: False`): each sentence encoded with `[CLS]` and `[SEP]`, cut to 128 and right-padded with `[PAD]` | `[CLS]`, the sentence and `[SEP]`; `[PAD]` is not scored. In the MDLM code the padding positions are noised like the others and the network sees them (it gets no attention mask) | The rows: `tokenizer(texts, max_length=128, padding="max_length", truncation=True)`. DLMKit's `MaskedLikelihoodBound` neither attends to nor scores padding and has no mode for positions that are noised, attended and not scored, so its padded value is a different quantity from the publishers' |
| Packed ("wrapped", "sentence packing"; BD3-LMs, arXiv:2503.09573v3, Suppl. C.1, p. 24) | In the MDLM code's wrapping (`_group_texts`): `[SEP]` after every sentence, the stream cut into 126-token pieces framed by `[CLS]` and `[SEP]`, the remainder dropped per batch of a batched `datasets.map` in each process | Every position; in BD3-LMs's evaluation of its MDLM (`scripts/ppl/ppl_lm1b_mdlm.sh`), position 0 is kept clean and not scored (`algo.ignore_bos`, default `True`, not overridden) | `pack_documents(docs, 128, separator_id=102, bos_id=101, eos_id=102)` |

The sentence order of LM1B was randomised (Chelba et al., p. 2), so packed rows join unrelated sentences. Numbers of the two conventions are never compared with each other. Any LM1B number DLMKit produces later uses the packed convention and is labelled with it.

### Published numbers by convention

| Convention | Source | Rows (perplexity; ≤ marks the values the papers label bounds) |
|---|---|---|
| Padded | MDLM, arXiv:2406.07524v2, Table 1 (p. 7) | Transformer, retrained: 22.32 (33B tokens), 20.86 (327B tokens); SEDD ≤32.79 (33B tokens, from SEDD); MDLM ≤27.04 (33B tokens), ≤23.00 (327B tokens) |
| Padded | Duo, arXiv:2506.10892v3, Table 1 (p. 8), column marked "the dataset didn't incorporate sentence packing" | Transformer (retrained) 22.3; SEDD Absorb (retrained) 32.7; MDLM 27.0; SEDD Uniform 40.3; UDLM (retrained) 31.3; Duo 29.9 |
| Packed | BD3-LMs, arXiv:2503.09573v3, Table 3 (p. 7), "trained for 65B tokens on LM1B" | Transformer 22.83; D3PM (absorb) ≤82.34; SEDD ≤32.68; MDLM ≤31.78; BD3-LMs L′ = 16 / 8 / 4: ≤30.60 / ≤29.83 / ≤28.23 |
| Packed | Duo, arXiv:2506.10892v3, Table 1 (p. 8), packed column | Transformer 22.8 and MDLM 31.8 (both marked "Reported in Arriola et al."); UDLM (retrained) 36.7; Duo 33.7 |
| Unclear | SEDD, arXiv:2310.16834v3, Table 3 (p. 6) | Transformer 31.98; SEDD Absorb ≤32.79; SEDD Uniform ≤40.25; D3PM Absorb ≤77.50. The paper says that it follows He et al. (2022) for tokenization and training (section 5.2.2), and ("When training, we employ sentence packing to create uniform length blocks") that its only exception is text8 (section 5.1, p. 5). A statement about training does not establish how the test rows were built, so the evaluation convention stays unclear |
| Unclear | UDLM, arXiv:2412.10193v3, Table 1 (p. 7) | UDLM ≤31.28. Its Table 8 (p. 26) says "Padding? Yes" for LM1B, while its appendix D.1 (p. 27) reports, "after chunking the data", 7M training and 72k validation sequences, counts that look like packed rows (not verified) |
| Not comparable | D3PM, arXiv:2107.03006v3, Table 2 (p. 7) | D3PM absorbing 76.9 ± 2.3, uniform 137.9 ± 2.1: a sentencepiece vocabulary of 8,192, packed sequences, and perplexity per English word (p. 25). MDLM's Table 1 lists the absorbing value as ≤76.90 beside bert-base-uncased values |

MDLM's packed value 31.78 is BD3-LMs's retraining ("we retrain our autoregressive baseline, SEDD, and MDLM on LM1B with wrapping", Suppl. C.1); MDLM's own paper reports only the padded convention. The token budgets are counted differently: MDLM counts the expected masked tokens, half of 1M steps × 512 × 128 ("≈ 33B", Suppl. D.2), while BD3-LMs's "65B tokens" for 850K + 150K steps counts all of them (Suppl. C.3).

### Why no LM1B number is produced now

- No LM1B checkpoint of MDLM, SEDD or the autoregressive baseline was found among the publishers' models on the Hub (the `kuleshov-group` organisation); third-party retrainings exist, whose provenance is not the publishers'.
- Training to the papers' length is far beyond DLMKit's validation budget (one GPU for about an hour): MDLM says its LM1B models "take 2 days to train on [8 A100s]" (p. 46). A shorter run could be compared with the papers' numbers only as a trend.
- The padded convention cannot be estimated as the publishers estimate it (above).
