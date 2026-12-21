# Licensing

## DLMKit

DLMKit is licensed under the Apache License 2.0. The full text is in `LICENSE` at the root of the repository; the distribution `dlmkit` declares `license = "Apache-2.0"` and ships `LICENSE` and [THIRD_PARTY_NOTICES.md](https://github.com/nishide-dev/dlmkit/blob/main/THIRD_PARTY_NOTICES.md) in its wheel and sdist.

The distribution also contains a small amount of third-party material, listed with its source, licence and notice in [THIRD_PARTY_NOTICES.md](https://github.com/nishide-dev/dlmkit/blob/main/THIRD_PARTY_NOTICES.md) (see below). DLMKit's licence grants nothing for the weights and datasets below, which keep their own terms.

## Third-party material in the repository

- **Third-party material is listed.** Everything in the distribution that comes from a third party is listed in [THIRD_PARTY_NOTICES.md](https://github.com/nishide-dev/dlmkit/blob/main/THIRD_PARTY_NOTICES.md) with its source, licence and notice; at present that is the d1 strings below and nothing else (see "Reference implementations" for the policy). Where a published network matches a transformers architecture, the port uses transformers' own model classes (`Qwen2Model` for Dream and DiffuCoder, `Ministral3Model` and `Ministral3ForCausalLM` for Nemotron-Labs-Diffusion, `DiffusionGemmaEncoderTextModel` and `DiffusionGemmaDecoderModel` for DiffusionGemma).
- **Prompt strings of the d1 convention.** The prompted tasks `sudoku_4x4_prompted` and `countdown_prompted` contain the instruction strings, question formats and answer-extraction patterns of d1 (GitHub `dllm-reasoning/d1`, Apache-2.0), copied or taken from it because the convention is defined by those exact strings. They are part of the distribution; the source files mark them, and [THIRD_PARTY_NOTICES.md](https://github.com/nishide-dev/dlmkit/blob/main/THIRD_PARTY_NOTICES.md) gives their source, licence and notice.
- **Test reference files.** `tests/models/ports/references/` holds, for each published model, the input tokens and a summary of the publisher's network output on them (SHA-256 of the logits, argmax tokens, 32 fixed values, generated tokens), except for DiffusionGemma, for which it holds only the SHA-256 and sizes of the comparison's records, which are kept outside the repository, and the comparison's counts; `tests/golden/published/manifest.json` holds the same kind of summary of the [recorded reference outputs](validation/reference-outputs.md) on published weights. Neither contains weights or output tensors. The scorer in `tests/golden/evaluation/scorer/` is a tiny model with random weights, not GPT-2 Large.

## Optional dependencies

The extras ([Installation](index.md#installation)) install other packages under their own licences; DLMKit does not include them. One of them is copyleft: the extra `mauve` installs `mauve-text` (the reference implementation of MAUVE, GitHub `krishnap25/mauve`), which is licensed GPL-3.0. DLMKit calls it from `mauve_score` and `mauve_over_seeds` when the extra is installed; DLMKit's own code, including those functions, contains no code of `mauve-text` and stays under Apache-2.0. Installing the extra adds `mauve-text` and its own dependencies; DLMKit itself never installs or imports it otherwise, and when it cannot be imported those two functions raise `ImportError`. Whoever installs `mauve-text`, through the extra or otherwise, receives it under its licence.

## Weights DLMKit can load

DLMKit does not distribute weights. `DiffusionLanguageModel.from_pretrained`, `convert_checkpoint` and `load_scorer` read files downloaded from the Hub into the user's environment, or local copies of them. Whoever downloads and uses weights is bound by their licence. The licences below are those the publishers state on their model cards or repositories; check the current terms before use.

| Weights | Licence as stated by the publisher | What it asks of a user |
|---|---|---|
| `GSAI-ML/LLaDA-8B-Base`, `GSAI-ML/LLaDA-8B-Instruct`, `GSAI-ML/LLaDA-1.5` | MIT (model cards) | Keep the copyright and licence notice when redistributing |
| `Dream-org/Dream-v0-Base-7B`, `Dream-org/Dream-v0-Instruct-7B` | Apache-2.0 (model cards) | The Apache-2.0 conditions when redistributing |
| `apple/DiffuCoder-7B-Base`, `-Instruct`, `-cpGRPO` | Apple Machine Learning Research Model License (`apple-amlr`) | **Non-commercial scientific research only** (experiments, analysis, testing); distributing the weights or derivatives (modified, retrained or fine-tuned weights) requires a copy of the licence and attribution |
| `nvidia/Nemotron-Labs-Diffusion-*` (3B, 8B, 14B; Base and Instruct) | The model cards name the NVIDIA Nemotron Open Model License; the publisher's GitHub repository (`NVlabs/Nemotron-Labs-Diffusion`, which holds no weights) names the NVIDIA Open Model License Agreement for its model weights | The publisher does not say which of the two applies to the weights. They differ: the first states that the works are commercially usable and asks redistributors to include the licence and keep notices; the second is revocable, ends if safety guardrails are circumvented without comparable alternatives, and requires following NVIDIA's Trustworthy AI terms. Check which terms apply to your use |
| `kuleshov-group/mdlm-owt`, `kuleshov-group/sedd-noeos-owt` | Apache-2.0 (model cards) | The Apache-2.0 conditions when redistributing |
| `kuleshov-group/udlm-lm1b`, `s-sahoo/duo`, `s-sahoo/duo-distilled` | Apache-2.0 (the `license` field of each model card at the pinned revision) | The Apache-2.0 conditions when redistributing |
| `louaaron/sedd-small` | None stated in the weights repository; the publisher's code repository (`louaaron/Score-Entropy-Discrete-Diffusion`) is MIT | Check the terms with the publisher |
| `embedded-language-flows/ELF-B-owt-torch` | None stated in the weights repository; the publisher's code repository (`lillian039/ELF`) is MIT | Check the terms with the publisher |
| `kuleshov-group/bd3lm-owt-block_size4`, `_size8`, `_size16`, `_size1024-pretrain` | Apache-2.0 (the `license` field of each model card at the pinned revision) | The Apache-2.0 conditions when redistributing |
| `google/diffusiongemma-26B-A4B-it` | Apache-2.0 (the `license` field of the model card at the pinned revision) | The Apache-2.0 conditions when redistributing |
| `openai-community/gpt2` (the tokenizer of the BD3-LM and Duo checkpoints, which ship none) | MIT (the `license` field of the model card) | Keep the licence notice when redistributing |
| `google-bert/bert-base-uncased` (the tokenizer of `kuleshov-group/udlm-lm1b`, which ships none) | Apache-2.0 (the `license` field of the model card) | The Apache-2.0 conditions when redistributing |
| `google-t5/t5-small` (ELF-B's encoder) | Apache-2.0 (model card) | The Apache-2.0 conditions when redistributing |
| `openai-community/gpt2-large` (the pinned scorer) | Modified MIT License (OpenAI) | Keep the licence notice when redistributing |

## Datasets

DLMKit does not contain or distribute datasets. Its functions and experiment scripts reference them by Hub id and revision (or by URL) and download them into the user's environment, by default into the git-ignored `data/`. Whoever downloads a dataset is bound by its terms.

| Dataset | Used by | Licence as stated |
|---|---|---|
| `Skylion007/openwebtext` | The MDLM and SEDD packing conventions (documentation) | CC0-1.0 |
| text8 (`http://mattmahoney.net/dc/text8.zip`) | `dlmkit.data` text8 helpers; the text8 validation run read the Hub copy `ardMLX/text8` after checking it is byte-for-byte the original file | No licence statement found on the distribution page or on the Hub copy's card; the text is derived from English Wikipedia |
| `Salesforce/wikitext` (`wikitext-103-raw-v1`) | The SEDD zero-shot comparison (`experiments/sedd_zero_shot/`); the Wikitext column of the [zero-shot suite](concepts/evaluation/benchmarks.md#zero-shot-perplexity) | CC-BY-SA-3.0 and GFDL (the dataset card's tags); the card's text names CC BY-SA 4.0 |
| `billion-word-benchmark/lm1b` (parquet conversion of the Hub repository; the original is the archive at `http://www.statmt.org/lm-benchmark/`) | The LM1B column of the zero-shot suite (`experiments/zero_shot/`) and the [LM1B convention](concepts/evaluation/benchmarks.md#lm1b) (documentation) | No licence stated: the dataset card's licensing section is empty, and the benchmark's page states none. The benchmark's GitHub repository (`ciprian-chelba/1-billion-word-language-modeling-benchmark`) is Apache-2.0, which covers its scripts; the text derives from the WMT 2011 News Crawl, whose terms were not verified |
| `ptb-text-only/ptb_text_only` (parquet conversion of the Hub repository) | The PTB column of the zero-shot suite (`experiments/zero_shot/`) | "other" on the dataset card, which names the "LDC User Agreement for Non-Members" and says "Dataset provided for research purposes only". The text is the Penn Treebank's Wall Street Journal material (LDC99T42) in the preprocessed form the card links from GitHub `wojzaremba/lstm`. Whether that redistribution is authorised was not verified |
| `EleutherAI/lambada_openai` (`data/lambada_test.jsonl`, the same file as OpenAI's `lambada_test.jsonl`) | The Lambada column of the zero-shot suite (`experiments/zero_shot/`) | MIT on the dataset card, whose text names OpenAI's "Modified MIT" licence of the GPT-2 repository. The licence of the original LAMBADA release (Paperno et al., 2016) was not verified |
| `fancyzhx/ag_news` | The AG News column of the zero-shot suite (`experiments/zero_shot/`) | "unknown" on the dataset card; the card describes the source corpus as provided "for research purposes" and "any other non-commercial activity" |
| `armanc/scientific_papers` (parquet conversion of the Hub repository; arXiv and PubMed) | The Pubmed and Arxiv columns of the zero-shot suite (`experiments/zero_shot/`) | "unknown" on the dataset card, whose licensing section is empty. The source repository of the data (`armancohan/long-summarization`) is Apache-2.0, which covers its code; the articles' own licences were not verified |
| `sapientinc/sudoku-extreme` | The Sudoku-Extreme validation | No licence stated on the dataset card; the card says the puzzles were collected from Sudoku community sources |
| `fhyfhy/diffusion-vs-ar-hard-sudoku` | Named in the Sudoku task's documentation | "other"; the card says the licence differs by source set |
| Kaggle "1 million Sudoku games" (Park, 2016) | Named as the source of Ye et al.'s Sudoku data | Not checked |
| `loubnabnl/humaneval_infilling` | `HumanEvalInfilling.from_hub()` | MIT (the card, and the original `openai/human-eval-infilling`) |
| d1's `dataset/` files (GitHub `dllm-reasoning/d1`) | The prompted 4 x 4 Sudoku and Countdown tasks, and the QLoRA validation | Apache-2.0 (the repository's licence) |

No function of the package reads the corpora of the zero-shot suite or LM1B; the experiment's loader (`experiments/zero_shot/data.py`) reads them at their pinned commits. Of these, WikiText's card states an open licence (CC BY-SA), and the card of the LAMBADA copy `EleutherAI/lambada_openai` is tagged MIT and names OpenAI's modified MIT licence; that card's statement does not by itself establish the rights in the original LAMBADA material, which were not verified. The others state no licence, "unknown", or restrictive terms. PTB is LDC material offered for research purposes only, so DLMKit does not read it by default: the experiment's loader refuses PTB unless it is enabled explicitly (`enable_ptb=True`), and whoever enables it is responsible for being entitled to use it.

## Reference implementations

- DLMKit is written from the papers' formulas and from descriptions of behaviour. Code of reference implementations and of model publishers whose licence is compatible with Apache-2.0 (Apache-2.0, MIT, BSD) may be adapted into DLMKit; adapted material is marked in the source with its origin (repository, commit, file), licence and copyright notice, and listed in [THIRD_PARTY_NOTICES.md](https://github.com/nishide-dev/dlmkit/blob/main/THIRD_PARTY_NOTICES.md). So far only material that defines an evaluation convention was taken this way: the d1 prompts above, and the WikiText, PTB, LM1B and LAMBADA detokenization rules of SEDD's MIT-licensed code in the experiment scripts `experiments/sedd_zero_shot/detokenize.py` and `experiments/zero_shot/detokenize.py` (not part of the package); the networks, objectives and samplers were written independently and checked against the publishers' outputs.
- Code that states no licence, or whose licence is not compatible with Apache-2.0 (non-commercial or research-only terms, copyleft), is read for understanding only and is not copied, not even in paraphrase.
- Where bitwise agreement with a publisher requires it, DLMKit reproduces numerical details (the order and precision of operations, tie-breaking rules) that it describes in its own docstrings, not the publisher's code.
- The library never runs publishers' code. Publishers' code was run only to record the reference outputs of the ports, in isolated, offline, disposable environments.
- The papers behind each component are cited in the docstrings and, for discrete and continuous diffusion, in [discrete-diffusion.md](discrete-diffusion.md) and [continuous-diffusion.md](continuous-diffusion.md). The maintainers keep the records of which reference implementations and publisher files were read, at which revisions, and the licence checks made for them.
