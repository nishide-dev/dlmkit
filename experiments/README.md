# 実験

検証のための学習と、手法の比較を置く場所である。ここにあるものはパッケージに入らず、公開 API の利用者として DLMKit を使う。

置くもの:

- 検証学習: 実装した手法が、論文に近い条件で期待どおりに学習することを確かめる、短い学習の設定とスクリプト。
- 比較: 実行の前に、比べる対象、指標、判定の規則を書いておき、その手順で行う比較。
- 結果は `docs/results/` に書く。結果の文書に書く数値は、すべて実行結果のファイルから取り、確かめていないことは「未確認」と書く。

置かないもの:

- ライブラリの機能。複数の実験で使うものは `src/dlmkit/` に入れる。
- データセットや重みそのもの。Hub の ID とリビジョンで指す。`data/` と `outputs/` は git の管理外である。

## 置いてあるもの

| スクリプト | 内容 | 結果 |
|---|---|---|
| `elf_bf16_unembedding.py` | ELF の射影と頭を bf16 で計算することが、unembedding の選ぶトークンに与える影響(小さな乱数のモデルと、手元にあれば公開の ELF-B の重み) | `docs/results/elf-bf16-unembedding.json` |
| `validation_training/` | MDLM の text8 の検証学習。設定は `config.json`、学習は `train_lightning.py`(Lightning のモジュール)と `train_trainer.py`(`Trainer`)、まとめと判定は `summarize.py`。データは Hub の `ardMLX/text8` をリビジョンで指し、SHA-256 が元の text8 と同じことを確かめてから、`dlmkit.data.text8_sequences` で切る。GPU 1 枚で手で動かす(コマンドは結果の文書にある) | `docs/results/validation-training.md`、`docs/results/validation-training.json` |
| `bitsandbytes_check.py` | bitsandbytes の 8 bit と 4 bit の読み込みと、4 bit の上の LoRA の1ステップ(GPU 1枚で手で動かす) | `docs/results/bitsandbytes-check.json` |
| `model_comparison.py` | 公開の重み(mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B、LLaDA-8B-Instruct、Dream-v0-Instruct-7B)を、決めた設定で DLMKit の課題に通し、記録と表を書く(GPU 1枚で手で動かす。何もダウンロードしない。手元のファイルは `--file 名前=パス` で渡し、記録ではパスを名前に置き換える)。計画(`--plan`)ごとに1つの JSON と Markdown の表 | `docs/results/model-comparison.md`(と、同じ場所の JSON) |
| `sudoku_validation/`(`config.json`、`run.py`) | マスクの拡散のモデルを Sudoku-Extreme で学習し、公開値(Helbling et al., 2026 の表 1)と比べる。部分集合を引く、学習、評価、難しさの内訳、まとめの5つの命令(GPU 1枚) | `docs/results/sudoku-validation.md`、`docs/results/sudoku-validation/` |
| `llada_qlora/`(`config.json`、`run.py`) | LLaDA-8B-Instruct を、d1 の慣習の 4 × 4 の数独の学習の組で QLoRA(4 bit の NF4 の上の LoRA)で微調整し、記録した零ショットの値と同じ設定で評価する。速さの測定、学習、検証の問題でのチェックポイントの選択、試験の問題での評価(GPU 1枚)と、学習と試験の解の盤の重なり、まとめ(GPU を使わない)の6つの命令。何もダウンロードしない | `docs/results/llada-qlora.md`、`docs/results/llada-qlora/` |
