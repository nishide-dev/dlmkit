# 実験

検証のための学習と、手法の比較を置く場所である。ここにあるものはパッケージに入らず、公開 API の利用者として DLMKit を使う。

置くもの:

- 検証学習: 実装した手法が、論文に近い条件で期待どおりに学習することを確かめる、短い学習の設定とスクリプト。
- 比較: 実行の前に、比べる対象、指標、判定の規則を書いておき、その手順で行う比較。
- 記録は、既定で git の管理外の `outputs/` に書く。利用者向けの要約は `docs/validation.md` に書き、そこに書く数値は、すべて実行結果のファイルから取り、確かめていないことは「未確認」と書く。詳細な記録(事前の登録、実行の記録、環境の細目)は、メンテナーの記録に置き、リポジトリには入れない。

置かないもの:

- ライブラリの機能。複数の実験で使うものは `src/dlmkit/` に入れる。
- データセットや重みそのもの。Hub の ID とリビジョンで指す。`data/` と `outputs/` は git の管理外である。

## 置いてあるもの

| スクリプト | 内容 | 記録の既定の書き出し先 |
|---|---|---|
| `elf_bf16_unembedding.py` | ELF の射影と頭を bf16 で計算することが、unembedding の選ぶトークンに与える影響(小さな乱数のモデルと、手元にあれば公開の ELF-B の重み) | 標準出力(JSON) |
| `validation_training/` | MDLM の text8 の検証学習。設定は `config.json`、学習は `train_lightning.py`(Lightning のモジュール)と `train_trainer.py`(`Trainer`)、まとめと判定は `summarize.py`。データは Hub の `ardMLX/text8` をリビジョンで指し、SHA-256 が元の text8 と同じことを確かめてから、`dlmkit.data.text8_sequences` で切る。GPU 1 枚で手で動かす(コマンドは下の「text8 の検証学習のコマンド」) | `outputs/validation_training/`(実行ごとの `record.json` と、まとめの `validation-training.json`) |
| `bitsandbytes_check.py` | bitsandbytes の 8 bit と 4 bit の読み込みと、4 bit の上の LoRA の1ステップ(GPU 1枚で手で動かす) | 標準出力(JSON) |
| `model_comparison.py` | 公開の重み(mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B、LLaDA-8B-Instruct、Dream-v0-Instruct-7B)を、決めた設定で DLMKit の課題に通し、記録と表を書く(GPU 1枚で手で動かす。何もダウンロードしない。手元のファイルは `--file 名前=パス` で渡し、記録ではパスを名前に置き換える)。計画(`--plan`)ごとに1つの JSON と Markdown の表 | `outputs/comparison/`(`--output` で変える。計画ごとの `<計画>.json` と `<計画>.md`) |
| `sudoku_validation/`(`config.json`、`run.py`) | マスクの拡散のモデルを Sudoku-Extreme で学習し、公開値(Helbling et al., 2026 の表 1)と比べる。部分集合を引く、学習、評価、難しさの内訳、まとめの5つの命令(GPU 1枚) | `outputs/sudoku_validation/`(チェックポイント)、`outputs/sudoku_validation/records/`(記録) |
| `llada_qlora/`(`config.json`、`run.py`) | LLaDA-8B-Instruct を、d1 の慣習の 4 × 4 の数独の学習の組で QLoRA(4 bit の NF4 の上の LoRA)で微調整し、記録した零ショットの値と同じ設定で評価する。速さの測定、学習、検証の問題でのチェックポイントの選択、試験の問題での評価(GPU 1枚)と、学習と試験の解の盤の重なり、まとめ(GPU を使わない)の6つの命令。何もダウンロードしない | `outputs/llada_qlora/`(アダプター)、`outputs/llada_qlora/records/`(記録)。まとめは、零ショットの記録を `outputs/comparison/d1-llada-128.json`(`config.json` の `baseline`)から読む |

## text8 の検証学習のコマンド

リポジトリのルートで、GPU 1 枚(`CUDA_VISIBLE_DEVICES` で 1 枚に限る)で動かす。本番は `config.json` の `bf16-mixed` で、ほかの精度はコマンドのとおりである。

```bash
E=experiments/validation_training
# 本番(8,000 ステップ。学習の後に、検証の種 0〜4 の評価と生成をする)
uv run python $E/train_lightning.py --name lightning
uv run python $E/train_trainer.py --name trainer
# 再開(決定的なアルゴリズム)
uv run python $E/train_lightning.py --name resume_uninterrupted --max-steps 400 --val-every-n-steps 200 --deterministic --final-evaluation seed0
uv run python $E/train_lightning.py --name resume_first --max-steps 200 --val-every-n-steps 200 --deterministic --final-evaluation none
uv run python $E/train_lightning.py --name resume_resumed --max-steps 400 --val-every-n-steps 200 --deterministic --final-evaluation seed0 \
    --ckpt-path outputs/validation_training/resume_first/final.ckpt
# bf16 と float32(1,000 ステップ)
uv run python $E/train_lightning.py --name bf16_true --max-steps 1000 --val-every-n-steps 500 --precision bf16-true --final-evaluation seed0
uv run python $E/train_lightning.py --name float32 --max-steps 1000 --val-every-n-steps 500 --precision 32-true --final-evaluation seed0
# まとめと判定(CPU)
CUDA_VISIBLE_DEVICES="" uv run python $E/summarize.py
```
