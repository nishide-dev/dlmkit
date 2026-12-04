# 公開モデルの比較

この文書は、実行の前に書いた手順と判定の基準から始まる。結果は、実行の後に下に足す。

## 事前に決めた基準(実行の前に記録)

**d1 の表との照合(LLaDA-8B-Instruct)。** Zhao et al. (2025)(d1、arXiv:2504.12216)の表 1 は、LLaDA-8B-Instruct の零ショットの値を、4 × 4 の数独で 11.7 / 6.7 / 5.5、Countdown で 20.7 / 19.5 / 16.0(生成の長さ 128 / 256 / 512)と報告する。DLMKit の `sudoku_4x4_prompted` と `countdown_prompted` を、d1 の設定(長さの半分のステップ、32 のブロック、温度 0、d1 の評価と同じ 256 問)で動かし、次の基準で判定する。

- 採点の確認(GPU を使わない): d1 のリポジトリが公開した LLaDA-8B-Instruct の生成(`eval/eval_baselines/`)を DLMKit の採点で採点し直した値が、表 1 の値と、小数第 1 位に丸めて一致すること。一致しなければ、採点の実装の誤りとして調べる。
- 再現: DLMKit の生成で測った値と表 1 の値の差が、各長さ、各課題で 3.0 ポイント以内なら「再現した」とする。3.0 ポイントは、問題を単位にした二項の標準誤差(256 問、正答の割合 0.1〜0.2 で約 1.9〜2.5 ポイント)の 1.2〜1.6 倍で、同じ設定でも数値の型と核の違いで生成が変わることを許す幅として、実行の前に決めた。外れたときは、合わせるために設定を変えず、違いの原因を調べて記録する。
- 違いうる点として、実行の前に分かっていること: d1 は左詰めの詰め物(EOS のトークン)に注意のマスクを付けずにモデルを呼ぶ(詰め物にも注意する)が、DLMKit は詰め物に注意しない。d1 は autocast の下で確信度の softmax を float32 で計算するが、DLMKit の `LLaDASampler` はロジットの型(bf16)で計算する。d1 は 8 個(長さ 512 では 4 個)ずつ、DLMKit は 32 個ずつ生成する。問題の選び方は同じ(d1 の評価のスクリプトの NumPy の種 42 による 500 問からの 256 問。d1 の公開した生成の問題の集合と一致することを確かめた)。

## 実行したもの

スクリプトは `experiments/model_comparison.py` である。計画(`--plan`)ごとに、実行の記録(各実行の `EvaluationResult` の全体、重みとデータのファイルの SHA-256、環境)を JSON に、主な数を Markdown の表に書く。重み、採点器、データは手元のファイルを読み、何もダウンロードしていない。記録の中の手元のパスは、ファイルの名前(`<llada-8b-instruct>` など)に置き換えた。下の数値は、すべてこの文書と同じディレクトリの JSON(`model-comparison-*.json`)から取った。

環境(どの実行も同じ): Python 3.11.17、DLMKit 0.1.0(この PR のブランチ)、torch 2.15.0+cu132、transformers 5.26.0、NVIDIA RTX 6000 Ada Generation 1 枚、CUDA 13.2。乱数は、どの実行も種 0 の生成器(評価の装置の上)である。

## 採点の確認: d1 の公開した生成を採点し直す

記録: `model-comparison-d1-rescore.json`。d1 のリポジトリ(コミット `faf85d6dcea40477c722c467023c73b08a46cb82`)の `eval/eval_baselines/` にある LLaDA-8B-Instruct の生成(課題と長さごとに 7 つのファイル、256 個の生成)を、DLMKit の `extract_sudoku_answer`、`score_sudoku_answer`、`extract_countdown_expression`、`check_countdown_answer` で採点し直した。

| 課題 | 長さ | 生成の数 | DLMKit の採点(%) | d1 の表 1(%) |
|---|---|---|---|---|
| 4 × 4 の数独 | 128 | 256 | 11.7188 | 11.7 |
| 4 × 4 の数独 | 256 | 256 | 6.6895 | 6.7 |
| 4 × 4 の数独 | 512 | 256 | 5.4688 | 5.5 |
| Countdown | 128 | 256 | 20.7031 | 20.7 |
| Countdown | 256 | 256 | 19.5312 | 19.5 |
| Countdown | 512 | 256 | 16.0156 | 16.0 |

6 つすべてが、小数第 1 位に丸めて表 1 と一致した。事前に決めた採点の確認の基準を満たす。表 1 の値は、d1 の HTML 版の表 1 で確かめた。

公開の生成の問題は、DLMKit の選び方(NumPy の種 42 で 500 問から 256 問)で選んだ問題の集合と同じだった(長さ 256 のファイルで確かめた。順序は d1 の GPU ごとの分け方のために違う)。

## d1 の表との照合: DLMKit で生成した値

記録: `model-comparison-d1-llada-<長さ>.json`。LLaDA-8B-Instruct(`GSAI-ML/LLaDA-8B-Instruct` のリビジョン `08b83a6feb34df1a6011b80c3c00c7563e963b07` の手元の写し、bf16)を `load_published` で読み、`sudoku_4x4_prompted` と `countdown_prompted` を、`LLaDASampler(num_steps=長さ/2, block_length=32, temperature=0)`(`low_confidence`、ガイダンスなし)で、32 例ずつ(長さ 512 では 16 例ずつ)生成した。長さの違うプロンプトは、`pad_token_id=126081`(LLaDA の EOS)で左に詰めた(詰め物は注意しない)。

| 課題 | 長さ | 例 | 例あたりの NFE | DLMKit(%) | d1 の表 1(%) | 差(ポイント) | 判定(±3.0) |
|---|---|---|---|---|---|---|---|
| 4 × 4 の数独(`cell_accuracy`) | 128 | 256 | 64 | 10.45 | 11.7 | −1.25 | 再現した |
| Countdown(`correct`) | 128 | 256 | 64 | 21.09 | 20.7 | +0.39 | 再現した |
| 4 × 4 の数独(`cell_accuracy`) | 256 | 256 | 128 | 6.49 | 6.7 | −0.21 | 再現した |
| Countdown(`correct`) | 256 | 256 | 128 | 21.09 | 19.5 | +1.59 | 再現した |

数独の長さ 128 の値は `cell_accuracy` 0.1044921875(正答のマス / 空のマス)、`solved` 0.00390625(256 問のうち 1 問)、`answer_found` 1.0。Countdown の長さ 128 は `correct` 0.2109375(54 問)、`uses_numbers` 0.47265625。長さ 256 は、数独が `cell_accuracy` 0.06494140625、`solved` 0、`answer_found` 0.98046875、Countdown が `correct` 0.2109375(54 問。長さ 128 と同じ数だが、同じ問題かは比べていない)、`uses_numbers` 0.3984375。数独の 256 問のプロンプトは、LLaDA のトークナイザーで同じ長さになり、詰め物は無かった(`runner_padded_examples` 0)。Countdown では 183 問が詰め物を持った。

## 小さな無条件のモデル

記録: `model-comparison-unconditional-mdlm-owt.json`。プリセットの既定のサンプラーで、長さ 1,024 のサンプルを生成し、固定した GPT-2 Large(`openai-community/gpt2-large` のコミット `32b71b12589c2f8d625668d2335a01cac3249519`、手元の写し)で採点した。テキストは GPT-2 のトークナイザーで `decode(skip_special_tokens=False)` し、EOS の目標を数えず(`eos_targets="exclude"`)、サンプルごとのパープレキシティを平均した(`reduction="samples"`)。1,024 を超える採点器の id を持つテキストは、先頭の 1,024 個だけを採点し、数を記録した(`truncation="allow"`)。

| モデル | サンプラー | サンプル | 例あたりの NFE | 生成パープレキシティ | エントロピー(nats) | 切り詰めたテキスト |
|---|---|---|---|---|---|---|
| mdlm-owt(`kuleshov-group/mdlm-owt` の `d0958fa…`、float32) | `MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5), final_step="argmax")`、float32 の引き | 128 | 1,001 | 109.02 | 5.611 | 7(落とした id は 12) |

この値は、MDLM の論文の値とも、後の論文の値とも比べていない。以前の実装の記録(`mdlm-owt` の生成パープレキシティの目標を探した記録)は、この重みと手順について比べられる公表の値が無いとしている。参考として、Sahoo et al. (2025, Duo) は、自分たちで学習した MDLM を float64 で 1,024 ステップ生成し 104.85(エントロピー 5.63)と報告しているが、重み、精度、集め方が違う。Zheng et al. (2024) が示したとおり、float32 の引きはエントロピーを下げて値を変える。
