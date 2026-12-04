# ライセンスと参考実装

## このプロジェクトのライセンス

Apache-2.0 である。全文はリポジトリのルートの `LICENSE` にある。配布物 `dlmkit` は `pyproject.toml` で `license = "Apache-2.0"` と `license-files = ["LICENSE"]` を宣言し、wheel に `LICENSE` を含める(`tests/test_packaging.py` が確かめる)。

## 参考実装の扱い

- 実装は、論文の数式と、振る舞いの記述から書く。参考実装や配布元のコードは、読んでよいが、写さない。コードを言い換えたものも取り込まない。
- ライセンスが Apache-2.0 と両立しないもの(非商用に限るものなど)は、理解のために読むだけにする。
- 参考実装や配布元のコードを読んだときは、そのライセンスを確かめ、何を読んだかをこの文書に記録する。
- 公開モデルの重みを読み込むことと、その重みを配布することは別である。DLMKit は重みを配布しない。利用者は、それぞれの重みのライセンスに従う。

## 設計の検証で読んだもの

設計を決めるための試作(2026 年 12 月)で、次のものを読んだ。配布元のコードは、比較のための参照の出力を作るためだけに、隔離した環境で動かした。DLMKit のリポジトリには、どのコードも写していない。移植は、配布元のネットワークの振る舞い(層の構成、数値の精度、名前の対応)の記述から書く。

| もの | 読んだもの | ライセンス | 根拠 |
|---|---|---|---|
| LLaDA-8B-Instruct の重み(`GSAI-ML/LLaDA-8B-Instruct`) | `config.json`、safetensors | MIT | Hub のモデルカードの `license` |
| LLaDA のネットワークのコード(同じ Hub のリポジトリの `modeling_llada.py`) | 全文 | ファイルにライセンスの記載が無い | ファイルの先頭を読んだ |
| LLaDA の GitHub のリポジトリ(`ML-GSAI/LLaDA`、`generate.py`) | 生成のルーチン | GitHub の API はライセンスを示していない | GitHub の API の応答 |
| Dream-v0-Instruct-7B の重み(`Dream-org/Dream-v0-Instruct-7B`) | `config.json`、safetensors | Apache-2.0 | Hub のモデルカードの `license` |
| Dream のネットワークと生成のコード(同じ Hub のリポジトリの `modeling_dream.py`、`generation_utils.py`) | 全文 | Apache-2.0 | ファイルの先頭の記載。GitHub の `DreamLM/Dream` も Apache-2.0 |
| Diffusers(0.43.0 と `main`) | `LLaDA2Pipeline`、`DiffusionGemmaPipeline`、`BlockRefinementScheduler`、`DiscreteDDIMScheduler`、`EntropyBoundScheduler`、`SchedulerMixin`、`ConfigMixin`、`DiffusionPipeline` の保存と読み込み | Apache-2.0 | リポジトリの `LICENSE` |
| transformers(5.18.0、5.24.1、5.26.0) | 注意のマスク、`from_pretrained` の読み込みと名前の付け替え、Llama と Qwen2 のモデル | Apache-2.0 | リポジトリの `LICENSE` |

LLaDA のネットワークのコードにはライセンスの記載が無いため、その表現を取り込まないよう特に注意する。LLaDA の移植は、そのコードを写さず、振る舞いの記述(双方向の注意、RoPE を float32 で回すこと、sin/cos の表を CPU で作ること、パラメータの名前)から書く。Dream は transformers 本体の `Qwen2ForCausalLM` で読み込めるため、配布元のコードを含まない。

## 段 5(公開モデルの移植)で読んだもの

LLaDA と Dream の移植(`dlmkit.models.llada`、`dlmkit.models.dream`、`dlmkit.models.conversion` の付け替えと設定の写し)は、次のものを読んで、振る舞いの記述から書いた。配布元のコードは写していない。言い換えたものも取り込んでいない。配布元のコードを動かしたのは、比較の参照のロジットを作るためだけで、使い捨ての隔離した環境で行った(`docs/validation.md`)。

| もの | 読んだもの | ライセンス | 根拠 |
|---|---|---|---|
| LLaDA のネットワークのコード(`GSAI-ML/LLaDA-8B-Instruct` の `modeling_llada.py`、リビジョン `08b83a6`) | RoPE の表と回転(`RotaryEmbedding`)、RMS 正規化、注意(`attention`、`_scaled_dot_product_attention`、`_cast_attn_bias`)、ブロックの順伝播(`LLaDALlamaBlock`)、モデルの順伝播の注意のマスクの扱いと出力、構築の時の SDPA の設定、初期化の名前 | ファイルにライセンスの記載が無い | ファイルの先頭を読んだ。コードの表現は取り込んでいない |
| LLaDA の設定(`config.json`、`tokenizer_config.json`、Base は `0f2787f`、Instruct は `08b83a6`) | 欄の名前と値 | MIT(重みのリポジトリ) | Hub の API の `cardData.license`(2026 年 12 月 4 日) |
| LLaDA の GitHub(`ML-GSAI/LLaDA`、設計の検証の試作が固定した版)の `GUIDELINES.md` | 事前学習と SFT の損失の式(マスクの割合、重み、正規化) | GitHub の API はライセンスを示していない | 数式だけを使った。プリセットの目的関数は DLMKit の既存の部品で表した |
| Dream のネットワークと生成のコード(`Dream-org/Dream-v0-Instruct-7B` の `modeling_dream.py`、`generation_utils.py`、リビジョン `05334cb`) | 注意のマスクと位置の扱い、出力を1つずらす約束、詰め物のある入力に渡すマスクと位置、`top_k` の扱い | Apache-2.0 | ファイルの先頭の記載 |
| Dream の設定(`config.json`、`tokenizer_config.json`、Base は `6572adb`、Instruct は `05334cb`) | 欄の名前と値、トークナイザーのクラス | Apache-2.0(重みのリポジトリ) | Hub の API の `cardData.license`(2026 年 12 月 4 日) |
| transformers 5.26.0 | `core_model_loading.py`(読み込みの付け替えと、保存の時の逆の付け替え)、`conversion_mapping.py`、`modeling_utils.py`(`initialize_weights`、`_init_weights`、`dtype` の既定、`save_pretrained` の `save_original_format`)、`masking_utils.py`(`is_causal` と双方向のマスク)、`models/qwen2`(設定とモデル)、`models/llama/modeling_llama.py`(`LlamaRMSNorm`、`LlamaMLP`)、`modeling_layers.py`(`GradientCheckpointingLayer`)、`modeling_rope_utils.py` | Apache-2.0 | リポジトリの `LICENSE` |

LLaDA の `modeling_llada.py` にはライセンスの記載が無い。移植は、そのコードの表現を取り込まず、上の表の振る舞い(双方向の注意、RoPE の表を CPU で float32 で作ること、q と k を float32 で回すこと、鍵の詰め物を float32 の加算のバイアスにして活性の型に変えること、memory-efficient の核を使わないこと)と、公開のチェックポイントの名前と形から書いた。正規化と順伝播の層は transformers の部品を使う。Dream の移植は transformers 本体の `Qwen2Model` を使い、配布元のコードを含まない。

重み: LLaDA-8B-Base と LLaDA-8B-Instruct は MIT、Dream-v0-Base-7B と Dream-v0-Instruct-7B は Apache-2.0 である(Hub のモデルカードの `license`)。DLMKit は重みを配布しない。`tests/models/ports/references/` の参照のファイルは、配布元のネットワークがこれらの重みで出したロジットの要約(SHA-256、argmax のトークン、固定した座標の 32 個の値)と入力のトークンだけを持ち、テンソルは持たない。

## 段 5(公開モデルの生成)で読んだもの

`LLaDASampler`、`DreamSampler` と `dlmkit.functional.remasking` は、次のものを読んだうえで、その振る舞いの記述から書いた。配布元のコードを動かしたのは、比較の参照のトークンを作るためだけで、使い捨ての隔離した環境で行った(`docs/validation.md`)。

書き方の経緯と、配布元と共有するもの:

- 最初の版(PR #19 の初版)では、nucleus の絞り込み(Dream の `top_p_logits`)と確信度のステップの組み立て(Dream の `_sample`)が、配布元の文の並び、名前、手口(ずらした切り出しと複製、`scatter`、型の最小値での埋め方、添字の代入)をほぼ文ごとに追っていると、外部のレビューで指摘された。そこで、この PR で `dlmkit.functional.remasking` のすべての関数と `dlmkit.samplers.published` を配布元の文と突き合わせ、まず各関数の docstring に仕様(何を計算するか、トークンを決める同順位と端の規則)を書き、それから DLMKit の書き方で書き直した。書き直した関数: `transfer_counts`、`gumbel_scores`、`llada_step`、`top_p_filter`、`top_k_filter`、`dream_tokens`(とその補助の `_probabilities`、`_categorical_draw`)、`dream_origin_step`、`dream_transfer_count`、`dream_confidence_step`(と補助の `_select`、`_rowwise_top`)、`guided_logits`。
- 配布元と同じにしたのは、出力のトークンをビット単位で決めるものだけである: 演算の型(ロジットの型の softmax、Gumbel の float64)、式とその順序(`exp(l) / (-log U)^T`、`u + (s + 1)(c - u)`、温度で割ってから top-p、top-k、softmax、`p log(p + 1e-10)` の和、行あたりのマスクの数の平均の float32 の計算と切り捨て)、nucleus の境界(直前までの累積和で比べること)、`torch.topk` を行ごとに取るかバッチ全体で取るか、`Categorical` の正規化と検証とその失敗のときの切り替え、乱数を引く順と形、絞り込みで埋める値(型の有限の最小値)。これらの箇所には、コードのコメントで「配布元のルーチンとのビット単位の一致で決まる」と書いた。
- ライセンス: Dream のコードは Apache-2.0(ファイルの先頭の記載)、LLaDA の GitHub のリポジトリはライセンスを示していない(GitHub の API)。LLaDA のコードの表現は取り込んでいない。

前の PR(#16)で入れた移植のネットワーク(`dlmkit/models/llada/modeling_llada.py`、`dlmkit/models/dream/modeling_dream.py`)も、同じく配布元のファイル(`modeling_llada.py`、Dream の生成のルーチン)と突き合わせた。層の構成(射影、RoPE の回転、SDPA、正規化)は Llama の形の一般的な書き方で、配布元に固有の手口はなかった。配布元の式をそのまま追っていた次の箇所を、この PR で書き直した(参照のロジットとの一致はビット単位のまま): LLaDA の詰め物のバイアス(`(1 - m) * min` の形を、`torch.where` で 0 と最小値を選ぶ形に)、バイアスの型の変換(`-inf` を探して埋める形を、型の最小値で `clamp` する形に)、RoPE の回転の式の書き方、Dream の位置(`cumsum - 1` と `masked_fill` を `torch.where` に)、4 次元のマスク(外積の書き方)、出力のずらし方(`cat` による1つずらしを、`roll` と「自分の出力を持つ位置」のマスクに)。

| もの | 読んだもの | ライセンス | 根拠 |
|---|---|---|---|
| LLaDA の GitHub(`ML-GSAI/LLaDA`、コミット `9182493720ed723ef8031210d85959364e51cbe0`)の `generate.py` | `generate`(ブロック、明かす数の配分、Gumbel の雑音、low-confidence と random の remasking、分類器なしガイダンス、詰め物の扱い)、`add_gumbel_noise`、`get_num_transfer_tokens`。`chat.py` の呼び方 | GitHub の API はライセンスを示していない | 振る舞いだけを使った。ルーチンの表現は取り込んでいない |
| Dream の `generation_utils.py`(`Dream-org/Dream-v0-Instruct-7B`、リビジョン `05334cb`)と `generation_config.json` | `diffusion_generate`、`_sample`(時刻の格子、4 つのアルゴリズム、明かす数)、`sample_tokens`、`top_p_logits`、`top_k_logits`、`DreamGenerationConfig` とその既定値の作り方 | Apache-2.0 | ファイルの先頭の記載 |
| transformers 4.46.2 の `GenerationConfig.from_model_config` と、その版の `PretrainedConfig` の生成の既定値 | Dream のルーチンが暗黙に使う `temperature=1.0`、`top_k=50`、`top_p=1.0` の出どころ | Apache-2.0 | リポジトリの `LICENSE` |
| torch 2.15.0 の `torch.distributions.Categorical` | 正規化、検証、`sample` の引き方 | BSD-3-Clause | リポジトリの `LICENSE` |

## 数式と、重みを持たない部品の出典

`dlmkit.functional`、`dlmkit.processes`、`dlmkit.schedules`、`dlmkit.parameterizations`、`dlmkit.objectives` は、DLMKit の以前の社内の試作(同じ作者による、このプロジェクト自身のコード)の版 v0.5.0 から移した。そのコードは論文の数式から書かれており、出典は各 docstring にある。離散拡散の数式の照合は [discrete-diffusion.md](discrete-diffusion.md) の 1 節に、読んだ論文と版とともにある。

| 部品 | 論文 |
|---|---|
| `MaskedDiffusion`、`SUBSParameterization`、`MDLMObjective`、`dlmkit.functional.masked` | Sahoo et al. (2024), "Simple and Effective Masked Diffusion Language Models", arXiv:2406.07524 |
| `UniformDiffusion`、`D3PMObjective`、`DiscreteTimeSampler`、`dlmkit.functional.interpolating` の事後分布と KL | Austin et al. (2021), "Structured Denoising Diffusion Models in Discrete State-Spaces", arXiv:2107.03006 |
| `ScoreEntropyObjective`、`LogScoreParameterization`、スコアの関数 | Lou, Meng, Ermon (2024), "Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution", arXiv:2310.16834。Ou et al., arXiv:2406.03736。Campbell et al. (2022), arXiv:2205.14987。Shi et al. (2024), arXiv:2406.04329 |
| `GaussianDiffusion`、`GaussianX0Objective`、`X0Prediction`、`dlmkit.functional.gaussian` の事後分布 | Li et al. (2022), "Diffusion-LM Improves Controllable Text Generation"。Ho et al. (2020), "Denoising Diffusion Probabilistic Models" |
| `CosineGaussianSchedule` | Nichol & Dhariwal (2021) の cosine スケジュール(オフセットなし) |
| `LinearGaussianSchedule`、`VelocityPrediction`、速度の重み | Liu et al. (2023), "Flow Straight and Fast"。Lipman et al. (2023), "Flow Matching for Generative Modeling"。Salimans & Ho (2022) |
| `UniformTimeSampler` の低食い違いの引き方 | Kingma et al. (2021), "Variational Diffusion Models" |
| `ELFObjective`、`dlmkit.functional.gaussian` の ELF の関数、`LogitNormalTimeSampler` | Hu et al. (2026), "ELF: Embedded Language Flows", arXiv:2605.10938 |
| `newton_schulz` | Muon の更新の方向を求める5次の Newton–Schulz の反復。移したコードの docstring に出典の記載は無い(未確認) |

以前の試作では、論文の読み方と配布されたモデルとの照合のために、次の参考実装を読んだ(写していない)。移した部品のコードに、これらのコードは含まれていない。

| リポジトリ | 版 | ライセンス | 読んだもの(部品に関わるもの) |
|---|---|---|---|
| `kuleshov-group/mdlm`(GitHub) | `22cd7e54c2f27c21971297ca6186c26896de8bb8` | Apache-2.0 | `diffusion.py`、`noise_schedule.py`(一部) |
| `louaaron/Score-Entropy-Discrete-Diffusion`(GitHub) | `0605786da5ccb5747545e26d66fdf477187598b6` | MIT | `losses.py`、`noise_lib.py`(一部) |
| `google-research/google-research` の `d3pm/`(GitHub) | `90d8da31512e2945f3b4d3a04c02e4419333ad44` | Apache-2.0 | `d3pm/text/diffusion.py`(一部) |
| `lillian039/ELF`(GitHub、枝 `pytorch_elf`) | `b29d8833609e9ab7f67cd9da39435ac5cea04837` | MIT | `src/train_step.py`、`src/modules/model.py` ほか |

## ネットワークと表現の出典

`dlmkit.models` のネットワーク(`DDiTModel`、`TransformerModel`、`ELFModel`)と表現(`EmbeddingRepresentation`、`ELFRepresentation`)の中のモジュールは、以前の実装(v0.5.0、このプロジェクト自身のコード)の `backbones`、`denoisers`、`representations`、`hf` から移した。それを `PreTrainedModel` にする殻は、このプロジェクトで書いた。公開の重みの名前の対応(`dlmkit.models.conversion`)は、以前の実装の読み込みの表から移した。その表は、公開のファイルの名前と形から書かれている。

| 部品 | 論文と、元にした記述 |
|---|---|
| `DDiTModel` | Peebles & Xie (2023), "Scalable Diffusion Models with Transformers"(adaLN-Zero)。Su et al. (2021), "RoFormer"(RoPE)。形とパラメータの名前は MDLM(Sahoo et al., 2024)と SEDD(Lou et al., 2024)の参考実装の DiT に合わせた(以前の実装が、上の表の参考実装を読んで記述から書いた) |
| `TransformerModel` | 同じ2つの論文と、Vaswani et al. (2017)、Ho et al. (2020) の時刻の正弦波の特徴 |
| `ELFModel`、`ELFRepresentation` | Hu et al. (2026), "ELF: Embedded Language Flows"。以前の実装は、論文の記述と公開の重みの名前、形、数から書き、慣習を配布元の PyTorch のコード(上の表の `lillian039/ELF`)を文として読んで確かめた。T5 の符号化器は transformers の `T5EncoderModel` を使う |
| `EmbeddingRepresentation` | Li et al. (2022), "Diffusion-LM Improves Controllable Text Generation" |

## 段 2 で読んだもの

| もの | 読んだもの | ライセンス | 根拠 |
|---|---|---|---|
| transformers(5.26.0、5.18.0) | `modeling_utils.py` の `post_init`、`initialize_weights`、`_init_weights`、`tie_weights`、`get_input_embeddings`、`_from_config`。`configuration_utils.py` の入れ子の設定と `to_diff_dict`、生成の引数の検査。`initialization.py`。`models/auto` の登録と `from_config`。`models/t5/modeling_t5.py` の `T5EncoderModel` の共有する重み | Apache-2.0 | リポジトリの `LICENSE` |
| 公開の重み(上の表と下の表の5つ) | safetensors のヘッダーと、`pytorch_model.bin` と ELF-B のチェックポイントのテンソルの名前(`torch.load(weights_only=True)` で読んだ。配布元のコードは読んでいない)。T5-small の `config.json` | 下の表 | 下の表 |

## サンプラーの出典(段 3)

`dlmkit.samplers` のサンプラーは、以前の実装(v0.5.0、このプロジェクト自身のコード)の `samplers` から移した。1ステップの形と汎用のループは、設計の検証の試作(このプロジェクト自身のコード)を元にこのプロジェクトで書いた。1ステップの形の約束は、Diffusers のスケジューラーの慣習(`set_timesteps`、`timesteps`、`step(...).prev_sample`)を、上の「設計の検証で読んだもの」で読んだ記述に合わせたもので、Diffusers のコードは写していない(import もしない)。段 3 の作業では、以前の実装と試作のほかに新しく読んだものは無い。

| サンプラー | 論文 |
|---|---|
| `MaskedAncestralSampler` | Sahoo et al. (2024), "Simple and Effective Masked Diffusion Language Models" |
| `ConfidenceUnmaskingSampler` | Chang et al. (2022), "MaskGIT: Masked Generative Image Transformer"。Nie et al. (2025), "Large Language Diffusion Models" |
| `InterpolatingAncestralSampler` | Austin et al. (2021), arXiv:2107.03006。[discrete-diffusion.md](discrete-diffusion.md) の 3.4 |
| `AnalyticScoreSampler` | Lou, Meng, Ermon (2024), arXiv:2310.16834 の式 19(Algorithm 2)。[discrete-diffusion.md](discrete-diffusion.md) の 7.1 |
| `GaussianAncestralSampler` | Ho et al. (2020)。Li et al. (2022) |
| `GaussianODESampler` | Song et al. (2021) の確率流の ODE。Karras et al. (2022) の Algorithm 1(Heun)。Lipman et al. (2023) |
| `ELFSampler` | Hu et al. (2026), "ELF: Embedded Language Flows" |

## 段 4 で読んだもの

`dlmkit.training` の Lightning のモジュール、`EMACallback`、`Muon` と `muon_param_groups` は、以前の実装(v0.5.0、このプロジェクト自身のコード)の `lightning` パッケージから移した。ルートの `conftest.py` の extra のテストの見張りは、以前の実装のリポジトリのルートの `conftest.py` を簡単にしたものである。

| もの | 読んだもの | ライセンス | 根拠 |
|---|---|---|---|
| transformers(5.26.0) | `trainer.py` の学習のループ(`on_step_begin` を呼ぶ位置、勾配の累積)と `accepts_loss_kwargs` / `num_items_in_batch` の扱い、`trainer_callback.py` | Apache-2.0 | リポジトリの `LICENSE` |
| accelerate(1.16.0) | `big_modeling.py` の `dispatch_model`、`hooks.py` の `AlignDevicesHook` と `remove_hook_from_module`、`utils/operations.py` の `send_to_device` | Apache-2.0 | リポジトリの `LICENSE` |
| Lightning(2.6.6) | `loops/fit_loop.py`(評価のモードのモジュールの警告と、フックの順序)、`fabric/plugins/environments/slurm.py` の警告 | Apache-2.0 | リポジトリの `LICENSE` |
| pytest-xdist(3.8.0) | `remote.py` と `dsession.py` の、収集の報告を制御のプロセスに送る扱い | MIT | リポジトリの `LICENSE` |

## 以前の実装との比較に使う公開の重み

`tests/golden/published/manifest.json` は、以前の実装(v0.5.0)が次の公開の重みで計算した出力を記録する。重みと、出力のテンソルは、リポジトリに入れず、配布しない。マニフェストには、ファイルの出所と SHA-256、入力のトークン、出力の要約(argmax のトークン、いくつかの値、サンプルのトークン)だけを書く。ライセンスは、以前の実装が重みを読み込むときに確かめて記録したものである。T5-small だけは、この作業で確かめた。

| 重み | ライセンス | 根拠 |
|---|---|---|
| `kuleshov-group/mdlm-owt`(`d0958fa`) | Apache-2.0 | Hub のモデルカードの `license` |
| `louaaron/sedd-small`(`bf0d9f7`) | MIT | 重みのリポジトリにライセンスの記載が無く、配布元のプロジェクト(`louaaron/Score-Entropy-Discrete-Diffusion`)のライセンスに従うと所有者が判断した |
| `kuleshov-group/sedd-noeos-owt`(`96e0118`) | Apache-2.0 | Hub のモデルカードの `license` |
| `embedded-language-flows/ELF-B-owt-torch`(`146f841`) | MIT | 重みのリポジトリにライセンスの記載が無く、配布元のプロジェクト(`lillian039/ELF`)のライセンスに従うと所有者が判断した |
| `google-t5/t5-small`(`df1b051`) | Apache-2.0 | Hub のモデルカードの `license`(2026 年 12 月に、Hub の API で、`main` の先頭が `df1b051` であることと合わせて確かめた) |
