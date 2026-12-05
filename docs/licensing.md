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
| LLaDA の GitHub(`ML-GSAI/LLaDA`、設計の検証の試作が固定した版)の `GUIDELINES.md` | 事前学習と SFT の損失の式(マスクの割合、重み、正規化) | GitHub の API はライセンスを示していない | 数式だけを使った。プリセットの目的関数は DLMKit の既存の部品で表した。SFT の応答の長さによる正規化(`MDLMObjective(normalization="sequence")`)は、LLaDA の論文の付録 A.3 のアルゴリズム 2 の式から書き、手引きのコードは写していない |
| Dream のネットワークと生成のコード(`Dream-org/Dream-v0-Instruct-7B` の `modeling_dream.py`、`generation_utils.py`、リビジョン `05334cb`) | 注意のマスクと位置の扱い、出力を1つずらす約束、詰め物のある入力に渡すマスクと位置、`top_k` の扱い | Apache-2.0 | ファイルの先頭の記載 |
| Dream の設定(`config.json`、`tokenizer_config.json`、Base は `6572adb`、Instruct は `05334cb`) | 欄の名前と値、トークナイザーのクラス | Apache-2.0(重みのリポジトリ) | Hub の API の `cardData.license`(2026 年 12 月 4 日) |
| transformers 5.26.0 | `core_model_loading.py`(読み込みの付け替えと、保存の時の逆の付け替え)、`conversion_mapping.py`、`modeling_utils.py`(`initialize_weights`、`_init_weights`、`dtype` の既定、`save_pretrained` の `save_original_format`)、`masking_utils.py`(`is_causal` と双方向のマスク)、`models/qwen2`(設定とモデル)、`models/llama/modeling_llama.py`(`LlamaRMSNorm`、`LlamaMLP`)、`modeling_layers.py`(`GradientCheckpointingLayer`)、`modeling_rope_utils.py` | Apache-2.0 | リポジトリの `LICENSE` |

LLaDA の `modeling_llada.py` にはライセンスの記載が無い。移植は、そのコードの表現を取り込まず、上の表の振る舞い(双方向の注意、RoPE の表を CPU で float32 で作ること、q と k を float32 で回すこと、鍵の詰め物を float32 の加算のバイアスにして活性の型に変えること、memory-efficient の核を使わないこと)と、公開のチェックポイントの名前と形から書いた。正規化と順伝播の層は transformers の部品を使う。Dream の移植は transformers 本体の `Qwen2Model` を使い、配布元のコードを含まない。

重み: LLaDA-8B-Base と LLaDA-8B-Instruct は MIT、Dream-v0-Base-7B と Dream-v0-Instruct-7B は Apache-2.0 である(Hub のモデルカードの `license`)。DLMKit は重みを配布しない。`tests/models/ports/references/` の参照のファイルは、配布元のネットワークがこれらの重みで出したロジットの要約(SHA-256、argmax のトークン、固定した座標の 32 個の値)と入力のトークンだけを持ち、テンソルは持たない。

## 段 5(公開モデルの生成)で読んだもの

`LLaDASampler`、`DreamSampler` と `dlmkit.functional.remasking` は、次のものを読んだうえで、その振る舞いの記述から書いた。配布元のコードを動かしたのは、比較の参照のトークンを作るためだけで、使い捨ての隔離した環境で行った(`docs/validation.md`)。

配布元と共有するもの:

- 実装は、各関数の docstring に書いた仕様(何を計算するか、トークンを決める同順位と端の規則)から、DLMKit の書き方で書いた。
- 配布元と同じにしたのは、出力のトークンをビット単位で決めるものだけである: 演算の型(ロジットの型の softmax、Gumbel の float64)、式とその順序(`exp(l) / (-log U)^T`、`u + (s + 1)(c - u)`、温度で割ってから top-p、top-k、softmax、`p log(p + 1e-10)` の和、行あたりのマスクの数の平均の float32 の計算と切り捨て)、nucleus の境界(直前までの累積和で比べること)、`torch.topk` を行ごとに取るかバッチ全体で取るか、`Categorical` の正規化と検証とその失敗のときの切り替え、乱数を引く順と形、絞り込みで埋める値(型の有限の最小値)。これらの箇所には、コードのコメントで「配布元のルーチンとのビット単位の一致で決まる」と書いた。
- ライセンス: Dream のコードは Apache-2.0(ファイルの先頭の記載)、LLaDA の GitHub のリポジトリはライセンスを示していない(GitHub の API)。LLaDA のコードの表現は取り込んでいない。

移植のネットワーク(`dlmkit/models/llada/modeling_llada.py`、`dlmkit/models/dream/modeling_dream.py`)も、配布元のファイル(`modeling_llada.py`、Dream の生成のルーチン)の振る舞いの記述から書いた。層の構成(射影、RoPE の回転、SDPA、正規化)は Llama の形の一般的な書き方である。配布元と同じにしたのは、ロジットをビット単位で決める数値の細部(RoPE の表を作る装置と精度、q と k を回す精度、詰め物の float32 の加算のバイアスとその型への変換と有限の最小値への切り詰め、Dream の位置の値と 4 次元のマスク)だけである。

| もの | 読んだもの | ライセンス | 根拠 |
|---|---|---|---|
| LLaDA の GitHub(`ML-GSAI/LLaDA`、コミット `9182493720ed723ef8031210d85959364e51cbe0`)の `generate.py` | `generate`(ブロック、明かす数の配分、Gumbel の雑音、low-confidence と random の remasking、分類器なしガイダンス、詰め物の扱い)、`add_gumbel_noise`、`get_num_transfer_tokens`。`chat.py` の呼び方 | GitHub の API はライセンスを示していない | 振る舞いだけを使った。ルーチンの表現は取り込んでいない |
| Dream の `generation_utils.py`(`Dream-org/Dream-v0-Instruct-7B`、リビジョン `05334cb`)と `generation_config.json` | `diffusion_generate`、`_sample`(時刻の格子、4 つのアルゴリズム、明かす数)、`sample_tokens`、`top_p_logits`、`top_k_logits`、`DreamGenerationConfig` とその既定値の作り方 | Apache-2.0 | ファイルの先頭の記載 |
| transformers 4.46.2 の `GenerationConfig.from_model_config` と、その版の `PretrainedConfig` の生成の既定値 | Dream のルーチンが暗黙に使う `temperature=1.0`、`top_k=50`、`top_p=1.0` の出どころ | Apache-2.0 | リポジトリの `LICENSE` |
| torch 2.15.0 の `torch.distributions.Categorical` | 正規化、検証、`sample` の引き方 | BSD-3-Clause | リポジトリの `LICENSE` |

## Nemotron-Labs-Diffusion の移植で読んだもの

`dlmkit.models.nemotron_diffusion`、`dlmkit.models.conversion` の Nemotron-Labs-Diffusion の付け替え、設定の写し、`load_published_causal_lm`、`nemotron_diffusion_config` は、次のものを読んで、振る舞いの記述から書いた。ネットワークは transformers 本体の `Ministral3Model` と `Ministral3ForCausalLM` をそのまま使い、配布元のコードを含まない。言い換えたものも取り込んでいない。配布元のコードを動かしたのは、比較の参照のロジットを作るためだけで、使い捨ての隔離した環境で行った(`docs/validation.md`)。

| もの | 読んだもの | ライセンス | 根拠 |
|---|---|---|---|
| 配布元のネットワークのコード(`nvidia/Nemotron-Labs-Diffusion-8B` の `modeling_nemotron_labs_diffusion.py` と `modeling_ministral.py`、リビジョン `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc`。6 つの大きさのリポジトリで同じ MD5) | 全文。注意の層の向きの切り替え(層の属性 `diffusion_lm`)、双方向の道の SDPA の呼び方(マスクなし、`is_causal=False`)、因果の道のマスク、キャッシュを読むだけの道、RoPE と問いの尺度、出力層、学習の順伝播の損失(`forward_process` と、`bidirectional` と `block_diff` の損失)、生成のルーチン(`generate`、`ar_generate`、`linear_spec_generate`)、FlexAttention のブロックのマスク | ファイルにライセンスの記載が無い | ファイルの先頭を読んだ。コードの表現は取り込んでいない |
| 配布元の設定のコード(同じリポジトリの `configuration_nemotron_labs_diffusion.py`) | 欄の名前と既定値 | Apache-2.0(ファイルの先頭の記載) | ファイルの先頭 |
| 6 つの公開のリポジトリの `config.json`、`tokenizer_config.json`、`special_tokens_map.json`、`generation_config.json`、モデルカード(3B-Base `4bd78816ba988ca8b71b8f432b00b682572b236c`、3B `0d51902da1f8869f83413ce642fab402fa5641e0`、8B-Base `59ff0ffee284112fc6ccf37493ced41a11031434`、8B `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc`、14B-Base `ca30a6db6274c0b01d4eb21e6f1cb28222ea0c63`、14B `f8c3e2c078e193599b8882d965b1001c456ba738`) | 欄の名前と値、トークナイザーのクラス、チャットの雛形、ライセンスの指定 | 下の「重みのライセンス」 | Hub の API の `cardData`(2026 年 12 月 4 日) |
| 技術報告(研究のページの PDF、"Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding"、SHA-256 `7f30d82a…`) | 2.1 節の目的関数(式 1〜3、`α = 0.3`、2 段の学習)と global loss averaging(式 4、5) | 未確認(PDF にライセンスの記載を探していない) | 数式だけを使った |
| GitHub `NVlabs/Nemotron-Labs-Diffusion`(コミット `2aabcf75ecf70264d4047ff090d842450853f2e4`)の `LICENSE` | 全文 | 下の「重みのライセンス」 | ファイル |
| transformers 5.26.0 | `models/ministral3`(設定、モデル、`get_llama_4_attn_scale`)、`masking_utils.py`(`create_causal_mask` と `create_bidirectional_mask`、4 次元のマスクの扱い)、`integrations/sdpa_attention.py`(`is_causal` の決め方と GQA)、`utils/generic.py` の `merge_with_config_defaults`(`is_causal` の引数が設定より優先されること) | Apache-2.0 | リポジトリの `LICENSE` |
| transformers 5.0.0 | `modeling_rope_utils.py` の YaRN の表(5.26.0 と同じ値になることを確かめた) | Apache-2.0 | リポジトリの `LICENSE` |

### 重みのライセンス

6 つの重みのリポジトリのモデルカードは、どれも `license: other`、`license_name: nvidia-nemotron-open-model-license` で、本文に "Use of this model is governed by the [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/)." とある。そのページ(2026 年 12 月 4 日に全文を読んだ。"Last Modified: December 15, 2025")の要点:

- 冒頭: "Works are commercially usable."、"You are free to create and distribute Derivative Works."、"NVIDIA does not claim ownership to any outputs generated using the Works or Derivative Works."
- 2 節: "NVIDIA hereby grants to You a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable license to reproduce, prepare Derivative Works of, publicly display, publicly perform, sublicense, and distribute the Work and such Derivative Works in source or object form." 特許または著作権の訴訟を起こすと、その作品の許諾が終わる。
- 3 節(再配布): ライセンスの写しを渡すこと、源の形の派生物に著作権、特許、商標、帰属の表示を残すこと、作品に "NOTICE" のファイルがあれば "Licensed by NVIDIA Corporation under the NVIDIA Nemotron Model License." を含む Notice のファイルを付けること。
- 安全の仕組みの回避で許諾が終わる条項と、Trustworthy AI の条項は、全文に無い。

一方、GitHub のリポジトリ `NVlabs/Nemotron-Labs-Diffusion` の `LICENSE`(上の表のコミット)は二重のライセンスで、"SOURCE CODE - Apache License 2.0"(すべてのソースコード)と "MODEL WEIGHTS - NVIDIA Open Model License"("All trained model checkpoints and weights")を挙げ、後者の本文に "NVIDIA OPEN MODEL LICENSE AGREEMENT"("Last Modified: October 24, 2025")を載せる。この本文は上と次の点で違う: 許諾が "revocable" である(2.2)。"If You circumvent any safety guardrails or safety measures built in to the Model without providing comparable alternatives, Your rights under this Agreement shall terminate."(2.1)。NVIDIA の Trustworthy AI の条項に従うことを求める(2.3)。再配布の帰属の文は "Licensed by NVIDIA Corporation under the NVIDIA Open Model License." である(3 節)。

配布元は、重みについて2つのライセンスの文書を指している。重みのリポジトリ(Hugging Face)のモデルカードは NVIDIA Nemotron Open Model License を、GitHub のリポジトリ(重みを含まない)の `LICENSE` は NVIDIA Open Model License Agreement を挙げる。どちらが重みに効くかを、配布元は書いていない。DLMKit は重みを含まず、再配布もしない。利用者の手元で公開の safetensors を読むだけである。重みを使う人は、当てはまる条件を自分で確かめる必要がある。`tests/models/ports/references/` の参照のファイルは、配布元のネットワークがこの重みで出したロジットの要約(SHA-256、argmax のトークン、固定した座標の 32 個の値)と入力のトークンだけを持ち、重みもテンソルも持たない。

## 段 7(Diffusers と lm-evaluation-harness への橋渡し)で読んだもの

`dlmkit.integrations` は、上流のコードを写さず、その振る舞い(パイプラインが呼ぶもの、読むもの、要求の型)に合わせて書いた。`DLMKitScheduler`、`DiffusersSchedulerSampler`、`PipelineModel` の形は、設計の検証の試作(このプロジェクト自身のコード)の包みから移した。

| もの | 読んだもの | ライセンス | 根拠 |
|---|---|---|---|
| Diffusers(0.43.0) | `pipelines/llada2/pipeline_llada2.py` の `__init__` と `__call__`(ブロックのループ、ネットワークの呼び方、`step` に渡す引数、`transfer_index` の書き方、2つの補助メソッドの呼び方)、`schedulers/scheduling_block_refinement.py`、`scheduling_discrete_ddim.py`、`scheduling_entropy_bound.py` の `__init__`、`set_timesteps`、`step` の署名と出力、`configuration_utils.py` の `register_to_config`(設定から外した引数があると位置引数の名前がずれること) | Apache-2.0 | パッケージのメタデータと、リポジトリの `LICENSE` |
| lm-evaluation-harness(`lm-eval` 0.4.13) | `lm_eval/api/model.py`(`LM` の3つのリクエストのメソッドの約束、`CacheHook`、`_encode_pair` の空白の扱い)、`api/instance.py`、`evaluator.py` の `simple_evaluate`(`get_model_info` を結果の `config` に入れること、種)、`models/utils.py` の停止の文字列の扱い、`loggers/utils.py` の `add_tokenizer_info`、課題の設定の `dataset_path` と `dataset_kwargs` | MIT | パッケージに入った `LICENSE`(EleutherAI) |

テストは、Diffusers の `LLaDA2Pipeline` と組み込みのスケジューラーをそのまま動かし、harness の `simple_evaluate` を、テストの中で定義した小さな課題で動かす。どちらのコードもリポジトリには入れない。

## ネットワークを共有する公開モデル(LLaDA 1.5、DiffuCoder、Base の重み)で読んだもの

LLaDA 1.5 と DiffuCoder は、既存の移植のネットワークをそのまま使うので、新しいネットワークのコードは書いていない。足したのは、`PORTS` の名前、プリセット `diffucoder_config`(既存の `DreamSampler` の設定を変えたもの)、参照の記録とテストだけである。配布元のコードは、ファイルを既に読んだ兄弟のモデルのものと比べ(git の blob の id と差分)、違う箇所だけを読んだ。配布元のコードを動かしたのは、比較の参照の出力を作るためだけで、使い捨ての隔離した環境で行った(`docs/validation.md`)。読んだのは 2026 年 12 月 4 日である。

| もの | 読んだもの | ライセンス | 根拠 |
|---|---|---|---|
| LLaDA 1.5 の重みのリポジトリ(`GSAI-ML/LLaDA-1.5`、リビジョン `84346fd`) | `config.json`、safetensors、`README.md`(モデルカード)、`generation_config.json`、トークナイザーのファイル。`modeling_llada.py` は LLaDA-8B-Instruct と同じ blob、`configuration_llada.py` は最後の改行だけが違う(差分を読んだ) | MIT | Hub の API の `cardData.license` とモデルカード |
| LLaDA 1.5 の GitHub(`ML-GSAI/LLaDA-1.5`、コミット `70d7b73`) | `README.md`(推論は LLaDA-8B-Instruct の `generate.py` を使うとの記述)。リポジトリには README と画像だけがある | GitHub の API はライセンスを示していない | GitHub の API の応答 |
| LLaDA-8B-Base の重み(`GSAI-ML/LLaDA-8B-Base`、リビジョン `0f2787f`) | safetensors、`README.md`、トークナイザーのファイル。`modeling_llada.py`、`configuration_llada.py`、`config.json` は Instruct と同じ blob | MIT | Hub の API の `cardData.license` |
| Dream-v0-Base-7B の重み(`Dream-org/Dream-v0-Base-7B`、リビジョン `6572adb`) | safetensors、`README.md`、`generation_config.json`。`modeling_dream.py`、`configuration_dream.py`、`generation_utils.py`、トークナイザーのファイルは Instruct と同じ blob | Apache-2.0 | Hub の API の `cardData.license` |
| DiffuCoder の重みのリポジトリ(`apple/DiffuCoder-7B-Base` の `a2c3305`、`-Instruct` の `4fdd458`、`-cpGRPO` の `98bc42b`) | `config.json`、`generation_config.json`、`README.md`、トークナイザーのファイルと `chat_template.jinja`、safetensors の頭(Base は float16、ほかは bf16)。重みは cpGRPO だけをダウンロードした。`modeling_dream.py`、`configuration_dream.py`、`tokenization_dream.py` は Dream と同じ blob。`generation_utils.py` は Dream との差分(3 か所)を読んだ。`training_args.bin`(pickle)は開いていない | 重みは `apple-amlr`(Apple Machine Learning Research Model License)。コードのファイルは先頭に Dream の Apache-2.0 の記載がある | Hub の API の `cardData.license`、ファイルの先頭の記載 |
| DiffuCoder の GitHub(`apple/ml-diffucoder`、コミット `9f34510`) | `README.md`(推論の例と勧める設定)、`inference_demo.py`、`setup.py`(固定した transformers のコミット `acdbe627`)、`LICENSE` | Apple のサンプルコードのライセンス(`LICENSE`。GitHub の API は `NOASSERTION`) | リポジトリの `LICENSE` |
| Apple Machine Learning Research Model License の本文 | 全文 | — | DiffuCoder のリポジトリには本文が無いので、同じ名前のライセンスを置く Apple の別のリポジトリ(`apple/ml-fastvlm` の `LICENSE_MODEL`)で読んだ |
| transformers(コミット `acdbe627e323dbc822f21499fead789b439cf45b`、4.52.0.dev0) | DiffuCoder の参照の環境に入れただけで、コードは読んでいない | Apache-2.0 | リポジトリの `LICENSE` |

DiffuCoder の重みのライセンス(`apple-amlr`)は、使用を非商用の科学研究(実験、分析、試験)に限り、重みとその派生物(重みの変更、再学習、微調整で作ったもの)を配布するときは本文の写しと帰属の表示を求める。DLMKit は重みを配布せず、DiffuCoder のコードも含まない。参照のファイル(`tests/models/ports/references/diffucoder-7b-cpgrpo.*`)は、配布元のネットワークが出したロジットの要約と生成のトークンだけで、重みも派生のモデルも含まない。重みを読んで使う利用者は、このライセンスに従う(研究の目的に限る)。DLMKit の Apache-2.0 とは別の条件である。

## エコシステムとの対応(architecture.md の 11 節)で読んだもの

名前、署名、既定値と振る舞いを確かめるためだけに読んだ。コードは取り込んでいない。

| もの | 読んだもの | ライセンス | 根拠 |
|---|---|---|---|
| transformers(5.26.0) | `trainer.py` の `prediction_step`(評価の損失を計算する条件)、`utils/generic.py` の `find_labels`、`can_return_loss`、`can_return_tuple`、`loss/loss_utils.py` の `LOSS_MAPPING` と `ForCausalLMLoss` の署名、`modeling_utils.py` の `loss_type` と `loss_function`、`TrainingArguments.max_grad_norm` の既定値 | Apache-2.0 | パッケージのメタデータ |
| Diffusers(0.43.0) | `schedulers/scheduling_ddpm.py`(`add_noise`、`prediction_type`、`timesteps`)、テキストの3つのスケジューラーの `timesteps` と `add_noise` の有無、`DiscreteDDIMScheduler` の添字と `alpha` の対応、`configuration_utils.py` の `from_config`(`_class_name` の扱い)、`pipelines/ddpm/pipeline_ddpm.py` と `pipelines/llada2/pipeline_llada2.py` の `__call__` の引数 | Apache-2.0 | パッケージのメタデータと、リポジトリの `LICENSE` |
| Lightning(2.6.6) | `lightning/pytorch/callbacks/weight_averaging.py`(`WeightAveraging`、`EMAWeightAveraging` の引数とフック) | Apache-2.0 | パッケージのメタデータ |
| torch(2.15.0) | `torch/optim/_muon.py`(`Muon` の引数と、2 次元でないパラメータの扱い)、`torch/optim/swa_utils.py` の `AveragedModel` の `use_buffers` | 複合(Apache-2.0、BSD-3-Clause など) | パッケージのメタデータの `License-Expression` |
| LLaDA の `generate.py` と Dream の `generation_utils.py`(段 5 で読んだものと同じファイルの手元の写し。Dream は Base-7B のリポジトリのもの) | `generate` と `diffusion_generate` の引数の名前と既定値、`DreamGenerationConfig` の欄の名前 | 段 5 の表のとおり | 段 5 の表のとおり |

## 数式と、重みを持たない部品の出典

`dlmkit.functional`、`dlmkit.processes`、`dlmkit.schedules`、`dlmkit.parameterizations`、`dlmkit.objectives` は、DLMKit の以前の社内の試作(同じ作者による、このプロジェクト自身のコード)の版 v0.5.0 から移した。そのコードは論文の数式から書かれており、出典は各 docstring にある。離散拡散の数式の照合は [discrete-diffusion.md](discrete-diffusion.md) の 1 節に、読んだ論文と版とともにある。

| 部品 | 論文 |
|---|---|
| `MaskedDiffusion`、`SUBSParameterization`、`MDLMObjective`、`dlmkit.functional.masked` | Sahoo et al. (2024), "Simple and Effective Masked Diffusion Language Models", arXiv:2406.07524 |
| `UniformDiffusion`、`D3PMObjective`、`DiscreteTimeSampler`、`dlmkit.functional.interpolating` の事後分布と KL | Austin et al. (2021), "Structured Denoising Diffusion Models in Discrete State-Spaces", arXiv:2107.03006 |
| `ScoreEntropyObjective`、`LogScoreParameterization`、スコアの関数 | Lou, Meng, Ermon (2024), "Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution", arXiv:2310.16834。Ou et al., arXiv:2406.03736。Campbell et al. (2022), arXiv:2205.14987。Shi et al. (2024), arXiv:2406.04329 |
| `GaussianDiffusion`、`GaussianX0Objective`、`X0Parameterization`、`dlmkit.functional.gaussian` の事後分布 | Li et al. (2022), "Diffusion-LM Improves Controllable Text Generation"。Ho et al. (2020), "Denoising Diffusion Probabilistic Models" |
| `CosineGaussianSchedule` | Nichol & Dhariwal (2021) の cosine スケジュール(オフセットなし) |
| `LinearGaussianSchedule`、`VelocityParameterization`、速度の重み | Liu et al. (2023), "Flow Straight and Fast"。Lipman et al. (2023), "Flow Matching for Generative Modeling"。Salimans & Ho (2022) |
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

## 段 6(評価とデータ)で読んだもの

`dlmkit.evaluation` の採点器、指標、比較の規則と、`dlmkit.data` の詰め方の規則は、以前の実装(v0.5.0、このプロジェクト自身のコード)の `eval` パッケージ、`dlmkit.core.metrics`、レシピ(`recipes/mdlm_owt`、`recipes/sedd_owt`)から移した。課題の型、実行の関数、尤度の上界、数独の課題は、このプロジェクトで書いた。

| 部品 | 出典 |
|---|---|
| `masked_diffusion_nelbo` | Sahoo et al. (2024), arXiv:2406.07524 の連続時間の上界。Shi et al. (2024), arXiv:2406.04329。[discrete-diffusion.md](discrete-diffusion.md) の 6.5 と 6.7 |
| `SudokuInfilling` | Ye et al. (2024), "Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning", arXiv:2410.14157 の 4.2 節(データの形と指標。HTML 版を読んだ)。比べた別の慣習: Kim et al. (2025), "Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions", arXiv:2502.06768 の 4.2 節と付録 D.2(HTML 版)。配布元のリポジトリ `HKUNLP/diffusion-vs-ar` は README だけを読み、コードは読んでいない |
| `pack_documents` の規則 | Sahoo et al. (2024)(MDLM)、Lou et al. (2024)(SEDD)、Arriola et al. (2025)(BD3-LM)の規則を、以前の実装の監査の記録(配布元のコードを文として読んだもの)から引き継いだ。この段では配布元のコードを読んでいない |
| `truncate_and_pad` の規則 | Hu et al. (2026), "ELF: Embedded Language Flows" の規則を、以前の実装の監査の記録から引き継いだ |

### 採点器の重み

`GPT2_LARGE` が指す `openai-community/gpt2-large`(コミット `32b71b12589c2f8d625668d2335a01cac3249519`)の重みは、OpenAI の Modified MIT License で公開されている(以前の実装が確かめて記録したもの)。DLMKit は重みを含まず、配布しない。`load_scorer` は利用者の環境に、固定したコミットのファイルをダウンロードする。採点器で測った値を報告するときは、GPT-2 Large で測ったと書く。テストのデータ(`tests/golden/evaluation/scorer/`)の採点器は、以前の実装のテストと同じ形の、乱数の重みの小さなモデルで、GPT-2 Large の重みを含まない。

### 指すだけのデータセット

DLMKit はデータセットを含まず、配布しない。文書が名前を挙げるデータセットは次のとおりである。使う人がライセンスを確かめる。

| データセット | ライセンス | 根拠 |
|---|---|---|
| `Skylion007/openwebtext`(MDLM と SEDD の規則の説明) | CC0-1.0 | 以前の実装がデータセットのカードで確かめて記録したもの |
| Kaggle "1 million Sudoku games"(Park, 2016。Ye et al. が使った数独) | 未確認 | Kaggle のページの本文を読めなかった。Hub に公式の写しは見つからなかった |
| `fhyfhy/diffusion-vs-ar-hard-sudoku`(Hub) | other(カードは、元の集合ごとにライセンスが違うと書く) | Hub のデータセットのカード。内容と出所は確かめていない。DLMKit は固定しない |
| text8(Mahoney、`http://mattmahoney.net/dc/text8.zip`。`dlmkit.data` の text8 の関数と検証学習) | 未確認(英語版 Wikipedia の文章から作られたもの。配布元のページにライセンスの記載を見つけていない) | 検証学習は、Hub の写し `ardMLX/text8`(リビジョン `cd695c9411cfd56dbb576aa3f5c5d8e48547f3c3`。カードにライセンスの記載なし)を、内容が元のファイルと同じ SHA-256 であることを確かめてから読んだ。DLMKit は内容を含まない |
| `sapientinc/sudoku-extreme`(Hub、コミット `58942f96baeb572ca3127e2a9e9c70f330783d6b`。Wang et al. (2025) の HRM が公開した Sudoku-Extreme。公開値との比較に使った) | 記載なし | データセットのカードにも Hub の情報にもライセンスが無い。カードは、問題を数独の愛好家の集まり(tdoku のベンチマーク、enjoysudoku のフォーラム、Kaggle の集合)から集めたと書く。DLMKit は ID とリビジョンで指し、利用者の環境の git の管理外の `data/` にダウンロードするだけで、問題を配布しない。記録には、使った行の番号の SHA-256 だけを書く |
| `loubnabnl/humaneval_infilling`(Hub。`HumanEvalInfilling.from_hub()` の既定のコミット) | MIT | Hub のデータセットのカードの印と、元の `openai/human-eval-infilling` の `LICENSE` |
| d1 の `dataset/4x4_test_sudoku.csv`、`dataset/countdown_cd3_test.jsonl`、`dataset/4x4_sudoku_unique_puzzles.csv`(GitHub) | Apache-2.0(リポジトリの `LICENSE`) | リポジトリの `LICENSE`。ファイルごとの別のライセンスの記載は無い。DLMKit は固定せず、比較のスクリプトが固定したコミットのファイルを手元で読む |

## 数独の公開値との比較で読んだもの

`dlmkit.data` の `sudoku_symmetry`、`balanced_subset`、`SudokuCollator`、確信度の unmasking の `confidence="margin"`、`experiments/sudoku_validation/` は、次の論文の記述と、公開のコードを文として読んで書いた。コードは写していない(この比較の事前の登録と手順は [results/sudoku-validation.md](results/sudoku-validation.md))。

| 読んだもの | ライセンス | 読んだ範囲 |
|---|---|---|
| Helbling et al. (2026), "Flow Reasoning Models: Turning Flows Into Efficient Recurrent Reasoners", arXiv:2606.29150v3 | arXiv の論文 | PDF の本文、表 1、付録 A(データ、学習、基準の出どころ)と B |
| `github.com/helblazer811/Flow-Reasoning-Models`(コミット `eb13b400a28516be62f578526e75d38da58bf825`) | 記載なし(GitHub の API がライセンスを返さない) | `README.md`、`configs/sudoku.yaml`、`frm/datasets/sudoku.py`(部分集合の釣り合わせの規則と対称性の水増し)、`frm/datasets/loading.py`、`frm/config.py`、`frm/evaluate.py` と `frm/train.py` のデータの読み方の部分。ライセンスが無いので、規則を文として読むだけにした |
| Kim et al. (2025), "Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions", arXiv:2502.06768v3 | arXiv の論文 | PDF の 4 節、表 2 と 5、付録 D(top probability と top probability margin、明かす数の選び方、数独の学習と推論の設定) |
| `github.com/JaeyeonKim01/PUMA`(コミット `2f97f872176dbdb4ebddfd17861bae176ac1c2f4`。Kim et al. の後続の研究) | 記載なし | `README.md`(数独のデータの置き場所)、`yaml_files/sudoku_baseline.yaml`、`data/preprocess_sudoku.py` の始めの部分。Kim et al. の数独のデータの出所を探すために読んだ |
| `github.com/sapientinc/HRM`(コミット `ac15626f8db096a63c775b84c9dc868776a6feda`) | Apache-2.0 | `dataset/build_sudoku_dataset.py` の部分集合と水増しの引数と、`shuffle_sudoku` の注釈(帯と行の並べ替え) |
| Hub の `sapientinc/sudoku-extreme` のデータセットのカード(コミット `58942f96baeb572ca3127e2a9e9c70f330783d6b`) | 記載なし | 出所(tdoku のベンチマーク、enjoysudoku のフォーラム)、分割、列、`rating` の意味、使い方の指針 |

## 評価の課題の追加で読んだもの

課題の慣習を確かめるために、次の論文と配布元のコードを読んだ。コードは読むだけで写していない。振る舞い(プロンプトの文字列、答えの読み方、採点の規則)を書き出し、DLMKit の書き方で実装した。指示文の文字列は慣習そのもの(同じ文字列でなければ同じ慣習にならない)なので、同じ文字列を持つ。答えを読む正規表現も、慣習の答えの読み方そのものとして同じ型を書いた。

| 読んだもの | ライセンス | 使い方 |
|---|---|---|
| GitHub `dllm-reasoning/d1` のコミット `faf85d6dcea40477c722c467023c73b08a46cb82`: `eval/sudoku.py`、`eval/countdown.py`、`eval/gsm8k.py`、`eval/parsers.py`、`eval/parse_and_get_acc.py`、`eval/eval.py`、`eval/generate.py`、`eval/run_eval.sh`、`diffu-grpo/data_utils.py` | Apache-2.0(リポジトリの `LICENSE`) | `sudoku_4x4_prompted`、`countdown_prompted` の指示文、プロンプトの作り方、答えの読み方、採点、評価の設定。データのファイル(`dataset/`)と公開の生成(`eval/eval_baselines/`)は、比較の手元の実行に、git の管理外の `data/` へ固定したコミットから取って使い、リポジトリに入れない |
| Zhao et al. (2025), arXiv:2504.12216(d1)の HTML 版 | arXiv | 評価の設定と表 1 の値 |
| GitHub `DreamLM/Dream` のコミット `31f94a60d187e3fd481fee3bbc2c732eb94a879c`: `eval/eval_planning.py`、`eval/eval_dream_gen_planning.sh`、`eval/sudoku_metric.py`、`eval/cd_metric.py`、`eval/data/` の形 | Apache-2.0 | 数独の慣習の表の Dream 7B の行(実装していない) |
| GitHub `sapientinc/HRM` のコミット `ac15626f8db096a63c775b84c9dc868776a6feda` の `dataset/build_sudoku_dataset.py`、Hub の `sapientinc/sudoku-extreme`(コミット `58942f96baeb572ca3127e2a9e9c70f330783d6b`)のカード | リポジトリは Apache-2.0。データセットはカードにライセンスの記載が無い | 数独の慣習の表の Sudoku-Extreme の行(データの形) |
| Fried et al. (2022), arXiv:2204.05999(InCoder)の PDF の 4.1 節。Gong et al. (2024), arXiv:2410.17891(DiffuLLaMA)の HTML 版 | arXiv | `humaneval_infilling` の作り方と指標 |
| GitHub `openai/human-eval-infilling` のコミット `88062ff9859c875d04db115b698ed4b0f0395170` の `data/HumanEval-SingleLineInfilling.jsonl.gz` | MIT | Hub の写しと行が等しいことの確認(手元の `data/` で。リポジトリに入れない)。コード(`human_eval_infilling/`)は読んでいない |

## 以前の実装との比較に使う公開の重み

`tests/golden/published/manifest.json` は、以前の実装(v0.5.0)が次の公開の重みで計算した出力を記録する。重みと、出力のテンソルは、リポジトリに入れず、配布しない。マニフェストには、ファイルの出所と SHA-256、入力のトークン、出力の要約(argmax のトークン、いくつかの値、サンプルのトークン)だけを書く。ライセンスは、以前の実装が重みを読み込むときに確かめて記録したものである。T5-small だけは、この作業で確かめた。

| 重み | ライセンス | 根拠 |
|---|---|---|
| `kuleshov-group/mdlm-owt`(`d0958fa`) | Apache-2.0 | Hub のモデルカードの `license` |
| `louaaron/sedd-small`(`bf0d9f7`) | MIT | 重みのリポジトリにライセンスの記載が無く、配布元のプロジェクト(`louaaron/Score-Entropy-Discrete-Diffusion`)のライセンスに従うと所有者が判断した |
| `kuleshov-group/sedd-noeos-owt`(`96e0118`) | Apache-2.0 | Hub のモデルカードの `license` |
| `embedded-language-flows/ELF-B-owt-torch`(`146f841`) | MIT | 重みのリポジトリにライセンスの記載が無く、配布元のプロジェクト(`lillian039/ELF`)のライセンスに従うと所有者が判断した |
| `google-t5/t5-small`(`df1b051`) | Apache-2.0 | Hub のモデルカードの `license`(2026 年 12 月に、Hub の API で、`main` の先頭が `df1b051` であることと合わせて確かめた) |
