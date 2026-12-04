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

## 以前の実装との比較に使う公開の重み

`tests/golden/published/manifest.json` は、以前の実装(v0.5.0)が次の公開の重みで計算した出力を記録する。重みと、出力のテンソルは、リポジトリに入れず、配布しない。マニフェストには、ファイルの出所と SHA-256、入力のトークン、出力の要約(argmax のトークン、いくつかの値、サンプルのトークン)だけを書く。ライセンスは、以前の実装が重みを読み込むときに確かめて記録したものである。T5-small だけは、この作業で確かめた。

| 重み | ライセンス | 根拠 |
|---|---|---|
| `kuleshov-group/mdlm-owt`(`d0958fa`) | Apache-2.0 | Hub のモデルカードの `license` |
| `louaaron/sedd-small`(`bf0d9f7`) | MIT | 重みのリポジトリにライセンスの記載が無く、配布元のプロジェクト(`louaaron/Score-Entropy-Discrete-Diffusion`)のライセンスに従うと所有者が判断した |
| `kuleshov-group/sedd-noeos-owt`(`96e0118`) | Apache-2.0 | Hub のモデルカードの `license` |
| `embedded-language-flows/ELF-B-owt-torch`(`146f841`) | MIT | 重みのリポジトリにライセンスの記載が無く、配布元のプロジェクト(`lillian039/ELF`)のライセンスに従うと所有者が判断した |
| `google-t5/t5-small`(`df1b051`) | Apache-2.0 | Hub のモデルカードの `license`(2026 年 12 月に、Hub の API で、`main` の先頭が `df1b051` であることと合わせて確かめた) |
