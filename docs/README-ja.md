<div align="center">

<h1 align="center"><img src="assets/logo/wordmark.svg" alt="DLMKit" width="495"></h1>

**Hugging Face のエコシステムを土台にした、拡散言語モデルのための PyTorch ライブラリ。**

[ドキュメント](https://nishide-dev.github.io/dlmkit/)
· [はじめに](index.md)
· [モデル](models/index.md)
· [検証](validation/overview.md)
· [English](../README.md)

[<img src="assets/readme/python.svg" alt="Python: 3.11+" width="134" height="22">](#対応バージョン)
[<img src="assets/readme/built-on.svg" alt="Built on: PyTorch + transformers" width="324" height="22">](#対応バージョン)
[<img src="assets/readme/license.svg" alt="License: Apache-2.0" width="188" height="22">](../LICENSE)
[<img src="assets/readme/status.svg" alt="Status: alpha" width="144" height="22">](releases/README.md)

<p><img src="assets/readme/band.svg" alt="" width="100%"></p>

</div>

DLMKit は、離散拡散(マスク型、一様型)と連続拡散(ガウス型、埋め込み空間型)の言語モデルを扱う。ネットワークは transformers の `PreTrainedModel` である。拡散の手法は、前向き過程、パラメータ化、目的関数を組み合わせたオブジェクトとしてモデルの外に置く。モデルの保存と読み込みの API や各種の連携機能は transformers のものを使う。PEFT、量子化、`device_map` も、対応している範囲で使える。検証した内容は [Validation](validation/overview.md) を参照。

新しい手法を学習から試したい研究者と、公開されている拡散言語モデルを、再現可能なサンプリングのもとで動かし、ファインチューニングし、評価したい人に向けたライブラリである。

この README は英語版を正とする。ドキュメントは英語で書いている。

## 特徴

- **モデルと手法を分けて持つ。** ネットワークは transformers のモデルである。手法はその外に置き、過程、パラメータ化、目的関数からなる。`mdlm_method` などの関数はモデルの族ごとの手法を返し、`DiffusionMethod` には3つの部品を自分で選んで渡す。[Models and methods](concepts/methods.md)
- **リモートコードなしで公開モデルを読み込める。** LLaDA、Dream、DiffuCoder、Nemotron-Labs-Diffusion、DiffusionGemma(テキストのみ)、FLUNG、BD3-LMs、Nemotron-Labs-Sigma、MDLM、SEDD、ELF、UDLM、Duo の重みを、配布元のリモートコードを実行せずに読み込む。多くは、公開されている形のまま transformers の `AutoModel.from_pretrained` で読み込める。[Ports of published models](models/index.md)
- **サンプラーはモデルの外に置く。** 各サンプラーは自分のループを持ち、乱数はすべて渡された乱数生成器から引く。LLaDA、Dream、Nemotron-Labs-Diffusion、Nemotron-Labs-Sigma、FLUNG のモデルには、配布元のサンプラーを動かす `generate` もある。DiffusionGemma の `generate` は transformers のものである。[Samplers](concepts/samplers.md)
- **使い慣れたツールで学習できる。** 素の学習ループでは `method.loss(model, batch)` が損失になる。transformers の `Trainer` と Lightning では、`DiffusionTrainer` と `DiffusionModule` が同じモデルと手法を学習する。[Data and training](concepts/data-and-training.md)
- **評価では数値の出どころを記録する。** 評価結果には、サンプラー、シード、ライブラリのバージョンなど、その結果を出したときの条件が残る。評価タスクには尤度のバウンドも含まれる。[Evaluation](concepts/evaluation/index.md)
- **lm-evaluation-harness と連携できる。** lm-evaluation-harness で DLMKit のモデルを評価できる。[Integrations](concepts/integrations.md)
- **自作の部品を組み込める。** 過程、目的関数、サンプラー、ネットワークは、どれも普通のクラスとして新しく書ける。[Try a new method from training](guides/new-method.md)

## インストール

Python 3.11 以上が必要である。Git リポジトリからリリースタグを指定してインストールする。

```bash
pip install "dlmkit-torch @ git+https://github.com/nishide-dev/dlmkit.git@v0.5.1"
pip install "dlmkit-torch[accelerate,peft] @ git+https://github.com/nishide-dev/dlmkit.git@v0.5.1"
```

配布物の名前は `dlmkit-torch` で、import するときの名前は `dlmkit` である。

0.5.1 のリリースのワークフローは、PyPI へのアップロードも試みる。[プロジェクトのページ](https://pypi.org/project/dlmkit-torch/)に DLMKit が載った後は、次のコマンドでもインストールできる。

```bash
uv add dlmkit-torch                          # in a uv project
pip install dlmkit-torch                     # or with pip
pip install "dlmkit-torch[accelerate,peft]"  # with extras
```

Linux では、PyPI の torch は CUDA 版で、一緒に入るライブラリと合わせて数 GB ある。CPU 版など別のビルドを使うときは、先に [PyTorch のインデックス](https://pytorch.org/get-started/locally/)から torch を入れるか、uv のプロジェクトで [torch のインデックス](https://docs.astral.sh/uv/guides/integration/pytorch/)を設定する。

オプションの機能は extra で追加する。extra には `accelerate`、`lightning`、`peft`、`datasets`、`lm-eval`、`mauve` があり、それぞれで使えるようになる機能は [Installation](index.md#installation) に書いてある。extra `mauve` が入れる `mauve-text` のライセンスは GPL-3.0 である([Licensing](licensing.md#optional-dependencies))。

## クイックスタート

小さな MDLM のモデルと手法を作り、1ステップ学習して1回サンプリングする例である。CPU で数秒で終わり、何もダウンロードしない。

```python
import torch

from dlmkit.methods import mdlm_method
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.objectives import MDLMObjective
from dlmkit.samplers import ConfidenceUnmaskingSampler
from dlmkit.schedules import UniformTimeSampler

# The network of MDLM at a tiny size: a transformers model.
config = MDLMConfig(
    vocab_size=64, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16, model_length=16
)
model = MDLM(config)

# The method, outside the model: masked diffusion, the SUBS parameterization
# and the MDLM objective, here with a time sampler of our own choice. Without
# objective=, mdlm_method uses MDLM's own settings.
time_sampler = UniformTimeSampler(low_discrepancy=False)
objective = MDLMObjective(time_sampler)
method = mdlm_method(mask_token_id=63, objective=objective)

# One training step.
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
batch = {"input_ids": torch.randint(0, 63, (4, 16))}
generator = torch.Generator().manual_seed(0)
output = method.loss(model, batch, generator=generator)
loss = output.loss
loss.backward()
optimizer.step()

# Sample with an explicit generator; the prompt stays fixed.
model.eval()
sampler = ConfidenceUnmaskingSampler(num_steps=8)
prompt = batch["input_ids"][:2, :4]
generator = torch.Generator().manual_seed(0)
out = sampler.sample(
    model, method=method, prompt_ids=prompt, seq_len=16, generator=generator
)
print(out.tokens.shape, out.nfe)  # torch.Size([2, 16]) 8
```

公開モデルは Hub のリポジトリから読み込む。この例では、出力を公開元と比べたリビジョンを指定する。次の例は、bfloat16 の LLaDA-8B-Instruct の重みを約 16 GB ダウンロードする。

```python downloads
import torch
from transformers import AutoModel, PreTrainedTokenizerFast

import dlmkit.models  # registers DLMKit's classes with AutoModel

# DLMKit's own LLaDAModelLM reads the published safetensors; the publisher's
# code is not run.
repository = "GSAI-ML/LLaDA-8B-Instruct"
revision = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
model = AutoModel.from_pretrained(repository, revision=revision, dtype=torch.bfloat16)
model.to("cuda").eval()

tokenizer = PreTrainedTokenizerFast.from_pretrained(repository, revision=revision)
messages = [{"role": "user", "content": "What is the capital of France?"}]
prompt = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=False
).to(model.device)

# The publisher's sampler, with its default settings.
tokens = model.generate(prompt, max_new_tokens=128)
print(tokenizer.decode(tokens[0, prompt.shape[1] :], skip_special_tokens=True))
```

この例には GPU が必要で、この形ではまだ実行していない。記録した LLaDA の生成(その1つは既定の設定で、似たプロンプト)では、`generate` が公開元のルーチンと同じトークンを返した([根拠](validation/published-ports.md#evidence-llada-8b-instruct))。読み込める公開モデルの一覧は [Loading weights](models/loading.md#known-checkpoints) にあり、それぞれの手法、サンプラー、`generate` の呼び方を示している。`generate` のないモデルでは、サンプラーを使って生成する。

## ドキュメント

ドキュメントは https://nishide-dev.github.io/dlmkit/ で公開している(英語)。同じページは [docs/](index.md) にもある。

| 内容 | 参照先 |
|---|---|
| インストール、対応バージョン、最初の例 | [Get started](index.md) |
| ガイド: 新しい手法を学習から試す、条件付け、部品を1つ差し替える | [New method](guides/new-method.md)、[Conditioning](guides/conditioning.md)、[Swap one component](guides/swap-a-component.md) |
| ガイド: 学習、保存、サンプリング、評価をモデルの族ごとに | [Train and sample a model](guides/train-and-sample.md) |
| 設計とその理由 | [Concepts](concepts/index.md)、[Models and methods](concepts/methods.md) |
| 公開モデルと重みの読み込み | [Models](models/index.md)、[Loading weights](models/loading.md) |
| 評価タスク、尤度のバウンド、記録 | [Evaluation](concepts/evaluation/index.md) |
| 何を何と比較したか、何が未検証か | [Validation](validation/overview.md) |
| DLMKit 本体と、DLMKit が読み込む重みとデータのライセンス | [Licensing](licensing.md) |
| 各バージョンの内容 | [リリースノート](releases/README.md) |

## 対応バージョン

Python 3.11 以上、torch 2.7 以上、transformers 5.24.0 以上。各 extra の下限バージョンと、CI で確認している内容は [Supported versions](index.md#supported-versions) を参照。

## 開発

uv を使った環境構築、コミットのたびに行うチェック、テスト、ドキュメントサイトのビルドについては [Development](development.md) を参照。

## ライセンス

Apache-2.0([LICENSE](../LICENSE))。DLMKit で読み込める重みにはそれぞれのライセンスがあり、DiffuCoder の重みは非商用の研究用途に限られる。詳しくは [Licensing](licensing.md) を参照。
