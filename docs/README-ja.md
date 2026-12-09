# DLMKit

[English](../README.md)(英語版を正とする) · [文書のサイト](https://nishide-dev.github.io/dlmkit/)(英語)

**差し替えられる部品で組み立てる拡散言語モデルを、Hugging Face のエコシステムの上で。**

DLMKit は、離散(マスク、一様)と連続(ガウス、埋め込み空間)の拡散言語モデルのための PyTorch のライブラリである。手法は、前向きの過程、ネットワーク、目的関数などの部品の組み合わせで、ほかを固定したまま部品を1つだけ1行で差し替えられる。組み立てたモデルは transformers の `PreTrainedModel` で、その保存と読み込みの API と連携の仕組みを使う。PEFT、量子化、`device_map` も、対応する範囲で使える。何を確かめたかは [Validation](validation.md) にある。新しい手法を学習から試したい研究者と、公開されている拡散言語モデルを再現できるサンプリングで動かし、追加学習し、評価したい人のためのライブラリである。

## 特徴

- **部品を差し替えられる1つのモデル。** 1つの `config.json` が手法の全体を表し、`model.swap(...)` で部品を1つ替えると、保存する設定もそれに従う。[Model structure](concepts/model.md)
- **配布元のコードを動かさない公開モデルの読み込み。** LLaDA、Dream、DiffuCoder、Nemotron-Labs-Diffusion、BD3-LMs、MDLM、SEDD、ELF の重みを、配布元のコードを動かさずに DLMKit 自身のネットワークに読む。[Ports of published models](models/index.md)
- **モデルの外のサンプラー。** サンプラーはループを自分で持ち、乱数をすべて渡された生成器から引く。[Samplers](concepts/samplers.md)
- **使い慣れた道具での学習。** 損失を `forward` の中で計算するので、素のループでも、transformers の `Trainer` でも、Lightning のモジュールでも、同じモデルを学習できる。[Data and training](concepts/data-and-training.md)
- **数値がどう出たかを記録する評価。** 評価の結果は、サンプラー、種、ライブラリの版など、それを出した条件を持ち、課題には尤度の上界も含まれる。[Evaluation](concepts/evaluation/index.md)
- **エコシステムへの橋渡し。** DLMKit のサンプラーを Diffusers の `LLaDA2Pipeline` のスケジューラーとして使え、lm-evaluation-harness で DLMKit のモデルを評価できる。[Integrations](concepts/integrations.md)
- **自分の部品。** 新しい過程、目的関数、サンプラー、ネットワークは普通のクラスとして書け、それを持つモデルはコードとともに共有できる。[Try a new method from training](guides/new-method.md)

## インストール

DLMKit には Python 3.11 以上が要る。パッケージの索引には置いていないので、Git のリポジトリからリリースのタグを指定して入れる。

```bash
pip install "dlmkit @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.9"
pip install "dlmkit[accelerate,peft] @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.9"
```

任意の機能は extra で入れる: `accelerate`、`lightning`、`peft`、`datasets`、`diffusers`、`lm-eval`。それぞれで何が使えるかは [Installation](index.md#installation) にある。

## 使い方の例

小さな MDLM のモデルを、プリセットから作って部品を1つ差し替え、1ステップ学習して、サンプリングする。CPU で数秒で動き、何もダウンロードしない。

```python
import torch

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.samplers import ConfidenceUnmaskingSampler
from dlmkit.schedules import UniformTimeSampler

# MDLM at a tiny size: a DDiT network, masked diffusion, the SUBS
# parameterization and the MDLM objective, in one transformers model.
model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)

# A variant: swap exactly one component (here the objective's time sampler);
# the configuration that save_pretrained writes follows.
model.swap(objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False)))

# One training step: the loss is computed inside forward.
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
batch = torch.randint(0, 63, (4, 16))
model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss.backward()
optimizer.step()

# Sample outside the model, with an explicit generator; the prompt stays fixed.
out = model.generate(
    sampler=ConfidenceUnmaskingSampler(num_steps=8),
    prompt_ids=batch[:2, :4],
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
print(out.tokens.shape, out.nfe)  # torch.Size([2, 16]) 8
```

公開モデルは、名前を指定して固定したリビジョンで読む。これは重みをダウンロードする(bfloat16 の LLaDA-8B-Instruct で約 16 GB)。

```python downloads
import torch

from dlmkit.models import load_published

# DLMKit's port of LLaDA's network reads the published safetensors; the
# publisher's code is not run.
model = load_published("llada-8b-instruct", dtype=torch.bfloat16)
print(model.checkpoint_origin)  # the commit read, and whether it is verified
```

[LLaDA and Dream](models/llada-and-dream.md#generation) が、この例を生成まで続ける。

## 文書

文書は https://nishide-dev.github.io/dlmkit/ に公開している(英語)。同じページが [docs/](index.md) にある。

| 内容 | 場所 |
|---|---|
| インストール、対応する版、最初の例 | [Get started](index.md) |
| ガイド: 新しい手法を学習から試す、条件付け、部品を1つ替える | [New method](guides/new-method.md)、[Conditioning](guides/conditioning.md)、[Swap one component](guides/swap-a-component.md) |
| 設計とその理由 | [Concepts](concepts/index.md) |
| 公開モデルと、その重みの読み込み | [Models](models/index.md)、[Loading weights](models/loading.md) |
| 課題、尤度の上界、記録 | [Evaluation](concepts/evaluation/index.md) |
| 何を何と比べたか、確かめていないこと | [Validation](validation.md) |
| DLMKit と、読める重みとデータのライセンス | [Licensing](licensing.md) |
| 各版の内容 | [リリースノート](releases/README.md) |

## 状態とロードマップ

DLMKit はアルファである。今のリリースは 0.2.9 で([リリースノート](releases/v0.2.9.md)、英語)、API はこの後の 0.x のリリースで変わりうる。何を何と比べたか、何を確かめていないかは [Validation](validation.md) にある。

今後の方向:

- Nemotron-Labs-Diffusion の生成のルーチンの検証。`main` では、そのルーチンはサンプラー(`NemotronDiffusionSampler`。確定済みのプレフィックスのキャッシュは任意)として存在するが、配布元の出力と照らして確かめてはいない。
- 利用者が書く構造を持つ手法のための、公開の部品の検討。2つの流れの状態や、拡散の時刻を持たない手法をどう表すかを含む。
- 学習の損失を、バッチをまたいでトークンで重み付けする選択肢(検討中)。
- リポジトリの公開。

## 対応する版

Python 3.11 以上、torch 2.7 以上、transformers 5.18.0 以上。extra の下限と CI が確かめることは [Supported versions](index.md#supported-versions) にある。

## 開発

[Development](development.md) に、uv での準備、コミット前の確認、テスト、文書のサイトの作り方がある。

## ライセンス

Apache-2.0。[LICENSE](../LICENSE) を参照。DLMKit が読める重みには、それぞれのライセンスがある(DiffuCoder のものは非商用の研究に限る)。[Licensing](licensing.md) を参照。
