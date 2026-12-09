# DLMKit

[English](../README.md)(英語版を正とする) · [文書のサイト](https://nishide-dev.github.io/dlmkit/)(英語)

**拡散言語モデルを、差し替えられる部品から、Hugging Face のエコシステムの上で組み立てる。**

DLMKit は、離散(マスク、一様)と連続(ガウス、埋め込み空間)の拡散言語モデルのための PyTorch のライブラリである。手法は部品(前向きの過程、ネットワーク、パラメータ化、目的関数)の組み合わせで、それを1つの transformers の `PreTrainedModel` に収める。そのため、ほかを固定したまま部品を1つだけ1行で差し替えられ、保存と読み込み、Hub、PEFT、量子化、`device_map` が、ほかの transformers のモデルと同じように使える。新しい手法を学習から試したい研究者と、公開されている拡散言語モデルを、明示的で再現できるサンプリングで動かし、追加学習し、評価したい人のためのものである。

## 特徴

- **部品を差し替えられる1つのモデル。** `DiffusionLanguageModel` は部品を1つの `config.json` で持ち、損失を `forward` の中で計算する。`model.swap(...)` で部品を1つ替えると、保存する設定もそれに従う。プリセットは MDLM、SEDD、ELF、ブロック拡散(BD3-LMs)を作る。[Model structure](concepts/model.md)
- **配布元のコードを動かさずに読む公開モデル。** `from_pretrained` と `load_published` は、配布元の safetensors を、DLMKit の側で書いたネットワークの移植に読む。LLaDA、Dream、DiffuCoder、Nemotron-Labs-Diffusion(ネットワークだけ)、BD3-LM のチェックポイントである。`convert_checkpoint` は、公開の MDLM、SEDD、ELF の重みを読む。[Ports of published models](models/index.md)
- **モデルの外のサンプラー。** マスクと補間の祖先サンプリング、確信度による unmasking、ブロック拡散、SEDD の解析的なサンプラー、ガウスの祖先サンプリングと確率流の ODE、ELF のもの、LLaDA と Dream のルーチン。どれも `torch.Generator` を明示して受け取る。`model.generate` はプリセットの既定のサンプラーに呼び出しを渡す。Diffusers のスケジューラーの形をした1ステップの形は、汎用のループの下で同じトークンを出す。[Samplers](concepts/samplers.md)
- **使い慣れた道具での学習。** 素の PyTorch のループ、transformers の `Trainer`(派生させない)、Lightning のモジュール `DiffusionLanguageModule` のどれでも学習でき、ステップごとの種、重みの移動平均、学習の再開、決まった間隔での評価を備える。LoRA は PEFT で使う。[Data and training](concepts/data-and-training.md)
- **数値がどう出たかを記録する評価。** `evaluate` は、指標を、サンプラー、モデルを呼んだ回数、種、モデル、ライブラリの版とともに記録する。マスクとブロックの拡散、サンプラーの有限ステップの連鎖、スコアを出力するモデルについての尤度の上界、固定した GPT-2 Large の採点器による生成パープレキシティ、数独、Countdown、HumanEval の穴埋めなどの課題がある。[Evaluation](concepts/evaluation/index.md)
- **エコシステムへの橋渡し。** DLMKit のサンプラーを Diffusers の `LLaDA2Pipeline` のスケジューラーとして使え、Diffusers のテキストのスケジューラーで DLMKit のモデルを回せ、lm-evaluation-harness のためのモデルのクラスがある。[Integrations](concepts/integrations.md)
- **自分の部品。** 過程、パラメータ化、目的関数、サンプラーを登録した部品として書き、ネットワークを transformers のモデルとして書ける。それらを持つモデルは、コードとともに transformers の custom code の仕組みで共有できる。[Try a new method from training](guides/new-method.md)

## インストール

DLMKit には Python 3.11 以上が要る。パッケージの索引には置いていないので、Git のリポジトリからリリースのタグを指定して入れる。

```bash
pip install "dlmkit @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.7"
pip install "dlmkit[accelerate,peft] @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.7"
```

必須の依存は torch、transformers、safetensors、huggingface_hub である。任意の機能は extra で、使う時にだけ import する: `accelerate`(transformers の `Trainer`、`device_map`)、`lightning`、`peft`、`datasets`、`diffusers`、`lm-eval`。それぞれで何が使えるかは [Installation](index.md#installation) にある。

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

[LLaDA and Dream](models/llada-and-dream.md#generation) が、この例の続き(トークナイザー、チャットのテンプレート、生成)を示す。

## 文書

文書は https://nishide-dev.github.io/dlmkit/ に公開している(英語)。同じページが [docs/](index.md) にある。

| 内容 | 場所 |
|---|---|
| インストール、対応する版、最初の例 | [Get started](index.md) |
| 新しい手法を試す: 部品を書き、学習し、評価し、共有する | [Try a new method from training](guides/new-method.md) |
| トークンのほかの入力による条件付け | [Train a conditional method](guides/conditioning.md) |
| 部品を1つ替え、変種を公平に比べる | [Swap one component](guides/swap-a-component.md) |
| 設計とその理由 | [Concepts](concepts/index.md) |
| 公開モデルと、その重みの読み込み | [Models](models/index.md)、[Loading weights](models/loading.md) |
| 課題、尤度の上界、記録 | [Evaluation](concepts/evaluation/index.md) |
| 何を何と比べたか、確かめていないこと | [Validation](validation.md) |
| DLMKit と、読める重みとデータのライセンス | [Licensing](licensing.md) |
| 各版の内容 | [リリースノート](releases/README.md) |

## 現在の状態と今後

DLMKit はアルファである。今のリリースは 0.2.7 で([リリースノート](releases/v0.2.7.md)、英語)、API はこの後の 0.x のリリースで変わりうる。文書で「照合済み」というのは、記録した参照か、配布元のネットワークやルーチンと、決めた条件の下で比べたという意味である。CI は CPU で、部品、ネットワーク、サンプラーが、小さなモデルで記録した参照の出力を再現することを確かめる。公開のチェックポイントの多くについて、移植を配布元のネットワークと(LLaDA と Dream では生成のルーチンとも)、公開の重みを使って手元で比べた。[Validation](validation.md) が、それぞれの比較、それが対象とするチェックポイント、確かめていないことを挙げる。

今後の方向:

- キャッシュした確定済みの接頭を使うブロックの復号。Nemotron-Labs-Diffusion の生成のルーチンに要る。
- 利用者が書く構造を持つ手法のための、公開の部品(2つの流れの状態、拡散の時刻を持たない手法など)。
- 学習の損失を、バッチをまたいでトークンで重み付けする選択肢(検討中)。
- リポジトリの公開。

## 対応する版

Python 3.11 以上、torch 2.7 以上、transformers 5.18.0 以上。extra の下限と CI が確かめることは [Supported versions](index.md#supported-versions) にある。

## 開発

開発に加わるときは [Development](development.md) から始める。uv によるリポジトリの準備、コミット前の確認、テスト(文書のコード例を含む)、文書のサイトの作り方がある。

## ライセンス

Apache-2.0。[LICENSE](../LICENSE) を参照。DLMKit が読める重みには、それぞれのライセンスがある(DiffuCoder のものは非商用の研究に限る)。[Licensing](licensing.md) を参照。
