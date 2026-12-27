# DLMKit

[English](../README.md)(英語版を正とする) · [ドキュメント](https://nishide-dev.github.io/dlmkit/)(英語)

**Hugging Face のエコシステム上で、差し替えられる部品から拡散言語モデルを組み立てる。**

DLMKit は、離散拡散(マスク型、一様型)と連続拡散(ガウス型、埋め込み空間型)の言語モデルを扱う PyTorch ライブラリである。ネットワークは transformers の `PreTrainedModel` である。拡散の手法は、前向き過程、パラメータ化、目的関数を組み合わせたオブジェクトとしてモデルの外に置き、ほかの部品はそのままに、1つの部品だけを1行で差し替えられる。モデルの保存と読み込みの API や各種の連携機能は transformers のものを使う。PEFT、量子化、`device_map` も、対応している範囲で使える。検証した内容は [Validation](validation/overview.md) を参照。
新しい手法を学習から試したい研究者と、公開されている拡散言語モデルを、再現可能なサンプリングのもとで動かし、ファインチューニングし、評価したい人に向けたライブラリである。

## 特徴

- **モデルと手法を分け、部品を1つずつ差し替えられる。** 手法はモデルの外に置く。`method.swap(...)` は部品を1つ差し替え、`method.bind(model)` は手法とモデルが合うかを確かめる。[Models and methods](concepts/methods.md)
- **リモートコードなしで公開モデルを読み込める。** LLaDA、Dream、DiffuCoder、Nemotron-Labs-Diffusion、DiffusionGemma(テキストのみ)、FLUNG 8B、BD3-LMs、Nemotron-Labs-Sigma、MDLM、SEDD、ELF、UDLM、Duo の重みを、配布元のリモートコードを実行せずに読み込む。多くは、公開されている形のまま transformers の `AutoModel.from_pretrained` で読み込める。[Ports of published models](models/index.md)
- **サンプラーはモデルの外に置く。** 各サンプラーは自分のループを持ち、乱数はすべて渡された乱数生成器から引く。[Samplers](concepts/samplers.md)
- **使い慣れたツールで学習できる。** 素の学習ループでは `method.loss(model, batch)` が損失になる。transformers の `Trainer` と Lightning では、`DiffusionTrainer` と `DiffusionModule` が同じモデルと手法を学習する。[Data and training](concepts/data-and-training.md)
- **評価では数値の出どころを記録する。** 評価結果には、サンプラー、シード、ライブラリのバージョンなど、その結果を出したときの条件が残る。評価タスクには尤度のバウンドも含まれる。[Evaluation](concepts/evaluation/index.md)
- **エコシステムと連携できる。** DLMKit のサンプラーは Diffusers の `LLaDA2Pipeline` のスケジューラーとして使える。また、lm-evaluation-harness で DLMKit のモデルを評価できる。[Integrations](concepts/integrations.md)
- **自作の部品を組み込める。** 過程、目的関数、サンプラー、ネットワークは、どれも普通のクラスとして新しく書ける。[Try a new method from training](guides/new-method.md)

## インストール

Python 3.11 以上が必要である。DLMKit はパッケージインデックスには公開していないので、Git リポジトリからリリースタグを指定してインストールする。

```bash
pip install "dlmkit @ git+https://github.com/nishide-dev/dlmkit.git@v0.3.0"
pip install "dlmkit[accelerate,peft] @ git+https://github.com/nishide-dev/dlmkit.git@v0.3.0"
```

このページとドキュメントの例は、まだリリースしていない開発版のものである。`v0.3.0` には `dlmkit.methods` がないので、これらの例は動かない。例を動かすには、開発版(リポジトリの既定のブランチ)をインストールする。

```bash
pip install "dlmkit @ git+https://github.com/nishide-dev/dlmkit.git"
```

オプションの機能は extra で追加する。extra には `accelerate`、`lightning`、`peft`、`datasets`、`diffusers`、`lm-eval`、`mauve` があり、それぞれで使えるようになる機能は [Installation](index.md#installation) に書いてある。extra `mauve` が入れる `mauve-text` のライセンスは GPL-3.0 である([Licensing](licensing.md#optional-dependencies))。

## クイックスタート

小さな MDLM のモデルと手法を作り、部品を1つ差し替えてから、1ステップ学習して1回サンプリングする例である。CPU で数秒で終わり、何もダウンロードしない。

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
# and the MDLM objective.
method = mdlm_method(mask_token_id=63)

# A variant: a new method with exactly one component changed (here the
# objective's time sampler).
method = method.swap(objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False)))

# One training step.
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
batch = {"input_ids": torch.randint(0, 63, (4, 16))}
method.loss(model, batch, generator=torch.Generator().manual_seed(0)).loss.backward()
optimizer.step()

# Sample with an explicit generator; the prompt stays fixed.
prompt = batch["input_ids"][:2, :4]
out = ConfidenceUnmaskingSampler(num_steps=8).sample(
    method.bind(model.eval()),
    prompt_ids=prompt,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
print(out.tokens.shape, out.nfe)  # torch.Size([2, 16]) 8
```

公開モデルは Hub のリポジトリから読み込む。この例では、出力を公開元と比べたリビジョンを指定する。次の例は、bfloat16 の LLaDA-8B-Instruct の重みを約 16 GB ダウンロードする。

```python downloads
import torch
from transformers import AutoModel

import dlmkit.models  # registers DLMKit's classes with AutoModel
from dlmkit.methods import llada_method

# DLMKit's own LLaDAModelLM reads the published safetensors; the publisher's
# code is not run.
model = AutoModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct",
    revision="08b83a6feb34df1a6011b80c3c00c7563e963b07",
    dtype=torch.bfloat16,
)
bound = llada_method().bind(model)  # what a sampler and the evaluation take
```

この続きとして生成まで行う例は [Loading weights](models/loading.md#loading) にある。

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

## 現状とロードマップ

DLMKit はアルファ版である。現在のリリースは 0.3.0 で([リリースノート](releases/v0.3.0.md)、英語)、API は今後の 0.x のリリースでまだ変わる可能性がある。何を何と比較したか、何が未検証かは [Validation](validation/overview.md) に書いてある。

今後は次の方向で進める予定である。

- Nemotron-Labs-Diffusion の生成ルーチンの検証。0.3.0 からこのルーチンをサンプラー `NemotronDiffusionSampler` として実装しており、確定済みのプレフィックスのキャッシュも任意で使える。GPU の確認セットは不合格である。確認セットは、8B Instruct を1種類の GPU の bfloat16 で1行ずつ11回実行したものである。探索セットの後に決めた GPU の基準で判定したところ、主要な9つの実行について、キャッシュありとなしを合わせた18通りのうち3通りが受け入れられなかった。受け入れられなかったのは、`countdown-card-256` のキャッシュありとなしの両方と、`countdown-count-256` のキャッシュなしである。どれも、教師強制で両者の判断が分かれた箇所に、near-tie の幅に収まらない top-k の順位の判断があった。判定の後に原因を調べたが、判定は変わらない。再現した呼び出しについて、キャッシュありの違いはアテンションのカーネルの違い、つまり同じ計算を bfloat16 で丸めた違いから来ることを示した。キャッシュなしの違いは原因を切り分けておらず、bfloat16 の丸めの違いと矛盾しないことがわかっただけである([Validation](validation/published-ports.md))。確認セットの11回のうち、トークンが一致したのはキャッシュありで10回、なしで9回だった。教師強制の呼び出しにも、対応付けた呼び出しにも、ロジットがビット単位で一致したものはなかった。GPU の2つ目の確認セットは、キャッシュありの形で合格である。このセットは、アテンションの構造を transformers 自身の仕組みで渡すようにポートを変えた後に固定した。主要な12回の実行(8B Instruct を1種類の GPU の bfloat16 で1行ずつ、それまで実行していなかった3つのプロンプトで実行したもの)では、キャッシュありの形で対応付けたすべての呼び出しのロジットが配布元のルーチンとビット単位で一致し、トークンと補正後の呼び出し回数も一致した。キャッシュなしの形は判定していない。キャッシュなしでもトークンは一致したが、主要な12回のうち4回は振る舞いが一致したとは分類されなかった。また、以前の、キャッシュありとなしの両方を判定する GPU の基準をこのセットに当てはめると、1回の実行のキャッシュなしの形が受け入れられない([Validation](validation/published-ports.md))。CPU では固定した2つのセットで比べた。どちらも、8B Instruct のチェックポイントを CPU の float32 で1行ずつ16回実行したものである。1つ目のセットは不合格である。キャッシュあり・なしの両方で、トークンと補正後の呼び出し回数は配布元の出力とすべて一致したが、実行前に決めたビット単位の厳密な基準は2回で満たさなかった。その後の調査で、この不合格の原因は、両者が使った transformers の版の違いから生じる丸めの差だとわかった。記録した結果は変わらない。2つ目のセットは合格である。このセットは、すべてのキーに注意してよい1位置のキャッシュありの呼び出しをマスクなしで注意に渡すようにポートを変えた後に固定した。キャッシュありの形で対応付けたすべての呼び出しがビット単位で一致し、キャッシュあり・なしの両方で、トークンと補正後の呼び出し回数も一致した。16回のうち2回はセットの固定前に開発中に再実行しており、独立した証拠ではない。残る14回は、それまで実行していなかった4つのプロンプトによるものである([Validation](validation/published-ports.md))。GPU の探索セットは、基準を決める前に実行したもので、判定はない。11回のうち、振る舞いが一致したのはキャッシュありで7回、なしで9回だった。キャッシュありの1回は数値で説明でき、キャッシュありの3回とキャッシュなしの2回は説明できなかった。1回はトークンが異なり、教師強制の呼び出しにも、対応付けた呼び出しにも、ロジットがビット単位で一致したものはなかった。
- 利用者が独自の構造を持つ手法を実装するための、さらなる公開部品の検討。拡散時刻を持たない手法をどう表現するかなど(一般の2ストリームの構造と状態は 0.3.0 で公開した)。
- 学習損失を、複数のバッチにまたがってトークン単位で重み付けするオプション(検討中)。
- リポジトリの一般公開。

## 対応バージョン

Python 3.11 以上、torch 2.7 以上、transformers 5.24.0 以上。各 extra の下限バージョンと、CI で確認している内容は [Supported versions](index.md#supported-versions) を参照。

## 開発

uv を使った環境構築、コミットのたびに行うチェック、テスト、ドキュメントサイトのビルドについては [Development](development.md) を参照。

## ライセンス

Apache-2.0([LICENSE](../LICENSE))。DLMKit で読み込める重みにはそれぞれのライセンスがあり、DiffuCoder の重みは非商用の研究用途に限られる。詳しくは [Licensing](licensing.md) を参照。
