# 設計

DLMKit の目指す設計を書く。各節の先頭に、実装の状態を示す。「未実装」の節は、これから作るものの約束であり、作る時に変わりうる。DLMKit は、以前の社内の試作から発展したものである。

## 1. 目的と、目的にしないこと

状態: 方針(実装の対象ではない)

- 離散と連続の拡散言語モデルを、研究のために部品を差し替えて試せること。
- 公開されている拡散言語モデルを、同じ入口で読み込み、生成し、学習し、評価できること。
- Hugging Face のエコシステムにあるもの(保存と読み込み、Hub、PEFT、量子化、`device_map`、トークナイザー、チャットの雛形)は、書き直さずに使うこと。
- 目的にしないこと: `import dlmkit` の後で torch だけで動くこと(transformers は必須の依存である)。データセットを配布すること。

### なぜ Hugging Face のエコシステムの上に作るか

公開されている拡散言語モデル(LLaDA、Dream など)は、どれも transformers のモデルとして配布されている。重みを持つものを transformers の `PreTrainedModel` にすると、次のものが、DLMKit の側で何も書かずに使える。

- `save_pretrained` / `from_pretrained` と Hub への公開。
- PEFT(LoRA など)、bitsandbytes や torchao による量子化、`device_map` による装置への分散と CPU への退避。
- `Trainer` と、Lightning からの利用。

## 2. 部品

状態: 実装済み(数式、過程、スケジュール、パラメータ化、目的関数、登録表は段 1、ネットワークと表現は段 2、公開モデルの移植のネットワークは段 5)

手法は、次の部品の組み合わせで表す。部品を1つ差し替えるだけで、手法の一部を変えられることを重視する。

| 部品 | 役割 | 場所 | 状態 |
|---|---|---|---|
| 過程(process) | 前向きの過程。データから時刻 `t` の状態を作る(吸収 `MaskedDiffusion`、一様 `UniformDiffusion`、ガウス `GaussianDiffusion`) | `dlmkit.processes` | 実装済み |
| スケジュール | ノイズのスケジュール、学習の時刻の分布(`TimeSampler`)、推論の時刻の格子(`TimeGrid`) | `dlmkit.schedules` | 実装済み |
| ネットワーク | 状態(と時刻)から出力を作る。`PreTrainedModel`(`DDiTModel`、`TransformerModel`、`ELFModel`、公開モデルの移植の `LLaDAModel`、`DreamModel`) | `dlmkit.models` | 実装済み |
| パラメータ化 | ネットワークの出力を、目的関数とサンプラーが使う量(`x_0` の分布、スコア、`x_0`、速度)に写す | `dlmkit.parameterizations` | 実装済み |
| 目的関数 | 損失(MDLM、D3PM、スコアエントロピー、ガウスの `x_0`、ELF) | `dlmkit.objectives` | 実装済み |
| 表現(任意) | 離散のトークンと連続の空間の間の写像。`PreTrainedModel`(学習する埋め込み `EmbeddingRepresentation`、凍結した T5 の符号化器と学習する unembedding の `ELFRepresentation`) | `dlmkit.models` | 実装済み |

数式は `dlmkit.functional` の純関数にある(`masked`、`interpolating`、`uniform`、`gaussian` と、族によらない分類の抽出)。離散拡散の数式の導出と論文との照合は [discrete-diffusion.md](discrete-diffusion.md) にあり、コードの docstring はその節を引用する。部品が共有する名前は、最上位の4つのモジュールにある: `dlmkit.types`(状態、予測、損失の入れ物)、`dlmkit.protocols`(能力の約束と組み合わせの検査)、`dlmkit.exceptions`(`IncompatibleComponentsError` と、登録表の `ComponentConfigError`。後者は `dlmkit.registry` からも同じクラスを引ける)、`dlmkit.registry`(登録表)。これらは、サブパッケージと同じく、属性として初めて触れた時に import する。

型の置き場所の規則: `dlmkit.types` には、すべての部品が共有する型(`DiffusionState`、`CorruptionOutput`、`Prediction`、`LossOutput`)だけを置く。1つの手法だけが使う型は、その手法の場所に置く(transformers と Diffusers も、多くのモデルが共有する型を共通のモジュールに、1つのモデルだけが使う型をそのモデルのファイルに置く)。ELF の状態 `ELFState` は、ELF の目的関数、サンプラー、ネットワークだけが使うので、ELF の目的関数のファイル(`dlmkit.objectives.elf`)に置き、`dlmkit.objectives` から引く。ELF のモデルのパッケージ(`dlmkit.models.elf`)に置かないのは、目的関数とサンプラーがそれを import すると、`dlmkit.models` の初期化(プリセットが目的関数とサンプラーを import する)と循環するためである。

時刻の格子は、サンプラーではなくスケジュールの側(`dlmkit.schedules`)に置いた。格子は時刻の関数の設定で、重みを持たず、サンプラーの設定に登録名と引数で入る。学習の時刻の分布と同じ場所にあると、時刻の規約(`t ∈ [0, 1]`、`t = 0` がデータ)を1か所で確かめられる。

約束:

- 数式は `dlmkit.functional` の純関数に書き、数学的なテストを付ける。主な式には、記録した値とビット単位で一致するテスト(`tests/functional/test_recorded_values.py`)もある。
- 時刻は `t ∈ [0, 1]` で、`t = 0` がデータ、`t = 1` がノイズである。
- 乱数を使う関数は `generator: torch.Generator | None` を受け取る。
- 互換性のない部品の組み合わせは、組み立ての時か、サンプラーの開始の時に、`IncompatibleComponentsError` にする。目的関数とパラメータ化は、過程と表現に求めるものを宣言する(`requires`、`requires_representation`、`requires_prediction`、`provides`、`guarantees`)。`dlmkit.protocols.check_components` がそれを確かめ、モデルは組み立ての時と部品を差し替える時に呼ぶ。
- 基底クラスには、実装済みの手法がどれも使うものだけを入れる。
- これらのサブパッケージは transformers を import しない(torch だけで動く。`tests/test_import_boundary.py` が確かめる)。

### 目的関数がモデルに求めるもの

目的関数は、モデルのクラスを知らない。受け取るのは、次の3つだけを持つもの(`dlmkit.objectives.DenoisingModel`、構造的な Protocol)である。

- `process`: 前向きの過程。
- `representation`: 表現、または `None`。
- `predict(state)`: 状態に対する予測。パラメータ化をネットワークの出力に当てたもので、パラメータ化が `provides` に挙げた欄を必ず埋める。

表現に求める能力は、目的関数が `requires_representation` に宣言する。ELF の目的関数は、エンコーダーを `encode(input_ids, attention_mask)` と呼ぶので、`dlmkit.protocols.HasEncodingWithMask`(マスクを2つ目の位置引数として受け取る `encode`)を要求する。能力の検査は、メソッドがあることに加えて、能力の呼び方(宣言の位置引数の数と、キーワードだけの引数の名前)を、メソッドの `inspect.signature` に仮の値で当てはめ(`bind`)、呼べることを確かめる。余分な必須の引数(位置でもキーワードだけでも)を求めるメソッドは満たさず、省略できる余分な引数や `*args` を持つメソッド、`functools.partial`、束縛したメソッドは満たす。シグネチャを読めない呼び出し可能なもの(組み込みの関数など)は、確かめずに受け付ける。`encode(input_ids)` だけを持つ表現は、組み立ての時に `IncompatibleComponentsError` になる。

目的関数は `objective(model, input_ids, attention_mask, generator=...)` と呼ばれ、時刻を引き、過程で壊し、`model.predict` で予測し、損失(`LossOutput`)を返す。組み立てたモデル(3 節)は、この呼び出しを `forward` の中で行う。ELF のように1回の損失で何度も予測する目的関数があるので、予測を1つだけ受け取る形にはしなかった。

```python
import torch
from dlmkit.objectives import MDLMObjective
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.protocols import check_components
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState


class TinyModel:
    """Anything with `process`, `representation` and `predict` can be trained."""

    def __init__(self) -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(), 4)
        self.representation = None
        self.parameterization = SUBSParameterization()
        self.logits = torch.zeros(5, requires_grad=True)

    def predict(self, state: DiffusionState):
        raw = self.logits.expand(*state.x.shape, 5)
        return self.parameterization(raw, state, process=self.process)


model, objective = TinyModel(), MDLMObjective()
check_components(
    process=model.process,
    parameterization=model.parameterization,
    objective=objective,
)
out = objective(model, torch.tensor([[0, 1, 2, 3]]), generator=torch.Generator())
out.loss.backward()
```

### 登録表

部品は、登録名と JSON の値の引数から作り直せる(`dlmkit.registry`)。組み立てたモデルは、重みを持たない部品をこの形で設定(`config.json`)に持つ。登録表は transformers を使わず、素の辞書を扱うので、`PreTrainedConfig` の中に入れ子にできる。

- 名前は部品の種類ごとにある。種類は、登録するクラスの基底クラスのうち `dlmkit.registry.Component` を直接継承するもので決まる(`GenerativeProcess`、`InterpolatingSchedule`、`GaussianSchedule`、`TimeSampler`、`TimeGrid`、`Parameterization`、`Objective`、`Sampler`。利用者が `Component` を直接継承したクラスは、それ自体が新しい種類になる)。どの深さの派生クラスも、その基底の種類に属する。`Component` の派生でないクラスと、2つの種類に属するクラス(`Component` を直接継承する基底を2つ持つもの)は、登録の時に `TypeError` になる。目的関数の `elf` とサンプラーの `elf` は別の名前である。
- `@register("name")` でクラスをその種類に登録する。同じ種類の中で名前が別のクラスに登録済みなら、登録の時に `ValueError` になる。同じクラスを別の名前で登録することもできない。組み込みの名前は、その種類の中で最初から予約されている(種類と名前と、それを登録するサブパッケージの表を、登録表が import せずに持つ。種類は基底クラスの完全な名前で書く)。組み込みのサブパッケージの外のクラスを、同じ種類の組み込みの名前で登録すると、組み込みを import する前でも後でも `ValueError` になる。別の種類なら、組み込みの名前でも登録できる。
- 登録するクラスの約束: 構築のどの引数も、同じ名前の属性に、構築がそれから同じ振る舞いを作り直せる値で持つ(渡されたそのままの値か、構築が同じ意味で受け付ける正規化した値。整数のような値なら `int`、`None` なら補った既定の部品)。構築の引数はどれもキーワードで渡せなければならない。位置だけの引数、`*args`、`**kwargs`、`type` という名前の引数を持つクラスは、登録の時に `TypeError` になる。
- `to_config(component)` は `{"type": "name", **引数}` を返す。引数は、構築の引数と同じ名前の属性から読む。そのため、構築の時に補った既定値(`MDLMObjective()` の時刻の分布など)も、その値で書かれる。ライブラリの既定が後で変わっても、保存した部品の意味は変わらない。
- 書式は再帰的で、曖昧さが無い。`"type"` の鍵を持つ写像は、どの深さでも必ず部品の設定である。そのため、素の写像の引数が `"type"` の鍵を持つと、設定を書く時に `ComponentConfigError` になる(既定値がそれを含むクラスは、登録の時に `TypeError`)。部品は、引数そのものとしても、引数のリスト、タプル、素の写像の中のどの深さにも置け、入れ子の設定として書かれ、作り直される。ほかの値は JSON の値(`None`、`bool`、`int`、有限の `float`、`str`、リスト、文字列の鍵の写像)だけで、それ以外(テンソル、無限大や NaN、バイト列)は、書く時も読む時も `ComponentConfigError` になる。リストとタプルはリストとして書かれ、リストとして作り直される。
- `from_config(config, kind=None)` は部品を作る。設定の JSON の形(`{"type": name, ...}`)は種類を書かない。種類は設定の位置で決まるからである。`kind`(種類の基底クラスか、その派生)を渡すと、その種類の中で名前を引く。組み立てたモデルは `process`、`parameterization`、`objective` をそれぞれの種類で、`default_sampler` はサンプラーの種類で引く。`kind` が無いときは、すべての種類で引く。1つの種類だけが持つ名前はそれを作り、複数の種類が持つ名前は `ComponentConfigError` になる(`Sampler.from_config(...)` のように種類から作るか、`kind=` を渡すよう示す)。入れ子の設定は、構築のその引数の型の注釈が部品の種類(部品のクラス、またはその和。`None` は除く)を示せば、その種類の中で引く(`MDLMObjective` の `time_sampler` は `TimeSampler`)。ほかの種類の名前は、1つの種類だけが持つ名前でも、期待する種類を示す `ComponentConfigError` で拒み、示した種類のうち複数が持つ名前は曖昧として拒む。注釈は、その引数のものだけを評価する(ほかの引数の注釈が解決できなくても使える)。注釈が無い、解決できない、部品の種類を示さない(`Any`、`object`、部品でない型)ときは種類が分からないので、すべての種類で引き、1つの種類だけが持つ名前は作って構築に任せ、複数の種類が持つ名前は拒む。複数の種類が持つ組み込みの名前は、目的関数とサンプラーの `elf`、過程と時刻の分布の `uniform` である。そのため、時刻の分布を受け取る利用者の部品の引数は `TimeSampler`(または `TimeSampler | None`)で注釈する。注釈が無いと、保存した `{"type": "uniform"}` を読む時にこの例外になる。知らない名前、知らない引数、足りない引数、構築が拒んだ値は、どの部品のどの引数かを示す `ComponentConfigError` になる(構築の例外を原因に持つ)。組み込みの名前は、そのサブパッケージを import していなくても引ける(初めて引いた時に import する)。利用者の部品は、登録するモジュールを import した後に引ける。
- 名前を変えた組み込みの部品の古い名前(サンプラーの `elf_sampler`、`llada_sampler`、`dream_sampler`、時刻の分布の `uniform_time`、`logit_normal_time`、`discrete_time`)は受け付けず、新しい名前を示す `ComponentConfigError` になる。古い名前はその種類の中で予約され、利用者のクラスも登録できない(`ValueError`)。古い名前を持つ保存済みの設定(`config.json` の `sampler` など)は、別のクラスを黙って作らず、この例外で止まる。
- `registered()` は、種類の基底クラスから、その種類の名前とクラスの辞書への辞書を返す(`registered()[Sampler]["elf"]`)。
- 登録と名前の解決は、再入できるロックで守る。組み込みのサブパッケージの import はロックの外で行い(その import の中の登録がロックを取るため)、その後でロックを取って引く。
- 部品の基底クラス(`GenerativeProcess`、スケジュール、`TimeSampler`、`TimeGrid`、`Parameterization`、`Objective`、`Sampler`)は `to_config()` と `from_config()` をメソッドとしても持つ。`GenerativeProcess.from_config(...)` は、過程の種類の中で名前を引き、`MaskedDiffusion.from_config(...)` のような具体的なクラスでは、作ったものがそのクラスでなければ拒む。

組み込みの名前: 過程 `masked`、`uniform`、`gaussian`。スケジュール `log_linear`、`cosine_gaussian`、`linear_gaussian`。時刻の分布 `uniform`、`logit_normal`、`discrete`。時刻の格子 `linear_time_grid`。パラメータ化 `subs`、`softmax`、`log_score`、`x0`、`velocity`。目的関数 `mdlm`、`d3pm`、`score_entropy`、`gaussian_x0`、`elf`。サンプラー `masked_ancestral`、`confidence_unmasking`、`interpolating_ancestral`、`analytic_score`、`gaussian_ancestral`、`gaussian_ode`、`elf`、`llada`、`dream`(4 節)。

### 登録の約束(部品と課題)

拡張を書く人のために、2つの登録表(部品の `dlmkit.registry.register` と、評価の課題の `dlmkit.evaluation.register_task`)は同じ約束を持つ。

- 1つのクラスに1つの名前。同じクラスを同じ名前でもう一度登録しても何も起きない。別のクラスが持つ名前と、別の名前で登録済みのクラスは `ValueError` で拒む(別名は作れない)。派生クラスは別のクラスなので、自分の名前で登録する(部品の `to_config` は、登録したクラスそのものだけを書き、派生クラスを親の名前で書かない)。
- 名前は空でない文字列で、そうでなければ `TypeError`。組み込みの名前は予約されていて、組み込みのモジュールの外のクラスをその名前で登録すると `ValueError`(部品の名前は種類ごとなので、予約も種類ごと)。
- 知らない名前を引くと `ValueError`(部品の `from_config` は、その派生の `ComponentConfigError`。課題の `task_class` と `make_task` は `ValueError`)。登録したモジュールを import した後に引ける。
- 登録と名前の解決は、再入できるロックで守る。

### 数値の型

部品は float32 を前提にした定数を持たない。部品とネットワークの間の型の境界は、次のとおりである。

- 重みを持つモジュール(ネットワーク、表現の `decode_logits` と `unembed_logits`)に渡すものは、きれいな状態が bf16 か fp16 なら、その型に丸めて渡す。部品の計算は float32 以上で行う。float32 と float64 の状態では何も丸めず、以前の実装とビット単位で同じ値になる。
- ガウスの過程は、係数(時刻の分布が出す float32 の時刻から求めたもの)との積をいつもの型の昇格で計算する。きれいな状態が bf16 か fp16 のときだけ、結果をその型に1回丸める(雑音はきれいな状態の型で引く)。float32 の状態に float64 の係数を掛ければ、以前のとおり float64 になる。
- ネットワークは、自分のパラメータの型で計算する。autocast は要らない。入力の連続の状態はパラメータの型に丸めてから読み、時刻の特徴、DDiT のノルム、RoPE の回転は float32 で計算してパラメータの型に戻す。ELF の入力の射影、接頭の位置(時刻と誘導の埋め込み)、2つの頭は、autocast を切って計算し、結果を float32 にする(以前の実装が float32 で計算した箇所)。層は必ずモジュールとして呼ぶ(`F.linear` や重みの直接の読み出しで迂回しない)ので、フックが働き、PEFT のアダプターや装置への退避の仕組みが層を包んでも効く。そのため、bf16 のパラメータではこれらの積も bf16 で計算し、結果を float32 にする。表現の埋め込みと ELF の unembedding も、モジュールとして呼ぶ(丸めのロジットのように表全体が要るときは、埋め込みをすべてのトークンの id で呼ぶ)。float32 のパラメータでは、以前の実装とビット単位で同じ計算になる。bf16 のパラメータで ELF の射影と頭を bf16 で計算することが、unembedding で選ばれるトークンに与える影響を、復号の経路(時刻 0 の `decode=True`。きれいな `x_0` と、目的関数の復号の行と同じ形の入力)で測った(`experiments/elf_bf16_unembedding.py`。記録は [v0.1.2 の時点のファイル](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/elf-bf16-unembedding.json))。公開の ELF-B の重みと 4 つの文(115 位置)では、すべてを bf16 にしたモデル(DLMKit の計算)は float32 のモデルと 99.1% の位置(2つの入力のどちらでも)で同じトークンを選び、射影、接頭の位置、頭だけを float32 に残した bf16 のモデル(以前の実装の計算)は 98.3% と 97.4% だった。小さな乱数の ELF(256 位置)では、それぞれ 98.4%(2つの入力)と、98.8% と 99.2% だった。この測定の範囲では、射影と頭を bf16 で計算しても、bf16 そのものによる 1〜3% の不一致を超える違いは見られなかった。DDiT、Transformer、ELF の各ネットワークと、MDLM、SEDD(吸収と一様)、ガウスの埋め込み、ELF の組み立てたモデルで、bf16 のパラメータでの順伝播と、autocast なしの学習の1ステップ(損失と勾配が有限)を CPU で確かめている。
- 確率とスコアの正規化と、損失は float32 で計算する。`SUBSParameterization`、`SoftmaxParameterization`、`LogScoreParameterization` は出力を float32 にしてから計算する(autocast の下でも)。`VelocityParameterization` はスケジュールの値を float64 で求めて float32 に丸め、float32 で `x_0` を計算する。`X0Parameterization` は出力をその型のまま渡す。ガウスの目的関数は、二乗誤差を float32 で計算し、`VelocityParameterization` の float32 の `x_0` は、表現の `decode_logits` にはきれいな状態の型で渡す。丸めの交差エントロピーは、ロジットが float32 より低い精度なら float32 にして計算する(float64 のロジットは float64 のまま)。ELF の目的関数は、ネットワークと `unembed_logits` にはエンコーダーの型(bf16 か fp16 のとき)のものを渡し、速度と損失は float32 で計算する(float32 と float64 の状態は、その型のまま)。
- スケジュールの値の精度が要る箇所(D3PM の隣り合う時刻の差、速度の重み、スコアの尺度)は float64 で計算する。テストした装置は CPU と CUDA である。float64 を持たない装置での動作は確かめておらず、約束しない。

以前の実装(v0.5.0)から移した関数と部品は、CPU で同じ入力に対して、値も勾配も以前の実装とビット単位で一致することを確かめた(比べるスクリプトはリポジトリに入れていない。主な式は記録した値のテストで守る)。

## 3. モデルの形

状態: 実装済み(段 2)

組み立て全体が1つのモデル `DiffusionLanguageModel`(`PreTrainedModel`)である。設定は1つの `config.json`(`DiffusionLanguageModelConfig`)で、損失は `forward` の中で計算する。

### 設定

重みを持つもの(ネットワークと表現)は、`AutoConfig` に登録した設定を入れ子に持つ。重みを持たない部品は、登録名と引数(2 節の登録表)で持つ。

```json
{
  "model_type": "dlmkit_diffusion_language_model",
  "network": {"model_type": "dlmkit_ddit", "vocab_size": 50258, "hidden_size": 768, "...": "..."},
  "representation": null,
  "process": {"type": "masked", "mask_token_id": 50257, "schedule": {"type": "log_linear", "eps": 0.001}},
  "parameterization": {"type": "subs"},
  "objective": {"type": "mdlm", "time_sampler": {"type": "uniform", "eps": 0.001, "low_discrepancy": true, "independent_strata": true}},
  "sampler": {"type": "masked_ancestral", "time_grid": {"type": "linear_time_grid", "num_steps": 1000, "t_start": 1.0, "t_end": 1e-05}, "sampling_dtype": null, "final_step": "argmax"},
  "time_input": "t"
}
```

- `__init__` は設定から全部を作り直す。ネットワークと表現は `AutoModel.from_config` で作り、直下の子 `network` と `representation` に置く。部品は `dlmkit.registry.from_config` で作り、直下の子 `process`、`parameterization`、`objective` に置く。入れ子の設定は、組み立てたモデルの設定とネットワークの設定で同じオブジェクトを指す(どちらを変えても保存される)。
- `sampler` は既定のサンプラーの登録の設定(または `None`)で、4 節の `default_sampler` が作る。モデルの計算には使わない。
- `time_input` は、ネットワークに渡す時刻: `"t"`(時刻そのもの)か `"total_noise"`(離散の族の全雑音 `-log alpha_t`。SEDD の条件付け)。全雑音は、モデルが過程から float64 で計算し、float32 に丸めて渡す。
- 組み立ての時と差し替えの時に、組み合わせを確かめる(`check_assembly`)。順に、`dlmkit.protocols.check_components`(目的関数とパラメータ化の宣言)、`time_input = "total_noise"` なら過程が `HasInterpolatingMarginal` を満たし、`t = 1` の全雑音が float64 と float32 で有限であること、ネットワークの `vocab_size` が過程の `vocab_size` と等しく `mask_token_id` を含むこと、ネットワークの `embedding_dim` が表現のものと等しいこと、ネットワークが読む状態の型(`state_type`)と目的関数が作る状態の型が同じであること。合わなければ `IncompatibleComponentsError` になる。
- 重みを持たない部品に重みは無いので、状態辞書には現れない。

### ネットワークの呼び方

ネットワークは、それぞれ単独で使える `PreTrainedModel` で、設定のクラスとともに `AutoConfig` / `AutoModel` に登録する(`dlmkit.models` を import した時。`auto_map` と `trust_remote_code` は使わない)。呼び方はどれも同じである。

```text
network(input_ids=None, timestep=None, attention_mask=None, *, latents=None, ...) -> NetworkOutput
```

- `input_ids`(トークン `[B, L]`)か `latents`(連続の状態 `[B, L, D]`)の、ネットワークが読む方を1つだけ渡す。もう一方を渡すと `ValueError` になる。
- `timestep`: `[B]`。ネットワークの時刻の入力(`t`、または組み立てたモデルが選んだ全雑音)。
- `attention_mask`: `[B, L]`。有効な位置が True(または 1)。transformers の慣習の整数のマスクも読む。
- そのネットワークだけの入力は、その後にキーワードで渡す(ELF: `self_condition`、`guidance_scale`、`decode`)。
- 返り値は `NetworkOutput` で、`logits` が生の出力である(トークンを読むネットワークでは語彙の上のロジット `[B, L, V]`、連続の状態を読むものでは `[B, L, D]`)。意味は、パラメータ化が与える。

| ネットワーク | 設定 | 読むもの | 備考 |
|---|---|---|---|
| `DDiTModel` | `DDiTConfig`(`model_type` `dlmkit_ddit`) | `vocab_size` ならトークン、`embedding_dim` を与えれば連続の状態 | MDLM と SEDD の参考実装の DiT の形と名前。`time_conditioning` |
| `TransformerModel` | `TransformerConfig`(`dlmkit_transformer`) | 同上 | DLMKit 自身の、時刻で条件付けた双方向の Transformer |
| `ELFModel` | `ELFConfig`(`dlmkit_elf`) | 連続の状態と `ELFState` の欄 | 文の長さの上限は `max_position_embeddings`。transformers 5.26 は、`max_length` という属性を持つモデルの設定の保存を、生成の引数とみなして拒むため |
| `LLaDAModel` | `LLaDAConfig`(`dlmkit_llada`) | トークン | LLaDA の移植(5 節)。時刻を読まない |
| `DreamModel` | `DreamConfig`(`dlmkit_dream`) | トークン | Dream の移植(5 節)。transformers の `Qwen2Model` を双方向で使う。時刻を読まない |
| `NemotronDiffusionModel` | `NemotronDiffusionConfig`(`dlmkit_nemotron_diffusion`) | トークン | Nemotron-Labs-Diffusion の移植(5 節)。transformers の `Ministral3Model` を双方向で使う。時刻を読まない。`attention_mask` に `[B, 1, L, L]` の構造のマスクも受け取る(SDPA と eager の注意だけ) |

ネットワークは、組み立てたモデルが呼び方と比べる設定を属性で示す: `reads_tokens`、`reads_time`(出力が `timestep` に依るか。`LLaDAModel`、`DreamModel`、`NemotronDiffusionModel`、時刻で条件付けない `DDiTModel` は False、ほかは True。時刻を渡さない呼び手(Diffusers のテキストのパイプライン、8 節)は、False のネットワークしか回せない)、`vocab_size`(トークンを読むもの)、`embedding_dim`(連続の状態を読むもの)、`state_type`、`state_inputs`(状態のどの欄をどのキーワードで渡すか)。基底クラスは `DiffusionNetwork` で、DDiT と Transformer は `BackboneNetwork`(幅 `H` の背骨と、その前後の埋め込みと頭)を共有する。ネットワークの中のモジュールの名前は以前の実装と同じで、PEFT の `target_modules` には `attn_qkv`、`attn_out`(DDiT)などの名前を使える。`_no_split_modules` は各ブロックのクラス(`DDiTBlock`、`TransformerBlock`、`ELFBlock`、`T5Block`)である。

初期化は、各モジュールの `reset_parameters` に書いた規則で行う(出力の頭と adaLN-Zero の回帰は 0、DDiT と Transformer のトークンの埋め込みは `U(-1/sqrt(H), 1/sqrt(H))`、ELF は Xavier の一様分布と `N(0, 0.02^2)`)。ネットワークの `_init_weights` はそれを呼ぶだけなので、新しく作ったネットワークと、`from_pretrained` で重みが欠けていたものは、同じ規則で初期化される。

表現も `PreTrainedModel` である。`EmbeddingRepresentation`(`EmbeddingRepresentationConfig`)は、ガウスの埋め込みの拡散の、学習する埋め込みである。`ELFRepresentation`(`ELFRepresentationConfig`)は、凍結した T5 の符号化器と、学習する unembedding を持つ。符号化器は、モデルの重みに含めるか(`encoder_source` が `None`)、出所で参照する(`encoder_source` に Hub のリポジトリかローカルのディレクトリ、`encoder_revision` にリビジョン)。参照する符号化器は `save_pretrained` が書かず、組み立てたモデルと表現の `from_pretrained` が出所から読む(`token`、`cache_dir`、`local_files_only`、`proxies` を渡す。`revision` は外のチェックポイントのリビジョンなので渡さず、符号化器は設定の `encoder_revision` で読む)。設定から作るだけでは、何もダウンロードしない。表現は、符号化器が読み込んだ重みを持つか(出所から、チェックポイントから、または `load_state_dict` で)を覚えていて、乱数の重みのままなら `encode`(したがって学習)を、出所と読み方を示す `RuntimeError` で拒む。小さな乱数の符号化器で試すときは、設定の `allow_random_encoder=True` で明示する。出所を読めないときは、出所とリビジョンを示す `OSError` に、出所に符号化器の重みの一部が欠けているときは `ValueError` になる。この守りは、設定から作ったモデル(プリセットなど)を、参照した符号化器を読まずに使う間違いを捕まえるためのもので、チェックポイントに既に入っている重みの出所は確かめない。

### 予測と損失

- `predict(state)` が、状態から予測への唯一の道である。ネットワークを、状態(`input_ids` か `latents`)、時刻の入力、マスク、`state_inputs` の欄で呼び、パラメータ化をその出力に当てる。目的関数とサンプラーは、ネットワークを直接呼ばない。
- `forward` は2通りに働く。`timestep` を渡さなければ学習で、目的関数の損失を `loss` と `metrics` で返す。`timestep` を渡すと予測で、雑音の入った状態(`input_ids` か `latents`)に対する予測の欄(`log_probs`、`x0`、`log_score`、`logits`)を返す。`logits` は、パラメータ化が出すとき(LLaDA と Dream のプリセットの `SoftmaxParameterization`)だけ、ネットワークの生のロジットをその型のまま持ち、ほかは `None` である。transformers のモデルと同じく `out.logits` で読める。`return_dict=False`(渡さなければ設定の `return_dict`)では、transformers のモデルと同じく、`None` でない欄を順にタプルで返す(学習では `(loss, metrics)`)。予測に `labels` や `generator` を渡すこと、どちらのモードでも `input_ids` と `latents` を両方渡すことは、`ValueError` で拒む。
- 学習の位置は3種類である。詰め物(`attention_mask` が False)は、注意されず、雑音を入れず、採点しない。文脈(`labels` が `-100`、transformers の無視する印、の有効な位置)は、きれいなまま(雑音を入れない)で注意され、採点しない。そのトークンは `input_ids` から読む。目標(ほかの有効な位置)は、雑音を入れて採点し、きれいなトークンは `labels`(なければ `input_ids`)から読む。これはプロンプトと応答の学習の形である(プロンプトを `input_ids` に置き、そのラベルを `-100` にする)。文脈は、目的関数の呼び出しの `target_mask`(目標で True)として渡す。目的関数は、過程で壊した後に文脈の位置をきれいなトークンに戻し(乱数は全部の位置で引くので、引く乱数は `target_mask` によらない)、採点を目標の位置に限る。損失と指標は、目標のトークン1つあたりに正規化する(分母は有効な目標の数)。文脈をきれいに保つことが定まっているのは吸収の拡散なので、`target_mask` を実装したのは、吸収の過程の `MDLMObjective`、`D3PMObjective`、`ScoreEntropyObjective` である。一様の拡散、ガウスの拡散、ELF の目的関数は、文脈のある学習のバッチを `ValueError` で拒む(別のものを黙って学習しない)。`-100` を有効な位置に持たないバッチは `target_mask` を渡さず、以前とビット単位で同じ損失になる。`target_mask` の引数を持たない利用者の目的関数も、文脈のないバッチではそのまま動く。
- 学習の乱数: 目的関数は、時刻と雑音を `forward` の `generator` から引く。`None` なら、装置の torch の既定の生成器から引く。`Trainer` は `forward(**batch)` を生成器なしで呼ぶので、`Trainer` の `seed`(または `transformers.set_seed`)が既定の生成器を固定し、実行が再現する。分散の実行では、各プロセスが同じ種で固定されるため、同じステップで同じ乱数を引く。プロセスごとに別の乱数にしたいとき、または `(seed, step, rank)` から作る生成器を使いたいときは、`generator` を明示して渡す。Lightning のモジュールはそうし、`Trainer` には既定の生成器をステップごとに種付けするコールバックがある(8 節)。モデルの中に乱数の状態を持たせる案は採らなかった。`forward` の結果が呼んだ回数に依り、保存と再開で再現しなくなるためである。dropout は、いつも既定の生成器から引く。

### 差し替え

`model.swap(objective=...)` は、部品を1行で差し替える。キーワードは `process`、`parameterization`、`objective` で、部品か、その登録の設定(辞書)を渡す。新しい組み合わせを組み立ての時と同じに確かめ、設定に書き戻す。組み合わせが合わないとき(`IncompatibleComponentsError`)と、部品を設定に書けないとき(登録していないクラス、`ComponentConfigError`)は、何も変えない。登録していない部品を保存の時ではなく差し替えの時に拒むのは、設定がいつもモデルを表すようにするためである。`model.objective = ...` のような代入は、`swap` を案内する `AttributeError` になる。ネットワークを替えるときは、設定の `network` を替えて新しいモデルを作る。

```python
import tempfile

import torch
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.schedules import UniformTimeSampler

config = mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
model = DiffusionLanguageModel(config)
batch = torch.randint(0, 63, (4, 16))
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()

model.swap(objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False)))
assert model.config.objective["time_sampler"]["low_discrepancy"] is False
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    reloaded = DiffusionLanguageModel.from_pretrained(directory)
assert reloaded.config.objective == model.config.objective
```

### 保存と読み込み

`save_pretrained` は `config.json` と `model.safetensors` を書く。`dlmkit.models` を import した後は、`AutoModel.from_pretrained` が `DiffusionLanguageModel`(またはネットワークだけを保存したものならそのネットワーク)を返す。保存と読み戻しで、重みと、固定した生成器での損失はビット単位で一致する。差し替えて保存し読み戻すと、差し替えた後の部品になる。利用者の部品は、インストールした Python のパッケージの中で `@register` し、そのパッケージを import してから読み込む。`from_pretrained(..., dtype=torch.bfloat16)` は、すべての部分を bf16 で作る。

### プリセット

`dlmkit.models` の3つの関数が、以前の実装の `create_mdlm`、`create_sedd`、`create_elf` と同じモデルの設定を返す。モデルは `DiffusionLanguageModel(config)` で作る(乱数の重み、ダウンロードなし)。公開モデルの移植のプリセット `llada_config()`、`dream_config()`、`nemotron_diffusion_config()` は 5 節にある。

- `mdlm_config()`: `DDiTConfig(vocab_size=50258, hidden_size=768, num_layers=12, num_heads=12, cond_dim=128, dropout=0.1, time_conditioning=False)`、`MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), 50257)`、SUBS、`MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))`。
- `sedd_config(graph="absorbing")`: 時刻で条件付けた同じ大きさの DDiT を全雑音で呼び(`time_input="total_noise"`)、`LogScoreParameterization(scale_by_noise=True)`、`ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False), score_from="log_score")`。`graph="uniform"` は、一様の拡散(`eps=1e-3`)と、雑音で尺度を変えない log-score。
- `elf_config()`: T5-small の符号化器を `google-t5/t5-small`(リビジョン `df1b051`)で参照する `ELFRepresentationConfig`、`ELFConfig()`(ELF-B の大きさ)、`GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0))`、`X0Parameterization`、公開の学習の値の `ELFObjective`(`mask_padding_in_denoiser=False`)。

どれも、ネットワークの大きさをキーワードで、またはネットワーク、スケジュール、目的関数、既定のサンプラーを丸ごと、1つ替えられる。既定のサンプラーは 4 節の「登録と既定のサンプラー」にある。

### 以前の実装と公開の重みの読み込み

- `convert_legacy_state_dict(state_dict)`: 以前の実装(v0.5.0)の状態辞書を、`DiffusionLanguageModel` の名前にする。ネットワークの中の名前は以前と同じなので、接頭辞だけが変わる(`denoiser.` が `network.`、`representation.` はそのまま)。`tests/golden/` の固定値の重みは、これで読む。
- `load_published(name, weights, *, encoder=None)`: 公開の重みを、プリセットのモデルに名前を付け替えて読む(公開モデルの移植の名前は 5 節)。`"mdlm-owt"`(`model.safetensors`)、`"sedd-small"`(`pytorch_model.bin`、`torch.load(weights_only=True)` で読む)、`"sedd-noeos-owt"`(誰も読まない2つのスカラーを捨てる)、`"elf-b"`(`checkpoint_95085` の移動平均 `ema_params1`。`(in, out)` で保存された2つの行列は転置して読む。T5-small の符号化器は `encoder`(ローカルの写し)か、設定の出所から読む)。DDiT のファイルが持つ RoPE の周波数は、式と比べてから捨てる(ネットワークは毎回計算する)。モデルのすべてのパラメータが、形の合うテンソルをちょうど1つ受け取ることを確かめる。読み込んだモデルを `save_pretrained` すると DLMKit の名前で書くので、読み戻しに付け替えは要らない。

### transformers の内部への依存

transformers の文書に無い内部の振る舞いに頼る箇所と、その手当て。どれも、手当てを外すと失敗するテストがある(`tests/models/`、`tests/extras/accelerate/`)。

| 振る舞い | 手当て | テスト |
|---|---|---|
| `from_pretrained` は `__init__` を `torch.device("meta")` の中で呼ぶ。部品の検査はスケジュールから数値を読む(SEDD の全雑音) | 部品の構築と検査を `torch.device("cpu")` の中で行う(部品は重みを持たない) | `test_construction_on_the_meta_device_builds_the_components_on_the_cpu` |
| 量子化器(torchao など)は、変換するモデルの `get_input_embeddings` を呼ぶ | 組み立てたモデルは、ネットワークの `get_input_embeddings` を返す | `test_input_embeddings_are_the_networks` |
| `post_init` は、`_no_split_modules`、`_keys_to_ignore_on_save` などを直下の子からだけ集める | ネットワークと表現を直下の子に置く | `test_properties_of_the_parts_reach_the_composed_model` |
| 入れ子の `PreTrainedModel` は `__init__` で作られ、その `from_pretrained` の上書きは呼ばれない | 組み立てたモデルの `from_pretrained` が、各部分の `load_referenced_weights` を呼ぶ | `test_a_referenced_encoder_is_read_on_loading_and_not_saved` |
| 読み込みは、読んだパラメータの `requires_grad` を戻す | 同じ `load_referenced_weights` が、符号化器を凍結し直す | `test_the_encoder_stays_frozen_after_loading` |
| `from_pretrained(..., output_loading_info=True)` は `(model, info)` を返す | 2つの上書きは、内部でいつも読み込みの情報を受け取り(欠けた鍵で、重みに含めた符号化器が読み込まれたかを決める)、呼び手が求めたときだけ `(model, info)` を返す | `test_loading_info_is_returned_as_transformers_returns_it` |
| 既定の `_init_weights` は線形層と埋め込みを `N(0, 0.02^2)` で上書きし、何もしない `_init_weights` では欠けた重みが初期化されない | 各モジュールの `reset_parameters` に規則を書き、`_init_weights` はそれを呼ぶ(`transformers.initialization` の関数は、読み込んだ重みを上書きしない) | `test_fresh_networks_follow_the_initialisation_rule`、`test_weights_missing_from_a_checkpoint_follow_the_rule` |
| transformers 5.26 は、`max_length` を持つモデルの設定の保存を拒む | ELF の上限は `max_position_embeddings` | `test_elf_bound_has_a_name_transformers_saves` |
| `from_pretrained(..., key_mapping=...)` で読んだモデルは、`save_pretrained` の既定(`save_original_format=True`)で名前の付け替えを逆にかけ、チェックポイントの名前で保存する。それを付け替えなしで読むと、欠けた重みとして乱数で初期化し、警告だけを出す | 組み立てたモデルと移植のネットワークは、`save_original_format` の既定を False にする(`dlmkit.models._saving.OwnNamesOnSave`)。明示すれば transformers の振る舞いに戻る | `test_a_saved_port_holds_dlmkit_names_and_reads_back_bitwise`、`test_a_network_loaded_with_the_mapping_saves_its_own_names` |
| transformers の注意のマスクは、設定の `is_causal` が False なら双方向になる | Dream の設定は `is_causal = False` を持つ | `test_attention_is_bidirectional`、`test_the_dream_check_detects_causal_attention` |
| `from_pretrained` はメタデバイスでモデルを作り、永続でない buffer を初期化しない。本体の RoPE の buffer は、入れ子の `PreTrainedModel` の `_init_weights` が初期化する | LLaDA の RoPE の表は buffer にせず、最初の使用の時に CPU で作る。Dream の `Qwen2Model` は入れ子の `PreTrainedModel` のまま置く | `test_a_saved_port_holds_dlmkit_names_and_reads_back_bitwise`(読み込みの後のロジットがビット単位で一致) |
| 4 次元の注意のマスクは、そのまま注意の関数に渡される | Dream の移植は、詰め物のあるバッチに配布元の生成と同じ 4 次元の bool のマスクを渡す。Nemotron-Labs-Diffusion の移植は、呼び手が渡した構造のマスクを加算のバイアス(注意してよいところが 0、ほかは活性の型の最小値)にして渡す。eager の注意は 4 次元のマスクをスコアに足すだけなので、bool のマスクを渡すと禁じた鍵が除かれないためである。SDPA と eager のほかの注意の実装では、構造のマスクを `ValueError` で拒む | `test_padded_positions_do_not_reach_the_valid_ones`、`test_a_structured_mask_is_applied_as_given`、`test_a_forbidden_key_does_not_reach_its_query`、印 `published_ports` のテスト |
| SDPA の注意は、マスクが無いとき、注意の層の属性 `is_causal`(Ministral3 では常に True)ではなく、順伝播の引数 `is_causal` を読む。`merge_with_config_defaults` が、その引数を設定の `is_causal` から補う | Nemotron-Labs-Diffusion の設定は `is_causal = False` を持つ。同じ重みを因果の注意で通すときは、transformers の `Ministral3ForCausalLM`(設定に `is_causal` が無く、既定の因果)で読む | `test_attention_is_bidirectional`、`test_the_same_weights_run_causally_with_transformers_causal_class` |
| `Trainer` は、`**kwargs` を受ける `forward` に、ラベルのあるバッチで `num_items_in_batch` を渡す(組み立てたモデルの余分なキーワードは予測の状態の欄で、学習では拒む) | `accepts_loss_kwargs = False`(`Trainer` が読む属性)。損失はバッチの目標のトークンあたりなので、勾配の累積の尺度は `Trainer` が合わせる | `test_prompt_completion_fine_tuning`(`tests/extras/accelerate/`) |
| `device_map` で読むと、accelerate はすべての子のモジュールにフックを付け、フックはモジュールの入力を装置へ移す。重みを持たない部品は入力にモデル自身を受け取り、一部を退避したモデルは移せない | 組み立てたモデルの `from_pretrained` が、パラメータもバッファも(どの深さにも)持たない部品(`process`、`parameterization`、`objective`。組み込みのものはどれもそう)のフックを外す。テンソルを持つ利用者の部品は、テンソルを置くフックを保つ(そのような目的関数は、モデルの一部を退避した間は動かない) | `test_offloading_to_the_cpu_and_the_disk_keeps_the_outputs` |
| 参照する符号化器の共有した埋め込みがファイルに無いと、読み込みが「壊れたチェックポイント」と記録する | 参照するときは表現の共有の対応表を空にし、`load_encoder` が共有し直す | `test_a_referenced_encoder_is_read_on_loading_and_not_saved` |

ネットワークを単独の `PreTrainedModel` に保つのは、組み立ての形が立ち行かなくなった時の退き先でもある(ネットワークだけを保存し、部品を別に持つ形に移れる)。これらは transformers 5.18.0(torch 2.7.0)と 5.26.0(torch 2.15.0)で確かめた(移植の小さなモデルのテストも両方で通る)。

## 4. サンプラー

状態: 実装済み(段 3)

サンプラーはモデルの外に置く(`dlmkit.samplers`)。モデルを引数に取り、予測は `model.predict(state)` からだけ得て(ネットワークを直接呼ばない)、乱数はすべて渡された `torch.Generator` から引く。主役は、ループ全体を自分で持つクラス(`Sampler` の子)で、状態は1回の呼び出しの中にだけある。それと並んで、1ステップの形の約束(`StepScheduler`)と、それを回す汎用のループ(`StepSampler`)を置く。研究者は、ループ全体を書くか、1ステップだけを書くかを選べる。

### 呼び方

どのサンプラーも、同じ呼び方をする。

```text
sampler.sample(model, *, batch_size=None, seq_len=None, prompt_ids=None, prompt_mask=None,
               attention_mask=None, generator=None, device=None) -> SamplerOutput
```

- 系列は、`batch_size` と `seq_len` で与えるか、プロンプトで与える。プロンプトは、接頭の `prompt_ids`(`[B, P]`、`seq_len` が全体の長さで `P` より長い)か、`prompt_ids` と `prompt_mask`(どちらも `[B, L]`、マスクが True の位置を固定する)である。どの系列にも、生成する位置が1つ以上残らなければならない。
- `attention_mask`(プロンプトがあるときだけ): 詰め物の位置が False(または 0)のマスクで、`prompt_ids` と同じ形である(トークナイザーが左詰めのバッチに返す `attention_mask` をそのまま渡せる)。下の「詰め物」を参照。
- `generator`: 乱数はすべてこれから引く。`None` なら、サンプリングする装置の torch の既定の生成器から引く(以前の実装と同じ)。
- `device`: サンプリングする装置。省略すると、モデルの `device`(なければ最初のパラメータの装置、それもなければ CPU)。生成器は、この装置のものでなければならない。装置は種類と番号で比べる(番号の無い CUDA は今の CUDA の装置、ほかの種類の番号なしは 0 番として扱う。`cuda:0` の生成器で `cuda:1` にサンプリングすることはできない)。乱数はすべてこの装置で引くので、別の装置の生成器は、モデルを呼ぶ前に `ValueError` にする(torch は最初の乱数を引くところで失敗し、そのときにはモデルを呼んだ後のことがある)。
- 長さ: モデルのネットワークが設定に長さの上限(`max_position_embeddings`、ELF)を持てば、それより長いキャンバスを、乱数を引く前、モデルを呼ぶ前に `ValueError` にする。上限を持たないモデルには、上限を作らない。連続の状態は、過程の事前分布が引く型(既定は float32)で持ち、ネットワークがパラメータの型に丸めて読む(2 節の「数値の型」)。
- 返り値は `SamplerOutput`(transformers の `ModelOutput`): `tokens`(`[B, L]`、プロンプトの位置はプロンプトのトークン)、`nfe`(モデルを呼んだ回数)、連続の手法では `final_state`(表現の `decode` か `unembed` に渡した状態、`[B, L, D]`。離散の手法では `None`)。
- 呼び出しは、引数、生成器、部品の組み合わせ(`check(model)`)、キャンバス(`check_canvas(model, canvas)`)の順に確かめてから、`sampling_mode`(評価モード、勾配なし、終わると各モジュールのモードを戻す)の中でループを回す。組み合わせが合わなければ、モデルを呼ぶ前に `IncompatibleComponentsError` になる。サンプラーは、目的関数と同じ形で求めるものを宣言する(`requires`、`requires_representation`、`requires_prediction`)。宣言で表せない検査は、モデルについてなら `check` を、キャンバスについてなら `check_canvas` を上書きして足す(どちらも基底のものを先に呼ぶ)。
- `check_canvas(model, canvas)` は、乱数を引かず、モデルを呼ばずに、サンプラーがそのキャンバスを埋められるかを確かめる、サンプリングの前の検査の公開の入口である。基底は、ネットワークの長さの上限と、プロンプトと詰め物(サンプラーが `supports_prompt` を宣言すること、固定するトークンがマスクでなく語彙の中にあること、詰め物がマスクのトークンを持つのは `fixed_by_position` のサンプラーだけ)を確かめる。確信度の unmasking は行ごとの自由な位置の数がそろうことを、`LLaDASampler` はそれに加えてブロックとステップが割り切れることを足す。`sample()` はこれを呼び、評価の実行の関数は、すべてのバッチについて最初のサンプルの前に呼ぶ(7 節)。そのため、後のバッチが合わないときも、何も生成する前に失敗する。
- `sampling_mode` が切り替えるモードは、モデルの各モジュールの属性で、スレッドの間で共有される。サンプリングの間は、ほかのスレッドから見てもモデルは評価モードで、終わると、始めの時のモードに戻す。そのため、学習中のモデル、または別の呼び出しがサンプリングしているモデルのオブジェクトを、別のスレッドからサンプリングしてはならない(学習が dropout なしで進み、戻す時に、その間にほかの呼び出しが変えたモードを上書きしうる)。DLMKit はロックを取らない。
- モデルの型は問わない。`process`、`representation`、`parameterization`、`predict` を持つもの(`SamplingModel`、構造的な Protocol)なら何でもよい。持っていれば、`device`、`network.vocab_size`(プロンプトのトークンの範囲)、`network.state_type`(ELF)も読む。

返り値の名前を transformers の `generate` に合わせて `sequences` にする案もあったが、離散と連続の両方で意味が同じ `tokens` にし、連続の手法の最後の状態を別の欄にした。

### 組み込みのサンプラー

以前の実装(v0.5.0)の7つを移した。数式は `dlmkit.functional` の純関数を呼び、ループだけをサンプラーが持つ。段 5 で、公開モデルの生成のルーチンを再現する2つを足した(5 節の「生成」)。

| サンプラー | 登録名 | 過程 | 予測 | 選択肢 |
|---|---|---|---|---|
| `MaskedAncestralSampler` | `masked_ancestral` | 吸収(`HasMaskingSchedule`) | `log_probs` | `time_grid`、`sampling_dtype`、`final_step`(`"reveal"` / `"argmax"`) |
| `ConfidenceUnmaskingSampler` | `confidence_unmasking` | 吸収(パラメータ化が `zero_mask_probability` を保証すること) | `log_probs` | `num_steps`、`confidence`(`"max_probability"` / `"margin"`) |
| `InterpolatingAncestralSampler` | `interpolating_ancestral` | 吸収と一様(`HasInterpolatingMarginal`) | `log_probs` | `time_grid` |
| `AnalyticScoreSampler` | `analytic_score` | 吸収と一様 | `log_score` | `time_grid`、`sampling_dtype`、`final_step`(`"to_zero"` / `"denoise"`) |
| `GaussianAncestralSampler` | `gaussian_ancestral` | ガウス | `x0` | `time_grid`、`float64_posterior` |
| `GaussianODESampler` | `gaussian_ode` | ガウス(微分を持つスケジュール) | `x0` | `time_grid`、`method`(`"euler"` / `"heun"`) |
| `ELFSampler` | `elf` | ガウス(`LinearGaussianSchedule`) | `x0` | `num_steps`、`gamma`、`guidance_scale` |
| `LLaDASampler` | `llada` | 吸収 | `logits` | `num_steps`、`block_length`、`temperature`、`remasking`、`cfg_scale`(5 節) |
| `DreamSampler` | `dream` | 吸収 | `logits` | `num_steps`、`eps`、`algorithm`、`temperature`、`top_p`、`top_k`、`algorithm_temperature`(5 節) |

引数の名前について。ステップ数は、ループを持つサンプラーでは `num_steps`、汎用のループ `StepSampler` と Diffusers のスケジューラーを包む `DiffusersSchedulerSampler` では Diffusers の慣習の `num_inference_steps` である(1ステップの形の約束が Diffusers のスケジューラーの形に合わせたものだから)。ガイダンスの強さは、`LLaDASampler` の `cfg_scale`(条件付きと無条件のロジットを `u + (cfg_scale + 1)(c - u)` で合わせる。0 がガイダンスなし)と、`ELFSampler` の `guidance_scale`(ELF のネットワークが入力として読む、学習した尺度 `omega`。出力に式を当てない)で、式も値の意味も違うので、2つの尺度は互いに置き換えられない。生成器は、サンプラーでは省略でき(`None` なら装置の既定の生成器から引く)、評価の `evaluate` と `masked_diffusion_nelbo` では必須である(記録に種と状態を書き、結果を再現できるようにするため)。

以前の実装との違いは次のとおりである。数値は変わらない(10 節)。

- `sampling_dtype` は、名前(`"float32"`、`"float64"`)で持つ。torch の dtype も受け付け、名前にして持つ。設定は JSON の値だけを持つためである。
- `ConfidenceUnmaskingSampler` は、選んだ位置を明かしたと数えるので、マスクのトークンに確率を置かない予測を求める。パラメータ化が `guarantees` に `zero_mask_probability` を挙げなければ(SUBS は挙げる)、`IncompatibleComponentsError` で拒む。以前の実装は確かめていなかった。固定値の該当する組はどれも SUBS なので、記録した値は変わらない。
- `ConfidenceUnmaskingSampler` の `confidence` は、明かす位置の順位の付け方である。`"max_probability"`(既定。以前の実装と同じ)は予測の分布の最大の確率、`"margin"` は上位2つの確率の差(Kim et al. (2025) の top probability と top probability margin)で、どちらも float32 で比べ、同点は `torch.topk` に任せる。規則は位置を選ぶだけで、トークンは同じく分布から引く。数独の公開値との比較のために足した(`docs/validation.md`)。1ステップの形もこれを持ち、汎用のループで回した結果はループを持つ形とビット単位で一致する。
- `fixed_first_token`(位置 0 のトークンを固定する選択肢)は、プロンプトに置き換えた。1トークンの接頭のプロンプトで同じ結果になる(固定値の `masked_float64` は、これで一致を確かめている)。
- 呼び方は `sample(model, *, batch_size, seq_len, device, generator)` から上の形になり、`device` は省略できる。返り値は `SampleOutput(tokens, nfe)` から `SamplerOutput` になり、連続の手法の最後の状態を持つ。

### プロンプト

プロンプトを受け付けるのは、吸収の拡散のサンプラー(`MaskedAncestralSampler`、`ConfidenceUnmaskingSampler`、吸収の過程での `InterpolatingAncestralSampler` と `AnalyticScoreSampler`)である。事前分布(すべてマスク)を引いた直後にプロンプトのトークンを置く。その位置はマスクではないので、吸収の拡散のどのステップも(最後のステップも)変えず、モデルは最初の呼び出しから、それをきれいな文脈として見る。これは学習の文脈の位置(3 節の「予測と損失」: きれいなまま、注意され、採点しない)と同じ扱いである。詰め物が無ければ、注意のマスクは渡さない(すべての位置が有効)。

- `prompt_mask` は固定する位置を示す。詰め物は `attention_mask` で示す(下の「詰め物」)。
- 確信度の unmasking は、明かす数とモデルの時刻を、生成する位置について数える。マスクの割合は「残っているマスクの数 / 生成する位置の数」で、学習で目標の位置がマスクされる割合と同じ意味になる。そのため、生成する位置の数がすべての系列で同じでなければならない(違えば `ValueError`)。
- 一様の拡散、ガウス、ELF のサンプラーと、プロンプトを宣言しない(`supports_prompt = True` を持たない)利用者のサンプラーとスケジューラーは、プロンプトを `IncompatibleComponentsError` で拒む。一様の拡散では、マスクでない位置もステップごとに変わりうるからである。
- プロンプトのトークンは、マスクのトークンであってはならず、ネットワークが `vocab_size` を持てばその範囲になければならない(どちらも、モデルを呼ぶ前に `ValueError`)。
- 正確な予測(位置ごとに、見えている位置で条件付けた分布)のモデルでは、生成した位置はプロンプトで条件付けた分布に従う(`tests/samplers/test_prompt.py` が、相関のある小さな分布で確かめる)。

ブロックごとの半自己回帰のキャンバスと分類器なしガイダンスは、LLaDA のルーチンを再現する `LLaDASampler` だけが持つ(5 節)。EOS による早い停止は、範囲の外である。

### 詰め物

長さの違うプロンプトのバッチ(チャットの問いなど)は、左に詰めて1つの長さにし、`attention_mask` で詰め物を示す。これは段 3 で残した制限(詰め物のマスクが無い)を、段 5 で解いたものである。足したのは `sample` の1つの引数だけで、意味は次のとおり。

- 詰め物の位置は固定する: `prompt_ids` のトークン(詰め物のトークン)のまま、生成せず、生成する位置の数に数えない(確信度の unmasking の明かす数とモデルの時刻、LLaDA の配分は、生成する位置について数える)。
- 注意しない: サンプラーは、モデルを呼ぶたびに状態の `attention_mask`(`[B, L]` の bool。生成する位置は有効)を渡し、ネットワークがそれを読む。
- 接頭のプロンプトでは、マスクは接頭の分(`[B, P]`)で、その後の生成する位置は有効とする。`prompt_mask` を使う全体のキャンバスでは、マスクもキャンバス全体(`[B, L]`)である。
- 詰め物の無いマスク(すべて有効)は捨てる。そのため、マスクを渡さない呼び出しと渡す呼び出しはビット単位で同じで、既存の呼び出しと固定値は変わらない(`tests/samplers/test_padding.py`)。
- 受け付けるのは、`supports_padding = True` を宣言したサンプラーである(`supports_prompt` と同じく、明示して調べられる能力。宣言しないものは、詰め物のあるキャンバスを `check_canvas` で `IncompatibleComponentsError` にする)。組み込みのサンプラーのうちプロンプトを受け付けるものは、どれも宣言する。汎用のループは、スケジューラーが `supports_padding` を持てばそれに従い、持たなければ `supports_prompt` を宣言したスケジューラーで詰め物を受け付ける(詰め物を固定し、マスクをモデルに渡すのはループ自身である)。汎用のループは、スケジューラーの `model_state` が `attention_mask` のキーワードを取ればそれを渡し、取らなければ返った状態に入れる。後者で、返った状態のバッチと長さがマスクと合わなければ(状態の形を変えるスケジューラー)、`ValueError` にする。状態の形を変えるスケジューラーは、`attention_mask` を受け取って自分で状態に入れなければならない。
- 詰め物のトークンが拡散のマスクのトークンと同じ id のとき: `LLaDASampler` と `DreamSampler`(と、その1ステップの形)は、固定した位置と生成する位置を、トークンではなく位置で区別する(`fixed_by_position = True`。更新の関数は「生成する位置で、かつ今マスク」の位置だけを書く)。そのため、そのような詰め物も生成せず、数えない。ほかの組み込みのサンプラーは、生成する位置をマスクのトークンで見分けるので、そのような詰め物を生成してしまう。それらは、詰め物がマスクのトークンを持つ呼び出しを `ValueError` で拒む(詰め物の約束の制限。別のトークンで詰めれば使える)。プロンプト(詰め物でない固定した位置)がマスクのトークンを持つ呼び出しは、どのサンプラーでも拒む。
- 確信度の unmasking と LLaDA は、生成する位置の数がすべての行で同じであることを求める。左に詰めて同じ数だけ生成すれば満たす。

### 登録と既定のサンプラー

サンプラーは、ほかの部品と同じく登録した部品である(2 節の「登録表」)。`to_config(sampler)` は `{"type": "masked_ancestral", "time_grid": {...}, ...}` を返し、`from_config` で作り直せる。

組み立てたモデルの設定は、既定のサンプラーを `sampler` に持つ(登録の設定、または `None`)。モデル自身はそれを使わない。`dlmkit.samplers.default_sampler(model)` がそれを作る。プリセットは、再現する手法のサンプラーを入れる: `mdlm_config` は `MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5), final_step="argmax")`、`sedd_config` は `AnalyticScoreSampler(LinearTimeGrid(1024, t_end=1e-5), final_step="denoise")`、`elf_config` は `ELFSampler(32, gamma=1.5, guidance_scale=3.0)`(以前の実装の `mdlm_sampler`、`sedd_sampler`、`elf_sampler` の既定)。`llada_config` は `LLaDASampler()`、`dream_config` は `DreamSampler()`(配布元の生成のルーチンの既定。5 節)。どのプリセットも `sampler=` で替えられる。作ったモデルでは `model.config.sampler = to_config(sampler)` で替え、`save_pretrained` が保存する。設定に入れる形にしたのは、保存したモデルが「どう生成するか」を一緒に持てるようにするためで、サンプラーをモデルの子にはしない(サンプラーは重みを持たず、1つのモデルを何通りにも生成できるようにする)。設定の `sampler` は、組み立ての時には作らず、確かめない(使う時に作り、そのときに組み合わせを確かめる)。

### 1ステップの形の約束

`StepScheduler` は構造的な Protocol で、Diffusers を import しない。形は Diffusers のスケジューラーの慣習に合わせた。

- `set_timesteps(num_inference_steps=None, device=None)`: 1回の実行のために `timesteps` と内部の状態を用意する。`None` はスケジューラー自身のステップ数。
- `timesteps`: ループが回る時刻。モデルを1回呼ぶごとに1つで、増えない(`t = 1` が雑音。Heun のような2次のスケジューラーは同じ時刻を繰り返す)。
- `step(model_output, timestep, sample, *, generator=None, return_dict=True)`: 次の状態。`return_dict` なら `prev_sample` を持つ `StepOutput`、そうでなければ `(prev_sample,)`。

汎用のループは、あれば次の任意の拡張を読む。組み込みの1ステップの形は、このどれかを使う。

| 拡張 | 意味 | 使うもの |
|---|---|---|
| `prediction` | `model_output` にする予測の欄(既定は `"log_probs"`) | `AnalyticScoreScheduler`(`log_score`)、ガウスと ELF(`x0`) |
| `set_timesteps(..., generator=)` | 時刻を生成器から引く | `ELFScheduler` |
| `set_timesteps(..., num_positions=)` | ステップが生成する位置の数に依る | `ConfidenceUnmaskingScheduler`、`LLaDAScheduler` |
| `set_timesteps(..., fixed_positions=)` | 固定した位置(プロンプトと詰め物、`[B, L]` の bool)を受け取り、位置で区別する | `LLaDAScheduler`、`DreamScheduler` |
| `remaining_masks(sample)` | 出力に残ったマスクの数(行ごと)。ループは出力の `num_masked` にする | `LLaDAScheduler`、`DreamScheduler` |
| `model_state(sample, timestep, *, generator=None)` | モデルを呼ぶ状態(既定は `sample` とその時刻) | 確信度(時刻が状態のマスクの割合で決まる)、ELF(呼ぶ前に再雑音化して乱数を引き、`ELFState` の欄を足す) |
| `decode(sample)` | 連続の手法の最後の状態をトークンにする | ガウスの2つ、ELF |
| `check(model)` | モデルを呼ぶ前に拒む。モデルに結び付くスケジューラーは、ここで渡されたモデルがそのモデルかと、今の部品が合うかを確かめる | 組み込みのすべて(作ったモデルと別のモデルを `ValueError` で拒み、サンプラーの検査をやり直す) |
| `check_canvas(model, canvas)` | 乱数を引く前、モデルを呼ぶ前に、埋められないキャンバスを拒む。`num_inference_steps` のキーワードを取れば、汎用のループのステップ数を渡す | 組み込みのすべて(サンプラーの `check_canvas`。`LLaDAScheduler` は汎用のループのステップ数でブロックを確かめる) |
| `supports_prompt = True` | プロンプトを受け付ける(宣言しなければ拒む) | 吸収の拡散の4つ |

`StepSampler(scheduler, num_inference_steps=None).sample(...)` は、サンプラーと同じ呼び方をする。順に、`set_timesteps`、事前分布(`[B, L]`、表現があれば `[B, L, D]`)を生成器で引いてプロンプトを置く、`timesteps` の各時刻でモデルの状態を作り `model.predict` で予測して `prediction` の欄を `step` に渡す、各ステップの後にプロンプトのトークンを置き直す(スケジューラーはそれを変えられない)、最後に `decode`(あれば。その後にもう一度置き直す)。モデルを呼ぶ前に、スケジューラーの `check(model)` を呼び、パラメータ化が `prediction` の欄を出さないモデルと、`supports_prompt` を宣言しないスケジューラーへのプロンプトを `IncompatibleComponentsError` で拒む。ループを持つサンプラーと同じく調べられるように、`StepSampler` は `supports_prompt`(スケジューラーの宣言をそのまま返す)、`check(model)`(スケジューラーの `check` と、予測の欄の確認)、`check_canvas(model, canvas)`(長さの上限、プロンプトと詰め物、`set_timesteps` が `num_positions` を取るときの自由な位置の数、スケジューラーの `check_canvas`)を持つ。評価の実行の関数は、これで、サンプリングの前の検査を区別なく行う(7 節)。

スケジューラーは1回の実行の状態を持つので、1つのインスタンスは同時に1つのサンプリングにしか使えない(2つの `StepSampler` が1つのスケジューラーを同時に回してはならない)。`set_timesteps` は状態をすべて作り直す(途中で例外が起きた実行の後も。テストがある)。`step` を直接呼ぶときは、`set_timesteps` の後、`timesteps` の順に1つずつ呼ぶ。

組み込みのサンプラーは、それぞれ1ステップの形を持つ。`sampler.scheduler(model)` が、モデルの部品(スケジュール、マスクの id、表現)を持った対の1ステップのオブジェクト(`MaskedAncestralScheduler` など)を返す。それはそのモデルに弱い参照(`weakref`)で結び付き、別のモデルで回すと `check` が `ValueError` で拒む。持つのはサンプラーの設定だけで、モデルの部品(スケジュール、マスクの id、過程、表現)は持たない。部品は、実行のたびに `set_timesteps` の始めにモデルから読み、その前にサンプラーの検査を今の部品に対してやり直す。そのため、実行の間に `model.swap(...)` で部品を替えると、次の実行は新しい部品で回るか、合わなければ拒まれる(古い部品で黙って回ることは無い)。弱い参照なので、1ステップの形はモデル(と重み)を生かし続けない。モデルが無くなった後に使うと `RuntimeError` になる。`copy.copy` と `copy.deepcopy` は同じモデルに結び付いたままで、モデルを写さない。pickle はできない(`TypeError`)。サンプラー(登録した部品)を保存し、1ステップの形を作り直す。サンプラーと同じクラスにせず対のクラスにしたのは、ループを持つクラスの「状態は呼び出しの中にだけある」という性質を保つためである。1ステップの形は、Diffusers のスケジューラーと同じく、実行の状態(ステップの添字、Heun の1回目の速度、ELF の自己条件付けと再雑音化した状態、`log pi`)をインスタンスに持つ。ステップの添字は `step` の呼び出しを数えて持ち、`timestep` の値からは引かない(Diffusers の提案中の慣習(PR #14741)の格子 `1 − i/n` と、DLMKit の `LinearTimeGrid` の格子は、同じ値のはずの時刻が 1 ulp 違うことがあり、時刻の完全一致で添字を引くと引けない場合があるため)。Heun は Diffusers の2次のスケジューラーと同じく、1区間に2回呼び、`timesteps` に区間の2つの時刻を並べる。`set_timesteps(n)` は、`LinearTimeGrid` のステップ数を `n` に替える(ほかの格子では `ValueError`)。汎用のループで1ステップの形を回した結果は、ループを持つ形とビット単位で一致する(トークン、NFE、呼び出しの時刻、最後の状態、その後の生成器。固定値の全部と、乱数の種、プロンプト、ステップ数を変えた組で確かめた)。

Diffusers のスケジューラーとの橋渡し(1ステップの形を `SchedulerMixin` で包む、Diffusers のスケジューラーを DLMKit のモデルで使う)は `dlmkit.integrations.diffusers` にある(8 節)。

### 乱数の規則

- サンプラーの乱数は、すべて渡した生成器から引く。大域の生成器は使わない。テスト(`tests/samplers/test_samplers.py`)は、組み込みの7つすべてで、ループの形と1ステップの形の両方について、(1) 呼び出しの前後で大域の生成器の状態が変わらないこと、(2) 大域の生成器を乱しても同じ種で同じ結果になること、(3) 別の種では結果が変わることを確かめる。
- 引く順は以前の実装と同じである。ELF は時刻の格子、事前分布、各区間の雑音の順に引く(汎用のループでは `set_timesteps` が格子を引き、その後に事前分布を引く)。
- 生成器はサンプリングする装置のものでなければならない(上の「呼び方」)。Diffusers の画像のパイプライン(生成器の装置で引いてから移す)とは違い、Diffusers の離散のパイプラインと同じ規則である。同じ種でも、装置が違えば別の乱数になる。
- `generator=None` では、サンプリングする装置の既定の生成器から引く。`torch.manual_seed` で再現する。

## 5. 公開モデルの移植

状態: 実装済み(段 5。ネットワーク、組み立てたモデル、読み込み、配布元のネットワークとのロジットの一致、配布元の生成のルーチンとトークン単位で一致する生成)。以前の実装で検証した MDLM、SEDD、ELF-B の公開の重みは、3 節の `load_published` で読む

### 移植とは

移植は、公開されている拡散言語モデルのネットワークを、DLMKit の側で書いた `PreTrainedModel` で表したものである。配布元のコード(remote code)は動かさず、`trust_remote_code` も使わない。公開の safetensors を、名前を付け替えて直接読む。移植は、ほかのネットワークと同じ呼び方(3 節)を持ち、組み立てたモデル `DiffusionLanguageModel` のネットワークになる。どのネットワークも時刻を読まない(`timestep` を受け取り、読まない)。

| 移植 | 公開のモデル | 作り | 配布元の数値の約束で、移植が再現するもの |
|---|---|---|---|
| `LLaDAModel`(`LLaDAConfig`) | `GSAI-ML/LLaDA-8B-Base`、`GSAI-ML/LLaDA-8B-Instruct`、`GSAI-ML/LLaDA-1.5` | 小さな子クラス。正規化と順伝播の層は transformers の `LlamaRMSNorm` と `LlamaMLP`。注意と RoPE は自前 | RoPE の sin/cos の表を、float32 で、CPU で、`max_position_embeddings`(4096)の位置について作り、活性の装置に移す(CPU と CUDA の sin/cos は最後のビットが違う)。q と k は float32 にして回し、元の型に戻す(`rope_full_precision`)。鍵の詰め物は float32 の加算のバイアス(有効な鍵は 0、詰め物は float32 の最小値)にし、各層が活性の型に変えて、その型の有限の最小値に置き換える。詰め物が無ければマスクを渡さない。`exact_attention_kernel`(既定で有効)なら、注意の計算は memory-efficient の核を使わない |
| `DreamModel`(`DreamConfig`) | `Dream-org/Dream-v0-Base-7B`、`Dream-org/Dream-v0-Instruct-7B`、`apple/DiffuCoder-7B-Base`、`apple/DiffuCoder-7B-Instruct`、`apple/DiffuCoder-7B-cpGRPO` | transformers 本体の `Qwen2Model` に `is_causal = False` を与え、結ばない出力層を足す。名前の付け替えは無い | 配布元の出力は、位置 `i` で位置 `i + 1` の予測である。`shift_logits` で1つずらし、位置 `i` の出力を位置 `i` の予測にする。各行の最初の有効な位置は自分の出力を持つ(下)。詰め物のあるバッチには、配布元の生成と同じく、有効な位置どうしの組の `[B, 1, L, L]` の bool のマスクと、各行の最初の有効なトークンから数えた位置(詰め物は 1)を渡す |
| `NemotronDiffusionModel`(`NemotronDiffusionConfig`) | `nvidia/Nemotron-Labs-Diffusion-{3B,8B,14B}` と `-Base`(6 つ。ネットワークだけ。下の節) | transformers 本体の `Ministral3Model` に `is_causal = False` を与え、結ばない出力層を足す。名前の付け替えは2つの接頭(`encoder.` を `model.`、`diffusion_head.` を `lm_head.`) | 位置 `i` の出力は位置 `i` の予測で、ずらさない。拡散のモードは双方向の注意で、自己回帰のモードは同じ重みを transformers の `Ministral3ForCausalLM` で読む。数値の細部は本体のクラスのままで、手を加えていない |

LLaDA の配布元のネットワークは、構築の時に SDPA の memory-efficient の核をプロセス全体で無効にする。制限しないと、マスクのある入力で別の核が選ばれ、bf16 のロジットが配布元とビット単位では一致しない(設計の検証の試作で、最大差 0.5〜0.875)。移植は、配布元とのビット単位の一致のために、設定の `exact_attention_kernel`(既定で有効)で同じ制限をかける。その方法は `torch.nn.attention.sdpa_kernel` で、torch のプロセス全体の核の設定を、注意の呼び出しのたびに、その呼び出しの間だけ変え、呼び出しの後に元に戻す。呼び出しの間は、同じプロセスのほかのスレッドからも、制限した設定が見える。そのため、この設定を有効にしたモデルを、同じプロセスのほかの注意の計算と並行して動かしてはならない(DLMKit はロックを取らない)。並行して動かすときや、配布元とのビット単位の一致が要らないときは、`exact_attention_kernel=False` にする。そのとき移植は核の設定に一切触れない。テストは、順に呼んだときに、呼び出しの中で memory-efficient の核が無効で、呼び出しの後に設定が元に戻ること(`test_the_exact_kernel_excludes_the_memory_efficient_backend_and_restores_the_flags`)と、設定を無効にすると `sdpa_kernel` が呼ばれず、設定が変わらないこと(`test_without_the_exact_kernel_the_flags_are_never_touched`)を確かめる。並行の実行での振る舞いは確かめていない。

LLaDA の詰め物のバイアスは、鍵の側だけの `[B, 1, 1, L]` で、問いの次元には放送する(配布元は `[B, 1, L, L]` を作る)。メモリは系列の長さに比例する。この形で、実際の重みの参照(GPU の bf16 と CPU の float32 の、詰め物のある入力を含む)とビット単位で一致することを確かめた。

Dream の出力のずらし方と詰め物。配布元の生成のルーチンは、どの行も物理的な位置で1つずらす。左詰めの行では、最初の有効な位置の出力が、その前の詰め物の問い(どの鍵にも注意しない)の出力になる。移植は、各行の最初の有効な位置には、ネットワークのその位置の出力を置く(詰め物の無い行では位置 0 で、配布元と同じ)。配布元のルーチンが出力を読むのは問いの後の位置だけなので、そこでは両者は同じである。参照との比較は、ずらす前の出力で行うので、この違いは参照の比較に影響しない。これで、左詰めの行の有効な位置の出力は、同じ列を詰め物なしで与えたときの出力と(注意の和の最後のビットを除き)同じになり、左詰めの行の最初の有効な位置を目標にした学習も意味を持つ(`test_a_left_padded_row_gives_the_logits_of_the_sequence_alone`、`test_a_left_padded_prompt_completion_batch_trains`)。

LLaDA の部品の名前は transformers の Llama の名前(`model.embed_tokens`、`model.layers.N.self_attn.q_proj`、`model.layers.N.mlp.gate_proj`、`model.norm`、`lm_head`)で、配布元の名前(`model.transformer.wte`、`model.transformer.blocks.N.attn_out` など)からの付け替えは `dlmkit.models.conversion.LLADA_KEY_MAPPING`(12 の正規表現)にある。PEFT の `target_modules` は、両方の移植で `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj` である。

### ネットワークを共有する公開モデル

LLaDA 1.5 と DiffuCoder は、既にある移植のネットワークをそのまま使う公開モデルである。Hub の API(ファイルごとの git の blob の id)と、ダウンロードしたファイルの比較で、次を確かめた(2026 年 12 月 4 日、各リポジトリの固定したリビジョン)。

| 公開モデル | ネットワークのコード | `config.json` | 生成のルーチン | トークナイザー |
|---|---|---|---|---|
| `GSAI-ML/LLaDA-1.5` | `modeling_llada.py` は LLaDA-8B-Instruct と同じ blob。`configuration_llada.py` は最後の改行だけが違う | Instruct と同じ blob | リポジトリに無い。モデルカードが LLaDA-8B-Instruct の `generate.py` を使うよう書いている(GitHub の `ML-GSAI/LLaDA-1.5` は README と画像だけ) | `tokenizer_config.json` と `special_tokens_map.json` は Instruct と同じ blob。`tokenizer.json` は JSON として同じ内容(書式の 1 バイトだけが違う) |
| `apple/DiffuCoder-7B-Base`、`-Instruct`、`-cpGRPO` | `modeling_dream.py`、`configuration_dream.py` は Dream と同じ blob | Dream-v0-Instruct-7B と違うのは、変換が無視する欄だけ(`_name_or_path` が無い、`transformers_version`、Base は `torch_dtype: float16`、Instruct は `use_cache: false`) | `generation_utils.py` が Dream のものと3か所違う(下) | Dream と同じ `DreamTokenizer`(`Qwen2Tokenizer` で読める)。雛形は `chat_template.jinja` に移り、内容は Dream の雛形と同じ。Instruct と cpGRPO は詰め物のトークン `<|dlm_pad|>`(151667)を足し、`<|im_end|>` を特別なトークンにした |

LLaDA 1.5 は、重みだけが LLaDA-8B-Instruct と違う。名前 `"llada-1.5"` は `llada_config` のプリセットで読み、既定のサンプラーも `LLaDASampler()` である。

DiffuCoder の `generation_utils.py` の Dream との違いは、`DreamGenerationConfig.validate` が引数 `strict` を受け取ること(新しい transformers の呼び方に合わせたもので、生成は変えない)、空行1つ、そして `_sample` が時刻の格子の終わりを、設定の `eps` を読まずに `1e-12` に固定することである。最後のものは、すべてのステップで明かす確率(`"origin"`)と明かす数(確信度のアルゴリズム)を変える。これはサンプラーの設定 `DreamSampler(eps=1e-12)` で表せるので、新しいサンプラーは作らない。プリセット `diffucoder_config()` は、`dream_config()` と同じモデルで、既定のサンプラーを `DreamSampler(eps=1e-12)`(ルーチンに生成の設定を渡さないときの値)にしたものである。3つの名前 `"diffucoder-7b-base"`、`"diffucoder-7b-instruct"`、`"diffucoder-7b-cpgrpo"` は、これで読む。DiffuCoder の重みのライセンスは非商用の研究に限る(`docs/licensing.md`)。

DiffuCoder の配布元が勧める生成の設定は、モデルカードと GitHub の `apple/ml-diffucoder` の README にある: 生成するトークンの数とステップの数を同じにし(256)、`alg="entropy"`、`alg_temp=0`、`top_p=0.95`、温度は cpGRPO のカードで 0.4、Base のカードで 0.2(GitHub の `inference_demo.py` は 0.3)。DLMKit では `DreamSampler(256, eps=1e-12, algorithm="entropy", algorithm_temperature=0.0, temperature=0.4, top_p=0.95, top_k=None)` と書く。配布元は Instruct と cpGRPO で、雛形を手で書いたプロンプト(問いの後に改行を入れて `<|im_end|>`)を使い、出力を `<|dlm_pad|>` で切る。

DiffuCoder-7B-Base の重みは float16 で保存されている(ほかは bf16)。`dtype=torch.bfloat16` で読むと bf16 に変わる(配布元のコードで `torch_dtype=torch.bfloat16` を渡したときと同じ)。

### 読み込み

```python downloads
import torch
import transformers
from dlmkit.models import load_published
from dlmkit.models.conversion import PORTS

# The published files at the revision the port was checked against
# (or a local directory: load_published("llada-8b-instruct", "path/to/files")).
model = load_published("llada-8b-instruct", dtype=torch.bfloat16)
tokenizer_class = getattr(transformers, PORTS["llada-8b-instruct"].tokenizer_class)
tokenizer = tokenizer_class.from_pretrained(
    PORTS["llada-8b-instruct"].repository,
    revision=PORTS["llada-8b-instruct"].revision,
)
messages = [{"role": "user", "content": "What is the capital of France?"}]
prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
```

`load_published` の名前は、約束の違う2つの組に分かれる。以前の実装で検証した手法の4つ(`"mdlm-owt"`、`"sedd-small"`、`"sedd-noeos-owt"`、`"elf-b"`。3 節)は、ローカルのチェックポイントを要り、読み込みの選択肢を取らず(`"elf-b"` は T5 の符号化器の選択肢を取る)、CPU の float32 のモデルを返す。移植の名前は、Hub から(またはディレクトリから)読み、transformers の読み込みの選択肢を受け取る。

`load_published(name, weights=None, *, output_loading_info=False, **options)` の移植の名前 `"llada-8b-base"`、`"llada-8b-instruct"`、`"llada-1.5"`、`"dream-v0-base-7b"`、`"dream-v0-instruct-7b"`、`"diffucoder-7b-base"`、`"diffucoder-7b-instruct"`、`"diffucoder-7b-cpgrpo"` と、Nemotron-Labs-Diffusion の 6 つ(`"nemotron-labs-diffusion-{3b,8b,14b}-{base,instruct}"`、下の節)は、次の順に読む(`dlmkit.models.conversion.PORTS`。LLaDA、Dream、DiffuCoder の名前はリポジトリの名前の小文字)。

1. 公開のリポジトリ(`weights` が無ければ、移植を確かめたリビジョン。`weights` にはローカルのディレクトリか Hub のリポジトリを渡せる)の `config.json` を、JSON として読む(`PreTrainedConfig.get_config_dict`。`auto_map` は辿らない)。
2. それを移植のネットワークの設定に写す(`llada_config_from_published`、`dream_config_from_published`)。設定のすべての欄を、読む欄、移植が実装する値でなければ拒む欄(ALiBi、バイアス、結んだ埋め込み、スライドする窓、LLaDA のドロップアウトの率など)、ネットワークに関係しないので無視する欄(版、`auto_map`、学習の精度、新しい重みの初期化など)に分け、どれでもない欄も `ValueError` で拒む。分け方は各関数の docstring にある。
3. プリセット(下)でモデルの設定を作り、`DiffusionLanguageModel.from_pretrained(source, config=..., key_mapping=..., use_safetensors=True, **options)` で safetensors を読む。transformers の読み込みを、そのまま使う: メタデバイスでの構築、`dtype`、`device_map`、量子化、シャードされたファイル、Hub のキャッシュ、`revision`、`token`。pickle のファイルは開かない。
4. 欠けた鍵、余った鍵、形の違う鍵が1つでもあれば、`ValueError` にする(transformers は、欠けた重みを警告だけで乱数で初期化する)。
5. `output_loading_info=True` なら、transformers の `from_pretrained` と同じく `(model, info)` を返す(`info` は `missing_keys`、`unexpected_keys`、`mismatched_keys`、`error_msgs`。前の3つは、4 で拒むので空)。検証した手法の4つの名前は、これを `TypeError` で拒む。

`dtype` を渡さないと、transformers の既定の float32 で作る(8B のモデルで約 32 GB)。配布の精度は、DiffuCoder-7B-Base(float16 で保存)を除いて bf16 である。`dtype="auto"` は各チェックポイントの保存の精度のまま読み(DiffuCoder-7B-Base は float16)、`dtype=torch.bfloat16` は bf16 に変えて読む(配布元のネットワークが動く精度。DiffuCoder-7B-Base では float16 からの変換になる)。読んだモデルの `save_pretrained` は DLMKit の名前で書き、`DiffusionLanguageModel.from_pretrained` だけで読み戻せる(3 節の transformers の内部への依存の表)。

トークナイザーとチャットの雛形は、transformers のものをそのまま使う。DLMKit はテキストの層を足さない。`AutoTokenizer` は、配布元の `tokenizer_config.json`(LLaDA は `trust_remote_code: true`、Dream は自前のクラス `DreamTokenizer` と `auto_map`)のために配布元のコードを動かすかを尋ねるので、`PORTS[name].tokenizer_class` のクラスで読む: LLaDA は `PreTrainedTokenizerFast`、Dream は `Qwen2Tokenizer`。どちらも `apply_chat_template` で配布元の雛形を当て、配布元のトークナイザーと同じトークンの列になる(印 `published_ports` のテスト)。LLaDA のマスクのトークン(126336)は、語彙には `<|mdm_mask|>` としてあるが、トークナイザーの `mask_token` ではなく、設定の `mask_token_id` で指す。Dream と DiffuCoder のマスクのトークンは `<|mask|>`(151666)で、トークナイザーの `mask_token` である。DiffuCoder の Instruct と cpGRPO のトークナイザーの `pad_token` は `<|dlm_pad|>`(151667)で、左詰めのバッチはこれで詰める(注意のマスクを渡すので、詰め物のトークンの値は出力に影響しない)。LLaDA-8B-Base のトークナイザーは、Instruct の雛形を持つが、雛形が使う `<|start_header_id|>`、`<|end_header_id|>`、`<|eot_id|>` を特別なトークンとして登録していない(Base は指示に従うよう学習されていないので、ふつうはテキストをそのまま与える)。

### プリセットと、学習の目的関数

`llada_config()` と `dream_config()` は、公開のモデルの形の `DiffusionLanguageModelConfig` を返す。過程、パラメータ化、目的関数は両方で同じである。

- 過程: `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask_token_id)`。`alpha(t) = 1 - t` なので、マスクの割合は `t` そのものである。マスクのトークンは LLaDA が 126336、Dream が 151666。
- パラメータ化: `SoftmaxParameterization()`。配布元の交差エントロピーと同じく、マスクのトークンも正規化に含める。
- 目的関数: `MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))`。LLaDA の論文の式 3 と、配布元の学習の手引き(GitHub `ML-GSAI/LLaDA` の `GUIDELINES.md`)の損失である: 割合 `p` を `[1e-3, 1]` から一様に独立に引き、各トークンを確率 `p` でマスクし、マスクしたトークンの交差エントロピーを `1 / p` で重み付けし、和をトークンの数で割る。MDLM の重み `-alpha'(t) / (1 - alpha(t))` は `1 / t` になる。重みは `1 - alpha(t)` を float32 で計算するので、配布元の `1 / p` とは小さな `t` で相対 1e-5 程度違う(`test_the_fine_tuning_loss_is_llada_s`)。
- プロンプトと応答の学習は、3 節の文脈の位置(`labels` が `-100`)で表す。文脈はきれいなまま注意され、採点されない。LLaDA の SFT は、応答の後を EOS で詰め、その EOS も応答として採点するので、それは有効な目標の位置として渡す。
- 長さの上限: LLaDA は `max_position_embeddings = 4096`(配布元の RoPE の表の長さ。移植はそれより長い入力にも表を作るが、配布元との一致はこの長さまでしか確かめていない)。Dream は 131072(`Qwen2Config` の値)。

**LLaDA の SFT の正規化(`MDLMObjective(normalization="sequence")`)。** LLaDA の SFT は、各系列の損失をその応答の長さで割ってからバッチで平均する(Nie et al. (2025)、arXiv:2502.09992 の式 5 の推定量を、付録 A.3 のアルゴリズム 2 が `1 / (t L')` で割る。`L'` は応答の長さで、付録 B.1 のとおり詰め物の EOS を含む。配布元の `GUIDELINES.md` の SFT の損失も同じ式)。`MDLMObjective` の選択肢 `normalization` がこれを選ぶ。

- `"token"`(既定): バッチの重み付きの NLL の和を、採点するトークンの数で割る。以前のとおりで、既定の損失はビット単位で変わらない(`test_the_default_loss_is_bitwise_the_token_normalised_sum`。固定値のテストも変わらず通る)。この選択肢を持たない保存済みの設定は `"token"` で読まれる。
- `"sequence"`: 系列 `b` ごとに、重み付きの NLL の和 `(1 / t_b) Σ_i 1[x_t^i = M] (−log p(x_0^i))`(採点する位置の和)を、その系列の採点する位置の数 `L'_b`(有効で、文脈でない位置の数)で割り、系列について平均する。採点する位置を1つも持たない系列は `L'_b` が無いので、項にも数にも入れない(LLaDA の手引きはこの場合を定めておらず、DLMKit の決め方である)。指標 `diffusion_loss` はこの値である。
- 手計算との一致: 応答の長さが違い、詰め物と文脈(`-100`)のある3系列の小さな例で、損失が手計算の値になることを確かめる(`tests/objectives/test_mdlm_normalization.py`)。応答の長さがそろっていれば、2つの正規化は同じ値になる。
- プリセットの目的関数は変えていない(既定の `"token"`)。LLaDA の SFT の形で学習するときは、`model.swap(objective=MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False), normalization="sequence"))` とする。

**Dream の CART(実装していない)。** Ye et al. (2025)(Dream 7B、arXiv:2508.15487)の 4.2 節の、文脈に応じたトークンごとの雑音の再割り当て(CART)は、マスクした位置 `n` の損失を `w(t, x_t, n) = ½ Σ_i 1[x_t^i ≠ MASK] Geo(p, |n − i| − 1)`(式 5)で重み付けし、`−E[Σ_n 1[x_t^n = MASK] w(t, x_t, n) log p(x_0^n | x_t)]`(式 4)を損失にする。論文の本文と付録(HTML 版の全文)を読んだが、次のものが書かれておらず、式だけからは実装を決められない。推測で埋めず、実装していない。

- `Geo(p, k)` の定義。幾何分布の確率質量関数には、`k = 0` から始まる `(1 − p)^k p` と、`k = 1` から始まる `(1 − p)^(k−1) p` の2つの慣習がある。`|n − i| − 1` は隣の位置で 0 になるので前者らしいが、論文は定義を書いていない。
- `p` の値。論文は `p ∈ (0, 1]` が分布の鋭さを決めると書くだけで、学習に使った値を書いていない。
- `1 / t` の重みとの関係。式 4 と式 5 に `1 / t` は無く、`w` は「`w(t)` を一般化した項で、柔軟に設計できる」と書かれている。`1 / t` を置き換えるのか、掛け合わせるのかは明示されていない。
- 損失の正規化(トークンの数、系列の数、応答の長さのどれで割るか)。式 4 は正規化しない和である。
- 学習の時刻の分布の `eps`(上の段落と同じく未確認)。
- 参照の値。CART の切り分けの実験(アブレーション)も、照合できる数値も無い。

足すときは、これらを配布元の学習のコードか著者の記述で確かめ、確かめたものを出所とともにここに書いてから、手計算のテストを付けて目的関数の選択肢にする。

既存の部品で表せず、作っていないもの:

- LLaDA の事前学習は、データの 1 % を `[1, 4096]` の一様な長さに切る。データの側の扱いで、目的関数ではない。
- Dream の論文の CART(上)。
- Dream の学習の `eps` の値は、論文に書かれておらず未確認である。Dream のプリセットは LLaDA と同じ値を使う。

### 配布元のネットワークとの一致

固定した入力(乱数のトークン、マスク、左詰めの詰め物、チャットの雛形の問いとマスク、の 7 通り)に対する配布元のネットワークのロジットを、配布元のコードと、配布元が固定した transformers(LLaDA 4.38.2、Dream 4.46.2)の使い捨ての環境で記録し、小さな参照のファイル(`tests/models/ports/references/`、ロジットのテンソル全体の SHA-256、すべての位置の argmax、固定した座標の値、数値の設定)としてリポジトリに置いた。作り方は `tests/models/ports/generate_references.py` にある。重みのダウンロードが要る比較は、印 `published_ports` のテスト(`tests/models/ports/test_published_ports.py`)で、`DLMKIT_PORT_WEIGHTS` が重みのディレクトリを指すときだけ動き(指していて、モデルのディレクトリが無ければ失敗する)、CI では動かない。GPU の bf16 で 7 通りすべて、CPU の float32 で短い 2 通りと詰め物のある 1 通りが、ビット単位で一致した(結果は `docs/validation.md`)。同じ方法で、LLaDA-8B-Base、LLaDA 1.5、Dream-v0-Base-7B、DiffuCoder-7B-cpGRPO の参照も記録した(配布元のネットワークの環境は、DiffuCoder だけ、配布元の GitHub が固定する transformers のコミット `acdbe627`)。結果は `docs/validation.md` にある。DiffuCoder-7B-Base と -Instruct は重みをダウンロードしておらず、一致は未確認である(ネットワークのコードは cpGRPO と同じファイル)。

重みの要らない性質は、小さな乱数の設定で CI のテストにする(`tests/models/ports/test_ports.py`): 構築、名前の付け替えが公開の名前をちょうど覆うこと、公開の配置のファイルからの読み込み、保存と読み戻しが DLMKit の名前でビット単位に一致すること、双方向の注意(後のトークンを変えると前の位置のロジットが変わる)、詰め物(左詰めの行が同じ列を単独で与えたときと同じ出力になること、左詰めのプロンプトと応答のバッチの学習)、bf16、SDPA の核の設定(順に呼んだときに呼び出しの後で元に戻ること、無効にすると触れないこと)、RoPE の表と回転の精度、配布元の設定の欄の扱い、プリセットの形と LLaDA の損失。

### PEFT、量子化、`device_map`

移植は、ほかのネットワークと同じく、層をモジュールとして呼び(`test_every_layer_is_called_as_a_module`)、`get_input_embeddings` を持ち、`_no_split_modules`(`LLaDADecoderLayer`、`Qwen2DecoderLayer`)が組み立てたモデルに届く。LLaDA は勾配のチェックポイントにも対応する。全般の確認は段 4 で行う。ここでは、実際の重みで、4bit の量子化(bitsandbytes の NF4)の上の LoRA(`q_proj`、`v_proj`)で 1 ステップ学習できることを手で確かめた(結果は `docs/validation.md`)。transformers 5.26 は bitsandbytes の量子化で Hub のカーネル(`kernels`)を読みに行くので、オフラインでは `use_kernels=False` を渡す。LLaDA-8B-Instruct では、4 bit の上の LoRA を実際の大きさで学習し(4 × 4 の数独、GPU 1 枚で 50 分)、アダプターの保存と、新しく読んだ量子化の土台への読み戻しがロジットと生成をビット単位で再現することも確かめた([validation.md](validation.md#qlora-fine-tuning-of-llada-8b-instruct))。勾配のチェックポイントは、組み立てたモデルではなくネットワーク(`model.network.activation_checkpointing_enable()`)で有効にする。

### 生成

2つのサンプラーが、配布元の生成のルーチンを再現する(`dlmkit.samplers.llada` と `dlmkit.samplers.dream`、1ステップの式は `dlmkit.functional.remasking`)。どちらもループを持つ形と1ステップの形(`LLaDAScheduler`、`DreamScheduler`)を持ち、汎用のループで回した結果はビット単位で一致する。乱数はすべて渡した生成器から引く(配布元のルーチンは torch の大域の生成器から引くが、同じ種の生成器で同じ順に引くので、同じ乱数になる)。

`LLaDASampler` は、LLaDA の GitHub の `generate.py` の `generate` である。

- 生成する位置を `block_length` のブロックに分けて前から埋める(既定は1つのブロック。短いブロックは LLaDA の半自己回帰の remasking)。ステップの数をブロックに均等に割り、各ブロックの初めのマスクの数を、そのステップに `n // steps` ずつ、最初の `n % steps` ステップに1つ多く配る。
- 各ステップでモデルを1回呼び、ロジットに `temperature` の Gumbel の雑音を float64 で足した argmax を候補にする(温度 0 なら argmax)。確信度は、ロジットの型(bf16 のネットワークでは bf16)の softmax での候補の確率(`"low_confidence"`)か、一様乱数(`"random"`)で、今のブロックより後の位置は選ばない。各行で、確信度の高い順に配った数だけ明かす(行ごとの `torch.topk`)。
- `cfg_scale` が正なら、バッチと、プロンプト(詰め物を含む)をマスクにした写しを1回の呼び出しで予測し、`u + (scale + 1)(c - u)` で合わせる。2倍のバッチを1回で呼ぶのは、2回に分けると行列積の核が変わり、ビット単位で一致しないからである。モデルを呼ぶ回数は `num_steps` のままである。
- 再現しないもの: 特定のトークンのロジットを変える選択肢(`logits_eos_inf`、`confidence_eos_eot_inf`、思考の終わりの後押し)と、`var_generate`。
- 既定(`LLaDASampler()`、`llada_config` の既定のサンプラー)は `generate` の既定: 128 ステップ、1つのブロック、温度 0、`"low_confidence"`、ガイダンスなし。生成する長さはサンプラーではなく `seq_len` で決める(ルーチンの既定は 128 トークン)。この既定はルーチンの既定を再現するもので、最もよい生成の設定として勧めるものではない。
- ルーチンとの違い(参照の実行には現れない場合だけ): 行の書ける位置(生成する位置で、かつマスク)が、そのステップに配った数より少ないとき、それだけを明かす。ルーチンは、そのとき今のブロックより後のマスクの位置にも候補を書く(前のステップでマスクのトークンを選んだときにだけ起きる)。

`DreamSampler` は、Dream の重みのリポジトリの `generation_utils.py` の `diffusion_generate` である。

- 時刻の格子は `linspace(1, eps, num_steps + 1)`(float32)で、各ステップは格子の1つ目の時刻でモデルを1回呼ぶ。
- `algorithm="origin"`: 各マスクの位置を確率 `1 - s/t`(最後は 1)で明かし、トークンを引く。これは `alpha(t) = 1 - t`、この格子、`final_step="reveal"` の `MaskedAncestralSampler` と同じアルゴリズムだが、トークンの引き方(温度、top-p、top-k、ロジットの型の softmax、`Categorical` の検証)がルーチンのものなので、同じトークンにはならない。そのため既存のサンプラーに選択肢を足さず、別のサンプラーにした。
- `"maskgit_plus"`、`"topk_margin"`、`"entropy"`: 各マスクの位置にトークンと確信度(確率、上位2つの確率の差、負のエントロピー)を求め、各行で `int(m (1 - s/t))`(最後のステップはすべて。`m` は行あたりのマスクの数の平均)の位置を、確信度の高い順に(`algorithm_temperature` が正なら確信度の softmax から引いて)明かす。
- トークンの引き方: 温度で割り、top-p、top-k の順に絞り、ロジットの型で softmax をとる。温度が正なら `torch.distributions.Categorical` と同じく正規化し直して検証し、`torch.multinomial` で引く。配布元のルーチンは、この検証(または引くこと)が失敗すると、そのステップの全部の行で最も確率の高いトークンに切り替える。bf16 ではそれが時々起きる(参照の実行では、温度が正の約 560 ステップのうち 1 回)。サンプラーも同じにする。
- 既定(`DreamSampler()`、`dream_config` の既定のサンプラー)は、`diffusion_generate` に生成の設定を渡さないときにルーチンが使う値である: 512 ステップ、`eps=1e-3`、`"origin"`、温度 1.0、`top_k=50`、top-p なし。ルーチンは設定をモデルの設定から作り(`DreamGenerationConfig.from_model_config`)、transformers 4.46.2 のモデルの設定が持っていた生成の古い既定値(`temperature=1.0`、`top_k=50`、`top_p=1.0`)がそこに入る。リポジトリの `generation_config.json` の `top_k: null` は、ルーチンが読まない。参照の実行で、ルーチンの実際の値を記録して確かめた。この既定は、配布元が固定した transformers での実際の設定を再現するもので、最もよい生成の設定として勧めるものではない。
- ルーチンとの違い(参照の実行には現れない場合だけ): 確信度のアルゴリズムは、全部の行に同じ数(行あたりのマスクの数の平均から決める)を明かす。すべての行がその数以上の書ける位置を持てば、選び方はルーチンと同じ(バッチ全体の1回の `topk` か `multinomial`)である。書ける位置がその数より少ない行があるとき(全体のキャンバスで行ごとにプロンプトの長さが違う、または前のステップでマスクのトークンを選んだ)、ルーチンはその行でも同じ数を選び、プロンプトや詰め物の位置にマスクのトークンを書くか、引くことに失敗する。サンプラーは、その行では書ける位置だけを(行ごとの `topk` か `multinomial` で)すべて明かし、書ける位置の無い行は変えない。固定した位置は、どちらの形でも書かない。
- DiffuCoder: 配布元の `generation_utils.py` は Dream のものの写しで、`_sample` が時刻の格子の終わりを設定の `eps` によらず `1e-12` にすることだけが、生成を変える違いである(上の「ネットワークを共有する公開モデル」)。`DreamSampler(eps=1e-12)` で同じになる。`diffucoder_config` の既定のサンプラーはこれで、ほかの値は、DiffuCoder の配布元が固定した transformers でルーチンが実際に使った値を参照の実行で記録して決めた(`references/diffucoder-7b-cpgrpo.generation.json` の `routine_defaults`)。
- ずらし: Dream の移植は、出力を位置に合わせてずらす(各行の最初の有効な位置は自分の出力。上の表)。ルーチンは全部の行を物理的な位置で1つずらすが、ルーチンが出力を読むのはプロンプトの後の位置だけなので、生成は同じになる。

**パラメータ化とマスクのトークン。** 配布元のルーチンはどちらも、マスクのトークンを選ぶトークンから除かない(LLaDA は語彙全体の argmax、Dream は語彙全体の softmax から引く)。マスクのトークンを選んだ位置は、明かした扱いのままマスクで残り、後のステップの数はそれを補わない(マスクが残れば、後のステップで再び選ばれうる)。確率は語彙全体で正規化する。これは移植のプリセットの `SoftmaxParameterization`(マスクのトークンにも確率を置く)と合う。2つのサンプラーは、`zero_mask_probability` の保証を求めない(`ConfidenceUnmaskingSampler` の検査は変えない)。代わりに、ネットワークの生のロジットを予測の欄 `logits`(`Prediction.logits`、ネットワークの型のまま)として求める。ルーチンの出力は bf16 のロジットの上の計算(bf16 の softmax の同順位など)にビット単位で依り、float32 の `log_probs` からは再現できないからである。`SoftmaxParameterization` は、`log_probs` に加えて `logits` を出す(`logits` はネットワークの出力のテンソルそのもの)。`log_probs`(float32 の log-softmax)は、最初に読まれた時に計算する(`SoftmaxPrediction`)。2つのサンプラーは `logits` だけを読むので、float32 の `[B, L, V]` のテンソルを作らない。語彙が 126,464 の LLaDA では、32 行、長さ約 600 のバッチで、このテンソルが 9 GiB になり、GPU 1 枚(48 GiB)のメモリを超えたため、こうした。予測の型は、欄を計算せずに持つかを答える `has(field)` を持ち、`model.predict` の `provides` の検査はそれを使う。`logits` を出さないパラメータ化(SUBS など)のモデルは、2つのサンプラーが `IncompatibleComponentsError` で拒む。マスクのトークンが出力に残りうるので、2つのサンプラーの出力(`SamplerOutput`)は、生成した位置に残ったマスクの数を行ごとに `num_masked`(`[B]`)に持つ(ほかのサンプラーでは `None`)。呼び手はトークンを走査しなくてよい。

**書き方。** 1ステップの関数(`dlmkit.functional.remasking`)は、ルーチンを読んで振る舞いを書き出し、その仕様(何を計算するか、トークンを決める同順位と端の規則)を各関数の docstring に書いてから、DLMKit の書き方で実装した(たとえば nucleus の絞り込みは、並べた累積確率から自分の形で作った保持のマスクを逆の置換で戻す。位置の選択は、書ける位置のマスクと torch の関数で表す)。ルーチンと同じにしたのは、出力のビットを決める数値の演算とその順序(ロジットの型の softmax、float64 の Gumbel の式、温度、top-p、top-k、softmax の順、累積和の取り方、行ごとの `topk`、`Categorical` の正規化と検証、乱数を引く順)だけで、その箇所にはコメントでそう書いた。

**一致。** 配布元のルーチンを、配布元のコードと固定した環境(ロジットの参照と同じ)で動かし、出したトークンを参照のファイル(`tests/models/ports/references/*.generation.json`、作り方は `generate_generation_references.py`)に置いた。LLaDA は 8 通り(ルーチンの既定、温度 0、ブロック、3 つの問いの左詰めのバッチ、温度 0.7 と 0.5、`"random"`、ガイダンス)、Dream は 8 通り(既定、3 つの確信度、左詰めのバッチ、温度 0.2 と top-p、`"origin"` の温度 0.2、`algorithm_temperature`)で、種のある実行は `torch.manual_seed` の後に呼んだ。印 `published_ports` のテスト(`tests/models/ports/test_published_generation.py`)が、移植の上のサンプラーで同じトークンになることを、ループの形と1ステップの形の両方で確かめる。GPU の bf16 で 16 通りすべてが一致した(`docs/validation.md`)。同じ方法で、LLaDA-8B-Base と LLaDA 1.5(LLaDA と同じ 8 通り。Base は問いを平文にした)、Dream-v0-Base-7B(Dream と同じ 8 通り、平文の問い)、DiffuCoder-7B-cpGRPO(9 通り。モデルカードの設定と問いの実行を含む)の 33 通りも一致した。

### Nemotron-Labs-Diffusion(ネットワークだけ)

状態: ネットワーク、組み立てたモデル、読み込み、自己回帰のモードの読み込み、8B Instruct での配布元のネットワークとのロジットの一致。配布元の生成のルーチンは無い(下)。

Nemotron-Labs-Diffusion(NVIDIA、2026。技術報告 "Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding")は、Ministral 3 の網を、自己回帰(AR)の損失とブロック単位の拡散の損失で学習し続けたモデルである。同じ重みが、注意の向きを変えるだけで、AR(因果の注意)と拡散(双方向の注意)の両方で動く。配布元のコードは、注意の層ごとの属性で向きを切り替える。

**ネットワークの対応。** 配布元のネットワーク(`modeling_ministral.py` と `modeling_nemotron_labs_diffusion.py`)は、transformers の Ministral3 の写しに、注意の向きの切り替えと、出力層 `diffusion_head` を足したものである。移植は、transformers 本体の `Ministral3Model` を `config.is_causal = False` で使う。違いと、そのそれぞれが数値に効かない理由:

| 項目 | 配布元 | 移植(本体の `Ministral3Model`) |
|---|---|---|
| 名前 | `encoder.*`、`diffusion_head.weight` | `model.*`、`lm_head.weight`(`NEMOTRON_DIFFUSION_KEY_MAPPING` の2つの正規表現。中の名前は同じ) |
| 拡散のモードの注意 | SDPA に `attn_mask=None, is_causal=False` を渡す | マスクが無ければ、transformers の双方向のマスクは `None` になり、SDPA の `is_causal` は設定の `is_causal`(False)から来る(3 節の表)。同じ呼び出しになる |
| AR のモードの注意 | transformers の因果のマスク(詰め物が無ければ `None` で、SDPA の `is_causal=True`) | 本体の `Ministral3ForCausalLM` の既定と同じ |
| RoPE(YaRN) | transformers の `ROPE_INIT_FUNCTIONS["yarn"]`。sin/cos は `inv_freq` と位置の行列積(内側の次元が 1) | 同じ表(transformers 5.0.0 と 5.26.0 で、6 つの公開の設定の `inv_freq` が同じ値になることを確かめた)。sin/cos は要素ごとの積で、内側の次元が 1 の行列積と同じ値になる(一致で確かめた) |
| 問いの尺度(Llama 4) | `cache_position` で計算 | `position_ids` で計算。位置 16384 未満ではどちらも 1 を掛けるだけである。それより長い入力での一致は未確認 |
| 詰め物 | 拡散のモードは `attention_mask` を捨てる | 詰め物の鍵を隠し、位置を各行の最初の有効なトークンから数える(Dream と同じ考え方)。配布元に対応するものが無く、参照も無い |

移植の呼び方(3 節)の `attention_mask` は、入力 `[B, L]` と同じ `B` と `L` の、`[B, L]` の詰め物のマスクか、`[B, 1, L, L]` の構造のマスク(問いが鍵に注意してよいところが True)である。ほかの次元と形(行の間の放送を含む)は拒む。値は bool か、0 と 1 だけの整数か浮動小数点で、加算のマスク(負の値)などほかの値は拒む(どちらも `ValueError`)。構造のマスクは、加算のバイアス(注意してよいところが 0、ほかは活性の型の最小値)にして注意に渡し、位置は `0 .. L - 1` にする。transformers の eager の注意は 4 次元のマスクをスコアに足すだけで、bool のままでは禁じた鍵が除かれないので、バイアスにする(SDPA と eager で同じ結果になることをテストで確かめる)。SDPA と eager のほかの注意の実装(FlexAttention、FlashAttention など)では、構造のマスクを拒む。バイアスの型は、transformers 自身のマスクと同じくパラメータ(入力の埋め込み)の型で、autocast の下でもそうである。構造のマスクの問いの行は、どれも少なくとも1つの鍵(たとえば自分)に注意してよいとしなければならない。どの鍵にも注意しない行の出力は、transformers の加算のマスクと同じく定まらない(すべての鍵が同じ最小値になり一様に注意し、eager の float16 では NaN になりうる)。拒みはしない。値の検査はマスクの値を毎回すべて調べるが、bool のマスクはこの検査を飛ばすので、多くの呼び出しで使い回す構造のマスクは bool で渡すのがよい。配布元のブロックの復号の1回の呼び出し(接頭を因果の注意で通してキャッシュに置き、ブロックはキャッシュと自分に双方向に注意する)は、接頭を因果、ブロックの行をすべて True にしたマスクで、列全体を1回通すことと数式の上で同じである。ただし行列の形が違うので、ビット単位では一致しない(下の一致の節に差を記録する)。同じ呼び出しをビット単位で再現するには、移植の背骨 `network.model` を transformers のキャッシュ(`DynamicCache`)と順伝播の引数 `is_causal` で2回呼ぶ(接頭は `is_causal=True`、ブロックは `is_causal=False`)。これは transformers の仕組みのままで、DLMKit のサンプラーはまだ使っていない。

**自己回帰のモード。** `load_published_causal_lm(name)` は、同じ公開のファイルを、同じ付け替えで transformers の `Ministral3ForCausalLM` に読む(設定は `nemotron_diffusion_causal_lm_config` が作る `Ministral3Config`)。transformers のモデルそのものなので、`generate` とキャッシュはそのまま使える。DLMKit は AR のモデルを部品として扱わない。transformers は読み込みの付け替えを覚えていて、`save_pretrained` の既定で配布元の名前で保存するので、`Ministral3ForCausalLM` の名前で保存するときは `save_original_format=False` を渡す。移植の `NemotronDiffusionModel` を保存したもの(`model.*`、`lm_head.*`)も、`Ministral3ForCausalLM` の名前と同じなので、その設定で読める。

```python downloads
import torch
from transformers import PreTrainedTokenizerFast

from dlmkit.models import load_published
from dlmkit.models.conversion import PORTS, load_published_causal_lm

name = "nemotron-labs-diffusion-8b-instruct"
port = PORTS[name]
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    port.repository, revision=port.revision
)
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is the capital of France?"}],
    add_generation_prompt=True,
    tokenize=False,
)
prompt = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]

# The diffusion mode: the network attends bidirectionally; the output at a
# position is the prediction for that position.
model = load_published(name, dtype=torch.bfloat16).to("cuda")
mask_id = model.network.config.mask_token_id
canvas = torch.cat([prompt, torch.full((1, 32), mask_id)], dim=1).to("cuda")
with torch.no_grad():
    logits = model.network(input_ids=canvas).logits

# A causal prefix and a block that attends to every position, as in the
# publishers' block decoding (computed in one pass).
length, prefix = canvas.shape[1], prompt.shape[1]
allowed = torch.ones(length, length, dtype=torch.bool, device="cuda").tril()
allowed[prefix:] = True
with torch.no_grad():
    block = model.network(input_ids=canvas, attention_mask=allowed[None, None])
del model

# The autoregressive mode of the same weights: transformers' own causal model.
causal = load_published_causal_lm(name, dtype=torch.bfloat16).to("cuda")
out = causal.generate(prompt.to("cuda"), max_new_tokens=32, do_sample=False)
print(tokenizer.decode(out[0, prompt.shape[1] :], skip_special_tokens=True))
```

**設定。** `nemotron_diffusion_config_from_published` は、公開の `config.json` のすべての欄を、読む欄、配布元の値でなければ拒む欄(`dlm_paradigm` が `"bidirectional"` 以外、`attention_bias`、`mlp_bias`、`tie_word_embeddings`、`sliding_window`)、ネットワークに関係しないので無視する欄(学習の損失の重み、学習のブロックの長さ、`attn_implementation`、`use_cache`、`torch_dtype` など)に分ける。`dlm_paradigm` の `"block_diff"` は、配布元のコードでは FlexAttention の学習用の2つの流れのマスクで注意するので、拒む。`pad_token_id` は、公開の設定に無いので None にする(`Ministral3Config` の既定の 11 は、Instruct の会話の終わりのトークンで、埋め込みの `padding_idx` になり勾配を受けなくなる)。

**名前と大きさ。** `load_published` の名前は `"nemotron-labs-diffusion-{3b,8b,14b}-{base,instruct}"` の 6 つで、Hub の Instruct のリポジトリは接尾辞が無い(`nvidia/Nemotron-Labs-Diffusion-8B`)。どれも、読んだリビジョンに固定した。6 つのリポジトリの配布元のコードは同じ MD5 で、`config.json` は形(3B は幅 3072、26 層。8B は 4096、34 層。14B は 5120、40 層、`rope_theta` 1e9)と、Base の長さ(3B-Base と 8B-Base は `max_position_embeddings` 4096、YaRN の `factor` 0.25。14B-Base は Instruct と同じ)と、`eos_token_id`(Base は 2、Instruct は 11)だけが違う。transformers は 1 未満の `factor` に警告を出すが、表は 5.0.0 と 5.26.0 で同じ値である。配布元のネットワークとの一致を確かめたのは 8B Instruct だけで、ほかの 5 つは未確認である(重みをダウンロードしていない)。トークナイザーは `PreTrainedTokenizerFast` で読む(`auto_map` が無く、配布元のコードは要らない)。マスクのトークン 100 は `<SPECIAL_100>` として登録されている。

**一致。** 配布元のネットワークのロジットを、配布元のコードと公開の `config.json` の版の transformers(5.0.0)の使い捨ての環境で記録し(`tests/models/ports/generate_nemotron_diffusion_references.py`)、3 種類の呼び出しを比べる(印 `published_ports` の `tests/models/ports/test_published_nemotron_diffusion.py`): 拡散のモードの呼び出し(列全体、双方向)、AR のモードの呼び出し(`Ministral3ForCausalLM`)、配布元のブロックの復号の1回の呼び出し(キャッシュで2回呼ぶ形はビット単位で、構造のマスクで1回通す形は argmax と差の上限で)。8B Instruct の CPU の float32 で、拡散と AR のモードとキャッシュで2回呼ぶ形がビット単位で一致し、構造のマスクで1回通す形は argmax が一致し、差は 5.4e-6 以下だった。GPU の bf16 での比較は記録が無い(`docs/validation.md`)。

**プリセット。** `nemotron_diffusion_config()` は、8B Instruct の形のネットワークに、`MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 100)`、`SoftmaxParameterization()`、`MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))` を組む。目的関数は、公開のコードの `"bidirectional"` の学習の損失(LLaDA の形: マスクの割合 `p = (1 - 1e-3) t + 1e-3`、マスクした位置の交差エントロピーを `1 / p` で重み付け)を、既存の部品で表したもので、LLaDA のプリセットと同じである。表せず、作っていないもの:

- 技術報告の学習の目的関数 `L = L_AR + α L_diff`(`α = 0.3`、式 3)。`L_diff` はブロック単位の拡散の損失(式 2)で、雑音の列ときれいな列を連結した1回の順伝播で、雑音のブロックの中は双方向、きれいな接頭へはブロック単位で因果、きれいな列の中は因果、というマスクで計算し、同じ順伝播の AR の損失と足す。DLMKit には、2つの流れの入力、その注意のマスクを作る目的関数、AR の損失が無い。
- 損失の正規化。配布元のコードはマスクした位置の数で割り(バッチ全体で割る global loss averaging、報告の式 5)、DLMKit は採点する位置の数で割る。
- 2 段の学習(AR だけ、次に両方)と、データ並列の rank ごとに変えるマスクの割合。

**生成。** 配布元の生成のルーチンは再現していない。プリセットは既定のサンプラーを持たない(`config.sampler` は None で、`default_sampler` は理由を示して失敗する)。配布元の拡散の復号(`generate`)は、プロンプトを因果の注意で通して KV キャッシュを作り、最後の位置の AR の予測をブロックの最初のトークンにし、32 トークンのブロックを、キャッシュを読むだけの双方向の呼び出しで、確信度の順と閾値で明かし、ブロックを因果の注意で通してキャッシュに書き、次のブロックへ進み、EOS で止める。DLMKit には、接頭のキャッシュ、呼び出しごとの注意の向きの切り替え、ブロックの AR の種、閾値の明かし方、可変長の停止が無い(ブロック拡散の機構として 0.3 で扱う)。自己投機(`linear_spec_generate`)と、その下書きの LoRA(`linear_spec_lora`)も無い。DLMKit の既存のサンプラーのうち、ソフトマックスのパラメータ化で動くもの(`MaskedAncestralSampler`、`LLaDASampler`)は、キャンバス全体を毎回双方向に通し、このネットワークの上でも動く(`test_masked_samplers_run_over_the_whole_canvas`)。ただしそれは配布元の手順ではなく(プロンプトも双方向に注意され、ブロックの種の AR の予測も無い)、出力の質は確かめていない。

### 移植の足し方

1. 配布元のネットワークのコードと設定を読み(取り込めるかどうかは `docs/licensing.md` の方針による)、層の構成、数値の精度(正規化、RoPE、注意のマスク、計算の核)、名前、出力の位置の約束を書き出す。読んだもの(リビジョンとライセンス)を、メンテナーの記録に残す(扱いの方針は `docs/licensing.md`)。
2. transformers 本体のクラスで同じ数値になるなら、それを使う(Dream)。ならなければ、本体の部品で組める範囲を使って小さな子クラスを書く(LLaDA)。数値の約束は設定の欄にする。ネットワークの呼び方(3 節)を持たせ、`save_pretrained` が自分の名前で書くようにする(`OwnNamesOnSave`)。
3. 公開の `config.json` を設定に写す関数と、名前の付け替えを `dlmkit.models.conversion` に書き、`PORTS` に名前、リポジトリ、リビジョン、トークナイザーのクラスを足す。プリセットを `dlmkit.models.presets` に足す。
4. 配布元のロジットの参照を `generate_references.py` で作り(配布元の固定した環境、オフライン、認証情報なし)、印 `published_ports` のテストと、小さな乱数の設定の CI のテストを足す。
5. 配布元の生成のルーチンを読み、既存のサンプラーで同じトークンになるか確かめる。ならなければ、1ステップの式を `dlmkit.functional` の純関数にし、ループを持つ形と1ステップの形のサンプラーを書く。ルーチンの出したトークンを `generate_generation_references.py` で記録し、一致をテストにする。既定のサンプラーを、ルーチンの既定にする。

## 6. データ

状態: 実装済み(段 6)

DLMKit はデータセットを持たず、配布もしない。データは Hub の ID とリビジョンで指し、`datasets`(extra `datasets`)で読む。ライブラリが持つのは、手法の定義の一部である前処理(トークン化の慣習、系列への詰め方、足す特別なトークン、長さ)を、純関数にしたものと、collator である。雑音を加えるものは置かない(雑音はモデルの目的関数が、明示した生成器で加える)。

| 名前 | 内容 |
|---|---|
| `pack_documents(documents, block_size, *, separator_id=None, bos_id=None, eos_id=None)` | 各文書の後に `separator_id` を足し、順につないで1本の流れにし、`block_size` から枠のトークンの数を引いた長さで切り、各切れの前に `bos_id`、後に `eos_id` を置く。最後の切れに満たない余りは捨て、数える(`Packed` の `documents`、`tokens`、`dropped`)。標準のライブラリだけを使う純関数で、それ以外にトークンを失いも重ねもしない(テストが性質として確かめる) |
| `truncate_and_pad(rows, max_length, *, pad_id=0)` | 行を保存されたまま(トークンを足さずに)`max_length` で切り、右を `pad_id` で詰め、`attention_mask`(1 と 0)を付ける |
| `packing_map(block_size, *, column="input_ids", ...)` | `pack_documents` を `datasets.Dataset.map(..., batched=True)` の関数にしたもの。バッチごとに詰めるので、余りはバッチごとに捨てられ、結果は `batch_size` に依る |
| `tokenize_documents(tokenizer, texts)` | 特別なトークンを足さないトークン化(transformers のトークナイザーか `tokenizers.Tokenizer`)。手法が足すトークンは、詰め方の関数で足す |
| `load_hub_dataset(repo_id, *, revision, split, **kwargs)` | `datasets.load_dataset` に、完全なコミットの id のリビジョンを必須にして渡す(extra `datasets`)。キャッシュ、ストリーミング、トークンなどは `datasets` のまま |
| `DiffusionLanguageModelCollator(pad_token_id)` | 例を右に詰めて学習のバッチにする(8 節の「バッチと collator」)。`dlmkit.training.DiffusionLanguageModelCollator` としても引ける |
| `text8_sequences(corpus, split, *, seq_len=256)`、`encode_text8`、`decode_text8`、`TEXT8_*` | text8 の慣習。27 文字を id 0〜26 に、マスクを 27 にし(語彙 28)、コーパスを順に学習 9,000 万、検証 500 万、試験 500 万文字に分け、各分割を `pack_documents` で何も足さずに `seq_len` ずつ切る(余りは捨てる)。以前の実装の text8 のレシピと同じ規則である。コーパスの大きさだけを確かめ、内容は `TEXT8_SHA256` と比べて呼ぶ側が確かめる。符号は `bytes`(1文字1バイト)で返し、標準のライブラリだけを使う |
| `sudoku_symmetry(puzzle, solution, *, generator=None)` | 数独の対称性(確率 1/2 の転置、帯と帯の中の行、柱と柱の中の列の並べ替え、数字の付け替え)を1つ引き、問題と解に同じものを当てる(Wang et al. (2025) の HRM の水増し)。各写像が行、列、箱を行、列、箱に写すことをテストが確かめるので、解けた盤は解けた盤に、与えられた数字は同じ数のまま写る |
| `balanced_subset(ratings, count, *, edges=(0, 5, 20, 50), exclude=(), generator=None)` | 難しさの区間から同じ数ずつ引いた行の番号(足りない区間の分は残りから一様に)。既定の区間は、Helbling et al. (2026) が Sudoku-Extreme で使った `rating` の区間 |
| `SudokuCollator(*, digit_token_ids, symmetry_probability=0.0, generator=None)` | 数独の例(`puzzle` と `solution`)を、解のトークンの `input_ids` と、与えられた数字を文脈(`-100`)にした `labels` にする。確率 `symmetry_probability` で `sudoku_symmetry` を当てる |

### 手法ごとの詰め方

以前の実装(v0.5.0)が使った規則と、そこで確かめたこと、確かめていないことである。以前の実装の監査の記録に、学習のデータの詰め方は「未決」として残っていた。この表は、その状態をそのまま引き継ぐ。

| 手法 | 規則 | DLMKit での書き方 | 確かめたこと | 未確認 |
|---|---|---|---|---|
| MDLM(OpenWebText) | GPT-2 のトークナイザーで特別なトークンを足さずに符号化し、各文書の後に EOS(50256)を足してつなぎ、1,022 トークンずつ切って、前後に BOS と EOS(どちらも 50256)を置く。長さ 1,024 | `pack_documents(docs, 1024, separator_id=50256, bos_id=50256, eos_id=50256)` | 以前の実装が MDLM の検証の系列を作った関数(`recipes/mdlm_owt` の `wrap_documents`)と、固定した入力で同じ系列と数になる(固定値) | MDLM 自身のデータの処理は、文書の組ごとに余りを捨てる(組み方は読み込みのバッチとプロセスに依る)。`pack_documents` は1本の流れの最後の余りだけを捨て、`packing_map` はバッチごとに捨てる。どちらも MDLM の組と同じではない。OpenWebText の今の parquet の行の順序が、MDLM の読んだ順序かは未確認。以前の実装はこの規則を検証の系列にだけ使い、学習には使っていない |
| SEDD(small) | 各文書の後に EOS を足してつなぎ、1,024 で切る。前後には何も置かない | `pack_documents(docs, 1024, separator_id=50256)` | 以前の実装が WikiText-103 の探索的な比較に使った関数(`cut_rows`)と、固定した入力で同じ系列と数になる(固定値) | SEDD の学習の詰め方は、以前の実装でも未決のまま残った。WikiText-103 の比較の規則は、その比較のために決めたもので、配布元の組み方とも論文の表の手順とも同じとは言えない(WikiText の detokenize の規則は持ってきていない) |
| SEDD no-EOS(BD3-LM の `sedd-noeos-owt`) | 何も足さずにつなぎ、1,024 で切る | `pack_documents(docs, 1024)` | 以前の実装の関数(`cut_without_end_tokens`)と、固定した入力で同じ系列と数になる(固定値) | これは BD3-LM の検証の規則である。BD3-LM の学習のスクリプトの設定どおりなら、学習のデータは文書の間に EOS が入り、前後に何も置かない(SEDD の行の規則と同じ)。ただし、配布元のコードはキャッシュがあればそれを読むので、実際の学習に使われたデータは未確認 |
| ELF | T5 のトークナイザーでトークン化して保存された行を、そのまま 1,024 で切り、右を id 0 で詰め、有効な位置の印を `attention_mask` にする。EOS は保存された行にあれば残る(足さない) | `truncate_and_pad(rows, 1024, pad_id=0)` | 以前の実装の監査で、配布元の読み込みと学習のステップの規則と一致として扱った(以前の実装はデータの関数を持たず、固定値の比較は無い)。テストは小さな行で規則を確かめる | 標本では、長さ 1,024 の行の約半分が EOS を持たなかった。それが損失に与える影響は確かめていない |

固定値の比較は、関数の規則が以前の実装と同じことを確かめる。上の「未確認」の項目(どの規則で配布の重みが学習されたか)は、この比較では確かめられない。

### collator を `dlmkit.data` に置いた理由

collator(`DiffusionLanguageModelCollator`)は `dlmkit.data` にあり、`dlmkit.training` からも同じクラスを引ける。collator は Lightning にも transformers にも依存せず、データの形(学習の入力の辞書)を決めるものなので、詰め方の関数と同じ場所に置く。

## 7. 評価

状態: 実装済み(段 6)。`lm-evaluation-harness` への出口は段 7 で実装した(8 節)

DLMKit の評価は、自前の「課題」の型を中心にする。自己回帰の言語モデルの評価の道具(`lm-evaluation-harness` など)の型に合わせない。拡散言語モデルには、それらが表せない評価があるからである: 位置を固定した穴埋め(数独など)、生成の設定(サンプラー、ステップ数)を評価の条件の一部にすること、モデルを呼ぶ回数(NFE)と質の兼ね合い、固定した採点器での生成パープレキシティやエントロピーや尤度の上界のような拡散言語モデルに固有の指標。`lm-evaluation-harness` は、任意のつなぐ先(出口)の1つとして扱う(8 節。課題の型はそれに合わせない)。

公開する名前は、すべて `dlmkit.evaluation` から import する。使ってよい import は `dlmkit.evaluation` からのものだけである。`tasks/` と `metrics/` を含め、パッケージの中のモジュールは内部の整理で、公開の import の場所ではない(`tasks` と `metrics` は、中のモジュールが import された後に `dlmkit.evaluation` の属性として見えるが、公開の API ではなく、予告なく変わりうる)。置き場所は次のとおりである。

- パッケージの直下: 実行の仕組み(課題の型と登録表 `_tasks.py`、実行の関数 `_runner.py`、記録を JSON の値にする `_records.py`、スイープ `_sweep.py`)と、比較の規則(`_comparison.py` と、それだけが使う t 分布の分位点 `_student_t.py`)。
- `tasks/`: 組み込みの課題を1つずつ1つのファイルに置く(`sudoku.py`、`sudoku_4x4.py`、`countdown.py`、`humaneval.py`、`unconditional.py`、`masked_likelihood.py`)。プロンプトで解く2つの課題の共通の基底(`prompted.py`)もここに置く。課題の型に依存し、使うのは課題だけで、実行の仕組みはそれを知らないからである。
- `metrics/`: 指標と採点器(`perplexity.py`、`entropy.py`、`words.py`、尤度の上界 `likelihood.py`、採点器の固定 `pins.py`、読み込み `scorer.py`、テキストの採点 `scoring.py`)。

依存の向きは `tasks/` → `metrics/` と仕組み、仕組みの中では `_sweep.py` → `_runner.py` → `_tasks.py` → `_records.py` で、`metrics/` は課題も仕組みも import しない。`tasks/` と `metrics/` の `__init__.py` は何も import しない。組み込みの課題は、その登録名を初めて引いた時(`task_class`、`make_task`)か、そのクラスや関数を `dlmkit.evaluation` から初めて引いた時に、その課題のモジュールだけを import して登録する(ほかの課題のモジュールは import しない)。

### 課題

課題(`Task`)は、例がどこから来るか(`examples()`: Hub のデータセットとリビジョン、または生成したもの。順序は固定)と、どう採点するかを決める。課題には2つの種類があり、実行の関数はクラスで見分ける。

- 生成の課題(`GenerationTask`): 例を生成の依頼にし(`request(example) -> GenerationRequest`: キャンバスの長さ `seq_len`、固定する位置とそのトークン(`prompt_ids` と `prompt_mask`、どちらも `[seq_len]`)、任意で詰め物の印(`attention_mask`、`[seq_len]` の bool で詰め物が False。詰め物は固定し、自由な位置に数えず、注意しない)、残りの自由な位置)、サンプラーが生成し、課題が生成したトークンを採点する(`score(examples, tokens) -> TaskScores`)。課題はモデルを呼ばない。接頭のプロンプトも、キャンバスのどこにでも置く固定の位置も、同じ形で表す。
- モデルで採点する課題(`ModelScoringTask`): 課題が、例をモデルと生成器で直接採点する(`score_with_model(model, examples, *, generator) -> TaskScores`)。サンプラーは使わない。尤度のように、与えた系列をモデルで評価するものに使う。

どちらも、例ごとの指標と、バッチをまたいで足す数(`TaskScores.totals`)を返し、`aggregate` が集計する(既定は例ごとの指標の平均)。`config()` は引数を、`provenance()` は例の出所を記録に書く(既定は例の数と、例の正準な JSON の SHA-256)。

3つ目の種類を足すときは、`Task` を派生させた基底クラス(固有の `kind` と、その種類が実装する抽象メソッド)を `src/dlmkit/evaluation/_tasks.py` に置き、`evaluate` にその種類の分岐を1つ足す。登録表(`register_task`)は、その基底クラスも受け付けるように広げる。今ある2つの種類の約束は変えない。

課題は名前で登録する(`@register_task("name")`、`task_class`、`make_task(name, **arguments)`、`registered_tasks()`)。部品の登録表(2 節)は使わなかった。課題は、例の列や採点器(重みを持つモデル)のような、JSON の値でない引数を持つためである。登録の約束は部品の登録表と同じである(2 節の「登録の約束」)。利用者の課題は、登録するモジュールを import した後に引ける。

組み込みの課題は6つで、どれも文献の名前のある慣習に結び付ける(下の各節)。

| 課題 | 種類 | 登録名 | 例 | 指標 |
|---|---|---|---|---|
| `SudokuInfilling` | 生成 | `sudoku_infilling` | 9 × 9 の 81 桁の問題と、あれば解(下の「数独」)。81 位置のキャンバスで、与えられた数字を固定し、空のマスを自由にする | `solved`、`exact_match`、`cell_accuracy` |
| `Sudoku4x4Prompted` | 生成 | `sudoku_4x4_prompted` | 4 × 4 の 16 桁の問題と解。d1 の指示文とチャットの雛形のプロンプトの後に、`gen_length` 個の自由な位置(下の「数独」) | `cell_accuracy`(空のマスの正答を全問題で足して割る)、`solved`、`answer_found` |
| `CountdownPrompted` | 生成 | `countdown_prompted` | 数の組と目標。d1 の指示文とチャットの雛形のプロンプトの後に、`gen_length` 個の自由な位置(下の「Countdown」) | `correct`、`uses_numbers` |
| `HumanEvalInfilling` | 生成 | `humaneval_infilling` | HumanEval の1行の穴埋め。接頭と接尾を固定し、参照の行のトークンの数だけ自由な位置を置く(下の「コードの穴埋め」) | `exact_match`、`middle_tokens` |
| `UnconditionalGeneration` | 生成 | `unconditional_generation` | 生成する(`num_samples` 個の番号)。プロンプトなしの `seq_len` 位置 | `generative_perplexity`(採点器があれば)、`scored_tokens`、`samples_without_targets`、`truncated_texts`、`dropped_tokens`、`entropy` |
| `MaskedLikelihoodBound` | モデルで採点 | `masked_likelihood_bound` | 与えた系列と、任意で採点する位置の印(残りは文脈) | `nelbo`、`nelbo_standard_error`、`bits_per_token`、`perplexity_bound`、`target_tokens` |

プロンプトで解く2つの課題(`sudoku_4x4_prompted`、`countdown_prompted`)は、共通の基底 `PromptedTask`(`src/dlmkit/evaluation/tasks/prompted.py`)を持つ。プロンプトは、トークナイザーの `apply_chat_template` を、1つの利用者の発言 `指示文 + "\n\n" + 問い` に生成の合図を足して当て、その後に `"<reasoning>"` を置いた文字列を、特別なトークンを足さずに符号化したものである。自由な位置は `tokenizer.decode(..., skip_special_tokens=False)` で文字列にして採点する。プロンプトの長さは例ごとに違うので、`evaluate(..., pad_token_id=tokenizer.pad_token_id)` で左に詰めて1つのバッチにする(詰め物は注意しない)。記録には、`gen_length`、指示文と雛形の SHA-256、トークナイザーのクラスと `name_or_path` を書く。

### 実行と記録

`evaluate(model, task, *, generator, sampler=None, batch_size=32, device=None, keep_tokens=False, weights_sha256=False, pad_token_id=None) -> EvaluationResult` が課題を実行する。乱数はすべて `generator` から引く。`device` は、課題の種類によらず、評価を動かす装置である(既定はモデルの装置。`model.device`、なければ最初のパラメータの装置、それもなければ CPU)。生成器はこの装置のものでなければならず、違えば何もする前に `ValueError` にする。生成の課題はこの装置でサンプリングし、モデルで採点する課題は生成器の装置(つまりこの装置)に入力を置く。記録の条件に `device` として書く。

- 生成の課題: `sampler` が要る(無ければ `ValueError`)。汎用のループ `StepSampler` も、ループを持つサンプラーと同じく `supports_prompt`(スケジューラーの宣言)と `check(model)`(スケジューラーの `check` と、予測の欄の確認)を持つので、事前の検査は区別なく働く。依頼を、キャンバスの長さ、プロンプトの有無、自由な位置の数が同じものごとにまとめ(確信度の unmasking は行ごとの自由な位置の数が同じであることを求める)、最初の例の順に、`batch_size` 個ずつ、サンプラーの共通の呼び方(4 節)で生成する。依頼の詰め物は、サンプラーの `attention_mask` に渡す(詰め物のあるバッチだけに渡すので、`attention_mask` を取らない利用者のサンプラーも、詰め物の無い課題ではそのまま使える)。詰め物のあるバッチは、サンプラーが `supports_padding` を宣言していなければ、事前の検査で `IncompatibleComponentsError` になる(前のバッチを生成する前に)。`pad_token_id` を渡し、サンプラーが `supports_padding` を宣言するときは、自由な位置の数が同じプロンプトのある依頼を、長さが違っても1つのバッチにまとめ、短いものを `pad_token_id` で左に詰める(詰め物は固定し、注意しない)。課題は、実行の関数が足した詰め物を除いた、各依頼のキャンバスを採点する。左に詰めると依頼の位置が動くので、単独で生成したときと同じトークンになるとは限らない。記録の条件の `padding` に、`pad_token_id` と、実行の関数が詰めた例の数(`runner_padded_examples`)、課題の依頼が詰め物を持つ例の数(`task_padded_examples`)を書く。最初のサンプルの前に、すべてのバッチを、サンプラーが `sample` の始めに行うのと同じ検査にかける(生成器の装置と番号、サンプラーの `check(model)`、`check_canvas(model, canvas)`: ネットワークの長さの上限、プロンプトと詰め物を受け付けるか、サンプラーに固有のキャンバスの規則。`check_canvas` を持たないサンプラーには、長さの上限とプロンプトの検査だけを行う)。そのため、合わない依頼は、後のバッチのものでも、何も生成する前に失敗する。生成や採点の途中の失敗は、そのまま伝わり、途中までの結果は返さない。
- モデルで採点する課題: サンプラーと `pad_token_id` は取らない(渡せば `ValueError`)。例を `batch_size` 個ずつ課題に渡す。

返り値は、課題の指標、例ごとの指標、条件、任意で生成したトークン(`keep_tokens=True` のときだけ持つ)である。`to_dict()` と `to_json()` は記録全体を再帰的に JSON の値にする(無限大と NaN は文字列、テンソルと NumPy のスカラーはその値)。JSON にできない値は、その位置(`$.conditions.task.arguments.x` のような道)を示す `TypeError` にする。メモリ: 例、例ごとの指標、各バッチの `TaskScores` は最後まで持つ(結果の一部である)。生成したトークンは `keep_tokens` のときだけ持ち、各バッチのテンソルは採点の後に手放す。

条件として記録するものは次のとおりである。

- 課題: 名前、種類、引数、データの出所(`data`)。Hub から読んだ数独は、リポジトリ、リビジョン、分割、列、読んだ行の数を持つ。どの課題も、使った例の数とその SHA-256 を持つ。
- サンプラー(生成の課題): 登録した部品なら `to_config(sampler)`、そうでなければクラスと `repr`。NFE: バッチごとの値(`nfe_per_batch`)、その和(`nfe`)、バッチごとの例の数(`examples_per_batch`)と、例ごとの生成の予算 `nfe_per_example`(各例が属するバッチのモデルの呼び出しの数の、例についての平均。1回の呼び出しはバッチのすべての行を評価する)。
- 生成器: 装置、最初の種(`initial_seed()`)、実行の始めの状態の SHA-256。同じ種でも、既に乱数を引いた生成器は状態の SHA-256 で見分けられる。
- モデル: クラス、パラメータの数。transformers のモデルなら、設定の `name_or_path`、Hub から読んだときのコミット(`_commit_hash`)、設定の JSON の SHA-256。`weights_sha256=True` のときだけ、`state_dict()` の SHA-256。覆うものは正確に、`state_dict()` の項目を名前の順に並べ、項目ごとに名前、dtype と形、CPU に連続に写した生のバイト列である。パラメータと永続のバッファを含み、永続でないバッファ(状態辞書に無い)は含まない。結ばれたテンソルは名前ごとに数える。モジュールがテンソルを登録した順にはよらない。これはすべてのパラメータを1回読むので、大きなモデルでは数秒から数分かかる。これを使わない記録では、設定が同じ2つのチェックポイントは見分けられない。
- バッチの大きさ、例の数、Python、DLMKit、torch、transformers の版。

NFE と質の兼ね合いは、`sweep_samplers(model, task, {"steps=64": ..., "steps=256": ...}, seed=0, **evaluate の引数)` で測る。設定ごとに、評価の装置の新しい生成器を同じ種で作って `evaluate` を呼ぶので、設定の間で違うのはサンプラーだけである(同じ例、同じバッチ、同じ最初の乱数)。返り値 `SamplerSweep` は設定ごとの `EvaluationResult` を持ち、`table()` は設定ごとに、サンプラーの設定、`nfe`、`nfe_per_example`、指標を並べ、`to_json()` は表と全部の記録を1つの JSON にする。新しい抽象(課題の種類やサンプラーの型)は足していない。`evaluate` を繰り返すだけで同じことができるが、生成器を設定ごとに同じ種で作り直すこと(使い回すと、2つ目の設定は別の乱数で始まる)と、表の形をそろえることを、毎回書かずに済むようにした。種をまたいだ区間は、種ごとに実行して下の比較の規則に渡す。

### 採点器

生成パープレキシティは、固定した採点器で測る。`GPT2_LARGE` は `openai-community/gpt2-large` のコミット `32b71b12589c2f8d625668d2335a01cac3249519` の `config.json`、`model.safetensors`、`tokenizer.json` を、大きさと SHA-256 で固定したもの(`ScorerPin`)である。以前の実装の `dlmkit.eval` から移した。

- `load_scorer(pin=GPT2_LARGE, directory=None, *, download=False, cache_dir=None, local_files_only=False)`: ディレクトリを渡さなければ、huggingface_hub のキャッシュから読む(`hf_hub_download` を固定したリポジトリとコミットで呼ぶ。最初の使用でダウンロードし、約 3.2 GB、後はキャッシュを読む)。ディレクトリを渡せば、そこにある3つのファイルを読む(`download=True` なら、欠けたものだけを匿名で取ってくる)。どちらでも、ファイルの大きさと SHA-256 を確かめてから、確かめたバイト列だけを解釈する。読み込みは厳密で(すべてのテンソルが float32 で形が合い、余分なテンソルは固定で宣言した因果マスクだけ)、pickle、remote code、`from_pretrained` を使わない。出力の射影は入力の埋め込みに結ぶ。
- `score_texts(scorer, texts, *, max_length=1024, eos_targets)`: 各テキストを特別なトークンを足さずに符号化し(文字の `<|endoftext|>` は EOS の id になる)、最初の `max_length` 個に切り、1本ずつ(バッチ 1、詰め物なし、注意のマスクなし、BOS なし)float32 で、TF32 を切り、決定的なアルゴリズムで、autocast を切って計算する。位置 `j ≥ 1` の目標を、それより前の位置から採点する(位置 0 は目標にならない)。`eos_targets="exclude"` は EOS でない目標、`"first"` はそれに系列の最初の EOS を足したもの。目標が無いテキストも、数 0 として返す(落とさない)。
- `generative_perplexity(scorer, texts, *, eos_targets, reduction, max_length=1024, truncation="error")`: `score_texts` と `perplexity_from_nll` の組み合わせ。返り値 `GenerativePerplexity` は、値、採点した目標の数、切り詰めたテキストの数、落とした id の数、位置ごとの採点を持つ。`max_length` を超えるテキストは、`truncation="allow"` でなければ `ValueError` にする(接頭だけを採点した値を、黙って同じ指標として出さないため)。`ScoredTexts` は切り詰める前の id の数(`encoded_lengths`)も持つ。

GPT-2 Large の重みは DLMKit に含まれず、配布しない。テストはダウンロードしない(小さな乱数の採点器を使う。下の「以前の実装との一致」)。

### 指標

- `perplexity_from_nll(nll, mask, reduction)`: `"tokens"` は採点した全トークンの重みを等しくした `exp(Σ m l / Σ m)`、`"samples"` は行ごとのパープレキシティの平均。float64 で計算する。
- `unigram_entropy(tokens, vocab_size)`: 全位置をまとめた経験分布のエントロピー(nats)。`sequence_unigram_entropy(tokens)`: 行ごとのエントロピー(float64)。生成の退化(繰り返し)を見る。
- `frequent_word_share(samples, reference_counts, *, min_count=5, drop_edge_words=True)`: 生成した語のうち、参照のテキストで `min_count` 回以上現れる語の割合(`text_words`、`token_words`、`reference_word_counts`)。
- `UnconditionalGeneration` は、生成したトークンをテキストにする `decode` と、その説明 `decoding`(たとえば `"gpt2 tokenizer.decode, skip_special_tokens=False"`。採点器があれば必須)を受け取り、`decoding` と切り詰めの方針 `truncation`(既定 `"error"`)を記録に書く。何をテキストにして採点したかで値が変わるからである。`truncated_texts` と `dropped_tokens` を指標として返す。`"tokens"` の集計は、バッチごとの行の和を足してから割るので、全部を1つの表にして `perplexity_from_nll` で計算した値と、float64 の丸めの範囲で違いうる(テストは相対 `1e-12` で比べる)。

### 尤度の上界

`masked_diffusion_nelbo(model, input_ids, attention_mask=None, *, target_mask=None, num_time_samples, num_replicates=4, generator, t_min=0.0) -> LikelihoodBound` は、吸収の拡散の連続時間の負の ELBO(負の対数尤度の上界)を、モンテカルロで推定する([discrete-diffusion.md](discrete-diffusion.md) の 6.5 節と 6.7 節)。

```text
NELBO(x_0) = ∫_0^1 −α'(t)/(1 − α(t)) E_{x_t ~ q(x_t | x_0)} [ Σ_{マスクした目標の位置 i} −log p(x_0^i | x_t) ] dt
```

- 前提(`check_masked_bound(model)` が順に確かめ、破れた前提を名指す `IncompatibleComponentsError` にする): 吸収の拡散(`HasMaskingSchedule`)で事前分布がすべてマスク(`sample_prior`)、表現が無い、パラメータ化が `log_probs` を出す、スケジュールが推定の重み `−α'(t)/(1 − α(t))` に使う `alpha_prime` と `one_minus_alpha` を持つ、`α(0) = 1`(float64 で絶対の許容誤差 `1e-12`。時刻 0 の潜在変数がデータで、復元の項が要らない)、`α(1) = 0`(float64 で厳密に。全マスクの事前分布では、`t = 1` できれいなトークンが残る確率が少しでも正なら事前分布の項は無限大なので、`ε = 1e-13` も拒む)。スケジュールのクラスは問わない(派生クラスも、別のスケジュールも、これを満たせば受け付ける)。`α` が `[0, 1]` で微分可能かつ減少で、`alpha_prime` がその導関数であることは、関数の値から厳密には確かめられないので、確かめない前提として置く。ライブラリの中でこの端の値を持つスケジュールは `LogLinearInterpolatingSchedule(eps=0.0)` だけで、当てはまるのは、MDLM の組み立てをそれにしたもの、LLaDA と Dream のプリセットである。一様の拡散、ガウスの拡散、ELF、スコアだけを出すパラメータ化(SEDD)、MDLM のプリセット(`ε = 10⁻³`)は拒む。時刻を読まないネットワーク(MDLM の DDiT)は、`model.swap(process=...)` で `ε = 0` にすれば評価できる。
- 文脈: `target_mask` が False の有効な位置は文脈で、マスクせず、採点しない(学習の文脈と同じ扱い)。結果は `−log p(目標 | 文脈)` の上界になる。目標の無い行(すべて詰め物、またはすべて文脈)は `ValueError` にする(0/0 にしない)。
- 推定: `R = num_replicates` 個の独立な反復で、それぞれ時刻を `K = num_time_samples` 個の層に分けて引く(層化)。層 `k` では、系列ごとに float64 で `v ~ U[0, 1)` を引き、`t = t_min + (1 − t_min)(1 − (k + v)/K)` とする。時刻は、層の下端からの距離 `(1 − v)/K`(float64 で厳密で、`2⁻⁵³/K` 以上)から組み立てるので、`k + v` の丸めで `t = 0`(重みが無限大)になることはない(float32 の `v` では、`63 + (1 − 2⁻²⁴)` が `64` に丸まり、`t = 0` になりえた)。モデルには float32 の時刻を渡す(`2⁻⁵³/K` は float32 の正規の数なので、0 にならない)。そのうえで、モデルの過程でマスクして(文脈を戻し)、`model.predict` で被積分関数を求め(重みは `MDLMObjective` と同じ)、`(1 − t_min)/K` を掛けて足す。反復ごとの推定値は、層とバッチの和を目標のトークンの数で割ったもの(nats/トークン)で、`nelbo` はその平均、`standard_error` は反復の標準偏差を `√R` で割ったもの。乱数は、反復ごとに `[K, B]` の `v`、次に各層のマスクの順に、すべて `generator` から引く。評価モードで勾配なしに計算し、モードを戻す。
- 裾の重さ: 目標は確率 `t` でマスクされ、重み `1/t` が掛かる。目標の、ほかのトークンを与えた負の対数尤度が 0 でなければ、1回の引きは確率およそ `t` でおよそ `c/t` を与えるので、その2次のモーメントは `∫_0 dt/t` を含み、無限大である。層化しても最初の層 `(0, 1/K]` が残るので、これは消えない。推定は(`t_min = 0` で)不偏で、平均は有限なので `K R` を増やせば収束するが、分散が有限の推定より遅く、誤差は小さな `t` の稀な引きに支配される。`standard_error` は、引いた `R` 個の反復のばらつきを表すだけで、信頼区間ではない。どの反復もそうした稀な引きを含まなかったときは、誤差を小さく見せがちである。同じ推定の実行どうしを比べるのに使い、`K` と `R` とともに報告する。
- 打ち切り: `t_min > 0` では時刻を `(t_min, 1]` から引き、結果は `∫_{t_min}^1 f(t) dt` の推定になる。上界ではないので、上界の名前の数を出さない: `LikelihoodBound` は値を `value` に持ち、`nelbo` と `perplexity_bound` は `ValueError` にし、`to_dict()` は `truncated_nelbo`、`truncated_nelbo_standard_error`、`truncated_bits_per_token` を返す。課題も同じ名前にし、`perplexity_bound` を出さない。これは上界より `∫_0^{t_min} f(t) dt ≥ 0`(およそ `t_min` と、0 の近くの被積分関数(各目標の、ほかのすべてのトークンを与えた負の対数尤度の和)の積)だけ小さく、もう負の対数尤度の上界ではない。2次のモーメントは有限になる(`log(1/t_min)` のように増える)。既定は 0(打ち切りなし)。
- `log_probs` がマスクのトークンに確率を置く予測(softmax のパラメータ化)でも、値は上界のままである(より緩い)。
- `MDLMObjective` の指標 `diffusion_loss` との違い: そちらは `t ∈ [10⁻³, 1]` の被積分関数の平均で、上界ではない(discrete-diffusion.md の 8 節)。
- モデルで採点する課題 `MaskedLikelihoodBound(sequences, *, target_masks=None, num_time_samples, num_replicates=4, pad_token_id=0, t_min=0.0)` がこれを使う。バッチごとに右を詰めて推定し、反復 `r` の値をすべてのバッチで足してから目標のトークンの数で割るので、記録の `nelbo_standard_error` も全体の反復のばらつきである。反復が1つでも受け付けるが、そのとき標準誤差は得られず、指標の `nelbo_standard_error` は NaN(JSON の記録では、ほかの有限でない数と同じく文字列 `"nan"`)になる。

テスト(`tests/evaluation/test_likelihood.py`)は、確率に頼らない確かめ方を主にする。

- 正確な値: 時刻を読まないモデルでは、`n` 個の目標のうちマスクする集合 `M` ごとの値 `c_M` を列挙すれば、上界は `Σ_M c_M (|M| − 1)!(n − |M|)!/n!`(ベータ積分)で、厳密に求まる。正確な事後分布を予測するモデルで、データの分布で平均した値がデータのエントロピーに等しいこと(6.7 節の (F))を、相対 `1e-12` で確かめる。
- 推定の各部分: 推定と同じ順に生成器を呼んで引きを再現し、各引きの被積分関数を列挙した `c_M` から読んだ値と、推定の反復ごと・系列ごとの値を比べる(正確な事後分布で相対 `1e-12`、時刻を読まない小さな DDiT で float32 の丸めの範囲)。文脈の位置を含む。
- 別のスケジュール: テストに定義した `α(t) = 1 − sin(πt/2)`(端の値が浮動小数点で厳密)でも、時刻を読まないモデルの上界は `a = α(t)` の置き換えで同じベータ積分になる。各引きの再現と、収束(2次のモーメント `c² π²/8` からチェビシェフで導いた許容誤差)を確かめる。値を変えない派生クラスも受け付けることを確かめる。
- 端の時刻: 層の時刻を作る関数(`stratified_times`)に、1 のすぐ下の float64 と float32 の値と 0 を与え、どの層でも `0 < t ≤ 1` で重みが有限であることを確かめる。推定の乱数をすべて 1 のすぐ下にした実行でも、値が有限であることを確かめる。
- 収束: 1つの目標だけのマスクでは負の対数尤度が 0 になる分布(`(0, 0)` と `(1, 1)` が 1/2 ずつ)では分散が有限で、層ごとの分散を閉じた形で求められる。層化した推定の分散の上界から、チェビシェフの不等式(外れる確率 `10⁻³`)で許容誤差を導き(テストに導出を書いた)、正確な値 `log 2 / 2` と比べる。打ち切りの値も同じ方法で確かめる。

### 比較の規則

以前の実装の `dlmkit.eval` から、そのまま移した。

- `seed_cluster_interval(values, *, bootstrap_seed)`: 種を独立な単位にした、平均の両側 90 % の区間。`values` は `[S, n]`(種 `S` ごとに `n` 個の値)。主の区間は種ごとの平均に対する Student の t の区間、感度の確認は種ごとの平均を 10,000 回復元抽出したブートストラップの 5 % と 95 % の分位点。
- `equivalence_verdict(interval, *, target, margin, conditions, inconclusive_only=False, protocol_invalid=())`: 公開値 `target` との、判断の幅 `margin` での判定。`"protocol-invalid"`(理由が渡された、または種が 12 未満)、`"consistent"`(2つの区間がどちらも `[target − margin, target + margin]` の中)、`"not consistent"`(2つとも同じ側の外)、`"inconclusive"`(それ以外)。ラベルは、目標、幅、前提の条件を必ず書く。

### 数独

拡散言語モデルの文献の数独には、少なくとも4つの慣習があり、盤の大きさ、入力の形、指標が違う。違う慣習の数は比べられない。DLMKit の `sudoku_infilling` と `sudoku_4x4_prompted` は、それぞれ下の表の1つの慣習に当たる。どちらも「文献の数独のベンチマーク」そのものではなく、どの慣習の数と比べられるかは、この表で決まる。

| 慣習 | 盤 | データと試験の大きさ | 入力の形 | 指標 | 生成の設定 | 数を報告する論文 | DLMKit |
|---|---|---|---|---|---|---|---|
| Ye et al. (2024)、arXiv:2410.14157 の 4.2 節(小さなモデルを一から学習) | 9 × 9 | Kaggle の "1 million Sudoku games"(Park, 2016。列 `quizzes`、`solutions`)の最初の 10 万問で学習、次の 1,000 問で試験。ライセンスは未確認 | 81 桁(`0` が空)の問題をプロンプトにし、その後に解の 81 桁を生成する | 解けた問題の割合(解との完全一致か、解として正しいかは書かれていない) | 論文の設定(未確認) | Ye et al. (2024) | データの形と指標は `sudoku_infilling` で扱える。依頼の形(プロンプトの後に解)は実装していない |
| 小さなモデルの構造的な推論の系統: Sudoku-Extreme(Wang et al. (2025)、"Hierarchical Reasoning Model"、arXiv:2506.21734)と Sudoku-Shah(Shah et al. (2024) のデータ。Kim et al. (2025)、arXiv:2502.06768 が使う) | 9 × 9 | Sudoku-Extreme: Hub の `sapientinc/sudoku-extreme`(`train.csv` 約 380 万問、`test.csv` 約 42 万問、列 `source`、`question`(空は `.`)、`answer`、`rating`)。データセットのカードにライセンスの記載が無く、ライセンスは未確認(HRM のリポジトリ `sapientinc/HRM` は Apache-2.0 だが、データセットには及ばない)。HRM と後の論文は、学習の分割から 1,000 問を選んで学習し、試験の分割の決まった部分で評価する(選び方は論文ごと) | 盤そのものが 81 トークン(語彙 10)のキャンバスで、与えられた数字を固定し、空のマスを生成する | 盤が完全に解けた割合。NFE(と FLOPs)を効率として報告する | 論文ごと | Wang et al. (2025)、Kim et al. (2025)、Helbling et al. (2026)、"Flow Reasoning Models"、arXiv:2606.29150(MDLM 3.9 %、適応的な順序の MDLM 19.1 % などを Sudoku-Extreme で報告する。表 1 と付録 A.3 を読んだ。比べた結果は [validation.md](validation.md#sudoku-extreme-against-published-numbers) にある) | `sudoku_infilling` が入力の形と指標に合う。データは使う人がリポジトリ、コミット、分割を名指しする(Sudoku-Extreme は `from_hub(..., puzzle_column="question", solution_column="answer", blank=".")`)。DLMKit はデータを固定せず、配布しない |
| Dream 7B(Ye et al. (2025)、arXiv:2508.15487)の計画の課題(LLM の規模の Base のモデルを少数ショットで) | 4 × 4 | Dream のリポジトリ(`DreamLM/Dream`、Apache-2.0)の `eval/data/sudoku_4x4_10.jsonl`(与えられた数字が 10 個の盤、108 行。最初の 8 行をショットにし、残りの 100 問で評価する) | 4 行の数字(`0` が空)の盤を、課題の説明と 8 つの例の後に `Input:` / `Output:` の形で置いた生の文字列(チャットの雛形なし) | 解として正しい(与えられた数字を保ち、行、列、2 × 2 の箱がそれぞれ 1〜4 を1回ずつ持つ)割合 | 24 トークン、24 ステップ、`entropy`、温度 0、バッチ 1(`eval/eval_dream_gen_planning.sh`) | Dream 7B の表(Dream-v0-Base-7B 81.0、LLaDA-8B-Base 46.0 など。DLMKit の作業では論文の表を読んでおらず、値は未確認) | 実装していない。要るもの: 生のプロンプトの少数ショットの課題(`PromptedTask` と同じ形で、雛形を使わない)、答えの読み方(最初の空行までを取り、空白を除き、盤の長さで切る)、照合のための Base の重み(手元に無い) |
| d1(Zhao et al. (2025)、arXiv:2504.12216。LLM の規模の Instruct のモデルを零ショットで) | 4 × 4 | d1 のリポジトリ(`dllm-reasoning/d1`、Apache-2.0)の `dataset/4x4_test_sudoku.csv`(500 問)から、評価のスクリプトの NumPy の種 42 で選んだ 256 問。学習(強化学習)の集合は同じリポジトリの `dataset/4x4_sudoku_unique_puzzles.csv`(100 万問) | 16 桁(`0` が空)の問題を、指示文とともにチャットの雛形の1つの発言にし、`<reasoning>` を前置きした後に `gen_length` 個の位置を生成する | 空のマスのうち参照の数字と同じものの数を、全問題で足して空のマスの総数で割る(百分率) | 長さ 128 / 256 / 512、長さの半分のステップ(1ステップに2トークン)、32 のブロックの半自己回帰、温度 0 | d1 の表 1(LLaDA-8B-Instruct 11.7 / 6.7 / 5.5)と、d1 の手順を引き継いだ後の論文 | `sudoku_4x4_prompted` |

`sudoku_infilling`(9 × 9 の穴埋め)。盤そのものをキャンバスにし、与えられた数字を固定して空のマスを生成する。これは上の表の2行目の系統の形と指標であり、組み合わせるデータは Sudoku-Extreme か Sudoku-Shah が自然である。Ye et al. の慣習とは、データの形(81 桁、`0` が空、列名 `quizzes` と `solutions`)と指標を共有するが、依頼の形が違う。指標は、`solved`(数独の規則を満たし、与えられた数字を保つか。解けた割合)、`exact_match`(参照の解と同じか。解が1つの問題では `solved` と同じ)、`cell_accuracy`(空のマスのうち参照の解の数字と同じものの割合)。数字のトークンは `digit_token_ids`(既定は数字 1〜9 が id 1〜9 の語彙)で読む。数字でないトークンがあれば、盤は解けていないとする。

例は、Hub のデータセットから(`SudokuInfilling.from_hub(repo_id, revision=..., split=..., rows=..., dataset_options=...)`、extra `datasets`。`rows` は使う行とその順、`dataset_options` は `datasets.load_dataset` に渡す。Sudoku-Extreme の CSV は、列の型を `features` で文字列にしないと、81 桁の解が整数として読まれてあふれる)、表から(`from_dataset`)、文字列の列から、または生成して(`generate_sudoku(count, blanks=..., generator=...)`)作る。表の空のマスの文字は `blank`(既定 `"0"`。Sudoku-Extreme は `"."`)で指定する。Hub から読んだときは、リポジトリ、リビジョン、分割、列、空のマスの文字、読んだ行の数を、表から読んだときは列と空のマスの文字を、`rows` を渡したときは選んだ行の数とその JSON の SHA-256 を、記録のデータの出所に書く(使った例の数と SHA-256 はいつも書く)。数字のトークンの id は整数でなければならない(`1.0` や `"1"` は `TypeError`)。DLMKit は 9 × 9 の数独のデータセットを固定しない。Kaggle の集合は Hub に公式の写しが無く、ライセンスも確かめられなかった。Sudoku-Extreme はライセンスの記載が無い。Ye et al. の配布物の形を写した Hub の集合(`fhyfhy/diffusion-vs-ar-hard-sudoku`。ライセンスは「other」で、元の集合ごとに違うと書いている)はあるが、内容も出所も確かめていない。使う人が、リポジトリ、コミット、分割を名指しし、ライセンスを確かめる。Sudoku-Extreme で、マスクの拡散のモデルを学習して公開値と比べた結果は [validation.md](validation.md#sudoku-extreme-against-published-numbers) にある(学習のデータの関数は 6 節の `sudoku_symmetry`、`balanced_subset`、`SudokuCollator`)。`generate_sudoku` は、基本の模様の数字を入れ替え、帯の中の行、帯、柱の中の列、柱を並べ替えた正しい盤から、指定した数のマスを空にする。解が1つとは限らず、すべての数独を覆わないので、ベンチマークではない(テストと小さな実行のためのもの)。

テストは、解を知っている代わりのモデル(見えているマスと合う解に確率をすべて置く)で、マスクの祖先サンプリングと確信度の unmasking を通して、すべての問題が解けること、与えられた数字が保たれること、記録が JSON にできることを確かめる。小さな乱数のモデルでも、流れが通り、与えられた数字が固定されたままであることを確かめる(結果は悪い)。

`sudoku_4x4_prompted`(d1 の慣習)。d1 の評価のコード(`eval/sudoku.py`、`eval/parse_and_get_acc.py`、`eval/gsm8k.py` のプロンプトの作り方、`eval/eval.py`。固定したコミット `faf85d6dcea40477c722c467023c73b08a46cb82`)を読み、振る舞いを書き出して実装した。

- プロンプト: 利用者の発言は、d1 の指示文(前後の改行を含む。`src/dlmkit/evaluation/tasks/sudoku_4x4.py` の `SYSTEM_PROMPT`)、`"\n\n"`、問い `"Solve the following Sudoku puzzle: <16 桁>\n"`。チャットの雛形に生成の合図を足し、`"<reasoning>"` を後に置く。d1 はこの文字列を、トークナイザーの既定(特別なトークンを足す)で符号化する。LLaDA と Dream のトークナイザーは、この文字列に特別なトークンを足さないことを確かめたので、DLMKit は足さずに符号化する(同じトークンになる)。
- 答えの読み方: 生成した位置を特別なトークンを残して文字列にし、次の型を順に試して、最初に空白でない捕捉を得たものを答えにする(`.` は改行にも合う): `<answer>` の後の ```` ``` ```` で囲んだ数字と空白、`<answer>` から最初の `</answer>`、`<|eot_id|>`、`<|endoftext|>` まで、`</answer>` の後からそれらの印か末尾まで、`</answer>` の直前の 16 桁、単独の 16 桁。答えから空白を除く。数字であることは確かめない。
- 採点: 答えが空なら、その問題の正答は 0。そうでなければ、16 文字に満たない答えは `0` で右を埋め、長い答えは 16 文字で切り、空のマスの位置で参照の解と同じ文字を数える。指標 `cell_accuracy` は、正答のマスの数の総和を空のマスの数の総和で割る(問題ごとの割合の平均ではない)。DLMKit は、すべての空のマスが正しい割合 `solved` と、空でない答えを読み出せた割合 `answer_found`(読み出した答えが 16 文字の数字かは確かめない) も返す(d1 は報告しない)。
- 学習の組: `training_pair(example)` は、プロンプトの文字列と、目標の補完(既定は `"\n</reasoning>\n<answer>\n<解>\n</answer>"`。推論は空)を返す。`training_pairs(exclude=test_task.puzzles)` は、試験の問題と同じ文字列の問題を除く(4 × 4 の解の盤は 288 通りしかないので、解の盤の重なりは避けられない。除くのは問題の文字列である)。
- 照合: d1 が公開した LLaDA-8B-Instruct の生成(`eval/eval_baselines/`、長さごとに 256 問)を DLMKit の採点で採点し直すと、3 つの長さの集計の値が、表 1 の値と小数第 1 位に丸めて一致した(`docs/validation.md`)。集計の値の一致であり、答えごとの判定が d1 と同じことは確かめていない。

### Countdown

`countdown_prompted` は d1 の Countdown(3つの数)の慣習である。d1 の `eval/countdown.py` と `eval/parse_and_get_acc.py`(上と同じコミット)を読んで実装した。Countdown を拡散言語モデルの評価に使った先行の論文に Ye et al. (2024) と Dream 7B(4つの数、8 ショット、生のプロンプト、`a-b=c,...` の形の式の列。実装していない)がある。d1 の形を選んだのは、問題と答えの確かめ方が公開されていて、LLaDA-8B-Instruct の零ショットの値(表 1: 長さ 128 / 256 / 512 で 20.7 / 19.5 / 16.0)があるからである。

- データ: d1 のリポジトリの `dataset/countdown_cd3_test.jsonl`(256 行、`{"input": "30,100,93", "output": "23"}`)。d1 の評価はその 256 行をすべて使う(並べ替えるだけ)。DLMKit はデータを固定しない(`from_rows`、`from_hub`)。
- プロンプト: d1 の指示文(`src/dlmkit/evaluation/tasks/countdown.py` の `SYSTEM_PROMPT`。原文の "Respond" の前の空白の欠けも含む)、`"\n\n"`、問い `"Numbers: [a, b, c]\nTarget: t"`。後は数独と同じ。
- 式の読み方(`extract_countdown_expression`)。d1 の読み方を、その順に再現する。(1) `\boxed `(空白つき)が文字列のどこかにあれば、その最後の出現の後から次の `$` まで(この形は、前にも後にもある `\boxed{...}` より優先する。d1 と同じ)。そうでなければ、最後の `\boxed`(無ければ最後の `\fbox`)から、括弧の対応をとった閉じ括弧まで: `\boxed{...}` なら中身、`\fbox{...}` ならその形のまま。どちらも無ければ文字列全体。最後の組が閉じていなければ、最初の `<answer>...</answer>` の中身(空白を除く)、無ければ文字列全体。(2) `\div` を `/` に、`\times` と `\cdot` を `*` にする。(3) `式 = 数` の形(d1 の正規表現 `([0-9+\-*/() ]+)=[0-9. ]+` の最初の一致)があれば、その式の部分を取る。DLMKit は同じ一致を線形の時間で探す(正規表現の後戻りは、`=` の無い長い数字の列で 2 乗の時間がかかる)。
- 正誤(`check_countdown_answer`)。d1 の判定を、安全な範囲でそのまま再現する。`uses_numbers`: 式の中の連続した数字の列を整数にしたものの多重集合が、与えられた数の多重集合と等しい(d1 と同じく、小数 `1.2` は整数 1 と 2 に数える)。`correct`: そのうえで、式が数字、`+ - * / ( ) .`、空白だけからなり、Python の算術の式(整数と小数の定数、`+ - * / // **`、符号、括弧)として評価でき、目標との差が `1e-5` 未満。d1 は制限した `eval` で評価し、許す文字に `**` と `//` が入るので、DLMKit もそれらを受け付ける(`2**3`、`8//3` は正しくなりうる)。DLMKit は `eval` を使わず、構文木をこれらの演算だけで評価する。0 での割り算、あふれ、評価できない式は、d1 と同じく正しくない。安全のための d1 との違い(どれも例外にせず正しくないとする): 1,000 文字を超える式(数を使ったとも数えない)、Python の整数の文字列の長さの上限を超える数字の列を持つ式(同じ)、構文木の節が 200 を超えるか深さが 50 を超える式、指数の絶対値が 1024 を超えるか、整数のべきが 10,000 ビットを超える式、値が複素数の式(d1 は差の絶対値で比べる)。d1 の公開した 768 個の Countdown の生成では、この違いで判定が変わる答えは無かった(安全の制限を足す前と後の DLMKit の採点を答えごとに比べた)。
- 照合: 数独と同じく、d1 の公開した生成を採点し直すと、3 つの長さの集計の値が表 1 と丸めて一致した(集計の値の一致)。

### コードの穴埋め

`humaneval_infilling` は、HumanEval の1行の穴埋めである。Fried et al. (2022)、"InCoder"、arXiv:2204.05999 の 4.1 節が作り方(各関数の正準な実装の空でない行を1つずつ隠し、前のコードと後のコードを与えて、その行を埋める)と指標(機能の通過率と完全一致)を定め、Bavarian et al. (2022)、arXiv:2207.14255 が 1,033 例の集合(`HumanEval-SingleLineInfilling`)を公開した。拡散言語モデルでは Gong et al. (2024)(DiffuLLaMA)、arXiv:2410.17891 が通過率を報告する。

- データ: Hub の `loubnabnl/humaneval_infilling`(MIT)のコミット `ad46002f24b153968a3d0949e6fa9576780530ba` の `data/HumanEval-SingleLineInfilling.jsonl`(`HUMANEVAL_INFILLING`、`HumanEvalInfilling.from_hub()` の既定)。その行が、GitHub の `openai/human-eval-infilling`(MIT)のコミット `88062ff9859c875d04db115b698ed4b0f0395170` の `data/HumanEval-SingleLineInfilling.jsonl.gz` の行とすべて等しいことを確かめた(1,033 行)。Hub のリポジトリは読み込みのスクリプトを持ち、今の `datasets` はそれを動かさないので、ファイルを JSON lines として読む。
- キャンバス: `leading_ids + encode(接頭) + [自由] * n + encode(接尾)`。`n` は参照の行を符号化したトークンの数(正しい長さを与える。拡散のモデルは長さを決めたキャンバスを埋めるため。DiffuLLaMA は拡散のモデルの長さの決め方を書いておらず、自己回帰のモデルを正しい長さで切ると書く)。3つの部分は別々に、特別なトークンを足さずに符号化する。境界のトークン化は全体を符号化したときと違いうる。参照の行が `decode(encode(行))` で戻らない例の数を、設定の `reference_roundtrip_failures` に記録する。
- 指標: `exact_match`(生成した行と参照の行が、各行の末尾の空白と末尾の空行を除いて等しい。字下げは比べる)。InCoder の完全一致は、正規化を書いていない。通過率は、生成したコードを試験とともに実行する必要があり、DLMKit は生成したコードを実行しないので計算しない(`keep_tokens=True` で生成を残せば、ベンチマークの道具で実行できる)。
- 書いていないこと: 複数行と任意の範囲の穴埋め(同じ形のファイルなので `from_hub(data_file=...)` で読めるが、指標の名前と既定の集合は1行のもの)。可変の長さの穴埋め(DreamOn など)。

### 以前の実装との一致

以前の実装(v0.5.0)の指標、採点器、比較の規則、詰め方の規則を、その固定された環境で固定した入力に対して動かし、値をテストのデータにした(`tests/golden/evaluation/`。作り方は `tests/golden/generate_evaluation_v0_5_0.py`)。比べ方は固定値の規則(10 節、`docs/validation.md`)に従う。小さな乱数の GPT-2 の形の採点器(バイト単位のトークナイザー、3つのファイルもテストのデータに入れた)での採点(id、負の対数尤度、目標の印、和、数、長さ、切り詰め)、パープレキシティ、エントロピー、区間はビット単位で一致し、t の分位点と語の割合(Python の float64 の計算)、判定のラベルは完全に一致した。固定した GPT-2 Large での採点は、手元のファイルで(印 `scorer_weights` のテスト、`DLMKIT_SCORER_WEIGHTS` に3つのファイルのディレクトリを渡す)ビット単位で一致した。CI はダウンロードしないので、このテストを飛ばす。

## 8. 学習と連携

状態: 学習、PEFT、`device_map`、量子化は実装済み(段 4)。Diffusers との橋渡しと `lm-evaluation-harness` への出口は実装済み(段 7)

損失が `forward` の中にあるので、transformers の `Trainer` は派生させずに使え、DDP などの分散の仕組み(`forward` を包む)の下で勾配が同期される。

損失の正規化の約束は、ふつうのものである。各 `forward` は、そのバッチの目標のトークンあたりの平均を返す。勾配の累積と分散の学習(`Trainer`、Lightning、DDP)は、バッチごとのこの平均を同じ重みで平均する。バッチの目標のトークンの数が違うとき、これは最適化のステップの全部の目標のトークンについての1つの平均ではない(2つのマイクロバッチで、目標が 2 と 24 のときの勾配を `test_accumulated_micro_batches_average_their_means` が固定している)。学習の補助は `dlmkit.training` にあり、どの名前も初めて使った時に import する(`import dlmkit.training` は Lightning も transformers も import しない)。

### バッチと collator

学習のバッチは、組み立てたモデルの学習の入力の辞書である: `input_ids`、任意で `attention_mask` と `labels`(3 節の3種類の位置)。`DiffusionLanguageModelCollator(pad_token_id)`(`dlmkit.data` に置き、`dlmkit.training` からも引ける。6 節)は、例を右に詰めてバッチにする。例は `input_ids`(任意で同じ長さの `labels`)か、`prompt_ids` と `completion_ids` の組で、後者はプロンプトを文脈(ラベル `-100`)にする。`attention_mask` は transformers の慣習の 1 と 0、詰め物のラベルは `-100`。`labels` はいつも入れる。ラベルもプロンプトも持たない例は、自分のトークンをラベルにする。トークンと同じラベル(`-100` は詰め物だけ)は、ラベルの無いバッチと同じ学習になる(有効な位置がすべて目標。固定値の損失がラベルの有無によらずビット単位で一致することを、`tests/models/test_golden_tiny.py` が確かめる)。`labels` をいつも入れるのは、`Trainer` が評価の損失(`eval_loss`)を、`TrainingArguments.label_names`(既定では `forward` の引数から読んだ `["labels"]`)の名前がすべてバッチにあるときだけ計算するからである。自分の collator を使うときも、`labels`(`input_ids` と同じで、詰め物は `-100`)を入れる。入れないと、`Trainer.evaluate` は損失を返さない。`Trainer` の `data_collator` にも、`DataLoader` の `collate_fn` にも使える。`Trainer` は `forward` が名指さない列を落とすので、`prompt_ids` と `completion_ids` の例には `TrainingArguments(remove_unused_columns=False)` を渡す。

- collator のバッチは学習の入力なので、予測(`timestep` を渡す `forward`)に `model(**batch, timestep=...)` と展開して渡すことはできない。予測は `labels` を `ValueError` で拒む。予測には、`input_ids` か `latents`、`timestep`、任意で `attention_mask`、ネットワークが読む状態の欄を渡し、`labels` と `generator` は渡さない。
- 損失は組み立てたモデルの `forward` の中にあり、ロジットとラベルから計算する損失ではない。そのため、`TrainingArguments(label_smoothing_factor=...)` の正の値(ラベルの平滑化)は使えない。`Trainer` の平滑化は出力のロジットを読むが、学習の出力はロジットを持たないので、失敗する。構造化した出力(`DiffusionLanguageModelOutput`)では `logits` の欄が無く、`config.return_dict=False` のタプルでは最初の要素(損失)をロジットとして読む(どちらも transformers 5.26 で確かめた)。
- `Trainer(compute_loss_func=...)` を渡すと、`Trainer` は(ラベルの平滑化のときと同じく)モデルを呼ぶ前にバッチから `labels` を取り除き、関数に、モデルの出力、取り除いた `labels`、`num_items_in_batch` を渡す。出力は、構造化した出力なら `DiffusionLanguageModelOutput`(`loss` と `metrics` を持ち、ロジットは持たない)、`config.return_dict=False` なら `(loss, metrics)` のタプルである。モデルは `labels` なしで呼ばれるので、プロンプトと応答のバッチでは、文脈の位置(ラベル `-100`)も目標として雑音を入れ、採点する。DLMKit の損失を使うなら、`compute_loss_func` は渡さない。

### 乱数

| 入口 | 目的関数の乱数 | dropout(既定の生成器) |
|---|---|---|
| `forward` を直接 | `generator`、無ければ既定の生成器 | 既定の生成器 |
| `Trainer` | 既定の生成器(`Trainer` の `seed` で固定。全プロセスで同じ) | 同じ |
| `Trainer` と `StepSeedCallback` | ステップの始めに `derive_seed("train", seed, global_step, process_index, "default")` で種付けした既定の生成器 | 同じ |
| `DiffusionLanguageModule` | `derive_seed("train", seed, global_step, global_rank, micro_batch, "generator")` で種付けした、バッチの装置の生成器 | ステップの間だけ `..., "default"` で種付けし、後で戻す |

`derive_seed(*parts)` は、部分を `/` でつないだ ASCII の文字列の BLAKE2b の最初の 8 バイト(リトルエンディアン)である。足し算(`seed + step`)と違い、隣り合う部分の種が関係しない。`micro_batch` は、勾配の累積の組の中のバッチの位置である。こうして、同じ種、初期値、データの2回の学習は同じ重みになり、DDP のプロセスは別の乱数を引き、再開した学習は中断しない学習と同じ乱数を引き、学習の乱数は検証の頻度によらない。ステップの種が決めるのは、目的関数の乱数と dropout だけである。データの順序、データローダーのワーカーとその種、分散の構成(プロセスの数と、それぞれが受け取るデータ)は、利用者が固定する。中断して再開した Lightning の学習が中断しない学習と同じ重みになるのは、データローダーが止まった位置から再開するとき(位置を状態に持ち、Lightning がチェックポイントに保存するローダー)で、勾配の累積と dropout のある小さなモデルでテストしている(`test_a_resumed_run_gives_the_weights_of_an_uninterrupted_one`)。`StepSeedCallback` は、各ステップの始めに既定の生成器を種付けし、戻さない。ステップの間に既定の生成器から引くもの(データローダー、利用者のコールバック、ステップの終わりの評価)は同じ列を使うので、同じステップの後のマイクロバッチの乱数を変える。目的関数のための別の生成器は無い。CPU と CUDA の生成器は同じ種から別の列を出すので、値は装置の種類に依る。

### Lightning(extra `lightning`)

`DiffusionLanguageModule(model, *, seed=0, val_seed=0, learning_rate, weight_decay, betas, eps, warmup_steps, warmup_offset, optimizer, max_grad_norm)` は、`DiffusionLanguageModel`(または PEFT の包み)を部分モジュール `model` として持ち、ステップで `model(**batch, generator=...)` を呼び、損失を `<stage>/loss`、指標を `<stage>/<名前>` で記録する。以前の実装のモジュールから、検証したプリセットが使う設定を移した。

- 最適化: `"adamw"`(学習するパラメータだけ。勾配のクリップは Lightning の `gradient_clip_val`)か `"muon"`(`Muon` と `muon_param_groups`。`nn.Linear` の重みに Muon、ほかに Nesterov の Adam、`max_grad_norm` で全体の勾配のノルムを最適化器の中でクリップ。`gradient_clip_val` との併用は拒む)。線形の warmup(`warmup_offset` で始めのステップの率をずらせる)。以前の実装の学習のプリセットは、ELF を Muon で、MDLM と SEDD を AdamW で学習する設定だった。
- 検証: `val_seed` から `("val", val_seed, rank, dataloader_idx, batch_idx)` で種を作る。検証の損失は重みと検証のデータの関数になり、学習の乱数に影響しない。
- `fit` の始めにモデルを学習のモードにする(`from_pretrained` は評価のモードで返す)。自分で評価のモードを保つ部分(ELF の凍結した符号化器)はそのまま。
- `EMACallback(decay)`: 重みの指数移動平均。平均は、モデルの型によらず float32(float64 の値は float64)で持ち、モデルに入れる時にモデルの型に丸める(bf16 で持つと、`decay` が 0.9999 のとき更新が丸めで消え、平均が動かない)。チェックポイントの平均は読む時に変換するので、別の精度で再開できる。検証、`test`、`predict` を平均の重みで行い、後で学習の重みに戻す。チェックポイントに平均を保存する。`with ema.ema_weights(module): module.model.save_pretrained(...)` で平均を transformers のモデルとして保存できる。
- 移さなかったもの: 学習のプリセットの束(`mdlm_training` など)、チェックポイントから重みを読む関数、サンプルを評価するコールバック、text8 のデータモジュール(text8 の語彙と分け方は `dlmkit.data` の関数にした。6 節)。
- `Trainer` の EMA: `EMATrainerCallback(decay)` が、`Trainer` の学習の重みの指数移動平均を、`EMACallback` と同じ規則(float32 で持ち、最適化のステップごとに更新し、バッファは写す)で持つ。`Trainer` は平均で検証も保存もしないので、`with ema.ema_weights(model): ...` で入れて評価や保存をする。平均は `Trainer` のチェックポイントに入らないので、途中から再開する学習は拒む。拒むのは `Trainer` のチェックポイントからの再開だけである。`save_model` や `save_pretrained` で書いたモデルを読んで新しい学習を始めると、新しい平均が始まる。その出力に前の平均が入るのは、`ema_weights` の中で保存したときだけである。1つのプロセス、1つの装置でだけ確かめた。分散、シャーディング、複数の GPU での学習は未確認である。
- 実際の大きさでの確かめ: 以前の実装の検証学習と同じ設定の MDLM を text8 で学習した結果が `docs/validation.md` にある(Lightning のモジュール、`Trainer`、再開、EMA、bf16)。
- Lightning を import するモジュール(`dlmkit.training._lightning`)は `dlmkit._optional.MODULES_WITH_EXTRAS` に挙げ、ほかのモジュールは extra なしで import できる(`scripts/check_wheel.sh` は、挙げたモジュールが extra を名指す `ImportError` になることを確かめる)。
- `precision="bf16-true"`(パラメータを bf16 にし、autocast なし)で、MDLM と ELF の小さなモデルの学習のステップを CPU で確かめている。

### PEFT

PEFT の API をそのまま使う: `get_peft_model(model, LoraConfig(target_modules=[...]))`(`task_type` なし、ネットワークの層の名前を明示する。DDiT なら `attn_qkv`、`attn_out`)、`peft_model.save_pretrained`(アダプターだけ)、`PeftModel.from_pretrained(DiffusionLanguageModel.from_pretrained(base), adapter)`、`merge_and_unload()`(`DiffusionLanguageModel` が戻る)。読み戻したアダプターで、損失と固定した生成器でのサンプルがビット単位で一致する。学習するのは LoRA の重みだけである。transformers の `load_adapter` は使わない(移植したネットワークで PEFT と違うロジットを出した。原因は未確認)。補助は要らなかった。

### `device_map` と量子化

- `from_pretrained(..., device_map="auto", max_memory=..., offload_folder=...)` で一部を CPU と disk に退避しても、損失と予測はビット単位で一致する。ELF の背骨を `"auto"` が分けると、背骨が直接持つパラメータ(時刻、誘導、モードのトークン)について accelerate が警告する(出力は同じ)。テストは ELF を明示した対応表で確かめる。
- torchao: `TorchAoConfig(Int8WeightOnlyConfig())` で読むと、線形層の重みが int8 になり、損失は float32 との差が小さい(依存のグループ `torchao` のテスト)。
- bitsandbytes: 8 bit と 4 bit(nf4)の読み込みと、4 bit の上の LoRA を、GPU で手で確かめた(CI では動かさない。`docs/validation.md`)。bitsandbytes の層は重みを整数で持ち、入力を自分で型変換する。ネットワークは層の入力の型を重みの型から決めるが、重みが浮動小数点でなければ float32 にする(`tests/models/test_quantized_layers.py`)。

### 確かめていないこと

Lightning の FSDP と DeepSpeed、複数の GPU での学習、`push_to_hub`、CI での bitsandbytes。

### Diffusers との橋渡し(extra `diffusers`)

`dlmkit.integrations.diffusers` は、Diffusers 0.43.0(テキストのパイプラインとスケジューラーを持つ最初の版で、今の最新の版)で確かめた。`pyproject.toml` の下限も 0.43.0 である。Diffusers は土台にしない。`import dlmkit` も組み込みのサンプラーも Diffusers を import せず、このパッケージは名前を使う時に import する。Diffusers のテキストの拡散は若く、パイプラインがスケジューラーとネットワークに求めるものは、パイプラインごとの書かれていない約束である(`LLaDA2Pipeline` は `step` に11個のキーワード引数を渡し、2つの補助メソッドを呼ぶ。`DiffusionGemmaPipeline` は `inspect.signature` で渡す引数を選ぶ)。共通の慣習にそろえる Diffusers の提案(PR #14741: 時刻を `(0, 1]` の減る浮動小数点に、出力を共通の型に、ループの制御をパイプラインに)は開いたままで、マージされれば約束が変わる。上流の約束を DLMKit の側で固めたり、上流の不具合を避ける細工をしたりはしない。

| 名前 | すること | 限界 |
|---|---|---|
| `DLMKitScheduler(scheduler, block_length=32, num_inference_steps=32)` | DLMKit の1ステップの形(`StepScheduler` の任意のオブジェクト。組み込みの `sampler.scheduler(model)` でも、研究者が書いたクラスでも)を、`SchedulerMixin` と `ConfigMixin` の Diffusers のスケジューラーにする。変更なしの `LLaDA2Pipeline` が受け付ける | 吸収の拡散だけ。抽出は1ステップの形の設定が決める。パイプラインの抽出と編集の選択肢(`temperature`、`top_p`、`top_k`、`sampling_method`、`threshold`、`editing_threshold`、`minimal_topk`、`max_post_steps`)は、既定の値なら受け付けて何もせず、ほかの値は名前を挙げた `ValueError` で拒む。EOS での停止は拒む(EOS のトークンがあるときは `eos_early_stop=False` を渡す)。パイプラインが再現できないもの(下の「`LLaDA2Pipeline` の中での動き」)は拒む |
| `DiffusersSchedulerSampler(scheduler, num_inference_steps, step_options=None)` | ループを持つ DLMKit のサンプラー。Diffusers の組み込みのテキストのスケジューラーを DLMKit のモデルで回す: `BlockRefinementScheduler`(吸収の拡散。マスクのモード)、`DiscreteDDIMScheduler` と `EntropyBoundScheduler`(一様の拡散)。`step` のほかの引数は `step_options` で渡す プロンプト、`DiscreteDDIMScheduler` の修正子(`step_correct` はモデルを呼び直した出力を要る。`corrector_steps` を設定したスケジューラーは作る時に `ValueError` で拒む)、`BlockRefinementScheduler` の一様のモード、ほかのスケジューラーは扱わない。キャンバス全体を1つのブロックで回す。登録した部品ではないので、評価の記録にはクラスと `repr` が残る |
| `PipelineModel(model, prediction="log_probs")` | DLMKit のモデルに、`LLaDA2Pipeline` がネットワークを呼ぶ形 `model(input_ids, attention_mask=..., position_ids=...).logits` を与える(パイプラインが読む `device` も持つ)。`logits` は `model.predict` の予測の欄 `prediction`(1ステップの形が使う欄。LLaDA と Dream の1ステップの形では `"logits"`) | 時刻を読むネットワーク(`reads_time` が False でないもの: 時刻で条件付けた DDiT(SEDD)、DLMKit の Transformer、ELF)、吸収でない過程、表現を持つモデル、`prediction` を出さないパラメータ化を `IncompatibleComponentsError` で拒む。`position_ids` は `0, ..., L − 1` だけを受け付ける |

**意味を持つ組み合わせ。** パイプラインの中で回せるのは、時刻を読まないネットワークの、吸収の拡散のモデルである: LLaDA と Dream の移植と、MDLM のプリセット(時刻で条件付けない DDiT)。`DiffusionGemmaPipeline` は、自分のエンコーダーとデコーダーの内部を直接呼び、一様の乱数のトークンから始めるので、DLMKit のモデルは入らず、対象にしない。ガウスと ELF のテキストのパイプラインは Diffusers に無い。

**時刻。** Diffusers のテキストのパイプラインは、ネットワークに時刻を渡さない。`PipelineModel` は状態の時刻を、窓の有効な位置のマスクの割合に、モデルのスケジュールでその割合になる時刻にするが、受け付けるモデルはそれを読まない。反対向きの `DiffusersSchedulerSampler` では、Diffusers のスケジューラーがモデルの時刻を知らないので、サンプラーが選ぶ。`BlockRefinementScheduler` では状態のマスクの割合に当たる時刻(確信度の unmasking と同じ)。`DiscreteDDIMScheduler` では、スケジューラーが固定した `alpha = i/n` にモデルのスケジュールがなる時刻(`time_at_masked_fraction(1 − i/n)`。2つの予定はこの逆関数でしか合わず、スケジューラーの事後分布は自分の線形の予定のもの)。予定を持たない `EntropyBoundScheduler` でも同じ時刻にした(このサンプラーの選び方)。`BlockRefinementScheduler` は閾値で予定より多く確定することがあるので、マスクが無くなればループを止め、`nfe` はステップの数より少ないことがある。`LLaDA2Pipeline` と同じく、`transfer_index` か `editing_transfer_index` の位置にだけスケジューラーのトークンを書く。

**`LLaDA2Pipeline` の中での動き。** パイプラインはブロックごとに、それまでの接頭でネットワークを呼び、そのブロックのトークンで `step(timestep=<ブロックの中の 0 からの添字>, ...)` を呼び、`transfer_index` の位置にだけ `prev_sample` を書く。ステップの数はパイプラインが決める: Diffusers 0.43 の `LLaDA2Pipeline` は、スケジューラーを呼ぶ前に `min(num_inference_steps, gen_length // minimal_topk)` を `set_timesteps` に渡す(`minimal_topk` は既定の 1 だけを受け付けるので、`num_inference_steps` が `gen_length` より大きいとき、ブロックのステップは `gen_length` 個になる)。`DLMKitScheduler` は、ブロックの最初のステップで1ステップの形の `set_timesteps` を、その数と、汎用のループと同じ選択肢(`generator`、`num_positions` にブロックのプロンプトでない位置の数、`fixed_positions` にブロックのプロンプトの位置)で呼ぶ。その後の `timesteps` の数がそれと違う1ステップの形(自分のステップ数を保つもの)は、`ValueError` で拒む。以後は1ステップの形の時刻 `timesteps[i]` で `step` を呼び、変わった位置を `transfer_index` にする。1ステップの形の `mask_token_id` がパイプラインのものと違えば `ValueError` にする。1ステップの形のステップを使い切るか、マスクが無くなればブロックを終える(パイプラインは呼ぶ前にマスクを数えるので、早くマスクが無くなったブロックでは、ネットワークをもう1回呼ぶ)。

**パイプラインが再現できないものは拒む。** パイプラインは、ネットワークをブロックのトークンだけで(時刻なしで)呼び、`step` の結果を確定として書く。そのため、`DLMKitScheduler` は次を `ValueError` で拒む。

- `model_state` が返す状態が、ネットワークが見たものと違う: バッチの形が違う(LLaDA の分類器なしガイダンスは2倍のバッチで呼ぶ)、トークンの値が違う、または素の `DiffusionState` でないか注意のマスクやほかの入力を持つ(ELF の入力など)。`model_state` は汎用のループと同じ順に呼び、それが用意するもの(LLaDA の1ステップの形は、固定した位置をそこで知る)のために使い、返った状態は比べるだけである。
- `step` が、マスクでない位置(プロンプトのトークン、または前に明かしたトークン)を変える。許すのは、プロンプトでない、マスクの位置を変えること(明かすこと)だけである。汎用のループは変えられたプロンプトを黙って戻すが、パイプラインの中では、編集と明かすことを区別できないので拒む。確定したトークンを戻す(remasking)1ステップの形も、ここに入る。組み込みの吸収の拡散の1ステップの形は、どれもマスクの位置しか変えない。

**一致。** プロンプトと生成する位置を1つのブロックで覆う(`block_length` = プロンプトの長さ + `gen_length`)と、パイプラインは毎ステップ、キャンバス全体でネットワークを呼ぶ。このとき、時刻を読まないネットワークでは、パイプラインのトークンは、同じ1ステップの形、生成器、プロンプトで汎用のループ `StepSampler` が出すトークンとビット単位で同じになる。テスト(`tests/extras/diffusers/`)は次を確かめる: テストの中で研究者として書いたスケジューラー(top-k から引く祖先サンプリング)の1つのクラスが、汎用のループで、対になるループを持つサンプラーとビット単位で同じトークンを出し、同じオブジェクトを包んだものが変更なしの `LLaDA2Pipeline` で同じトークンを出すこと(3つの種)。複数のブロックとプロンプトで、マスクを残さず動くこと。組み込みの1ステップの形(マスクの祖先サンプリングを MDLM と LLaDA で、確信度の unmasking、`LLaDASampler` の温度 0.5)が、同じ条件でそれぞれのサンプラーと同じトークンを出すこと。どの実行も大域の生成器の状態を変えず、それを乱しても同じ結果になること(乱数は渡した生成器からだけ)。上の拒むもの(トークンを変える `model_state`、ほかの入力を足す `model_state`、プロンプトや明かしたトークンを変える `step`、既定でないパイプラインの選択肢それぞれ、EOS での停止、ステップ数を受け取らない1ステップの形、修正子を設定した DDIM)が拒まれ、パイプラインの既定の選択肢は通ること。小さな乱数のモデルを CPU で使い、何もダウンロードしない。

**保存。** `DLMKitScheduler` の設定は `block_length` と `num_inference_steps` だけで、1ステップの形は JSON にできないので保存されない。それを含むパイプラインは、`save_pretrained` の後に読み戻せない(作り直す)。

**上流に残る制限(0.43.0)。**

- CPU の生成器と GPU のパイプライン: Diffusers の離散のパイプラインとスケジューラーは、生成器を `torch.multinomial` などにそのまま渡して状態の装置で引くので、CPU の生成器で CUDA や MPS のパイプラインを動かすと PyTorch が拒む(Diffusers の issue #15285。修正の PR は開いたまま)。これは DLMKit の規則(生成器はサンプリングする装置のもの。4 節)と同じなので、橋渡しは手を加えない。生成器はパイプラインの装置で作る。GPU では確かめていない。
- `DiffusionGemmaPipeline` は、0.43.0 と transformers 5.26 では組み込みのスケジューラーでも失敗する(`past_key_values` のキーワード。Diffusers の `main` で直った)。橋渡しはこのパイプラインを使わない。
- 約束が PR #14741 のように変わると(`step` の引数、`check_eos_finished` などの補助メソッドのパイプラインへの移動、時刻の格子 `1 − i/n`)、`DLMKitScheduler` は書き直しになる。DLMKit の1ステップの形は `step` の呼び出しを数えて添字を持ち、時刻の値から引かないので、格子の 1 ulp の違い(4 節)には影響されない。

### lm-evaluation-harness への出口(extra `lm-eval`)

`dlmkit.integrations.lm_eval.HarnessLM` は、lm-evaluation-harness(PyPI の `lm-eval`、MIT)のモデルのインターフェース(`lm_eval.api.model.LM`)を実装し、harness が DLMKit のモデルをその課題で評価できるようにする。lm-eval 0.4.13(今の最新の版。`pyproject.toml` の下限)で確かめた。DLMKit の評価は自前の課題の型(7 節)で、これは汎用の LLM のベンチマークへの出口にすぎない。課題の型を harness に合わせることはしない。

```text
lm_eval.simple_evaluate(model=HarnessLM(model, tokenizer, sampler=..., seed=0,
    max_gen_toks=256, batch_size=1, likelihood_time_samples=None, likelihood_replicates=1,
    ignored_generation_kwargs=()), tasks=[...])
```

harness のコマンドラインの `--model` には登録しない(Python から渡す)。チャットの雛形(`apply_chat_template`)は実装していない。

| リクエスト | 答え方 |
|---|---|
| `generate_until` | 文脈をトークン化して接頭のプロンプトにし、サンプラーが後ろの `max_gen_toks` 個(リクエストの値、なければ既定)の位置を生成する。生成した位置を `skip_special_tokens=True` で復号し、リクエストの `until` の文字列の最初の出現で切る。バッチの文脈は左に詰め、詰め物を `attention_mask` で示す(サンプラーはプロンプトと詰め物を受け付けるものに限る)。`until` と `max_gen_toks` 以外の生成の引数(`do_sample`、`temperature` など)は、名前を `ignored_generation_kwargs` に挙げなければ `ValueError` で拒む。生成の仕方はサンプラーの設定が決める |
| `loglikelihood` | `likelihood_time_samples`(`K`。推定の `num_time_samples`)を渡したときだけ。続きの対数尤度を、吸収の拡散の上界(`masked_diffusion_nelbo`、文脈の位置はきれいなまま)の符号を変えたもので推定する。対数尤度の下界のモンテカルロ推定で、対数尤度そのものではない。文脈の末尾の空白は続きに移す。貪欲かどうかの印は計算せず、いつも False を返す |
| `loglikelihood_rolling` | 同じ下界を、文脈なし、接頭のトークンなしで、文全体について推定する。モデルの長さの上限より長い文は拒む(rolling の窓は扱わない) |

`likelihood_time_samples` を渡さないと、尤度のリクエストは理由を書いた `ValueError` になる。渡したときは、作る時に `check_masked_bound(model)` が上界の前提を確かめる(`α(1) = 0` などを満たさないモデル、たとえば MDLM のプリセット(`ε = 10⁻³`)は拒む)。文脈が、生成または採点する位置とともにモデルの長さの上限(ネットワークの `max_position_embeddings`)に収まらなければ、左から切り、切った数を数える。

**乱数と記録。** 各リクエストのメソッドの呼び出しは、サンプリングする装置で `seed` から作った新しい生成器から引く。リクエストは harness が渡す順に `batch_size` 個ずつ(生成は `max_gen_toks` が同じものどうし)処理するので、結果は種、バッチの大きさ、その順に依る。`get_model_info()` が、harness の結果の `results["config"]["dlmkit"]` に、モデルの識別(7 節の記録と同じ)、サンプラーの設定、種、装置、バッチの大きさ、`max_gen_toks`、長さの上限、`add_special_tokens`、復号の仕方、尤度の推定の設定(`K`、`R`、推定の名前、貪欲の印を計算しないこと)、無視した生成の引数、リクエストと NFE の数、切った文脈の数、Python、DLMKit、torch、transformers、lm-eval の版を書く。harness 自身の種(`random_seed` など)と課題の設定は、harness が同じ所に書く。

**自己回帰のモデルの結果と比べられること、比べられないこと。**

- 生成の課題(`generate_until`)の採点は、同じ課題、同じ文脈、同じ採点で、自己回帰のモデルの値と並べられる。ただし生成の条件が違う。拡散のモデルは `max_gen_toks` の位置のキャンバス全体を生成してから停止の文字列で切るので、長さの予算が、停止の文字列より前のトークンにも影響する(自己回帰のモデルでは影響しない)。サンプラー、ステップ数、NFE、種は結果の条件の一部で、記録に残る。harness の生成の引数(温度など)は効かない。
- 対数尤度に基づく課題(`multiple_choice`、`loglikelihood`、`loglikelihood_rolling`)の値は、正確な対数尤度ではなく、その下界のモンテカルロ推定である。多肢選択の正解率は選択肢ごとの下界の推定の比較で、推定の分散(`K`、`R` に依る。7 節の「尤度の上界」の裾の重さ)が選択を変えうる。パープレキシティの課題の値は、上界の推定である。自己回帰のモデルの正確な値と同じ尺度として比べない。ほかの拡散言語モデルの、harness での値と比べるときも、推定の仕方と設定(`K`、`R`、時刻の引き方)が同じかを確かめる。
- 貪欲かどうかの印を使う指標(LAMBADA などの `loglikelihood` の課題の `acc`)は意味を持たない(いつも 0)。
- `loglikelihood_rolling` は BOS で条件付けない(harness の自己回帰のモデルは、BOS か EOS の後から採点する)。長い文を窓に分けない。

`loglikelihood` の文脈と続きは、harness が自分のモデルに使うやり方(`TemplateLM._encode_pair`)で符号化する: 文脈の末尾の空白を続きに移し、つないだ文を符号化し、文脈だけを符号化したトークンの数より後を続きのトークンにする。モデルが見るのは、文脈だけのトークンとその後の続きのトークンである。トークナイザーが境界をまたいで結合するときは、これはつないだ文のトークン化と完全には同じでない(harness も同じ)。続きにトークンが残らないときは `ValueError` で拒む。文脈が空なら、続きだけを特別なトークンなしで符号化し、接頭のトークンは置かない(harness は BOS か EOS を置く)。

**harness の応答のキャッシュは使えない。** 応答は種、リクエストの順とバッチの組み方、サンプラーの設定に依るが、harness のキャッシュ(`simple_evaluate(use_cache=...)`)の鍵はリクエストの引数だけである。キャッシュの応答は別の条件で出したものでありうるので、`HarnessLM` はキャッシュの付いたフックを渡されると `ValueError` で拒む。

**テスト**(`tests/extras/lm-eval/`)。小さな乱数の LLaDA と、テストの中で作った語の単位のトークナイザーを使う。harness は、テストの中で定義した2つの課題(`tmp_path` に書いた JSON Lines を harness の `json` の読み込みで読む。生成と多肢選択)を、ネットワークに触れずに実行できた。これで記録の中身を確かめ、各メソッドも、それが使うサンプラーと上界の関数に、同じ種の生成器で直接渡した結果と一致することを確かめる(左詰めのバッチ、空の文脈、文脈の末尾の空白、境界をまたいで結合する小さな BPE のトークナイザーでの分け方、切り詰め、キャッシュを含む拒むもの、大域の生成器を使わないこと)。

## 9. 依存の規則

状態: 実装済み(`import dlmkit` の範囲)

- 配布物は1つ(`dlmkit`)で、版も1つである。
- 必須の依存は torch、transformers、safetensors、huggingface_hub である。
- 任意の依存は extra で宣言する: `accelerate`、`lightning`、`diffusers`、`peft`、`datasets`、`lm-eval`。任意のライブラリは、使う時にだけ `dlmkit._optional.import_optional` で import する。無ければ、入れるべき extra を名指しする `ImportError` になる。
- `accelerate` は、transformers の `Trainer` と、`device_map` での読み込みが要る(DLMKit 自身は、`device_map` で読んだモデルの部品からフックを外すときだけ import する)。下限 1.3.0 は、transformers 5.18.0 の `Trainer` が呼ぶ `unwrap_model(keep_torch_compile=...)` を受け付ける最初の版である(transformers 自身は 1.1.0 を宣言する)。
- `lm-eval` は `lm-eval`(lm-evaluation-harness)だけを入れる。8 節の出口のためである。DLMKit 0.1.0 の名前 `eval` は、`lm-eval` を入れるだけの別名として残す(`dlmkit._optional.EXTRA_ALIASES`)。名前を変えたのは、中身が harness だけで、`dlmkit.evaluation` には extra が要らないからである。固定した採点器(7 節)は extra を要らず、必須の依存だけで動く: transformers の `GPT2LMHeadModel`、safetensors、huggingface_hub と、transformers が必須の依存として入れる tokenizers(`tokenizer.json` を読む)。
- 任意のライブラリを import の時に読むモジュール(`dlmkit.training._lightning`、`dlmkit.integrations.diffusers._scheduler`、`dlmkit.integrations.lm_eval._harness`)は `dlmkit._optional.MODULES_WITH_EXTRAS` に挙げ、パッケージが名前を使う時に import する。
- `import dlmkit` は、torch、transformers、任意のライブラリのどれも import しない。サブパッケージは、属性として初めて触れた時に import する。transformers のモデルのクラスの import には数秒かかるため、`import dlmkit` を軽く保つ(`tests/test_import_boundary.py` が確かめる)。
- 型を `AutoConfig` / `AutoModel` に登録する処理は、それを必要とするサブパッケージの import の時に行う。
- 上流のライブラリ(transformers、huggingface_hub)の仕組みは、そのまま使う。上流より厳しい検査を足さない。

```python
import dlmkit

# Subpackages are imported on first access; `import dlmkit` alone is cheap.
assert dlmkit.samplers.__name__ == "dlmkit.samplers"
```

## 10. 以前の実装の出力との一致

状態: ネットワーク、表現、組み立てたモデルは一致を確かめた(段 2)。サンプラーも一致を確かめた(段 3)。評価の指標、採点器、比較の規則、詰め方の規則も一致を確かめた(段 6。7 節)。公開モデルの移植と配布元のネットワークとの一致は 5 節

以前の実装(v0.5.0)で検証した手法(MDLM、SEDD、一様の拡散、ガウスの埋め込みの拡散、ELF)について、固定した入力に対するネットワークの出力、予測、損失と、固定した生成器でのサンプルを、ハッシュ付きのファイルとして書き出し、このリポジトリのテストのデータとして置いた(`tests/golden/`)。DLMKit の実装がそれとビット単位で一致することを、CPU のテストにする。一致しない箇所は、理由を調べて記録する。一致の基準と、確かめたことの要約は `docs/validation.md` に、固定値の内容は `tests/golden/README.md` にある。段 2 では、小さなモデルの 12 通りすべてで、ネットワークの生の出力、予測、表現、損失と指標がビット単位で一致し、公開の重みの 4 つ(mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B)でも、ネットワークの出力と予測がビット単位で一致した。段 3 では、小さなモデルの 12 通りで記録したすべてのサンプラー(41 組)のトークン、NFE、呼び出しの時刻、連続の手法の最後の状態、その後の生成器が、ループを持つ形でも1ステップの形でもビット単位で一致し、以前の実装が拒んだ組み合わせ(41 組)はサンプリングの開始の時に拒まれた。公開の重みの短いサンプルも、手元でビット単位で一致した。

## 11. エコシステムとの対応

状態: 説明(新しく作るものは無い)

DLMKit の名前と形を、transformers、Diffusers、Lightning、torch の近いものと並べる。働きが似ていても形が違うもの、名前が同じでも意味が違うものを、利用者が取り違えないように書く。対応は、transformers 5.26、Diffusers 0.43、Lightning 2.6、torch 2.15 のソースで確かめた。

### 過程と、Diffusers の `add_noise` と `step`

Diffusers の `DDPMScheduler` は、1つのオブジェクトに、前向きに雑音を加えること(`add_noise(original_samples, noise, timesteps)`)と、逆向きの1ステップ(`step(model_output, timestep, sample)`)と、ノイズのスケジュール(設定の `num_train_timesteps`、`beta_schedule` など)を持つ。flow matching の `FlowMatchEulerDiscreteScheduler` は、前向きを `scale_noise` で行う。テキストのスケジューラーは下に書く。スケジューラーごとに、持つものと名前と形が違う。DLMKit は、これらを分けて持つ。

- 過程(`dlmkit.processes`): 前向きの `corrupt(x0, t, generator=...)` と、事前分布の `sample_prior`。`add_noise` は呼び手が引いた雑音を受け取るが、`corrupt` は渡された生成器から自分で引く。吸収の拡散では、雑音は足すテンソルではなく、各トークンを隠すかどうかの抽選だからである。
- スケジュール(`dlmkit.schedules`): 過程が持つ部品。学習の時刻の分布と、推論の時刻の格子も、ここにある(2 節)。
- 逆向きのステップ: サンプラーと、その1ステップの形(4 節)。1ステップの形は、Diffusers のスケジューラーの逆向きの部分(`set_timesteps`、`timesteps`、`step(...).prev_sample`)に形を合わせてあり、前向きの過程は持たない。

Diffusers のテキストのスケジューラー(`BlockRefinementScheduler`、`DiscreteDDIMScheduler`、`EntropyBoundScheduler`)も `step` を持つ。`add_noise` を持つのは `BlockRefinementScheduler` だけで、その引数(注意のマスク、プロンプトとブロックの長さ、マスクのトークン、生成器)は、画像のスケジューラーのものと違う。

### 時刻と、Diffusers の整数の timestep

DLMKit の時刻は、連続の `t ∈ [0, 1]`(`t = 0` がデータ、`t = 1` が雑音)で、行ごとの浮動小数点(`[B]`)である。ネットワークは、それ(または全雑音)をキーワード `timestep` で受け取る(3 節)。Diffusers の timestep の型と意味は、スケジューラーごとに決まる。下の表のスケジューラーでは整数の添字である。flow matching のスケジューラー(`FlowMatchEulerDiscreteScheduler`)は、連続の `sigmas` と、それに `num_train_timesteps` を掛けた浮動小数点の `timesteps` を使う。

| スケジューラー | timestep | DLMKit の時刻との関係 |
|---|---|---|
| `DDPMScheduler` | 学習の格子 `0, ..., num_train_timesteps − 1`(既定 1000)の添字。推論では、選んだ添字を減る順に回る | 大きいほど雑音が多い点は同じ。連続の時刻とは、格子の上のスケジュールの値(`alphas_cumprod`)を通してしか対応しない |
| `BlockRefinementScheduler` | ブロックの中のステップの添字で、`num_inference_steps − 1` から 0 へ減る | 時刻を表さない |
| `DiscreteDDIMScheduler` | 0 から `num_inference_steps − 1` へ増える添字。添字 `i` を `alpha = i/n`(線形の予定)と読む | DLMKit の向きでは `t = 1 − i/n` |
| `EntropyBoundScheduler` | 0 から `num_inference_steps − 1` へ増える添字 | 時刻の予定を持たない |

DLMKit の1ステップの形の `timesteps` は、DLMKit の時刻(浮動小数点の `t`、減る順)そのものである。Diffusers のスケジューラーで DLMKit のモデルを回すときの時刻の決め方は、8 節の「Diffusers との橋渡し」にある。

### パラメータ化と `prediction_type`

Diffusers の連続のスケジューラーの多く(この節で確かめたのは `DDPMScheduler`)は、ネットワークの出力の意味を設定の `prediction_type`(`"epsilon"`、`"sample"`、`"v_prediction"`)で選び、`step` の中で `x_0` に直す(`FlowMatchEulerDiscreteScheduler` はこの設定を持たず、出力を速度として読む)。DLMKit では、これがパラメータ化という部品で、スケジューラーではなくモデルの側にある(`model.predict` がネットワークの出力に当てる)。サンプラーと目的関数は、パラメータ化が埋めた予測の欄だけを読むので、同じサンプラーが別のパラメータ化のモデルを回せる。

| DLMKit のパラメータ化(埋める欄) | `prediction_type` | 備考 |
|---|---|---|
| `X0Parameterization`(`x0`) | `"sample"` | 出力がそのまま `x_0` |
| `VelocityParameterization`(`x0`) | `"v_prediction"` の定数倍 | 出力は速度 `u = dx_t/dt`。分散を保つスケジュールでは、Salimans と Ho の v の定数倍(`u = D v`。余弦のスケジュールで `D = π/2`)。線形のスケジュールでは、rectified flow と flow matching の速度の符号を変えたもの(時刻の向きが逆のため) |
| (無い) | `"epsilon"` | 雑音を予測するパラメータ化は、まだ無い |
| `SUBSParameterization`(`log_probs`)、`SoftmaxParameterization`(`log_probs` と `logits`) | (無い) | Diffusers のテキストのスケジューラーは、`step` の `model_output` に生のロジットを受け取り、パラメータ化の選択肢を持たない |
| `LogScoreParameterization`(`log_score`) | (無い) | SEDD のスコア |

### 目的関数と、transformers の `loss/`

transformers の `transformers.loss` は、モデルの出力とラベルから損失を計算する、状態を持たない関数の集まりである(`ForCausalLMLoss(logits, labels, vocab_size, ...)`、`ForMaskedLMLoss` など)。どの関数を使うかは、既定ではモデルのクラスの名前から決まり(`...ForCausalLM` なら `"ForCausalLM"`。`PreTrainedModel.loss_type`)、モデルは `loss_function` を上書き(代入)して別の関数にできる。関数はモデルを呼ばない。モデルが `forward` で出力を計算した後に、その出力を受け取るだけである。

DLMKit の目的関数(`dlmkit.objectives`)は、これとは役割が違う。設定(時刻の分布、重み付けなど)を持つ部品で、登録名と引数で `config.json` に書かれ、`model.swap(objective=...)` で1行で差し替えられる。そして、損失を計算するために自分でモデルを呼ぶ: 時刻を引き、過程で雑音を加え(どちらも渡された生成器から)、`model.predict` で予測し、損失を返す(2 節の「目的関数がモデルに求めるもの」)。拡散の学習では、損失を決めるのは出力の後の計算だけではなく、どの時刻でどう壊した入力をモデルに見せるかであり、ELF のように1回の損失で何度も予測する手法もあるからである。そのため、DLMKit の損失を `transformers.loss` の関数として登録したり、`loss_function` で差し替えたりはしない。組み立てたモデルの `forward` が目的関数を呼び、`loss` を返す(3 節)。

### 長さとプロンプトの名前

| DLMKit(`sampler.sample`) | 意味 | 近い名前 |
|---|---|---|
| `seq_len` | キャンバス全体の長さ(プロンプトを含む)。接頭のプロンプト `[B, P]` なら、生成する位置は `seq_len − P` | transformers の `generate` の `max_length`(全体)。生成する数で数える名前は、`generate` と Dream の `diffusion_generate` の `max_new_tokens`、LLaDA の `generate` と Diffusers の `LLaDA2Pipeline` の `gen_length`、lm-evaluation-harness の `max_gen_toks` |
| `prompt_ids` | 固定するトークン。接頭(`[B, P]`)か、`prompt_mask` とともにキャンバス全体(`[B, L]`) | transformers の `generate` と `LLaDA2Pipeline` の `input_ids`、LLaDA の `generate` の `prompt`、Dream の `diffusion_generate` の `inputs`。どれも接頭のプロンプトで、キャンバスのどこにでも位置を固定する形は無い |
| `attention_mask` | プロンプトの詰め物(左詰め)の印 | 同じ名前で、同じ意味(トークナイザーが返すもの) |

生成する数ではなく全体の長さで指定するのは、位置を固定した穴埋め(数独など)と接頭のプロンプトを、同じキャンバスの形で表すためである。`max_new_tokens` の `n` は、`seq_len = P + n` にする。

### 登録の形と、`_class_name`、`_target_`

DLMKit の部品の設定は `{"type": "<登録名>", **引数}` で、どの深さにも入れ子にできる(2 節の「登録表」)。`from_config` は、登録名が指すクラスを作る。似た仕組みが2つある。

- Diffusers の `ConfigMixin` は、設定の JSON にクラスの名前 `_class_name` を書く。作るクラスは呼び手が選び(`SomeScheduler.from_config(config)` は、`_class_name` が別のクラスでも `SomeScheduler` を作る。スケジューラーの取り替えに使われる)、パイプラインでは `model_index.json` がライブラリとクラスの名前で部品を指す。設定の中に別の部品を入れ子にはしない。
- Hydra の `_target_` は、呼び出すものの import のパスで、`hydra.utils.instantiate` がそれを import して呼ぶ。

DLMKit が `type` に登録名を使うのは、保存した `config.json` から作れるものを、登録したクラスだけに限るためである(設定のファイルが任意の import のパスを指せない)。組み込みの名前は予約されていて、利用者の部品は、それを登録するモジュールを import した後に読める。登録名は部品の種類ごとにあり、種類は設定の中の位置(`objective`、`sampler` など)で決まるので、JSON に種類を書かない。Diffusers の `SomeScheduler.from_config(config)` が呼び手のクラスで作るのと同じく、`Sampler.from_config(config)` は呼び手の種類の中で名前を引く。

### 部品が `nn.Module` である理由

過程、スケジュール、パラメータ化、目的関数は `torch.nn.Module` である(学習の時刻の分布、推論の時刻の格子、サンプラー、1ステップの形は違う)。組み立てたモデルは、過程、パラメータ化、目的関数を直下の子に持つ。そのため、`model.to(...)`、`model.train()` と `model.eval()`(サンプラーの `sampling_mode` を含む)、フック(パラメータ化と目的関数は `nn.Module.__call__` を通して呼ばれる)が、部品にも届く。利用者の部品は、パラメータやバッファ(学習するスケジュールなど)を持てて、それはモデルの状態辞書に入り、モデルと一緒に保存され、装置を移る。組み込みの部品は何も持たないので、状態辞書には現れない(3 節)。Diffusers のスケジューラー(`SchedulerMixin` と `ConfigMixin`)と transformers の損失の関数は `nn.Module` ではない。

### 学習の補助と、Lightning と torch の同名のもの

| DLMKit | 近いもの | 違い |
|---|---|---|
| `EMACallback(decay=0.9999)`(`dlmkit.training`、Lightning の `Callback`) | Lightning の `EMAWeightAveraging(decay=0.999)`(`lightning.pytorch.callbacks`。torch の `AveragedModel` の上に作られている) | `EMAWeightAveraging` はモデルの写しをモデルの型のまま持ち(既定でバッファも平均する)、検証の間だけ平均を入れ、学習の終わりに平均をモデルに写す。`EMACallback` は、パラメータの平均だけを float32(float64 の値は float64)で持ち(バッファは写すだけ)、検証、`test`、`predict` の間だけ平均を入れ、学習の重みに戻す。平均の重みで保存するときは `ema_weights` を使う(8 節)。float32 で持つのは、bf16 では `decay` が 0.9999 のとき更新が丸めで消えるからである |
| `Muon`(`dlmkit.training`)と `muon_param_groups` | torch の `torch.optim.Muon` | `torch.optim.Muon` は 2 次元のパラメータだけを受け付け(ほかは `ValueError`)、分離した weight decay(既定 0.1)を持つ。DLMKit の `Muon` は、1つの最適化器の中で、行列に Muon、ほかのパラメータに Nesterov の Adam を当てる(群ごとの `"rule"`)。weight decay は無く、任意で全体の勾配のノルムを最適化器の中でクリップする(`max_grad_norm`) |
| `max_grad_norm`(`Muon` と、`DiffusionLanguageModule(optimizer="muon")` の引数) | transformers の `TrainingArguments.max_grad_norm`(既定 1.0) | `TrainingArguments.max_grad_norm` は、`Trainer` のどの最適化器の学習でも、`Trainer` が勾配をクリップする。DLMKit の `max_grad_norm` は Muon のときだけ効き、最適化器のステップの中で、勾配(`param.grad`)を変えずにクリップする。Lightning のモジュールで AdamW を使うときは、Lightning の `Trainer` の `gradient_clip_val` でクリップする(Muon と `gradient_clip_val` の併用は拒む)。transformers の `Trainer` で DLMKit のモデルを学習するときは、`TrainingArguments.max_grad_norm` がそのまま効く |

### 生成器は1つ

サンプラー、1ステップの形、評価の `evaluate` は、`torch.Generator` を1つだけ受け取り、すべての乱数をそこから順に引く。Diffusers の画像のパイプライン(`DDPMPipeline` など)は、バッチの各標本に1つずつの生成器のリストも受け取るが、DLMKit はリストを受け取らない(`TypeError`)。1つの列から引くので、結果はバッチの組み方に依る(同じ行でも、別のバッチで引けば別の乱数になる)。公開モデルの生成のルーチンを再現するサンプラーは、ルーチンと同じ順に1つの列から引くことで、同じトークンになる(5 節)。Diffusers の `LLaDA2Pipeline` も、生成器を1つだけ受け取る。

### 「time sampler」と「sampler」

- サンプラー(sampler、`dlmkit.samplers` の `Sampler`): 学習したモデルから生成するループ。モデルの外にある(4 節)。
- 時刻の分布(time sampler、`dlmkit.schedules` の `TimeSampler`): 学習で、目的関数が損失のための時刻を引く分布(`uniform`、`logit_normal`、`discrete`)。目的関数の引数 `time_sampler` で、生成とは関係しない。推論の時刻の格子は `TimeGrid` で、サンプラーの引数 `time_grid` である。
- Diffusers の「scheduler」に当たるのは、DLMKit の1ステップの形(`StepScheduler`)である。DLMKit は「scheduler」を、ノイズのスケジュール(`dlmkit.schedules` の `*Schedule`)の意味では使わない。

### LLaDA と Dream のサンプラーの引数

`LLaDASampler` と `DreamSampler`(5 節)の引数と、配布元の生成のルーチンの引数の対応である。名前は、配布元のコード(LLaDA の GitHub の `generate.py` の `generate`、Dream の重みのリポジトリの `generation_utils.py` の `diffusion_generate`)で確かめた。DLMKit の名前は、ほかのサンプラーとそろえた(ステップ数は `num_steps`、略さない名前)。

| `LLaDASampler` | LLaDA の `generate` | 備考 |
|---|---|---|
| `num_steps`(既定 128) | `steps`(128) | |
| `block_length`(既定 `None`: 生成する位置の全体を1つのブロック) | `block_length`(128。`gen_length` の既定と同じなので、既定では1つのブロック) | |
| `temperature` | `temperature` | |
| `remasking` | `remasking` | 同じ値(`"low_confidence"`、`"random"`) |
| `cfg_scale` | `cfg_scale` | |
| `seq_len` − プロンプトの長さ | `gen_length` | 上の「長さとプロンプトの名前」 |
| `prompt_ids`、`attention_mask` | `prompt`、`attention_mask` | |
| 過程の `mask_token_id`(モデルの設定) | `mask_id` | サンプラーの引数ではない |

| `DreamSampler` | Dream の `diffusion_generate` | 備考 |
|---|---|---|
| `num_steps`(既定 512) | `steps`(512) | |
| `eps` | `eps` | |
| `algorithm` | `alg` | 同じ値(`"origin"`、`"maskgit_plus"`、`"topk_margin"`、`"entropy"`) |
| `algorithm_temperature` | `alg_temp` | |
| `temperature`、`top_p`、`top_k` | `temperature`、`top_p`、`top_k` | 既定は、ルーチンが実際に使う値(5 節) |
| `seq_len` − プロンプトの長さ | `max_new_tokens`(または `max_length` − プロンプトの長さ) | |
| `prompt_ids`、`attention_mask` | `inputs`、`attention_mask` | |
| 過程の `mask_token_id`(モデルの設定) | 生成の設定の `mask_token_id` | サンプラーの引数ではない |
