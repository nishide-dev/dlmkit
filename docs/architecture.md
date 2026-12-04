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

状態: 数式、過程、スケジュール、パラメータ化、目的関数と登録表は実装済み。ネットワークと表現は未実装(段 2)

手法は、次の部品の組み合わせで表す。部品を1つ差し替えるだけで、手法の一部を変えられることを重視する。

| 部品 | 役割 | 場所 | 状態 |
|---|---|---|---|
| 過程(process) | 前向きの過程。データから時刻 `t` の状態を作る(吸収 `MaskedDiffusion`、一様 `UniformDiffusion`、ガウス `GaussianDiffusion`) | `dlmkit.processes` | 実装済み |
| スケジュール | ノイズのスケジュール、学習の時刻の分布(`TimeSampler`)、推論の時刻の格子(`TimeGrid`) | `dlmkit.schedules` | 実装済み |
| ネットワーク | 状態(と時刻)から出力を作る。`PreTrainedModel` | `dlmkit.models` | 未実装 |
| パラメータ化 | ネットワークの出力を、目的関数とサンプラーが使う量(`x_0` の分布、スコア、`x_0`、速度)に写す | `dlmkit.parameterizations` | 実装済み |
| 目的関数 | 損失(MDLM、D3PM、スコアエントロピー、ガウスの `x_0`、ELF) | `dlmkit.objectives` | 実装済み |
| 表現(任意) | 離散のトークンと連続の空間の間の写像(埋め込み、凍結した符号化器、...) | `dlmkit.models` | 未実装 |

数式は `dlmkit.functional` の純関数にある(`masked`、`interpolating`、`uniform`、`gaussian` と、族によらない分類の抽出)。離散拡散の数式の導出と論文との照合は [discrete-diffusion.md](discrete-diffusion.md) にあり、コードの docstring はその節を引用する。部品が共有する名前は、最上位の4つのモジュールにある: `dlmkit.types`(状態、予測、損失の入れ物)、`dlmkit.protocols`(能力の約束と組み合わせの検査)、`dlmkit.exceptions`(`IncompatibleComponentsError`)、`dlmkit.registry`(登録表)。これらは、サブパッケージと同じく、属性として初めて触れた時に import する。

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

目的関数は `objective(model, input_ids, attention_mask, generator=...)` と呼ばれ、時刻を引き、過程で壊し、`model.predict` で予測し、損失(`LossOutput`)を返す。段 2 のモデルは、この呼び出しを `forward` の中で行う。ELF のように1回の損失で何度も予測する目的関数があるので、予測を1つだけ受け取る形にはしなかった。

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

部品は、登録名と JSON の値の引数から作り直せる(`dlmkit.registry`)。段 2 のモデルは、ネットワーク以外の部品をこの形で設定(`config.json`)に持つ。登録表は transformers を使わず、素の辞書を扱うので、`PreTrainedConfig` の中に入れ子にできる。

- `@register("name")` でクラスを登録する。名前が別のクラスに登録済みなら、登録の時に `ValueError` になる。同じクラスを別の名前で登録することもできない。組み込みの名前は最初から予約されている(名前と、それを登録するサブパッケージの表を、登録表が import せずに持つ)。組み込みのサブパッケージの外のクラスを組み込みの名前で登録すると、組み込みを import する前でも後でも `ValueError` になる。
- 登録するクラスの約束: 構築のどの引数も、同じ名前の属性に、構築がそれから同じ振る舞いを作り直せる値で持つ(渡されたそのままの値か、構築が同じ意味で受け付ける正規化した値。整数のような値なら `int`、`None` なら補った既定の部品)。構築の引数はどれもキーワードで渡せなければならない。位置だけの引数、`*args`、`**kwargs`、`type` という名前の引数を持つクラスは、登録の時に `TypeError` になる。
- `to_config(component)` は `{"type": "name", **引数}` を返す。引数は、構築の引数と同じ名前の属性から読む。そのため、構築の時に補った既定値(`MDLMObjective()` の時刻の分布など)も、その値で書かれる。ライブラリの既定が後で変わっても、保存した部品の意味は変わらない。
- 書式は再帰的で、曖昧さが無い。`"type"` の鍵を持つ写像は、どの深さでも必ず部品の設定である。そのため、素の写像の引数が `"type"` の鍵を持つと、設定を書く時に `ComponentConfigError` になる(既定値がそれを含むクラスは、登録の時に `TypeError`)。部品は、引数そのものとしても、引数のリスト、タプル、素の写像の中のどの深さにも置け、入れ子の設定として書かれ、作り直される。ほかの値は JSON の値(`None`、`bool`、`int`、有限の `float`、`str`、リスト、文字列の鍵の写像)だけで、それ以外(テンソル、無限大や NaN、バイト列)は、書く時も読む時も `ComponentConfigError` になる。リストとタプルはリストとして書かれ、リストとして作り直される。
- `from_config(config)` は部品を作る。知らない名前、知らない引数、足りない引数、構築が拒んだ値は、どの部品のどの引数かを示す `ComponentConfigError` になる(構築の例外を原因に持つ)。組み込みの名前は、そのサブパッケージを import していなくても引ける(初めて引いた時に import する)。利用者の部品は、登録するモジュールを import した後に引ける。
- 登録と名前の解決は、再入できるロックで守る。組み込みのサブパッケージの import はロックの外で行い(その import の中の登録がロックを取るため)、その後でロックを取って引く。
- 部品の基底クラス(`GenerativeProcess`、スケジュール、`TimeSampler`、`TimeGrid`、`Parameterization`、`Objective`)は `to_config()` と `from_config()` をメソッドとしても持つ。`GenerativeProcess.from_config(...)` は、作ったものが過程でなければ拒む。

組み込みの名前: 過程 `masked`、`uniform`、`gaussian`。スケジュール `log_linear`、`cosine_gaussian`、`linear_gaussian`。時刻 `uniform_time`、`logit_normal_time`、`discrete_time`、`linear_time_grid`。パラメータ化 `subs`、`softmax`、`log_score`、`x0`、`velocity`。目的関数 `mdlm`、`d3pm`、`score_entropy`、`gaussian_x0`、`elf`。

### 数値の型

部品は float32 を前提にした定数を持たない。部品とネットワークの間の型の境界は、次のとおりである。

- 重みを持つモジュール(ネットワーク、表現の `decode_logits` と `unembed_logits`)に渡すものは、きれいな状態が bf16 か fp16 なら、その型に丸めて渡す。部品の計算は float32 以上で行う。float32 と float64 の状態では何も丸めず、以前の実装とビット単位で同じ値になる。
- ガウスの過程は、係数(時刻の分布が出す float32 の時刻から求めたもの)との積をいつもの型の昇格で計算する。きれいな状態が bf16 か fp16 のときだけ、結果をその型に1回丸める(雑音はきれいな状態の型で引く)。float32 の状態に float64 の係数を掛ければ、以前のとおり float64 になる。
- ネットワークは、自分の型で計算する。autocast は要らない(bf16 と fp16 の代役のモデルで、autocast なしの学習の1ステップを確かめている)。
- 確率とスコアの正規化と、損失は float32 で計算する。`SUBSParameterization`、`SoftmaxParameterization`、`LogScoreParameterization` は出力を float32 にしてから計算する(autocast の下でも)。`VelocityPrediction` はスケジュールの値を float64 で求めて float32 に丸め、float32 で `x_0` を計算する。`X0Prediction` は出力をその型のまま渡す。ガウスの目的関数は、二乗誤差を float32 で計算し、`VelocityPrediction` の float32 の `x_0` は、表現の `decode_logits` にはきれいな状態の型で渡す。丸めの交差エントロピーは、ロジットが float32 より低い精度なら float32 にして計算する(float64 のロジットは float64 のまま)。ELF の目的関数は、ネットワークと `unembed_logits` にはエンコーダーの型(bf16 か fp16 のとき)のものを渡し、速度と損失は float32 で計算する(float32 と float64 の状態は、その型のまま)。
- スケジュールの値の精度が要る箇所(D3PM の隣り合う時刻の差、速度の重み、スコアの尺度)は float64 で計算する。テストした装置は CPU と CUDA である。float64 を持たない装置での動作は確かめておらず、約束しない。

以前の実装(v0.5.0)から移した関数と部品は、CPU で同じ入力に対して、値も勾配も以前の実装とビット単位で一致することを確かめた(比べるスクリプトはリポジトリに入れていない。主な式は記録した値のテストで守る)。

## 3. モデルの形

状態: 未実装

組み立て全体が1つのモデル(`DiffusionLMModel`、`PreTrainedModel`)である。

- 設定は1つの `config.json` で、ネットワークの設定を入れ子に持ち、ほかの部品を登録名と引数で持つ。
- 損失は `forward` の中で計算する。`model(input_ids=..., labels=...).loss` が学習の入口である。損失を `forward` の中に置くのは、標準の学習のループ(`Trainer` や、`forward` を呼ぶ DDP の包み)が、つなぎのコードなしに使えるようにするためである。私たちの確認では、包んだ `forward` の外で目的関数を呼ぶと、その計算は勾配の同期に加わらなかった。
- 部品は1行で差し替える(`model.swap(objective=...)`)。差し替えは設定に書き戻され、保存して読み戻すと、差し替えた後の状態になる。
- ネットワークは、それぞれ単独でも使える `PreTrainedModel` で、`AutoConfig` / `AutoModel` に登録する。`import dlmkit` の後で、その型が使える。`auto_map` と `trust_remote_code` は使わない。
- 利用者の部品は、インストールした Python のパッケージの中で登録する。登録した部品は、保存と読み込みで往復する。
- 予測は必ずモデルから得る。目的関数とサンプラーは、ネットワークを直接呼ばない。

transformers の文書に無い内部の動きに頼る箇所がある(`from_pretrained` がメタデバイスの上でモデルを作ること、`post_init` が直下の子からだけ属性を集めること、既定の重みの初期化など)。頼る箇所はテストで確かめ、ネットワークを単独の `PreTrainedModel` に保つことで、組み立ての形が立ち行かなくなった時の退き先にする。

```python
import dlmkit

# Subpackages are imported on first access; `import dlmkit` alone is cheap.
assert dlmkit.samplers.__name__ == "dlmkit.samplers"
```

## 4. サンプラー

状態: 未実装

- サンプラーはモデルの外に置く。モデルを引数に取り、生成器を明示して受け取る。
- 主役は、ループ全体を自分で持つクラスである。状態は呼び出しの中にだけある。
- それに加えて、1ステップの形の約束(Protocol)と、それを回す汎用のループを置く。1ステップの形は、Diffusers のスケジューラーの慣習(`set_timesteps`、`timesteps`、`step(model_output, timestep, sample, generator=...)`)に合わせる。研究者は、ループ全体を書くか、1ステップだけを書くかを選べる。
- この Protocol は構造的で、Diffusers を import しない。

## 5. 公開モデルの移植

状態: 未実装

公開されている拡散言語モデルは、配布元のコード(remote code)を動かさずに、DLMKit の側で書いたネットワークが、公開の safetensors を直接読む。

- transformers 本体のクラスで表せるものは、本体のクラスを使う。たとえば Dream は、`Qwen2ForCausalLM` に `config.is_causal = False` を与えるだけで、配布元のネットワークとロジットがビット単位で一致した。
- 本体のクラスで数値が一致しないものは、小さな `PreTrainedModel` の子クラスを書く。LLaDA は、RoPE の回転の精度と、sin/cos の表を作る装置が配布元と違うと、bf16 で一致しない。
- 厳密な一致は、配布元の数値の細部(RoPE の精度、表を作る装置、注意の計算の核の選び方、サンプラーの暗黙の既定値)に依る。移植ごとに、この種の条件を設定の欄とテストと文書に残し、固定した入力に対する配布元のロジットとの一致をテストにする。
- 読み込みの時に名前を付け替えた(`key_mapping`)モデルは、保存の時に配布元の名前に戻る。保存と読み込みが対称になるよう、部品の名前を揃えるか、保存の時に名前を直す。
- 欠けた鍵があっても `from_pretrained` は警告だけで乱数の重みを使う。移植のテストは、欠けた鍵が無いことを確かめる。

## 6. データ

状態: 未実装

- DLMKit はデータセットを配布しない。データは Hub の ID とリビジョンで指す。
- ライブラリは、系列の詰め方の関数、collator、評価の手順を持つ。`datasets` を使う部分は、extra `datasets` に置く。

## 7. 評価

状態: 未実装

- DLMKit 自身の「課題」の型を持つ。課題は、データ、生成の条件、採点を1つにまとめる。
- 指標、尤度の推定、比較の規則(種をまたいだ区間、同等性の判定)を持つ。
- `lm-evaluation-harness` は、つなぐ先の1つとして扱う。

## 8. 学習と連携

状態: 未実装

- 損失が `forward` の中にあるので、transformers の `Trainer` は派生させずに使える。
- Lightning のモジュールは `dlmkit.training` に置き、extra `lightning` で入れる。
- Diffusers との橋渡し(1ステップのオブジェクトを `SchedulerMixin` で包む、Diffusers のスケジューラーを DLMKit のモデルで使う)は `dlmkit.integrations` に置き、extra `diffusers` で入れる。Diffusers を土台にはしない。テキストの拡散のパイプラインは若く、モデルに時刻を渡さず、過程がパイプラインごとに固定されているからである。
- PEFT は、そのまま使う(`get_peft_model`、`PeftModel.from_pretrained`)。補助が要るときだけ `dlmkit.integrations` に置く。

## 9. 依存の規則

状態: 実装済み(`import dlmkit` の範囲)

- 配布物は1つ(`dlmkit`)で、版も1つである。
- 必須の依存は torch、transformers、safetensors、huggingface_hub である。
- 任意の依存は extra で宣言する: `lightning`、`diffusers`、`peft`、`datasets`、`eval`。任意のライブラリは、使う時にだけ `dlmkit._optional.import_optional` で import する。無ければ、入れるべき extra を名指しする `ImportError` になる。
- `import dlmkit` は、torch、transformers、任意のライブラリのどれも import しない。サブパッケージは、属性として初めて触れた時に import する。transformers のモデルのクラスの import には数秒かかるため、`import dlmkit` を軽く保つ(`tests/test_import_boundary.py` が確かめる)。
- 型を `AutoConfig` / `AutoModel` に登録する処理は、それを必要とするサブパッケージの import の時に行う。
- 上流のライブラリ(transformers、huggingface_hub)の仕組みは、そのまま使う。上流より厳しい検査を足さない。

## 10. 以前の実装の出力との一致

状態: 固定値は用意済み。比べる実装は未実装

以前の実装(v0.5.0)で検証した手法(MDLM、SEDD、一様の拡散、ガウスの埋め込みの拡散、ELF)について、固定した入力に対するネットワークの出力、予測、損失と、固定した生成器でのサンプルを、ハッシュ付きのファイルとして書き出し、このリポジトリのテストのデータとして置いた(`tests/golden/`)。DLMKit の実装がそれとビット単位で一致することを、CPU のテストにする。一致しない箇所は、理由を調べて記録する。固定値の内容と一致の基準は `docs/validation.md` にある。
