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

試作では、組み立てたモデルを `PreTrainedModel` にした形で、保存と読み戻しが、重み、損失、固定した生成器でのサンプルについてビット単位で一致した。PEFT の LoRA、`device_map` による退避、量子化も動いた。

## 2. 部品

状態: 未実装

手法は、次の部品の組み合わせで表す。部品を1つ差し替えるだけで、手法の一部を変えられることを重視する。

| 部品 | 役割 | 場所 |
|---|---|---|
| 過程(process) | 前向きの過程。データから時刻 `t` の状態を作る(吸収、一様、ガウス、...) | `dlmkit.processes` |
| スケジュール | ノイズのスケジュールと、時刻の格子 | `dlmkit.schedules` |
| ネットワーク | 状態(と時刻)から出力を作る。`PreTrainedModel` | `dlmkit.models` |
| パラメータ化 | ネットワークの出力を、目的関数とサンプラーが使う量(`x_0` の分布、スコア、速度、...)に写す | `dlmkit.parameterizations` |
| 目的関数 | 損失(NELBO、スコアエントロピー、...) | `dlmkit.objectives` |
| 表現(任意) | 離散のトークンと連続の空間の間の写像(埋め込み、凍結した符号化器、...) | `dlmkit.models` |

約束:

- 数式は `dlmkit.functional` の純関数に書き、数学的なテストを付ける。
- 時刻は `t ∈ [0, 1]` で、`t = 0` がデータ、`t = 1` がノイズである。
- 乱数を使う関数は `generator: torch.Generator | None` を受け取る。
- 互換性のない部品の組み合わせは、組み立ての時か、サンプラーの開始の時に、例外にする。
- 基底クラスには、実装済みの手法がどれも使うものだけを入れる。

## 3. モデルの形

状態: 未実装

組み立て全体が1つのモデル(`DiffusionLMModel`、`PreTrainedModel`)である。

- 設定は1つの `config.json` で、ネットワークの設定を入れ子に持ち、ほかの部品を登録名と引数で持つ。
- 損失は `forward` の中で計算する。`model(input_ids=..., labels=...).loss` が学習の入口である。分散学習(DDP)で勾配がランクの間で同期されるのは、損失が `forward` の中にある時だけだからである。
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

試作では、既存の7つのサンプラーのどれも、1ステップの形に移して単純なループで回すと、ループを持つ形とビット単位で同じトークンを返した。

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

## 10. 以前の試作の結果とのつながり

状態: 固定値は用意済み。比べる実装は未実装

以前の試作(以前の実装、v0.5.0)で検証した手法(MDLM、SEDD、一様の拡散、ガウスの埋め込みの拡散、ELF)について、固定した入力に対するネットワークの出力、予測、損失と、固定した生成器でのサンプルを、ハッシュ付きのファイルとして書き出した(`tests/golden/`)。DLMKit の実装がそれとビット単位で一致することを、CPU のテストにする。一致しない箇所は、理由を調べて記録する。固定値の内容と一致の基準は `docs/validation.md` にある。
