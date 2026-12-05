# 以前の実装と配布元のネットワークとの一致の確かめ方

この文書は2つの一致を扱う(段 7 の橋渡しの確かめも、最後に記録する)。以前の実装(v0.5.0)との一致(下の「固定値」から「記録」の段 2、段 3、段 6)と、公開モデルの移植と配布元のネットワークとの一致(「段 5」)である。

DLMKit は、以前の実装(v0.5.0)で検証した手法(MDLM、SEDD、一様の拡散、ガウスの埋め込みの拡散、ELF)を、新しい構造の上に作り直す。作り直したものが以前の実装と同じ計算をすることを、以前の実装が出した値(固定値、ゴールデン)と比べて確かめる。以前の実装で行った検証(公開の重みの読み込み、配布元の出力との比較、検証学習)の結論は、この一致を通して DLMKit に引き継ぐ。

## 固定値

以前の実装のタグ `v0.5.0`(コミット `b0ce3d40467efb9072f5d659728fcbd3796cb69a`)を、その固定された環境(Python 3.11.17、torch 2.15.0、transformers 5.24.1)で動かし、次の2種類の値を書き出した。作り方は `tests/golden/generate_v0_5_0.py` に、データの内容は `tests/golden/README.md` にある。

- **小さなモデル**(`tests/golden/tiny/`、git に入れる、約 4.5 MB): 以前の実装の組み立て方の 12 通り(吸収の拡散と SUBS、スコアエントロピー(吸収と一様)、一様の拡散、D3PM、ガウスの埋め込みの拡散(x0 と速度)、ELF)を、組み込みのネットワーク(Transformer、時刻の条件ありとなしの DDiT、ELF)で、乱数の重みの小さな大きさにしたもの。重み、固定した入力に対するネットワークとデノイザーの生の出力、`predict` の出力(同じ状態で時刻だけを変えた組を含む)、固定した生成器での損失と指標、組み込みの各サンプラーのサンプル(トークン、呼び出しの時刻、NFE、連続の手法では最後の連続の状態)を持つ。ダウンロードは要らない。
- **公開の重み**(`tests/golden/published/manifest.json`): 以前の実装で検証した mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B について、固定したトークンと2つの時刻に対するロジットと予測、短いサンプル。テンソルは大きいのでリポジトリの外に置き、マニフェスト(重みの出所、リビジョン、SHA-256、入力、要約の値、各テンソルの SHA-256)だけを git に入れる。SEDD medium は手元に重みが無く、記録していない。

すべてのファイルに SHA-256 を付け、テスト(`tests/golden/test_golden_data.py`)が毎回確かめる。

## 一致の基準

比べる方法は2つあり、`assert_matches` が選んで、失敗のメッセージにその名前を書く。形、dtype、整数の出力(トークンと NFE)は、いつも完全に一致すること。

- ビット単位: 動いている torch のリリースが記録したもの(2.15.0。このリポジトリの `uv.lock` が入れる版。`+cu132` のようなビルドの接尾辞は比べない)と同じで、演算のスレッドが1つのとき。すべての値がビット単位で一致すること(`-0.0` と `0.0` は別の値として扱う)。NaN は、位置だけを比べる。
- 許容誤差つき: それ以外のとき。NaN と無限大の位置と値が同じで、有限の値の差が、そのテンソルの最大の絶対値の `1e-5` 倍以内であること。大きな値が1つあると、小さな値の誤差も広く許してしまうので、小さな値を厳しく確かめたいテストは、絶対値の許容誤差 `atol` を合わせて渡す。

固定値を読むフィクスチャ(`golden_case`、`published_golden`)は、テストの間だけスレッドを1つにする。知らない名前を渡すと、どちらも失敗する(飛ばさない)。

この基準は、次の測定に基づく。生成のスクリプトを新しいプロセスで2回動かすと、両方の種類でバイト単位で同じファイルになった。小さなモデルの値は、このリポジトリの固定した環境(torch 2.15.0、transformers 5.26.0)、torch 2.14.1、torch 2.7.0、8 スレッドのどれで作り直しても、ビット単位で同じだった。公開の重みの値は、このリポジトリの固定した環境ではビット単位で同じで、8 スレッドや torch 2.7.0 では、浮動小数点の値が末尾のビットで変わった(テンソルの最大の絶対値の 4.7e-6 倍以内)。トークンは変わらなかった。

段 2(ネットワークと組み立てのモデル)と段 3(サンプラー)のテストは、`golden_case(name)` で小さなモデルの固定値を読み、`tests/golden/golden.py` の `assert_matches` で比べる。公開の重みとの比較は、`golden_published` の印を付けたテストで行い、固定値のファイルがある環境(`DLMKIT_GOLDEN_PUBLISHED`)でだけ動く。一致しない箇所は、理由を調べてこの文書に記録する。

## 記録

### 段 2: ネットワーク、表現、組み立てたモデル(2026 年 12 月)

テストは `tests/models/test_golden_tiny.py`(小さなモデル)と `tests/models/test_golden_published.py`(公開の重み、印 `golden_published`)にある。以前の実装の状態辞書は `convert_legacy_state_dict` で、公開の重みは `load_published` で読んだ。

- 小さなモデルの 12 通りすべて: 3つの状態(`a`、`b`、`c`)のそれぞれで、背骨の入力(位置引数のすべて)と出力、ネットワークの時刻の入力(SEDD では全雑音)と生の出力、予測のすべての欄。ガウスと ELF の4通りでは表現の写像(符号化、丸めのロジットと丸め、ELF の unembedding)。記録したすべての目的関数の損失と指標(固定した生成器、学習のモード)と、その後の生成器の次の乱数。以前の実装が拒んだ目的関数(`case.json` の `incompatible`)は、`swap` が `IncompatibleComponentsError` で拒み、設定が変わらないことも確かめた。このリポジトリの固定した環境(torch 2.15.0、transformers 5.26.0)、1スレッドで、すべてビット単位で一致した。transformers 5.18.0 と torch 2.7.0(CPU 版)の使い捨ての環境では、許容誤差つきの基準で一致した。
- 公開の重みの 4 つ(mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B): 2つの時刻のそれぞれで、背骨の入力と出力、ネットワークの時刻の入力と出力、予測。ELF-B では unembedding のロジットと、T5-small の符号化(マスクあり)も。固定した環境、1スレッドで、すべてビット単位で一致した。transformers 5.18.0 と torch 2.7.0 の環境では、許容誤差つきの基準で一致した。
- 公開の重みとの比較は、重みと固定値のファイルがある環境でだけ動く任意のテストで、CI では動かない(重みは配布しない)。最後に手元で動かしたのは 2026 年 12 月 4 日で、環境は Python 3.11、torch 2.15.0、transformers 5.26.0(このリポジトリの固定した環境)と、使い捨ての環境の torch 2.7.0+cpu、transformers 5.18.0 である。固定した環境(CPU、1スレッド)では、サンプラーのキャンバスの事前の検査(`check_canvas`)を含む今のコードでも通った。下限の環境では、それより前のコードで動かした。
- サンプルの固定値(`sample/...`)は段 3 で比べた(次の節)。

### 段 3: サンプラー(2026 年 12 月)

テストは `tests/samplers/test_golden_samples.py`(小さなモデル)と `tests/samplers/test_golden_published_samples.py`(公開の重み、印 `golden_published`)にある。以前の実装のサンプラーの作り方(生成のスクリプトの `sampler_candidates`)を新しい API で書き、固定値と同じ呼び方(バッチ 2、長さ 16、生成器の種 5、呼ぶ前に大域の生成器を種 0 にする)で呼んだ。以前の実装の `fixed_first_token=3` は、1トークンの接頭のプロンプト `[[3], [3]]` にした。各サンプラーを、ループを持つ形(`sampler.sample`)と、1ステップの形を汎用のループで回した形(`StepSampler(sampler.scheduler(model)).sample`)の両方で比べた。

- 小さなモデルの 12 通りで記録したサンプラー 41 組のすべて: トークン、NFE、モデルを呼んだ回数、各呼び出しの時刻、連続の手法では最後の連続の状態(表現の `decode` か `unembed` に渡した状態)、その後の生成器の次の乱数と状態の SHA-256。2つの形のどちらでも、このリポジトリの固定した環境(torch 2.15.0、transformers 5.26.0)、1スレッドで、すべてビット単位で一致した。以前の実装が拒んだ 41 組は、どちらの形でも、モデルを呼ぶ前に `IncompatibleComponentsError` で拒まれた。
- 公開の重みの 4 つ(mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B)の短いサンプル(各プリセットのサンプラーで 4 ステップ、バッチ 2、長さ 32): 同じ項目が、2つの形のどちらでも、固定した環境、1スレッドでビット単位で一致した。各プリセットの既定のサンプラー(`default_sampler`)が、同じクラスであることも確かめた。最後に手元で動かしたのは 2026 年 12 月 4 日で、固定した環境、1スレッドで通った。
- transformers 5.18.0 と torch 2.7.0(CPU 版)の使い捨ての環境で `tests/samplers` を、公開の重みのテストを含めて動かすと、すべて通った(許容誤差つきの基準。トークンと NFE はいつも完全に一致を求める)。
- 比較が意味を持つことの確かめ: 生成器の種を 6 にすると、トークン(離散)か最後の状態(連続)が固定値と一致しなくなった(手元で、`mdlm_ddit`、`elf`、`gaussian_transformer`、`sedd_uniform_ddit` の各1組で確かめた。ELF の小さなモデルでは、トークンは種によらず同じだったが、最後の状態は違った)。
- 次の検査(1ステップの形を作ったモデルに結び付けること、汎用のループでプロンプトを置き直すこと、確信度の unmasking がパラメータ化の `zero_mask_probability` を求めること、装置の番号の比較、長さの上限)がある状態で、上の比較はすべてビット単位で一致した。確信度の unmasking を記録した4つの組はどれも SUBS で、この保証を持つ。テストは、記録した小さなモデルが 12 通り、サンプラーの組が 41 組、拒まれた組が 41 組、公開の重みのサンプルが 4 つあることも確かめる(記録が欠けると失敗する)。

### 段 4: 学習、PEFT、`device_map`、量子化(2026 年 12 月)

学習の入口は以前の実装の固定値と比べるものではないので、振る舞いをテストで確かめた。どれも CPU の小さなモデルで、CI で動く(bitsandbytes を除く)。

- 学習(`tests/extras/lightning/test_module.py`): Lightning のモジュールで 60 ステップ学習すると、固定した生成器で測った損失が 0.5 より大きく下がる。同じ種の2回の学習の重みはビット単位で一致し、種を変えると一致しない。検証を挟んでも学習の重みは変わらない。各ステップのモデルが受け取る生成器の種と、既定の生成器の最初の乱数が、`(seed, step, rank, micro_batch)` から決まる値と一致する。MDLM と ELF の bf16 の学習のステップ(`precision="bf16-true"`、autocast なし)で損失が有限で、重みが動く。ELF のプリセットの Muon は、凍結した符号化器を動かさない。
- DDP(`tests/extras/lightning/test_ddp.py`、印 `ddp`): Lightning の DDP で、CPU(gloo)の2つのプロセスが1ステップ学習する。2つのプロセスの損失は違い(別の乱数を引いた)、勾配はビット単位で同じで、各プロセスだけの勾配(同じ種で別に計算したもの)の平均と相対誤差 `1e-5` 以内で一致し、ステップの後の重みはビット単位で同じである。
- `Trainer`(`tests/extras/accelerate/test_trainer.py`): 派生させずに学習でき、`save_model` の出力が `from_pretrained` で同じ重みに戻る。`StepSeedCallback` で2回の学習の重みがビット単位で一致する。プロンプトと応答の例を `DiffusionLanguageModelCollator` で詰めると、プロンプトのラベルが `-100` のバッチがモデルに渡る。
- プロンプトと応答の形(`tests/extras/lightning/test_module.py`): 文脈の位置はきれいなままネットワークに届き、目標の位置は雑音が入る。
- 再開と乱数(`tests/extras/lightning/test_module.py`): 勾配の累積(2)と dropout のある小さな MDLM で、6 ステップを続けて学習した重みと、1 ステップで止めてチェックポイントから 6 ステップまで再開した重みが、ビット単位で一致する(位置を状態に持つデータローダー)。種を付けたステップの後(例外で抜けた時も)、既定の生成器の状態は前と同じである。勾配の累積は、目標のトークンが 2 と 24 の2つのマイクロバッチの平均の勾配を、各バッチの平均の勾配の平均として与える。
- EMA(`tests/extras/lightning/test_ema.py`): bf16 のパラメータと既定の `decay` 0.9999 で、平均が float32 で動き、float32 で計算したものとビット単位で一致する。float32 で保存したチェックポイントを bf16 で、その逆も、再開できる。
- PEFT(`tests/extras/peft/test_lora.py`): LoRA だけが学習し、土台の重みは変わらない。保存したアダプターを `PeftModel.from_pretrained` で読み戻すと、損失と、固定した生成器での `MaskedAncestralSampler` のサンプル(`PeftModel` をそのまま渡す)がビット単位で一致する。`merge_and_unload` は `DiffusionLanguageModel` を返し、損失は統合の前と相対誤差 `1e-5` 以内で、保存して読み戻すとビット単位で一致する。
- `device_map`(`tests/extras/accelerate/test_offload.py`): `device_map="auto"` で一部を CPU と disk に退避した MDLM と、ネットワークを disk に退避した ELF で、損失と予測がビット単位で一致する。
- torchao(`tests/extras/torchao/`、依存のグループ `torchao`): `Int8WeightOnlyConfig` で読むと線形層の重みが torchao の int8 のテンソルになり、損失は float32 との差が `0.05` 以内である。
- bitsandbytes(手で1回、GPU 1枚。CI では動かさない): `experiments/bitsandbytes_check.py` の結果は `docs/results/bitsandbytes-check.json` にある。環境は torch 2.15.0+cu132、transformers 5.26.0、bitsandbytes 0.50.2、peft 0.22.0。乱数の重みの小さな MDLM(語彙 512、幅 256、4 層)で、float32 の損失 6.0953 に対し、8 bit(`Linear8bitLt`)で 6.0977、4 bit(nf4、計算は bf16、`Linear4bit`)で 6.0924 だった。4 bit の上の LoRA(`prepare_model_for_kbit_training` の後)は1回の逆伝播で勾配が有限だった。最初の試行では 8 bit と 4 bit のどちらも順伝播で失敗した。DDiT の時刻の特徴を最初の線形層の重みの型(整数)に変換していたためで、重みが浮動小数点でなければ float32 を渡すように直した(`tests/models/test_quantized_layers.py`)。
- ELF の bf16: 射影と頭を bf16 で計算することの影響を `experiments/elf_bf16_unembedding.py` で測った。結果は `docs/results/elf-bf16-unembedding.json` にあり、要約は `docs/architecture.md` の 2 節「数値の型」にある。公開の ELF-B の重みは、以前の実装のチェックアウトの手元の写しを読んだ(ダウンロードしていない)。
- 依存の下限: 使い捨ての環境(Python 3.11、torch 2.7.0+cpu、transformers 5.18.0、safetensors 0.8.0、huggingface-hub 1.31.0、lightning 2.5.0、peft 0.22.0)で、`tests/extras/lightning`、`tests/extras/peft`、`tests/training`、`tests/models/test_offload.py`、`tests/models/test_quantized_layers.py`、`tests/test_extras_guard.py` が通った(162 件)。transformers 5.18.0 は accelerate 1.1.0 以上を宣言するが、その `Trainer` は 1.2.1 で `unwrap_model(keep_torch_compile=...)` の `TypeError` になり、1.3.0 で通った。開発の環境の下限を 1.3.0 にした(この下限は、後に extra `accelerate` の下限になった。この記録の時の `tests/training/test_trainer.py` と `tests/models/test_offload.py` は、今は `tests/extras/accelerate/` にある)。
- 確かめていないこと: Lightning の FSDP と DeepSpeed、複数の GPU、`push_to_hub`、CI での bitsandbytes。
- 全体の並列の実行(約 50 回)で、テストの1つ(`tests/test_low_precision.py::test_float64_rounding_logits_keep_float64`)が1回失敗し、再現していない。原因は分かっていない。CPU の最適化器のステップが見える GPU に CUDA を初期化するので、テストの実行は、`CUDA_VISIBLE_DEVICES` が設定されていなければ GPU を隠すようにした。

### 段 5: 公開モデルの移植と配布元のネットワーク(2026 年 12 月 4 日)

移植(`LLaDAModel`、`DreamModel`)を `load_published` で公開の重みから読み、固定した入力に対するネットワークのロジットを、配布元のネットワークのロジットと比べた。比べるのはロジットのテンソル全体の SHA-256 で、ビット単位の一致を求める。参照のファイルと作り方は `tests/models/ports/`(`references/`、`generate_references.py`)にあり、テストは印 `published_ports` の `tests/models/ports/test_published_ports.py` である。CI では動かない(重みは配布しない)。

**参照の作り方。** 配布元のコード(重みのリポジトリにある `modeling_llada.py`、`modeling_dream.py`)を読んだ後、使い捨ての環境で `trust_remote_code` で動かし、ロジットの要約だけを書き出した。環境は、環境変数を空にし(認証情報なし)、空の一時ディレクトリを HOME にし、`HF_HUB_OFFLINE=1`、`python -I` で動かした。読み込みは `use_safetensors=True` で、pickle は開いていない。使い終えた環境は消した。

| | LLaDA-8B-Instruct | Dream-v0-Instruct-7B |
|---|---|---|
| 重み | `GSAI-ML/LLaDA-8B-Instruct`、`08b83a6feb34df1a6011b80c3c00c7563e963b07` | `Dream-org/Dream-v0-Instruct-7B`、`05334cb9faaf763692dcf9d8737c642be2b2a6ae` |
| 配布元のネットワーク | `LLaDAModelLM`、transformers 4.38.2(配布元の README の指示)、tokenizers 0.15.2 | `DreamModel`、transformers 4.46.2(`config.json` の版)、tokenizers 0.20.3 |
| 共通 | Python 3.11.17、torch 2.15.0+cu132(このリポジトリの `uv.lock` と同じ版。比べる両側で GPU の核を同じにするため。配布元が指定した torch での一致は未確認)、safetensors 0.8.0、accelerate 1.16.0 | 同じ |
| 配布元のネットワークを作った後の SDPA の設定 | flash 有効、memory-efficient 無効(配布元のネットワークがプロセス全体にかける)、math 有効、cuDNN 有効 | すべて有効(既定のまま) |

入力は 7 通り: `s16`(1×16、乱数のトークン)、`m16`(1×16、40 % をマスク)、`m128`(1×128、30 % をマスク)、`m512b2`(2×512、50 % をマスク)、`pad`(2×96、30 % をマスク、2 行目は左に 40 個の詰め物と `attention_mask`)、`chat`(チャットの雛形の問い + 64 個のマスク。LLaDA 1×89、Dream 1×95)、`chatpad`(長さの違う2つの問いを左詰め + 32 個のマスク。LLaDA 2×71、Dream 2×77)。乱数は種 1234 で、入力のトークンは参照のファイルに書いてある。Dream の詰め物のある入力には、配布元の生成のルーチンと同じ 4 次元の bool のマスクと位置を渡した。

**GPU、bf16。** NVIDIA RTX 6000 Ada Generation 1 枚(`CUDA_VISIBLE_DEVICES` で1枚に限った)、CUDA 13.2、cuDNN 9.26.0、torch と transformers の数値の既定の設定(行列積の TF32 は無効、cuDNN の TF32 は有効)。移植の側は、このリポジトリの固定した環境(Python 3.11.17、torch 2.15.0+cu132、transformers 5.26.0)。

| 入力 | LLaDA-8B-Instruct | Dream-v0-Instruct-7B |
|---|---|---|
| `s16`、`m16`、`m128`、`m512b2`、`chat` | ビット単位で一致 | ビット単位で一致 |
| `pad`、`chatpad`(詰め物の位置を含むテンソル全体) | ビット単位で一致 | ビット単位で一致 |

Dream の移植は出力を1つずらす(`shift_logits`)。比べたのは、ずらす前の出力である。ずらした出力が、ずらす前の出力を1つずらしたもの(各行の最初の有効な位置は、ずらす前のその位置の出力)と等しいことも、同じテストで確かめた。

**CPU、float32。** `s16`、`m16` と、詰め物のある `pad` を、演算のスレッドを1つにして比べた(Intel Xeon w7-3465X、torch の CPU の能力は AVX512)。LLaDA、Dream とも、ビット単位で一致した。

**トークナイザー。** `PreTrainedTokenizerFast`(LLaDA)と `Qwen2Tokenizer`(Dream)の `apply_chat_template` が、配布元の環境の `AutoTokenizer`(配布元のコード)と同じトークンの列を出した(参照のファイルの2つの問い)。Dream の `mask_token` は `<|mask|>`(151666)だった。

**欠けた鍵。** どちらの読み込みも、欠けた鍵、余った鍵、形の違う鍵は 0 だった(`load_published` は1つでもあれば失敗する)。

**詰め物のバイアス。** LLaDA の移植の詰め物のバイアスは、鍵の側だけの float32 の `[B, 1, 1, L]`(問いの次元に放送)である(配布元は `[B, 1, L, L]` を作る)。詰め物のある `pad`、`chatpad`(GPU)と `pad`(CPU)を含め、この形で参照とビット単位で一致した。最後に手元で動かしたのは 2026 年 12 月 4 日である(印 `published_ports` の 6 件がすべて通った)。

**Base の重み。** この節を書いた時点では、Base の2つのモデルは重みをダウンロードしておらず、一致は未確認だった。その後に確かめた(下の「段 5 の続き」)。別の GPU の型、別の torch のリリース、4096 より長い入力での一致も未確認である。

**4bit の量子化の上の LoRA(手での確認)。** 同じ日に、移植を `load_published(..., dtype=torch.bfloat16, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16), device_map={"": 0}, use_kernels=False)` で読み、PEFT の `get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]))` で包み、乱数のトークン(2×64)で `forward` の損失、逆伝播、AdamW の 1 ステップを動かした(peft 0.22.0、bitsandbytes 0.50.2、transformers 5.26.0、torch 2.15.0+cu132、同じ GPU)。

| | LLaDA-8B-Instruct | Dream-v0-Instruct-7B |
|---|---|---|
| 読み込みの後の GPU のメモリ | 5.59 GiB | 5.45 GiB |
| 学習する引数 / 全体(4bit で詰めた数) | 4,194,304 / 4,530,114,560 | 2,523,136 / 4,355,495,424 |
| 損失 | 14.2448 | 12.7133 |
| 勾配 | すべて有限。LoRA の B の 64 個の行列に 0 でない勾配(A は B が 0 で初期化されるので最初のステップの勾配は 0) | すべて有限。B の 56 個の行列に 0 でない勾配 |
| ピークの GPU のメモリ | 6.45 GiB | 6.31 GiB |

**実際の大きさでの QLoRA の学習と、アダプターの保存と読み戻し(LLaDA-8B-Instruct)。** 4 bit(NF4)の土台の上の LoRA(rank 16、7 種類の線形層)を、4 × 4 の数独の学習の組で 2,984 ステップ学習し、保存したアダプターを別のプロセスで新しく読んだ量子化の土台に `PeftModel.from_pretrained` で読み戻すと、固定した入力のロジットがビット単位で、生成のトークンがすべて一致した(4 つのチェックポイントすべて)。課題の点は、同じ装置の零ショットの 7.42 % から 93.26 % に上がった。ただし、4 × 4 の解の盤は 288 通りしかなく、試験の 256 問の解の盤はすべて学習の解として現れる。この課題での成功は、数独を一般に解く力ではなく、繰り返し現れる解の盤を覚えたことを反映しているかもしれない。この結果が示すのは、実際の大きさで微調整の道筋(4 bit の土台、LoRA の学習、アダプターの保存と読み戻し、評価)が動くことであり、推論の力ではない。手順と結果は [results/llada-qlora.md](results/llada-qlora.md) にある。Dream ではこの学習を確かめていない(1 ステップの確認だけ)。

transformers 5.26 は bitsandbytes の量子化で Hub のカーネルを読みに行き、オフラインでは失敗したので、`use_kernels=False` を渡した。これはテストにしていない(段 4 で PEFT と量子化を全般に確かめる)。

### 段 5: 公開モデルの生成のルーチン(2026 年 12 月 4 日)

`LLaDASampler` と `DreamSampler` を移植の上で動かし、出したトークンを、配布元の生成のルーチン(LLaDA は GitHub `ML-GSAI/LLaDA` の `generate.py`、コミット `9182493720ed723ef8031210d85959364e51cbe0`、Dream は重みのリポジトリの `generation_utils.py` の `diffusion_generate`)が配布元のネットワークで出したトークンと比べた。比べるのは出力のトークンの列全体で、完全な一致を求める。参照のファイルと作り方は `tests/models/ports/`(`references/*.generation.json`、`generate_generation_references.py`)にあり、テストは印 `published_ports` の `tests/models/ports/test_published_generation.py` である。CI では動かない。

**参照の作り方。** ロジットの参照と同じ隔離した使い捨ての環境(配布元のコードを読んだ後、オフライン、認証情報なし、`python -I`)で、配布元のネットワークを bf16 で GPU に置き、ルーチンを呼んだ。LLaDA の `generate.py` は、写しを使い捨ての場所に置いて読み込んだ。問いは3つ(参照のファイルの `prompts`)で、配布元のトークナイザーのチャットの雛形を当て、左詰めにした。種のある実行は、呼ぶ直前に `torch.manual_seed(seed)` を呼んだ。環境はロジットの参照と同じ版(Python 3.11.17、torch 2.15.0+cu132、LLaDA は transformers 4.38.2、Dream は 4.46.2)と、同じ GPU の型(NVIDIA RTX 6000 Ada Generation)を1枚である。

| モデル | 実行 |
|---|---|
| LLaDA-8B-Instruct | `defaults`(ルーチンの既定: 128 ステップ、128 トークン、1つのブロック、温度 0)、`t0`(32 ステップ、32 トークン)、`t0_blocks`(64 トークン、16 のブロック)、`t0_padded`(3 つの問いの左詰め、16 のブロック)、`t07`(温度 0.7、種 0)、`t05_padded`(左詰め、温度 0.5、種 2)、`random`(`remasking="random"`、種 1)、`cfg`(`cfg_scale=1.0`、2 つの問いの左詰め) |
| Dream-v0-Instruct-7B | `defaults`(`max_new_tokens=64` だけを渡す。ルーチンの実際の値は 512 ステップ、`eps=1e-3`、`"origin"`、温度 1.0、`top_k=50`、`top_p=1.0`、種 0)、`entropy_t0`、`maskgit_plus_t0`、`topk_margin_t0`(16 ステップ、32 トークン、温度 0)、`entropy_t0_padded`(3 つの問いの左詰め)、`entropy_t02_top_p`(温度 0.2、`top_p=0.95`、種 0)、`origin_t02`(2 つの問いの左詰め、温度 0.2、種 1)、`maskgit_plus_alg_temp`(3 つの問い、温度 0.5、`alg_temp=0.5`、種 2) |

Dream のルーチンの実際の既定値は、参照のファイルの `routine_defaults` に、ルーチン自身が作った設定から記録した。

**結果。** 移植を `load_published(..., dtype=torch.bfloat16)` で読み、同じ GPU の型を1枚(`CUDA_VISIBLE_DEVICES` で限った)で、このリポジトリの固定した環境(torch 2.15.0+cu132、transformers 5.26.0)で動かした。サンプラーには、同じ種の CUDA の生成器を渡した。16 通りすべてで、ループを持つ形と、1ステップの形を汎用のループで回した形の両方が、ルーチンと同じトークンを出した。

Dream で温度が正の実行では、ルーチンのトークンの引き方(`torch.distributions.Categorical` の検証の後に引き、検証が失敗すればそのステップの全行で最も確率の高いトークンにする)を数えた。約 560 ステップのうち、検証の失敗(最も確率の高いトークンへの切り替え)は 1 回で(`maskgit_plus_alg_temp`)、ほかは引いた。どちらの道でも一致したので、両方の道を確かめたことになる。

**最後に動かした日。** 2026 年 12 月 4 日に、印 `published_ports` の 10 件(ロジット、トークナイザー、生成)をすべて動かし、すべて通った。生成のテストは、比べる実行の名前の一覧(LLaDA と Dream の 8 通りずつ)を先に確かめ、出力の `num_masked` が残ったマスクの数と等しいことも確かめる。環境は、上と同じ型の GPU 1 枚(`CUDA_VISIBLE_DEVICES` で限った)と、このリポジトリの固定した環境(torch 2.15.0+cu132、transformers 5.26.0)で、サンプラーのキャンバスの事前の検査(`check_canvas`)を含む今のコードである。

**未確認。** 別の GPU の型、別の torch のリリース、CPU での生成、ここに挙げていない選択肢の組み合わせ(たとえば LLaDA の `"random"` とブロック、ガイダンスと温度)での一致は未確認である。LLaDA の `logits_eos_inf`、`confidence_eos_eot_inf`、思考の終わりの後押しは再現していない。

### 段 5 の続き: ネットワークを共有する公開モデルと Base の重み(2026 年 12 月 4〜5 日)

0.1.0 で設定だけを確かめた Base の2つの重みと、既存の移植のネットワークを共有する LLaDA 1.5 と DiffuCoder-7B-cpGRPO を、上の2つの節と同じ方法(同じ入力、同じスクリプト、同じ基準)で確かめた。テストは同じ `tests/models/ports/test_published_ports.py` と `test_published_generation.py` で、印 `published_ports` のテストは 6 つのモデル(Instruct の2つを含む)を扱う。

**重み。** Hub から認証情報なしで、リポジトリの完全なコミットのリビジョンを指してダウンロードし、各 safetensors の大きさと SHA-256 が Hub の LFS の記録と一致することを確かめた。

| 名前 | リポジトリとリビジョン | 大きさ | 配布元のネットワークと環境 |
|---|---|---|---|
| `llada-8b-base` | `GSAI-ML/LLaDA-8B-Base`、`0f2787f2d87eac5eed8a087d5ecd24277e6255b2` | 16.03 GB(6 個、bf16) | `LLaDAModelLM`、transformers 4.38.2、tokenizers 0.15.2 |
| `llada-1.5` | `GSAI-ML/LLaDA-1.5`、`84346fd91ba60252d260022201ad6fc5a3468fb2` | 16.03 GB(6 個、bf16) | 同上 |
| `dream-v0-base-7b` | `Dream-org/Dream-v0-Base-7B`、`6572adb5535263e4d1a337b56942ba48b6dee2a9` | 15.23 GB(4 個、bf16) | `DreamModel`、transformers 4.46.2、tokenizers 0.20.3 |
| `diffucoder-7b-cpgrpo` | `apple/DiffuCoder-7B-cpGRPO`、`98bc42bfd871eeec92fd0a8439ab34f75b405204` | 15.23 GB(4 個、bf16) | `DreamModel`、transformers のコミット `acdbe627e323dbc822f21499fead789b439cf45b`(4.52.0.dev0。GitHub の `apple/ml-diffucoder` の `setup.py` が固定する版)、tokenizers 0.21.4 |

共通の環境は上の節と同じである(Python 3.11.17、torch 2.15.0+cu132、safetensors 0.8.0、accelerate 1.16.0、使い捨ての隔離した環境、オフライン、認証情報なし、`python -I`)。配布元のコードはリポジトリのファイルから `trust_remote_code` で読んだ(名前に `.` を含むディレクトリは transformers の動的モジュールの名前にできないので、別名のリンクから読んだ)。

**CPU、float32。** `s16`、`m16`、`pad` を演算のスレッド 1 つで(Intel Xeon w7-3465X、AVX512)。4 つのモデルすべてで、ビット単位で一致した。

**GPU、bf16。** 上の節と同じ型の GPU(NVIDIA RTX 6000 Ada Generation)1 枚(`CUDA_VISIBLE_DEVICES` で限り、各実行の直前に、使われていないことを確かめた)、CUDA 13.2、cuDNN 9.26.0、torch と transformers の数値の既定の設定。移植の側は、このリポジトリの固定した環境(torch 2.15.0+cu132、transformers 5.26.0)。

| 入力 | LLaDA-8B-Base | LLaDA 1.5 | Dream-v0-Base-7B | DiffuCoder-7B-cpGRPO |
|---|---|---|---|---|
| `s16`、`m16`、`m128`、`m512b2`、`chat` | ビット単位で一致 | ビット単位で一致 | ビット単位で一致 | ビット単位で一致 |
| `pad`、`chatpad`(詰め物の位置を含むテンソル全体) | ビット単位で一致 | ビット単位で一致 | ビット単位で一致 | ビット単位で一致 |

`chat` と `chatpad` は、各モデルのトークナイザーのチャットの雛形で作った(LLaDA-8B-Base の雛形の見出しのトークンは特別なトークンでないので、列が Instruct より長い。LLaDA 1×113 と 2×95)。

**トークナイザー。** `PreTrainedTokenizerFast`(LLaDA の2つ)と `Qwen2Tokenizer`(Dream-v0-Base、DiffuCoder。DiffuCoder の雛形は `chat_template.jinja` から読む)の `apply_chat_template` が、配布元の環境の `AutoTokenizer`(配布元のコード)と同じトークンの列を出した。Dream-v0-Base と DiffuCoder の `mask_token` は `<|mask|>`(151666)だった。

**欠けた鍵。** 4 つの読み込みのどれも、欠けた鍵、余った鍵、形の違う鍵は 0 だった。

**生成。** 上の「生成のルーチン」の節と同じ方法で、配布元のルーチンの出したトークンを記録し(`references/*.generation.json`)、移植の上のサンプラーと比べた。

| モデル | 配布元のルーチン | 実行 |
|---|---|---|
| LLaDA-8B-Base | LLaDA の GitHub の `generate.py`(コミット `9182493`) | Instruct と同じ 8 通り。問いはチャットの雛形でなく、3 つの平文(`BASE_PROMPTS`。トークナイザーの既定で特別なトークンを足す) |
| LLaDA 1.5 | 同じ `generate.py`(モデルカードの指示) | Instruct と同じ 8 通り(チャットの雛形の問い) |
| Dream-v0-Base-7B | 重みのリポジトリの `diffusion_generate`(Instruct と同じファイル) | Instruct と同じ 8 通り。問いは 3 つの平文 |
| DiffuCoder-7B-cpGRPO | 重みのリポジトリの `diffusion_generate`(Dream の写しで、格子の終わりが `1e-12`) | 9 通り: `defaults`(`max_new_tokens=64` だけ。ルーチンの実際の値は 512 ステップ、`"origin"`、温度 1.0、`top_k=50`、`top_p=1.0`、種 0)、`card`(モデルカードの設定と問い: 256 トークン、256 ステップ、`"entropy"`、温度 0.4、`top_p=0.95`、`alg_temp=0`、種 0)、`entropy_t0`、`maskgit_plus_t0`、`topk_margin_t0`、`entropy_t0_padded`、`entropy_t04_top_p_padded`(カードの設定の左詰めのバッチ、32 ステップ、種 1)、`origin_t02`、`maskgit_plus_alg_temp` |

DiffuCoder のサンプラーは `DreamSampler(..., eps=1e-12)`(`diffucoder_config` の既定のサンプラーと同じ格子)。ルーチンが実際に使った既定値は、参照のファイルの `routine_defaults` に記録した(DiffuCoder の固定した transformers でも、Dream の 4.46.2 と同じ値だった)。

**結果。** 33 通りすべてで、ループを持つ形と、1ステップの形を汎用のループで回した形の両方が、ルーチンと同じトークンを出した。テストは比べる実行の名前の一覧を先に確かめる。

**最後に動かした日。** 2026 年 12 月 5 日に、印 `published_ports` の 30 件(6 つのモデルのそれぞれで、GPU と CPU のロジット、トークナイザー、生成の2つの形)を、上と同じ型の GPU 1 枚と、このリポジトリの固定した環境で動かし、すべて通った。

**未確認。** `diffucoder-7b-base` と `diffucoder-7b-instruct` は、重みをダウンロードしておらず、確かめていない。そのネットワークのコードは cpGRPO と同じファイル(git の blob が同じ)で、`config.json` は変換が無視する欄だけが違う(`docs/architecture.md` の 5 節)ので、同じ移植で読めるが、ロジットとトークンの一致は未確認である。DiffuCoder-7B-Base の重みは float16 で保存されている。Instruct の2つで行った 4bit の量子化の上の LoRA は、LLaDA-8B-Base、LLaDA 1.5、Dream-v0-Base-7B、DiffuCoder-7B-cpGRPO のどれでも確かめていない(DiffuCoder-7B-Base と -Instruct は、上のとおり何も確かめていない)。

### Nemotron-Labs-Diffusion の移植と配布元のネットワーク(2026 年 12 月 4 日)

`NemotronDiffusionModel`(拡散のモード)を `load_published` で、transformers の `Ministral3ForCausalLM`(自己回帰のモード)を `load_published_causal_lm` で、公開の 8B Instruct の重みから読み、固定した入力に対するロジットを、配布元のネットワークのロジットと比べた。参照のファイルと作り方は `tests/models/ports/`(`references/nemotron-labs-diffusion-8b-instruct.{gpu,cpu}.json`、`generate_nemotron_diffusion_references.py`)にあり、テストは印 `published_ports` の `tests/models/ports/test_published_nemotron_diffusion.py` である。CI では動かない。

**重み。** `nvidia/Nemotron-Labs-Diffusion-8B` のリビジョン `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc` の `model.safetensors`(16,979,144,720 バイト、SHA-256 `14de6f8fee56e551a397b692f962bd5acb108e9f86cf86413de15326f3359384`。Hub の LFS の記録と一致)を、認証なしでダウンロードした(gated でない)。309 個のテンソルで、すべて bf16。`linear_spec_lora/` の LoRA はダウンロードしていない。

**参照の作り方。** 配布元のコード(重みのリポジトリの `modeling_ministral.py`、`modeling_nemotron_labs_diffusion.py`、`configuration_nemotron_labs_diffusion.py`)を読んだ後、使い捨ての環境で `trust_remote_code` で動かし、ロジットの要約だけを書き出した。環境は Python 3.11.17、torch 2.15.0(このリポジトリの `uv.lock` と同じ版)、transformers 5.0.0(公開の `config.json` の `transformers_version`)、tokenizers 0.22.2、safetensors 0.8.0 で、環境変数を空にし(認証情報なし)、空のディレクトリを HOME にし、`HF_HUB_OFFLINE=1`、`python -I` で動かした。読み込みは `use_safetensors=True` で、pickle は開いていない。使い終えた環境は消した。配布元のネットワークは注意の向きを層ごとの属性で切り替えるので、参照の実行はその属性を設定してから呼んだ:

- `bidirectional`: 全層を双方向にして、列全体を1回通す(キャッシュなし)。拡散のモードの呼び出し。
- `causal`: 全層を因果にして、配布元のルーチンと同じく因果のマスクを求めて通す。自己回帰のモードの呼び出し。
- `block`: 配布元のブロックの復号の1回の呼び出し。接頭を因果の注意で通してキャッシュを作り、ブロックを双方向にして、キャッシュを読むだけで通す。ブロックのロジットだけを記録した。

配布元のネットワークの RoPE の表(`inv_freq`)の SHA-256 は `a736a0fd…` で、transformers 5.26.0 の `Ministral3Config` が同じ設定から作る表と同じだった。

**記録した入力。** CPU の参照のファイルにある 4 通り(乱数は種 1234。乱数のトークンは特別なトークンを避けて `[1000, 131072)` から引いた。トークンは参照のファイルにある): `s16`(`bidirectional`、1×16)、`m16`(`bidirectional`、1×16、40 % をマスク)、`causal_s16`(`causal`、1×16)、`block_short`(`block`、接頭 12、ブロック 8、ブロックの半分をマスク)。詰め物のある入力は無い(配布元の拡散のモードは `attention_mask` を捨てる)。

**まだ記録していない入力。** 参照の生成のスクリプトは、GPU の実行では、さらに次の入力を作る。どれも参照のファイルは無く、結果も無い: `m128`、`m512b2`、`chat`(チャットの雛形の問い + 64 個のマスク)、`causal_s128`、`causal_s512b2`、`causal_chat`、`block_first`(問いの後の最初のブロック。最初のトークンは、その実行で配布元のネットワークが予測するもの)、`block_later`(2 つ目の問いと 32 トークンの後の、半分を明かしたブロック)。

**比べ方。** `bidirectional` は、移植のネットワークの呼び出しのロジットのテンソル全体の SHA-256。`causal` は、`load_published_causal_lm` で読んだ `Ministral3ForCausalLM` のロジットの SHA-256。`block` は2通り: (1) 移植の背骨 `network.model` を transformers の `DynamicCache` と順伝播の引数 `is_causal` で2回呼び(接頭は因果、ブロックは双方向)、出力層を当てたもののブロックの SHA-256。(2) 移植のネットワークの呼び出しで、列全体を構造のマスク(接頭は因果、ブロックの行はすべての位置に注意する)で1回通したもののブロックの位置。(2) は行列の形が違うので、すべての位置の argmax と、固定した 32 個の座標の差で比べる(CPU の float32 では、差が 1e-3 以下であることを求める。観測した差のおよそ 200 倍である)。構造のマスクは、移植が加算のバイアスにして注意に渡す。

**GPU、bf16。** 未確認。GPU の bf16 での比較は行っていない(参照のファイル `nemotron-labs-diffusion-8b-instruct.gpu.json` は無い)。印 `published_ports` の GPU のテストは、参照のファイルが無いあいだは飛ばし、構造のマスクで1回通す形の bf16 の比較は、差の上限を測っていないので、未確認として飛ばす。

**CPU、float32。** `s16`、`m16`、`causal_s16`、`block_short` を、演算のスレッドを1つにして比べた(Intel Xeon w7-3465X、torch の CPU の能力は AVX512)。

| 場合 | 結果 |
|---|---|
| `s16`、`m16`(拡散のモード) | ビット単位で一致 |
| `causal_s16`(`Ministral3ForCausalLM`) | ビット単位で一致 |
| `block_short`、キャッシュで2回 | ビット単位で一致 |
| `block_short`、構造のマスクで1回 | argmax はすべての位置で一致。固定した 32 個の座標の差の最大は 5.36e-6。キャッシュで2回呼んだもの(ビット単位で参照と同じ)とのテンソル全体の差の最大は 2.43e-5 |

**トークナイザー。** `PreTrainedTokenizerFast` の `apply_chat_template` が、配布元の環境の `AutoTokenizer` と同じトークンの列を出した(参照のファイルの2つの問い)。マスクのトークン 100 は `<SPECIAL_100>` だった。

**欠けた鍵。** `load_published` と `load_published_causal_lm` のどちらの読み込みも、欠けた鍵、余った鍵、形の違う鍵は 0 だった。

**未確認。** 8B Instruct 以外の 5 つ(3B と 14B の Instruct、3 つの Base)は重みをダウンロードしておらず、一致は未確認である(配布元のコードは同じ MD5 で、`config.json` の違いは 5 節に書いた)。16384 位置より長い入力(Llama 4 の問いの尺度が 1 でなくなる)、詰め物のある入力、別の GPU の型、別の torch のリリースでの一致も未確認である。配布元の生成のルーチンは再現しておらず、比べていない。

### 段 6: 評価の指標、採点器、比較の規則、詰め方(2026 年 12 月 4 日)

以前の実装のタグ `v0.5.0` を `git archive` で作業用のディレクトリに出し、その固定された環境(Python 3.11.17、torch 2.15.0+cu132、transformers 5.24.1、tokenizers 0.23.3、safetensors 0.8.0)で、`CUDA_VISIBLE_DEVICES=""`、1 スレッド、決定的なアルゴリズムで `tests/golden/generate_evaluation_v0_5_0.py` を動かし、固定した入力に対する値を `tests/golden/evaluation/` に書いた(`manifest.json` が各ファイルの SHA-256 と環境を持つ)。

| 比べたもの | 入力 | 結果 |
|---|---|---|
| 採点(`score_texts`): id、負の対数尤度、目標の印、和、数、長さ、切り詰め | 小さな乱数の GPT-2 の形の採点器(バイト単位のトークナイザー、位置 16、幅 8、2 層。3 つのファイルもテストのデータ)、文字の `<|endoftext|>` を含む 9 つのテキスト、`eos_targets` の 2 通り、`max_length` の 16 と 6 | ビット単位で一致 |
| パープレキシティ(`perplexity_from_nll`、`"tokens"` と `"samples"`) | 上の採点と、固定した `[6, 10]` の値と印 | ビット単位で一致 |
| エントロピー(`unigram_entropy`、`sequence_unigram_entropy`) | 固定した `[5, 20]` のトークン | ビット単位で一致 |
| 語の割合(`frequent_word_share`) | 固定した参照と 4 つの標本、3 通りの設定 | 完全に一致 |
| Student の t の分位点 | 4 つの確率と 6 つの自由度 | 完全に一致 |
| 区間(`seed_cluster_interval`)と判定(`equivalence_verdict`) | 種 12 × 25 と 種 3 × 4 の固定した値、3 つの目標と幅、protocol-invalid の場合 | 区間はビット単位で一致、判定とラベルは完全に一致 |
| 詰め方(`pack_documents`) | 空の文書を含む 5 つの文書、`block_size` の 3、4、8 | 以前のレシピの `wrap_documents`、`cut_rows`、`cut_without_end_tokens` と、系列、トークンの数、捨てた数が一致 |
| 固定した GPT-2 Large での採点 | 3 つのテキスト(文字の EOS を含む)、`eos_targets` の 2 通り | 手元の固定したファイルで、ビット単位で一致(印 `scorer_weights` のテスト。CI では飛ばす) |

比べ方は上の「一致の基準」に従う(このリポジトリの torch 2.15.0 と 1 スレッドでは、ビット単位)。テストは `tests/evaluation/test_golden_metrics.py` と `tests/data/test_packing.py` にある。GPT-2 Large のテストは、`DLMKIT_SCORER_WEIGHTS` に 3 つのファイルのディレクトリを渡して動かす。最後に手元で動かしたのは 2026 年 12 月 4 日で、固定した環境、1スレッドで通った。

確かめていないこと: 課題(`SudokuInfilling`、`UnconditionalGeneration`、`MaskedLikelihoodBound`)、実行の関数、尤度の上界は、以前の実装に無かったので、固定値と比べていない。尤度の上界は、列挙とベータ積分で求めた正確な値と、推定の各引きの値と、層化した推定の収束(導いた許容誤差)で確かめた(architecture.md の 7 節)。課題と実行の関数は、代わりのモデルでの端から端までのテストで確かめた。詰め方の規則が配布の重みの学習に使われた規則かは、architecture.md の 6 節の表のとおり未確認である。

### 段 7: Diffusers と lm-evaluation-harness への橋渡し(2026 年 12 月 4 日)

以前の実装には無かった機能なので、固定値とは比べず、振る舞いをテストで確かめた(`tests/extras/diffusers/`、`tests/extras/eval/`(今の名前は `tests/extras/lm-eval/`)。architecture.md の 8 節)。どれも小さな乱数のモデルを CPU で使い、何もダウンロードしない。CI は両方の extra を入れて動かす。

- 1ステップの形と `LLaDA2Pipeline`: テストの中で書いた研究者のスケジューラーが、汎用のループで対のループを持つサンプラーと、3つの種でトークンと NFE がビット単位で一致した。同じオブジェクトを `DLMKitScheduler` で包み、変更なしの `LLaDA2Pipeline` で1つのブロック(プロンプト 4 + 生成 12)を回すと、汎用のループと同じトークンになった。組み込みの1ステップの形(MDLM と LLaDA のマスクの祖先サンプリング、確信度の unmasking、`LLaDASampler` の温度 0.5)も、同じ条件でそれぞれのサンプラーとビット単位で一致した。
- `DiffusersSchedulerSampler`: `BlockRefinementScheduler` が MDLM のマスクをすべて明かし、`DiscreteDDIMScheduler` と `EntropyBoundScheduler` が一様の拡散のモデルで動いた。モデルに渡した時刻が、スケジューラーの `alpha = i/n` に当たる時刻と一致した。
- 拒むもの: パイプラインが再現できない `model_state`(トークンを変える、入力を足す)と `step`(プロンプトや明かしたトークンを変える)、既定でないパイプラインの選択肢、EOS での停止、パイプラインのステップ数を受け取らない1ステップの形、修正子を設定した DDIM。
- `HarnessLM`: 各メソッドの出力が、同じ種の生成器でサンプラーと上界の関数を直接呼んだ結果と一致した。境界をまたいで結合する小さな BPE のトークナイザーで、文脈と続きを harness と同じに分けた。harness の応答のキャッシュを拒んだ。harness の `simple_evaluate` が、テストで定義した生成と多肢選択の課題を実行し、設定を結果に記録した。
- 乱数: どの実行も大域の生成器の状態を変えず、それを乱しても同じ結果になった。

環境は2つで、どちらでも新しいテスト 47 件(`tests/extras/diffusers` の 36 件、文書の例を含む。`tests/extras/eval`(今の名前は `tests/extras/lm-eval`)の 11 件)がすべて通った。

| 環境 | torch | transformers | Diffusers | lm-eval | datasets | huggingface_hub |
|---|---|---|---|---|---|---|
| このリポジトリの固定した環境 | 2.15.0 | 5.26.0 | 0.43.0 | 0.4.13 | 5.2.0 | 2.5.0 |
| 下限の使い捨ての環境(wheel と extra `diffusers`、`eval` を入れたもの。終わった後に消した) | 2.7.0+cpu | 5.18.0 | 0.43.0 | 0.4.13 | 5.2.0 | 2.5.0 |

Diffusers 0.43.0 は huggingface_hub 1.32.0 以上を求めるので、下限の環境でも huggingface_hub は DLMKit の下限(1.31.0)より新しい。Diffusers と lm-eval は、今の最新の版が下限でもあり、ほかの版では確かめていない。GPU では確かめていない。

### 公開値との比較: Sudoku-Extreme(2026 年 12 月)

ここまでの確かめ方は、以前の実装や配布元のネットワークとの一致である。それとは別に、学習の経路を論文の公開値と比べた。小さなマスクの拡散のモデルを Sudoku-Extreme で 1 から学習し、素の順と適応的な順で明かすサンプリングの解けた割合を、Helbling et al. (2026) の表 1 の MDLM と Adaptive MDLM の値と比べる。比べる値、手順、出どころとの違い、合格の幅は学習の前に決めて書いた。3 つの種の平均で、素の順は 2.60 %(目標 3.9 %、幅 1.9〜5.9 % の中)、適応的な順は 14.93 %(目標 19.1 %、幅 15.1〜23.1 % のわずかに下)だった。記録、結果、調べたことは [results/sudoku-validation.md](results/sudoku-validation.md) にある。
### 実際の大きさでの学習: MDLM の text8

それまでの学習の確かめは、小さなモデルのテストだけだった。以前の実装の検証学習と同じ設定の MDLM(幅 512、8 層、38,889,500 個のパラメータ、8,000 ステップ)を、DLMKit の Lightning のモジュールと `Trainer` で text8 から学習し、以前の学習の値と比べた。比べる値と許容の幅は学習の前に決めた。どちらの経路も、事前に決めた幅(±0.03)の中だった。再開、EMA、bf16 の学習も、この大きさで1度ずつ通した。損失が有限であることは、記録した値(学習の損失は 50 ステップごと、検証の値は検証のたび)でだけ確かめた。ステップごとの学習の損失は記録しておらず、その間のステップは確かめていない。記録は [results/validation-training.md](results/validation-training.md) にある。
