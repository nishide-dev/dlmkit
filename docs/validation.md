# 以前の実装との一致の確かめ方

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
- 公開の重みとの比較は、重みと固定値のファイルがある環境でだけ動く任意のテストで、CI では動かない(重みは配布しない)。最後に手元で動かしたのは 2026 年 12 月 4 日で、環境は Python 3.11、torch 2.15.0、transformers 5.26.0(このリポジトリの固定した環境)と、使い捨ての環境の torch 2.7.0+cpu、transformers 5.18.0 である。
- サンプルの固定値(`sample/...`)は段 3 で比べた(次の節)。

### 段 3: サンプラー(2026 年 12 月)

テストは `tests/samplers/test_golden_samples.py`(小さなモデル)と `tests/samplers/test_golden_published_samples.py`(公開の重み、印 `golden_published`)にある。以前の実装のサンプラーの作り方(生成のスクリプトの `sampler_candidates`)を新しい API で書き、固定値と同じ呼び方(バッチ 2、長さ 16、生成器の種 5、呼ぶ前に大域の生成器を種 0 にする)で呼んだ。以前の実装の `fixed_first_token=3` は、1トークンの接頭のプロンプト `[[3], [3]]` にした。各サンプラーを、ループを持つ形(`sampler.sample`)と、1ステップの形を汎用のループで回した形(`StepSampler(sampler.scheduler(model)).sample`)の両方で比べた。

- 小さなモデルの 12 通りで記録したサンプラー 41 組のすべて: トークン、NFE、モデルを呼んだ回数、各呼び出しの時刻、連続の手法では最後の連続の状態(表現の `decode` か `unembed` に渡した状態)、その後の生成器の次の乱数と状態の SHA-256。2つの形のどちらでも、このリポジトリの固定した環境(torch 2.15.0、transformers 5.26.0)、1スレッドで、すべてビット単位で一致した。以前の実装が拒んだ 41 組は、どちらの形でも、モデルを呼ぶ前に `IncompatibleComponentsError` で拒まれた。
- 公開の重みの 4 つ(mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B)の短いサンプル(各プリセットのサンプラーで 4 ステップ、バッチ 2、長さ 32): 同じ項目が、2つの形のどちらでも、固定した環境、1スレッドでビット単位で一致した。各プリセットの既定のサンプラー(`default_sampler`)が、同じクラスであることも確かめた。最後に手元で動かしたのは 2026 年 12 月 4 日である。
- transformers 5.18.0 と torch 2.7.0(CPU 版)の使い捨ての環境で `tests/samplers` を、公開の重みのテストを含めて動かすと、すべて通った(許容誤差つきの基準。トークンと NFE はいつも完全に一致を求める)。
- 比較が意味を持つことの確かめ: 生成器の種を 6 にすると、トークン(離散)か最後の状態(連続)が固定値と一致しなくなった(手元で、`mdlm_ddit`、`elf`、`gaussian_transformer`、`sedd_uniform_ddit` の各1組で確かめた。ELF の小さなモデルでは、トークンは種によらず同じだったが、最後の状態は違った)。
- レビューを受けて足した検査(1ステップの形を作ったモデルに結び付けること、汎用のループでプロンプトを置き直すこと、確信度の unmasking がパラメータ化の `zero_mask_probability` を求めること、装置の番号の比較、長さの上限)の後も、上の比較はすべてビット単位で一致した。確信度の unmasking を記録した4つの組はどれも SUBS で、この保証を持つ。テストは、記録した小さなモデルが 12 通り、サンプラーの組が 41 組、拒まれた組が 41 組、公開の重みのサンプルが 4 つあることも確かめる(記録が欠けると失敗する)。

- サンプルの固定値(`sample/...`)は段 3 で比べる。

### 段 4: 学習、PEFT、`device_map`、量子化(2026 年 12 月)

学習の入口は以前の実装の固定値と比べるものではないので、振る舞いをテストで確かめた。どれも CPU の小さなモデルで、CI で動く(bitsandbytes を除く)。

- 学習(`tests/extras/lightning/test_module.py`): Lightning のモジュールで 60 ステップ学習すると、固定した生成器で測った損失が 0.5 より大きく下がる。同じ種の2回の学習の重みはビット単位で一致し、種を変えると一致しない。検証を挟んでも学習の重みは変わらない。各ステップのモデルが受け取る生成器の種と、既定の生成器の最初の乱数が、`(seed, step, rank, micro_batch)` から決まる値と一致する。MDLM と ELF の bf16 の学習のステップ(`precision="bf16-true"`、autocast なし)で損失が有限で、重みが動く。ELF のプリセットの Muon は、凍結した符号化器を動かさない。
- DDP(`tests/extras/lightning/test_ddp.py`、印 `ddp`): Lightning の DDP で、CPU(gloo)の2つのプロセスが1ステップ学習する。2つのプロセスの損失は違い(別の乱数を引いた)、勾配はビット単位で同じで、各プロセスだけの勾配(同じ種で別に計算したもの)の平均と相対誤差 `1e-5` 以内で一致し、ステップの後の重みはビット単位で同じである。
- `Trainer`(`tests/training/test_trainer.py`): 派生させずに学習でき、`save_model` の出力が `from_pretrained` で同じ重みに戻る。`StepSeedCallback` で2回の学習の重みがビット単位で一致する。プロンプトと応答の例を `DiffusionLMCollator` で詰めると、プロンプトのラベルが `-100` のバッチがモデルに渡る。
- プロンプトと応答の形(`tests/extras/lightning/test_module.py`): 文脈の位置はきれいなままネットワークに届き、目標の位置は雑音が入る。
- PEFT(`tests/extras/peft/test_lora.py`): LoRA だけが学習し、土台の重みは変わらない。保存したアダプターを `PeftModel.from_pretrained` で読み戻すと、損失と、固定した生成器での `MaskedAncestralSampler` のサンプル(`PeftModel` をそのまま渡す)がビット単位で一致する。`merge_and_unload` は `DiffusionLMModel` を返し、損失は統合の前と相対誤差 `1e-5` 以内で、保存して読み戻すとビット単位で一致する。
- `device_map`(`tests/models/test_offload.py`): `device_map="auto"` で一部を CPU と disk に退避した MDLM と、ネットワークを disk に退避した ELF で、損失と予測がビット単位で一致する。
- torchao(`tests/extras/torchao/`、依存のグループ `torchao`): `Int8WeightOnlyConfig` で読むと線形層の重みが torchao の int8 のテンソルになり、損失は float32 との差が `0.05` 以内である。
- bitsandbytes(手で1回、GPU 1枚。CI では動かさない): `experiments/bitsandbytes_check.py` の結果は `docs/results/bitsandbytes-check.json` にある。環境は torch 2.15.0+cu132、transformers 5.26.0、bitsandbytes 0.50.2、peft 0.22.0。乱数の重みの小さな MDLM(語彙 512、幅 256、4 層)で、float32 の損失 6.0953 に対し、8 bit(`Linear8bitLt`)で 6.0977、4 bit(nf4、計算は bf16、`Linear4bit`)で 6.0924 だった。4 bit の上の LoRA(`prepare_model_for_kbit_training` の後)は1回の逆伝播で勾配が有限だった。最初の試行では 8 bit と 4 bit のどちらも順伝播で失敗した。DDiT の時刻の特徴を最初の線形層の重みの型(整数)に変換していたためで、重みが浮動小数点でなければ float32 を渡すように直した(`tests/models/test_quantized_layers.py`)。
- ELF の bf16: 射影と頭を bf16 で計算することの影響を `experiments/elf_bf16_unembedding.py` で測った。結果は `docs/results/elf-bf16-unembedding.json` にあり、要約は `docs/architecture.md` の 2 節「数値の型」にある。公開の ELF-B の重みは、以前の実装のチェックアウトの手元の写しを読んだ(ダウンロードしていない)。
- 依存の下限: 使い捨ての環境(Python 3.11、torch 2.7.0+cpu、transformers 5.18.0、safetensors 0.8.0、huggingface-hub 1.31.0、lightning 2.5.0、peft 0.22.0)で、`tests/extras/lightning`、`tests/extras/peft`、`tests/training`、`tests/models/test_offload.py`、`tests/models/test_quantized_layers.py`、`tests/test_extras_guard.py` が通った(162 件)。transformers 5.18.0 は accelerate 1.1.0 以上を宣言するが、その `Trainer` は 1.2.1 で `unwrap_model(keep_torch_compile=...)` の `TypeError` になり、1.3.0 で通った。開発の環境の下限を 1.3.0 にした。
- 確かめていないこと: Lightning の FSDP と DeepSpeed、複数の GPU、`push_to_hub`、CI での bitsandbytes。
- 時々失敗したテスト(`tests/test_low_precision.py::test_float64_rounding_logits_keep_float64`、`-n 24` の全体の実行で1回失敗し、単独と後の3回の全体の実行では通った): テストは乱数を固定し、大域の状態(既定の型、`torch.nn.functional.cross_entropy` の差し替え)を戻しており、ほかのテストにも、戻さない大域の状態の変更は見つからなかった。`main` の写しで、xdist の順序を乱した全体の実行(pytest-randomly、12 回)、同じ順の全体の実行(約 35 回)、このテストだけを 300 回ずつ 24 のワーカーで、を試し、全体の実行の1回だけで失敗を再現した(そのときの失敗の内容は残せなかった)。原因は未確認である。調べる中で、GPU が見える環境では、CPU のテストでも最適化器のステップ(CUDA のグラフの捕捉の確かめ)が、最初に見える GPU に約 400 MiB の CUDA の文脈を作り、その後のそのワーカーの `torch.manual_seed` がすべての GPU の生成器も種付けすることが分かった(全体の実行の 24 のワーカーのうち 4〜5 つで起きた)。CI は GPU を隠して動き、この失敗は GPU が見える手元の実行でだけ起きたので、ルートの `conftest.py` が、変数が無ければ GPU を隠すようにした(`tests/test_cpu_only.py`)。これで失敗が無くなったかは、再現の頻度が低く、確かめられていない。
