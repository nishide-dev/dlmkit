# DLMKit

離散と連続の拡散言語モデルを、Hugging Face のエコシステムの上で、部品を差し替えて研究開発するための PyTorch のライブラリ。公開されている拡散言語モデルも、同じ入口で扱う。

## 最初に読む文書

| 文書 | 内容 |
|---|---|
| `docs/concepts/` | 目指す設計と、その理由。節ごとに実装の状態を書く |
| `docs/models/` | 公開モデルの移植(読み込み、モデルごとの細部、移植の足し方)。節ごとに実装の状態を書く |
| `docs/licensing.md` | ライセンス(このライブラリ、読める重みとデータ)と、参考実装の扱い。利用者向け |
| `docs/validation/` | 何を何と比べて確かめたか、一致の程度、検証の実行の結果、確かめていないことの要約。利用者向け。詳細な記録はリポジトリの外にある |
| `docs/releases/` | リリースノートとリリースの手順 |
| `CONTRIBUTING.md`、`SECURITY.md` | 外部の人に向けた、貢献の手引きと、脆弱性の報告のしかた。開発の決まりやコミット前の確認を変えるときは、`CONTRIBUTING.md` も合わせる |

設計判断の記録は、このリポジトリの外に置く。設計を変えるときは、実装の前に所有者に提案する。

## 構成

| 場所 | 内容 |
|---|---|
| `src/dlmkit/` | 配布物 `dlmkit-torch`(1つ)の、import するパッケージ `dlmkit`。サブパッケージは `functional`、`processes`、`schedules`、`parameterizations`、`objectives`、`samplers`、`models`、`data`、`evaluation`、`training`、`integrations`、`methods`、`rl` |
| `src/dlmkit/_optional.py` | 任意のライブラリと extra の表。`import_optional` |
| `tests/` | テスト。リポジトリの検査(言語、引用、文書のコード例、リリースノート、パッケージ、import の境界)を含む |
| `tests/golden/` | 以前の実装(別のコードの v0.5.0。このリポジトリの 0.5.0 ではない)の固定値(ゴールデン)と、それを読む `golden_case`。作り方と一致の基準は `tests/golden/README.md` |
| `examples/` | 公開 API だけで書く短い例(パッケージに入らない) |
| `experiments/` | 公開の結果との比べと、その道具(パッケージに入らない)。記録は既定で git 管理外の `outputs/` に書く。利用者向けの要約は `docs/validation/` のページ |
| `scripts/check_wheel.sh` | wheel を作り、extra なしで新しい環境に入れて import する。`--tests` では、extra も入れてテストを動かす |
| `scripts/check_dist.sh` | リリースで上げる2つのファイル(sdist と、それから作る wheel)を作って確かめる。メタデータと説明文を twine で検査し、それぞれを新しい環境に入れて、小さいモデルの学習の1ステップとサンプリングを動かす。何もアップロードしない |
| `scripts/install_cpu.sh` | `uv.lock` の版の環境(すべての extra と `dev`)を、CPU 版の torch で `.venv` に入れる。CI が使う。torch と torchao は PyTorch の CPU 用のインデックスから取るので、ハッシュを照合しない。この後は `uv run --no-sync` で動かす(付けないと、uv が CUDA 版に戻す) |
| `scripts/make_site_art.py` | ロゴ、ディザの模様、README のバッジと帯を描く(`docs/assets/` の下)。乱数も書体も使わず、いつも同じバイト列を書く。これらの画像は手で編集せず、スクリプトを直して描き直す(`tests/test_docs_site.py` が、ファイルがスクリプトの出力と同じことを確かめる) |
| `scripts/make_figures.py` | 文書の図を `docs/assets/figures/` に描く。ディザ、ピクセル文字、SVG の書き出しは `make_site_art.py` のものを使い、いつも同じバイト列を書く。SVG は手で編集しない。ページへの入れ方と決まりは `docs/development.md` の「Figures」 |
| `scripts/check_site_contrast.py` | サイトの色のコントラスト(WCAG 2)を確かめる。色は `docs/stylesheets/extra.css` の `--dlm-` のプロパティから読み、どの色がどの地に載るかは、スクリプトの一覧に手で書く。色を足したら、一覧にも足す |
| `overrides/` | 文書のサイトで、テーマのテンプレートを置き換えるもの(`zensical.toml` の `custom_dir`)。ヘッダー(`partials/header.html`。ロゴをホームへのリンクにする)と、`main.html`(SVG のファビコン、ホームの最初の画面、ディザの帯)。もとにしたテーマの版と変えた点は、ファイルの先頭に書く。`partials/header.html` はテーマのファイルを写して変えたものなので、`THIRD_PARTY_NOTICES.md` に載せてある。テーマを上げるときは、そこの版とコミットも合わせる |
| `zensical.toml` | 文書のサイト(https://nishide-dev.github.io/dlmkit/)の設定。依存のグループ `docs`。ナビゲーションは手で書き、`tests/test_docs_site.py` がすべての文書が載っていることを確かめる(日本語の README とリリースノートはサイトから外す)。色と書体は `docs/stylesheets/`、API リファレンスのページは `docs/api/` |

## 設計上の約束

- 配布物は1つ(`dlmkit-torch`。import するときの名前は `dlmkit`)。必須の依存は torch、transformers、safetensors、huggingface_hub、PyYAML。accelerate(`Trainer` と `device_map`)、Lightning、PEFT、datasets、評価のための依存は extra で、使う時に `dlmkit._optional.import_optional` で import する。`import dlmkit` は、torch、transformers、任意のライブラリのどれも import しない(サブパッケージは属性に触れた時に import する)。
- 重みを持つものは、すべて transformers の `PreTrainedModel` である。モデルはネットワークだけを持ち(ELF と `EmbeddingDiffusionModel` は表現も持つ。`FlungModel` は、自分の埋め込みの表の読み方を宣言する)、過程、パラメータ化、目的関数はモデルの外の `DiffusionMethod` が持つ。損失は `method.loss(model, batch)` で得る。サンプラーと評価の入口はモデルを受け取り、手法は `method=` で渡す(`sampler.sample(model, method=method, ...)`、`evaluate(model, task, method=method, ...)`)。モデルのクラスは既定の手法とサンプラーを `default_method()` と `default_sampler()` で宣言でき、宣言があれば省ける。`method.bind(model)` が返す `BoundMethod`(`predict` を持つ)と、それを受け取る `sample_bound`、`scheduler_bound`、`evaluate_bound` は、拡張を書く人の入口である。使う人の文書の例では `bind` を使わない。部品は `method.swap(...)` の1行で差し替えられる。手法はモデルと一緒に保存されない。
- 既定の手法とサンプラーを宣言する DLMKit の5つのクラス(LLaDA、Dream、Nemotron-Labs-Diffusion、Nemotron-Labs-Sigma、FLUNG)の `generate` は、それらを動かすだけの薄い入口にする。DiffusionGemma の `generate` は transformers のもので、DLMKit のサンプラーを通らない。
- サンプラーはモデルの外に置き、ループを自分で持ち、`torch.Generator` を明示して受け取る。それと並んで、1ステップの形の約束(Protocol)と汎用のループを置く。
- 公開モデルは、配布元のコードを動かさず、DLMKit の側で書いたネットワークが公開の safetensors を読む。
- 数式は `dlmkit.functional` の純関数に書き、数学的なテストを付ける。
- 時刻は `t ∈ [0, 1]` で、`t = 0` がデータ、`t = 1` がノイズ。乱数を使う関数は `generator: torch.Generator | None` を受け取る。
- 互換性のない部品の組み合わせは、組み立ての時か、サンプラーの開始の時に例外にする。基底クラスには、実装済みの手法がどれも使うものだけを入れる。
- 上流のライブラリより厳しい検査を足さない。transformers と huggingface_hub の仕組みを、そのまま使う。

## コマンド

Python は uv が用意する(3.11 以上)。リポジトリのルートで実行する。

```bash
uv sync --all-extras                     # 環境を作る(extra を含める。extra のテストに要る)
uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run pytest -n 24   # コミット前の確認
bash scripts/check_wheel.sh              # wheel を extra なしで新しい環境に入れて import する
bash scripts/check_wheel.sh --python 3.15
bash scripts/check_wheel.sh --lowest     # 必須の依存の下限で
bash scripts/check_wheel.sh --lowest --tests  # 下限で wheel と extra accelerate、datasets、lightning、lm-eval、peft を入れ、スクリプトの一覧 TESTS のテストを動かす(モデルと手法、AutoModel への登録、convert_checkpoint、公開チェックポイントの表、評価、extra との連携、学習の collator、文書の例)
bash scripts/check_dist.sh <まだ無いディレクトリ>  # リリースで上げる2つのファイルを作って確かめる(ディレクトリは残る)
DLMKIT_BASELINE_STRICT=1 uv run pytest -n 24   # リリースの前に、記録した環境で。CI が動かさない比べを含む
MKL_CBWR=COMPATIBLE DLMKIT_GOLDEN_TOLERANT=1 uv run pytest -n 4 -m "not recorded_cpu"   # AVX-512 のない CPU で。CI と同じ比べ方。-n はコアの数に合わせる
```

torchao のテストは `DLMKIT_TEST_EXTRAS=torchao uv run --all-extras --group torchao pytest tests/extras/torchao` で動かす(依存のグループ `torchao` は既定の環境に入れない。入れると transformers がモデルを読むたびに torchao を import する)。終わったら `uv sync --all-extras` で外す。

手元のテストの並列は `-n 24` にする(`-n auto` にしない)。1つのファイルだけを動かすときは `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run pytest <file>`。GPU を使うときは、`CUDA_VISIBLE_DEVICES` で1枚に限る。`data/` と `outputs/` は git の管理外。

## 開発ルール

**言語**

- コードと設定のファイルは、識別子、コメント、docstring、ログと出力の文字列まで英語で書く。コミットメッセージとリリースノートも英語。
- 文書は英語で書く(`docs/` の文書、`CONTRIBUTING.md`、`SECURITY.md`、`examples/README.md`、`experiments/README.md`、`tests/golden/README.md`)。日本語で書くのは、README の日本語版 `docs/README-ja.md` と、この `CLAUDE.md` だけである。
- `README.md` は英語で、これを正とする。日本語版は `docs/README-ja.md` に置き、見出しの構成とコードブロックを英語版と同じに保つ(`tests/test_docs.py` が検査する)。README を変えるときは、同じ変更で両方を直す。
- git が管理するファイルに日本語が入ると `tests/test_language.py` が失敗する。検査しないのは、`*.md`、ライセンス文、`uv.lock`、バイナリのファイルと、このテストの `ALLOWED` に理由を付けて挙げたファイルだけ。
- GitHub の Issue と PR は、タイトルを英語、本文を日本語で書く。外部の人は、英語でも日本語でも書いてよい(`CONTRIBUTING.md`)。
- このリポジトリは公開を前提に書く。マシンに固有のもの(マウント名、アカウントを含む絶対パス、ホスト名、ユーザー名)と、内部の作業の記録を、追跡するファイル、コミット、Issue、PR に書かない。

**コミットとブランチ**

- Conventional Commits にスコープを付ける: `feat(models): ...`、`fix(samplers): ...`、`docs(concepts): ...`。文書のスコープは `docs(concepts)`、`docs(models)`、`docs(guides)`、`docs(site)` を使う。種類は `feat`、`fix`、`refactor`、`docs`、`test`、`chore`、`perf`、`ci`、`build`。
- 関連する Issue があれば、件名の末尾に `(#N)` を付ける。帰属の行(`Co-Authored-By` など)は付けない。
- `main` には直接コミットしない。作業ブランチから PR を出す。検証の記録(リポジトリの外のメンテナーの記録と、`docs/validation/` のページ)はコミットのハッシュを引用するので、マージはマージコミットで行い、スカッシュとリベースは使わない。

**計画と文書**

- 計画は GitHub の Issue に置く。リポジトリに計画用のファイルを作らない。
- 実装を変えたら、設計の文書(`docs/concepts/`、`docs/models/`。実装の状態の印を含む)とガイド(`docs/guides/`)と2つの README を、同じ変更の中で合わせる。これらの `python` のコードブロックは `tests/test_docs.py` が実行する。まだ実装していない API の例は ```` ```python planned ```` で囲む。テストは構文だけを確かめ、スキップとして報告する。実装したら `python` に変える。実装済みでも、テストの環境に無いファイル(Hub の公開の重み)が要る例は ```` ```python downloads ```` で囲む。テストは構文だけを確かめ、スキップとして報告する。
- コードと設定のファイル(テストを含む)は、設計判断の記録、GitHub の Issue、PR、レビューの経緯(何回目のレビューか、レビューした人)を引用しない。番号や経緯で指す代わりに、理由そのものを短く書く(`tests/test_process_references.py` が検査する)。
- 利用者に見える変更は `docs/releases/unreleased.md` に書き足す。
- `docs/validation/` のページとリリースノートに書く数値は、すべて実行結果の記録から取る。確かめていないことは、確かめていないと書く。詳細な記録(手順、事前に決めた基準、実行ごとの記録)は、リポジトリの外のメンテナーの記録に置く。

**参考実装**

- 参考実装と配布元のコードは、ライセンスが Apache-2.0 と両立する場合(Apache-2.0、MIT、BSD)に限り、改変して取り込んでよい。取り込んだ箇所には、ソースのコメントに出典(リポジトリ、コミット、ファイル)、ライセンス、元の著作権表示を書き、`THIRD_PARTY_NOTICES.md` に載せる。
- ライセンスの記載のないコード、非商用や研究限定のライセンスのコード、コピーレフト(GPL など)のコードは、読んでよいが写さない。言い換えて写すこともしない。論文の数式と振る舞いの記述から書く。ライセンスが分からないときは、写さない側に倒し、所有者に確かめる。
- 取り込むときも、形は DLMKit の部品の構造に合わせる(ネットワークは `PreTrainedModel`、数式は `dlmkit.functional` の純関数、サンプラーはモデルの外)。配布元のファイルをそのまま置かない。
- 取り込んだコードも、配布元のコードを実行した出力との照合で確かめる。読んだものと取り込んだもの(リビジョンとライセンス)は、リポジトリの外のメンテナーの記録に残す。

**テスト**

- 振る舞いを変えるときは、先に失敗するテストを書く。統計的なテストは乱数を固定し、許容誤差をサンプル数から導く。
- 警告を出さない。警告を消すフィルターを足すときは、理由を書く。今は `pyproject.toml` の `filterwarnings` に Lightning の4つ(古い `LeafSpec`、CPU で学習するときの GPU と SLURM の案内、評価のモードのモジュールの警告。理由はそこにある)があり、`scripts/check_wheel.sh` が Python 3.15 での `kernels` の `DeprecationWarning` を、決まった3つのメッセージに限って無視する(理由はスクリプトにある)。
- extra(または依存のグループ)を要るテストは `tests/extras/<名前>/` に置き、そのディレクトリの `conftest.py` が `pytest.importorskip` で、ライブラリが無ければ飛ばす。環境変数 `DLMKIT_TEST_EXTRAS`(カンマ区切りの名前)がそのディレクトリを挙げると、ルートの `conftest.py` が、そこでの飛ばし、期待した失敗、収集の飛ばし、1つもテストが動かないことを、実行の失敗にする(xdist でも)。CI はすべてのディレクトリを挙げる(`tests/test_extras_guard.py` が確かめる)。文書の ```` ```python extra=<名前> ```` のコード例は、そのディレクトリのテストが動かす。
- `tests/baseline/` は、固定したコミットで記録した基準(そこにある記録のファイル。作り方は `weighted.py` の docstring)と、今のクラスをビット単位で比べる。環境が記録と違えば比べは飛ばされる。要る記録の部分と場合は、手で書く目録 `tests/baseline/weighted.json` が決める(記録のファイルからは導かない)。比べが要る所(段の門とリリースの前)では `DLMKIT_BASELINE_STRICT=1` を付け、ルートの `conftest.py` が、目録が要る記録の検査(目録と記録のファイル、場合ごとの手順のハッシュ)と比べのどれかの飛ばし、選ばれないこと、失敗を、実行の失敗にする(`tests/test_baseline_guard.py` が確かめる)。CI は記録した環境ではないので、この変数を付けない。
- ゴールデンは、記録した torch の版と1スレッドではビット単位で、それ以外では許容誤差の中で比べる。`DLMKIT_GOLDEN_TOLERANT=1` は、いつも許容誤差の中で比べさせる。`DLMKIT_BASELINE_STRICT=1` と一緒に付けた実行は、始める前にエラーになる。
- 1種類の CPU(AVX-512 のある x86-64)でだけ成り立つ比べには、印 `recorded_cpu` を付ける。CI と `scripts/check_wheel.sh --tests` は、これを外す。`DLMKIT_BASELINE_STRICT=1` が要求するのは `tests/baseline` の記録との比べだけで、ゴールデンや `recorded_cpu` のテストの飛ばしは失敗にしない。
- テストは CPU で動く。`CUDA_VISIBLE_DEVICES` が無ければ、ルートの `conftest.py` が空にする(CPU のテストでも、最適化器のステップが見える最初の GPU に CUDA の文脈を作るため)。GPU を使うテストを意図して動かすときだけ、変数を明示する。
- DDP のテスト(印 `ddp`)は2つのプロセスを起動する。プロセスを起動できない環境では `-m "not ddp"` で外す。
- Lightning のような、import の時に任意のライブラリを読むモジュールは、`dlmkit._optional.MODULES_WITH_EXTRAS` に挙げ、パッケージの `__getattr__` で使う時に import する。
- テストは pytest-xdist で並列に動く。ルートの `conftest.py` が、ワーカーのスレッドを合わせて 24 に抑え、テストの一時ディレクトリの書き込みの権限を後で戻す。書き込みの権限を外すテストは自分でも戻し、大きなファイルを書くテストは自分で消す。

**型検査**

- 型検査は ty で行う。設定はルートの `pyproject.toml` の `[tool.ty.*]` にあり、警告も失敗として扱う。
- 診断はコードを直して消す。直せないものだけを、1か所ずつ `# ty: ignore[<規則>]` で抑制し、理由をコメントに書く。`Any` で型を弱めて黙らせない。
- ty の版は `dev` グループで固定する(`ty==X.Y.Z`)。上げるときは `uv lock` と `uv sync` の後に `uv run ty check` を通し、版の更新とそれに伴う修正を別のコミットにする。

## CI

- `.github/workflows/ci.yml` と `release.yml` は、GitHub ホストのランナー(`ubuntu-latest`)で動く。外部の PR のコードが自分たちのマシンで動かないよう、セルフホストのランナーは使わず、登録もしない(登録があると、PR がワークフローを書き換えて使える)。`tests/test_workflows.py` が、ランナー、アクションの固定、PR に秘密情報と書き込みの権限を渡さないこと、PR がキャッシュを保存しないことを確かめる。`ci.yml` のジョブは次のとおり。
  - `lint`、`test`、`extras`、`wheel`、`lowest`(下記)。
  - `docs`: すべての実行で `uv run --locked --only-group docs zensical build --clean --strict` を動かし、mkdocstrings と griffe の警告も失敗にする。ビルドの後に `scripts/check_site_html.py` が作ったページを読み、文字として表示されたコードフェンスやリストの記号と、コードブロックと見出しの数が元の文書と違うページを失敗にする。`main` への push ではサイトを Pages の成果物として上げる。
  - `passed`: `lint`、`test`、`extras`、`wheel`、`lowest`、`docs` がすべて成功したときだけ通る。`main` を守るルールには、これだけを指定すればよい。ジョブを足したら、`needs` にも足す。
  - `deploy`: `main` への push でだけ、`passed` が通ったときに、`docs` の成果物を GitHub Pages に公開する。権限は `contents: read`、`pages: write`、`id-token: write` だけ。デプロイは1つずつ動き、待っているものは置き換えられずに並ぶ(待てるのは100件まで)。実行のコミットが `main` の先頭でなければ、何も公開せずに成功する。

  PR の実行は、同じ PR の新しい push で取り消される。`main` の実行は、互いに取り消しも置き換えもしない。先頭のコミットの実行が失敗したときは、それをやり直すまでサイトは古いままになる(手順は `docs/development.md` の「The documentation site」)。
- `lint`、`test`、`extras` は、`scripts/install_cpu.sh` で環境を作る。
  - `lint` は、ruff、ruff format、ty を動かす。
  - `test` は、`tests/extras` のほかのテストを、`-m "not recorded_cpu"` を付けて3つに分けて動かす。分け方は `ci.yml` の `matrix` のディレクトリの一覧で、テストのディレクトリを足したら、そのどれか1つに足す(`tests/test_workflows.py` が、どのテストのファイルもちょうど1つに入ることと、コマンドがその一覧を使うことを確かめる)。
  - `extras` は、`DLMKIT_TEST_EXTRAS=accelerate,datasets,lightning,lm-eval,mauve,peft` と `-m "not recorded_environment"` を付けた `tests/extras` と、依存のグループ `torchao` を足した `tests/extras/torchao` を動かす。
- CI のテストは、1スレッドのワーカー4つ(`TEST_WORKERS`。torchao のテストだけは1つのプロセス)で動き、Hub から何も取らない(`HF_HUB_OFFLINE=1`)。ランナーの CPU は決まっていないので、`DLMKIT_GOLDEN_TOLERANT=1` でゴールデンを許容誤差の中で比べ、`MKL_CBWR=COMPATIBLE` で MKL の経路を1つにする(経路によっては、結果の最後のビットが、重みを置いたメモリの位置で変わるため)。`recorded_cpu` のテストと、`tests/baseline` の記録との比べは、CI では動かない。リリースの前に手元で動かす(下の「リリース」)。
- uv のキャッシュは `uv.lock` ごとに持ち、保存するのは `main` の実行だけである。
- `wheel` は、`scripts/check_wheel.sh` を Python 3.11、Python 3.15、依存の下限(`--lowest`、Python 3.11)の3通りで実行し、続けて `scripts/check_dist.sh` を実行する。全部のテストを動かすのは Python 3.11 だけで、Python 3.15 と `--lowest` では wheel の import だけを確かめる。`lowest` は、`--lowest --tests` で、wheel を5つの extra と一緒に宣言した下限で入れ、固定した版と入った版の一致を確かめ、モデルと手法のテスト(`tests/baseline`、`tests/methods`、スクリプトの一覧 TESTS が挙げる `tests/models`、`tests/samplers`、`tests/evaluation`、`tests/extras` のファイル、文書の例)、AutoModel への登録、`convert_checkpoint`、公開チェックポイントの表、ELF の設定のテスト(`tests/models/test_registration.py`、`test_convert_checkpoint.py`、`test_published_checkpoints.py`、`test_elf_configuration.py`)、補助のテスト(`tests/test_installed_package.py`、`tests/test_shortest_decimal.py`、`tests/test_copies.py`)、学習の collator のテスト(`tests/data/test_collator.py`、`tests/extras/datasets/test_collator_datasets.py`)を、入れた wheel に対して動かす。印 `recorded_environment` と `recorded_cpu` の比べは外す。飛ばし、選ばれたテストが0、一覧の項目で1つも動かないことは失敗にする。
- テストする Python の版を変えるときは、`ci.yml` と `pyproject.toml` の classifiers を合わせる(`tests/test_packaging.py` が検査する)。
- uv の版は `ci.yml` と `release.yml` の `UV_VERSION` で固定し(`tests/test_packaging.py` が、同じ版であることを確かめる)、setup-uv は `require-checksums: true` で動かす。uv を上げるときは、そのチェックサムが固定している setup-uv の `src/download/checksum/known-checksums.json` にあることを確かめ、無ければ setup-uv も上げる。ワークフローのアクションは、完全なコミットの SHA で書き、版(`v10.4.0` のように版まで)をコメントに残す。SHA は `gh api repos/<所有者>/<名前>/git/ref/tags/<版>` で、上流のタグと照らして確かめる。

## リリース

手順の詳細は `docs/releases/README.md` にある。版は `0.1.0` から始まる。

1. 作業ブランチで、`pyproject.toml` と `src/dlmkit/__init__.py` の版を上げ、`uv lock` を実行する。インストールのコマンドには版を書いていないので、変えない。
2. `docs/releases/unreleased.md` を `v<版>.md` にしてノートを仕上げ、`docs/releases/README.md` の表に行を足し、`unreleased.md` を作り直す。
3. コミット前の確認に加えて、記録した環境で `DLMKIT_BASELINE_STRICT=1 uv run pytest -n 24` を通す。CI が動かさない比べを確かめるのはここだけで、自動では強制されない。
4. PR をマージコミットでマージし、`main` のそのコミットに `v<版>` の注釈付きタグを付けて push する。
5. `.github/workflows/release.yml` が、タグと版の一致とノートの存在を確かめ、ノートを本文にして GitHub のリリースを作る。
6. 同じ実行のジョブ `build` が `scripts/check_dist.sh` で sdist と wheel を作って確かめ、`publish` が、環境 `pypi` への所有者の承認の後に、それを PyPI に上げる(PyPI の API トークンを使う。トークンは環境 `pypi` の秘密情報 `PYPI_API_TOKEN` に所有者が置き、`publish` だけが読む)。この2つは、リポジトリの変数 `PYPI_PUBLISH` が `true` で、リポジトリが公開のときだけ動き、そうでなければ飛ばされる。準備の手順と、失敗したときのやり直し方は `docs/releases/README.md` の「Publishing on PyPI」にある。
