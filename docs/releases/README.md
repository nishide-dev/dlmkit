# リリースノート

版ごとの変更点を、1つの版につき1ファイルで記録する。ファイルの本文が、そのまま GitHub のリリースの本文になる。リリースノートは英語で書く。

## 一覧

| 版 | ノート |
|---|---|
| (未リリース) | [unreleased.md](unreleased.md) |
| 0.1.1 | [v0.1.1.md](v0.1.1.md) |
| 0.1.0 | [v0.1.0.md](v0.1.0.md) |

`unreleased.md` は、最後のリリースの後に `main` に入った変更を、次のリリースまで書きためるファイルである。リリースの直後は、次の1段落だけから始める(`<版>` は出したばかりの版)。節は、変更を書き足すときに足す。

```markdown
Changes on `main` since DLMKit <版> that no release contains yet. At the next release this file becomes the note of that version.
```

## 形式

ファイル名は `v<版>.md`(`v0.1.0.md` など)とし、タグの名前と同じにする。

先頭に見出しを置かない。GitHub のリリースの題名は `DLMKit v<版>` で、ワークフローが付ける。本文は、その版が何であるかを述べる1段落から始め、次の節をこの順に置く。書くことのない節は省く。`v<版>.md` には節が少なくとも1つ要る。`unreleased.md` だけは、節の無い1段落でもよい。

| 節 | 書くこと |
|---|---|
| `## Highlights` | 利用者にとって重要な点を数個 |
| `## Added` | 追加したもの |
| `## Changed` | 振る舞いの変わったもの |
| `## Fixed` | 直した不具合。何が起きていたかを書く |
| `## Supported versions` | 対応する Python と依存の版、CI で確かめる版 |
| `## Validation` | 何をどう確かめたか(比べたもの、環境、CI か手元か、日付)と、確かめていないこと。`docs/validation.md` の記録から取り、強めも弱めもしない |
| `## Known limitations` | その版で分かっている制約と不具合 |
| `## Compatibility` | 以前の版から移るときに影響するもの(保存したモデル、公開する名前、設定) |

- リンクは、タグに固定した絶対 URL(`https://github.com/nishide-dev/dlmkit/blob/v<版>/...`)で書く。GitHub のリリースの本文では、相対リンクが解決されないためである。

節の名前と順序、`v<版>.md` があること、上の `unreleased.md` の始めの形がこの規則を満たすことは、`tests/test_releases.py` が検査する。

## リリースの手順

1. 作業ブランチで、`pyproject.toml` と `src/dlmkit/__init__.py` の版を、出す版(`0.1.0` など、`.dev` の付かない形)に書き換え、`uv lock` を実行する。
2. `unreleased.md` を `v<版>.md` に名前を変え、先頭の段落をその版の説明に書き直す。上の一覧に行を足し、`unreleased.md` を上の始めの形で作り直す。
3. コミット前の確認(`CLAUDE.md` のコマンド)を通し、PR を出して、マージコミットで `main` にマージする。
4. `main` のマージコミットに注釈付きのタグを付けて push する。次の例の `0.1.0` は、出す版に置き換える。

   ```bash
   git switch main && git pull
   git tag -a v0.1.0 -m "v0.1.0"
   git push origin v0.1.0
   ```

5. タグの push で `.github/workflows/release.yml` が動き、タグとパッケージの版が一致すること、`docs/releases/<タグ>.md` があり空でないことを確かめてから、そのファイルを本文にして GitHub のリリースを作る。どれかが満たされなければ、リリースを作らずに失敗する。
6. リリースの後、次の開発版(`0.1.1.dev0` など)に版を上げる。

## リポジトリを公開する前の確認

最初の公開の前に、次を済ませる。

- [ ] **CI を、共有の機械のセルフホストのランナーから移す。** GitHub ホストのランナーか、隔離した使い捨てのランナーに移し、外部からの PR のコードが共有の機械で決して動かないようにする。今の `ci.yml` と `release.yml` は、共有の機械のセルフホストのランナー(ラベル `dlmkit-ci`)で動く。
- [x] **ワークフローのアクションを、コミットの SHA で固定する。** `actions/checkout` と `astral-sh/setup-uv` を、版のタグではなく完全なコミットの SHA で書き、版をコメントに残す。タグは付け替えられるためである。
- [ ] 追跡するファイル、Issue、PR に、内部の作業の記録とマシンに固有のものが無いことを確かめる。
