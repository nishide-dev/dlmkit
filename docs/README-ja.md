# DLMKit

[English](../README.md)(英語版を正とする)

DLMKit は、拡散言語モデルの研究のための PyTorch のライブラリである。離散(マスク、一様)の拡散と、連続(ガウス、埋め込み空間)の拡散を、同じ形で扱う。モデルは部品(前向きの過程、ネットワーク、パラメータ化、目的関数)を組み立てて作り、ほかを固定したまま、部品を1つだけ1行で差し替えられる。土台は Hugging Face のエコシステムで、重みを持つ部分はすべて transformers の `PreTrainedModel` である。そのため、保存と読み込み、Hub、PEFT、量子化、`device_map` が、ほかの transformers のモデルと同じように使え、公開されている拡散言語モデルも同じ入口から読み込める。

## 現在の状態

アルファ。今のリリースは 0.2.8 である([リリースノート](releases/v0.2.8.md)、英語)。0.2.8 は、組み立てたモデルの学習に渡した追加の入力(クラスのラベルなど)を目的関数に渡すようにし、条件付きの手法を学習するガイドを足し、自分の部品を持つモデルを transformers のカスタムコードの仕組みで共有する方法を文書にし、知らない能力を宣言する過程を組み立ての時に拒むようにした。0.2.7 は、位置を保存して戻せる学習のバッチの読み出し(`dlmkit.data.ShuffledBatches`。Lightning の学習を正確に再開するため)を足し、テンソルでない拡散の時刻を `TypeError` で拒むようにした([リリースノート](releases/v0.2.7.md))。0.2.6 は、スコアを出力するモデルの、連続時間の連鎖の尤度の上界(`ScoreEntropyLikelihoodBound`、`score_entropy_nelbo`)を足し、`UnconditionalGeneration` が、標本ごとの平均の生成パープレキシティが有限でないときに、例外を出す代わりにその値を報告するようにした([リリースノート](releases/v0.2.6.md))。0.2.5 は、学習中に決まった間隔で評価する仕組み(Lightning の `EvaluationCallback` と、transformers の `Trainer` の `EvaluationTrainerCallback`)、マスクと一様の拡散で、サンプラーの有限ステップの連鎖の尤度の上界(`DiscreteTimeLikelihoodBound`)、時刻の層をバッチの行に無作為に割り当てる選択肢(`permute_strata`)を足し、マスク拡散のパープレキシティの上界が、非常に大きい推定値で `OverflowError` を出す代わりに `inf` になるようにした([リリースノート](releases/v0.2.5.md))。0.2.4 は、評価のタスク `HeldOutBatchOneLoss`(取り置いた系列での、モデル自身の目的関数。系列を1つずつ渡す。尤度ではない)を足し、すべての評価の記録に、モデルの過程、パラメータ化、目的関数をそのまま書くようにした([リリースノート](releases/v0.2.4.md))。0.2.3 は、マスク拡散の尤度の上界が `alpha(1) > 0` のスケジュールを評価できるようにし(MDLM のプリセットを学習したまま評価する)、時刻に当たるテンソルの代わりに Python の数を渡すと `TypeError` で拒むようにした([リリースノート](releases/v0.2.3.md))。0.2.2 は文書のサイトを足し、定義し直した部品のクラス(ノートブックのセルの再実行や、モジュールの読み込み直し)が登録を置き換えるようにし、部品を書く人のための3つの補助を公開し、`convert_legacy_state_dict` を取り除いた([リリースノート](releases/v0.2.2.md))。0.2.1 は `model.generate` を足し、LLaDA と Dream の移植が構造を持つ注意のマスクと位置の ID を受け取れるようにした([リリースノート](releases/v0.2.1.md))。0.2.0 は、構造を持つ手法に要る状態の欄と能力の宣言、ブロック拡散(BD3-LMs)を足した([リリースノート](releases/v0.2.0.md))。0.1.4 は公開モデルの読み込み方を変え([リリースノート](releases/v0.1.4.md))、0.1.3 の名前を取り除いた(変更はすべてノートにある)。0.1.2 は 0.1.1 の公開の名前を変えた([リリースノート](releases/v0.1.2.md))。最初のリリースは 0.1.0 だった([リリースノート](releases/v0.1.0.md))。API は、この後の 0.x のリリースで変わりうる。含むもの:

- 純関数の数式(`dlmkit.functional`)と、重みを持たない部品。前向きの過程(`dlmkit.processes`)、ノイズのスケジュールと時刻の分布(`dlmkit.schedules`)、パラメータ化(`dlmkit.parameterizations`)、目的関数(`dlmkit.objectives`)で、どれも素の設定(`dlmkit.registry`)から作り直せる。
- transformers のモデルとしてのネットワーク(DDiT、Transformer、ELF)と表現、組み立てたモデル `dlmkit.models.DiffusionLanguageModel`(設定が1つで損失を `forward` の中に持つ、1つの `PreTrainedModel`)。プリセットが MDLM、SEDD、ELF を作り、`convert_checkpoint` が公開の mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B の重みを読む。ブロック拡散(BD3-LMs)を学習し、ブロックごとに生成できる(`bd3lm_config`、`BlockDiffusionObjective`、`BlockDiffusionSampler`。キーと値のキャッシュは持たない)。公開の4つの OWT のチェックポイント(`kuleshov-group/bd3lm-owt-block_size4`、`8`、`16`、`1024-pretrain`)は、`from_pretrained` か、固定したリビジョンで `load_published("bd3lm-owt-block-size4")` で読み、保存されたブロックの大きさと時刻の範囲を使う。ロジットを配布元のネットワークと CPU の float32 で比べると、はじめは事前に決めた基準を満たさなかった(差は最大 7e-4、基準は 1e-4)。原因は回転位置埋め込みの周波数の float32 の式だった。配布元の式(`DDiTConfig(rotary_frequencies="reciprocal")`)で読むと、記録した12の入力で配布元とビット単位で同じになったので、出力を照合済みとしている([docs/validation.md](validation.md))。
- モデルの外に置くサンプラー(`dlmkit.samplers`: マスクの祖先サンプリング、確信度による unmasking、補間の祖先サンプリング、SEDD の解析的なサンプラー、ガウスの祖先サンプリング、確率流の ODE、ELF のもの)。呼び方が共通で、生成器を明示して受け取り、吸収の拡散ではプロンプトを固定したまま生成し、Diffusers のスケジューラーの形の1ステップの形を持つ(汎用のループがそれを回すと同じ結果になる)。部品、ネットワーク、サンプラーは、記録した組(小さなモデルと、上の4つの公開の重み)で、[記録した参照の出力](validation.md#agreement-with-recorded-reference-outputs)とサンプルに CPU でビット単位で一致する。
- 公開の LLaDA と Dream のネットワークの移植(配布元のリポジトリを `DiffusionLanguageModel.from_pretrained` で読み、固定したリビジョンで名前から読むときは `load_published("llada-8b-instruct")`。配布元のコードは動かさない)と、それらを追加学習するためのプリセット(`llada_config`、`dream_config`、`diffucoder_config`)。2つの移植に、8つの公開モデルを読める: LLaDA-8B-Base、LLaDA-8B-Instruct、LLaDA 1.5(LLaDA のネットワーク)と、Dream-v0-Base-7B、Dream-v0-Instruct-7B、DiffuCoder-7B の Base、Instruct、cpGRPO(Dream のネットワーク)。そのうち 6 つ(LLaDA-8B の2つ、LLaDA 1.5、Dream-v0 の2つ、DiffuCoder-7B-cpGRPO)では、移植のロジットが、7 通りの固定した入力で配布元のネットワークとビット単位で一致し(1 つの型の GPU での bf16 と、そのうち 3 通りの CPU での float32)、既定のサンプラーが、記録した設定(GPU の bf16)で配布元の生成のルーチンとトークン単位で同じ結果を出す。版は [docs/validation.md](validation.md) にある。DiffuCoder-7B-Base と DiffuCoder-7B-Instruct はダウンロードしておらず、ファイルを確かめた cpGRPO のものと比べただけである(ネットワークのコードは同じで、設定はネットワークを変えない欄だけが違う)。ほかの選択肢の組み合わせは確かめておらず、ルーチンの既定は、最もよい生成の設定として勧めるものではない。DiffuCoder の重みのライセンスは、非商用の研究に限る([docs/licensing.md](licensing.md))。LLaDA の移植は、配布元とビット単位で一致させるために、既定で注意の計算のたびに torch のプロセス全体の注意の核を制限する。同じプロセスのほかの注意の計算と並行して動かさないか、`exact_attention_kernel=False` にする(["What a port is"](models/index.md#what-a-port-is))。
- 公開の Nemotron-Labs-Diffusion のネットワークの移植。**ネットワークだけ**である(`load_published("nemotron-labs-diffusion-8b-instruct")`、または配布元のリポジトリの `from_pretrained`。3B、8B、14B の Base と Instruct)。拡散のモードは transformers 本体の `Ministral3Model` を双方向の注意で使い、自己回帰のモードは同じ重みを transformers の `Ministral3ForCausalLM` で読む(`load_published_causal_lm`)。**8B Instruct** の重みでは、両方のモードのロジットが配布元のネットワークとビット単位で一致した(CPU の float32 で、短い入力。GPU の bf16 での比較はまだ動かしていない)。ほかの 5 つは未確認である。**配布元の生成のルーチン(因果の接頭のキャッシュを使うブロックの復号)はまだ使えない**。プリセット `nemotron_diffusion_config` は既定のサンプラーを持たない。DLMKit の吸収の拡散のサンプラーは、キャンバス全体を通してこのネットワークの上で動くが、配布元の手順ではなく、出力の質は確かめていない。
- transformers の `Trainer`(派生させない。extra `accelerate`)と、Lightning のモジュール `dlmkit.training.DiffusionLanguageModule`(extra `lightning`)での学習。Lightning のモジュールの各ステップは、実行の種、ステップ、プロセスから作った種で乱数を引く。どちらでも、学習中に最適化のステップの決まった間隔で評価の課題を動かし、評価ごとに記録を書ける(Lightning のモジュールでは `EvaluationCallback`、`Trainer` では `EvaluationTrainerCallback`)。LoRA は PEFT の API で、`device_map` による退避と量子化した読み込み(torchao、bitsandbytes)は transformers の仕組みで動く。
- 評価(`dlmkit.evaluation`): DLMKit 自身の課題(名前で登録する)、指標を条件(サンプラー、モデルを呼んだ回数、種、モデル、版)とともに記録する実行の関数、生成パープレキシティのための固定した GPT-2 Large の採点器、エントロピー、吸収の拡散の尤度の上界(ブロックの大きさを渡すとブロック拡散の上界)、吸収と一様の拡散で、サンプラーの有限ステップの連鎖の尤度の上界(`DiscreteTimeLikelihoodBound`)、スコアを出力するモデルの、連続時間の連鎖の尤度の上界(`ScoreEntropyLikelihoodBound`。0.2.6 から)、取り置いた系列を1つずつ渡したときのモデル自身の目的関数(`HeldOutBatchOneLoss`。どの目的関数にも使える。尤度ではない)、公開値と比べる規則、サンプラーの設定ごとの掃引(それぞれの生成の予算 NFE つき)、文献の名前のある慣習に結び付けた課題(位置を固定した穴埋めとしての 9 × 9 の数独、零ショットのプロンプトの補完としての 4 × 4 の数独と Countdown(d1 の慣習)、長さを固定したキャンバスでの HumanEval の1行の穴埋め)。
- `dlmkit.data`: MDLM、SEDD、ELF の系列の詰め方の純関数。データセットは Hub の ID とリビジョンで指し、配布しない。
- 任意の2つの橋渡し: `dlmkit.integrations.diffusers`(extra `diffusers`)は、DLMKit の1ステップの形を、変更なしの `LLaDA2Pipeline` が受け付ける Diffusers のスケジューラーとして包み(吸収の拡散で、時刻を読まないネットワーク。パイプラインが再現できないものは例外で拒む)、Diffusers のテキストのスケジューラー(吸収と一様)を DLMKit のモデルで回す。`dlmkit.integrations.lm_eval`(extra `lm-eval`)は、lm-evaluation-harness が DLMKit のモデルを評価できるようにする。対数尤度は吸収の拡散の上界の推定で、自己回帰のモデルの正確な対数尤度とは比べられない。

版ごとの内容は[リリースノート](releases/)に、設計は [concepts/](concepts/index.md) に、公開モデルの移植は [models/](models/index.md) にある。

## インストール

Python 3.11 以上が要る。パッケージの索引には無いので、Git のリポジトリから、`v0.2.8` のようなリリースのタグで入れる(`@` の後に、ほかのタグかコミットも書ける)。

```bash
pip install "dlmkit @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.8"
pip install "dlmkit[accelerate,peft] @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.8"
```

必須の依存は torch、transformers、safetensors、huggingface_hub である。任意の機能は extra で入れ、使う時にだけ import する。足りないときは、入れる extra を示すエラーになる。

- `accelerate`: transformers の `Trainer` と、`device_map` での読み込み。
- `lightning`: Lightning の学習のモジュール。
- `peft`: LoRA などのアダプター(PEFT の API をそのまま使う)。
- `datasets`: Hub のデータセットの読み込み(`dlmkit.data`、数独)。
- `diffusers`: Diffusers との橋渡し。
- `lm-eval`: lm-evaluation-harness への出口(`eval` は、DLMKit 0.1.0 から残した別名)。

量子化した読み込みは transformers の仕組みを使う。bitsandbytes や torchao は別に入れる。

```python
import dlmkit

print(dlmkit.__version__)
```

## 使い方の例

次のふつうのコードブロック(extra の無い `python` のブロック)は、1つのスクリプトである。後のブロックは前のブロックで定めた名前(`torch`、`model`、`batch`、import したものなど)を使うので、順に動かす。extra を要るブロック(Lightning、PEFT、transformers の `Trainer`、Diffusers を import するもの)と公開の重みを要るブロックは、それぞれ単独で完結した別のスクリプトである。ふつうのブロックの名前を使い直すので、ふつうのブロックの間で動かさず、それぞれを別の名前空間で動かす。文書のテストもそう動かす。

```python downloads
import torch

from dlmkit.models import DiffusionLanguageModel

# A publisher's repository of a ported family, recognised from its config.json
# and read by DLMKit's port of the network (no remote code is run).
model = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", dtype=torch.bfloat16
)
# The format, the commit read, the known checkpoint those files belong to (if
# any), whether it is output-validated (compared with the publisher's and
# meeting the comparison's criterion), and how the method (the preset) was
# chosen.
print(model.checkpoint_origin)
```

```python
import torch
from dlmkit import processes, registry, schedules

process = processes.MaskedDiffusion(
    schedules.LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id=3
)

# Every component is written to a configuration by its registered name and
# arguments, and rebuilt from it. Names are unique within a kind of component
# (the objective "elf" and the sampler "elf" are two components), so the
# configuration is read with its kind.
config = process.to_config()
assert config["type"] == "masked" and config["schedule"]["type"] == "log_linear"
rebuilt = registry.from_config(config, kind=processes.GenerativeProcess)
assert rebuilt.to_config() == config
assert processes.GenerativeProcess.from_config(config).to_config() == config

# Random functions take an explicit generator; t = 0 is data, t = 1 is noise.
x0 = torch.tensor([[0, 1, 2, 1]])
noisy = process.corrupt(
    x0, torch.tensor([0.5]), generator=torch.Generator().manual_seed(0)
)
print(noisy.state.x)
```

```python
import tempfile

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.schedules import UniformTimeSampler

# MDLM at a small size: a DDiT network, masked diffusion, SUBS and the MDLM
# objective, as one transformers model with one config.json.
config = mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
model = DiffusionLanguageModel(config)

# Train: the loss is computed inside forward.
batch = torch.randint(0, 63, (4, 16))
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()

# Swap exactly one component; the saved configuration follows.
model.swap(objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False)))
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    reloaded = DiffusionLanguageModel.from_pretrained(directory)
assert reloaded.config.objective == model.config.objective
```

```python
from dlmkit.samplers import ConfidenceUnmaskingSampler, StepSampler, default_sampler

# Sample outside the model, every random number from the generator given; the
# prompt's tokens stay fixed and the model sees them as clean context.
sampler = ConfidenceUnmaskingSampler(num_steps=8)
prompt = batch[:2, :4]
out = sampler.sample(
    model, prompt_ids=prompt, seq_len=16, generator=torch.Generator().manual_seed(0)
)
assert torch.equal(out.tokens[:, :4], prompt) and out.nfe == 8

# The same sampler as one step in the shape of a Diffusers scheduler, driven
# by the generic loop: the same tokens, bit for bit.
loop = StepSampler(sampler.scheduler(model))
again = loop.sample(
    model, prompt_ids=prompt, seq_len=16, generator=torch.Generator().manual_seed(0)
)
assert torch.equal(again.tokens, out.tokens)

# The preset names its default sampler in the configuration.
print(default_sampler(model).to_config()["type"])  # masked_ancestral

# model.generate hands the call to that sampler, or to the one given, and
# returns its output unchanged; the sampling stays outside the model.
same = model.generate(
    sampler=sampler,
    prompt_ids=prompt,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(same.tokens, out.tokens)
```

```python
from dlmkit.models import bd3lm_config

# Block diffusion (BD3-LMs) at a small size: train on blocks of 4 tokens,
# then sample block by block with the preset's default sampler, each call on
# the clean prefix and the current block (no key-value cache).
block_model = DiffusionLanguageModel(
    bd3lm_config(block_size=4, vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
block_model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss.backward()
out = block_model.generate(
    prompt_ids=prompt,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(out.tokens[:, :4], prompt) and out.nfe == 12
```

```python extra=accelerate
import tempfile

from transformers import Trainer, TrainingArguments

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.training import (
    DiffusionLanguageModelCollator,
    EMATrainerCallback,
    StepSeedCallback,
)

# Fine-tune on prompt-completion pairs with transformers' Trainer, unchanged:
# the prompt is context (kept clean, not scored), the completion is noised.
model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
examples = [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]}] * 8
ema = EMATrainerCallback(decay=0.999)
with tempfile.TemporaryDirectory() as directory:
    arguments = TrainingArguments(
        directory,
        max_steps=2,
        per_device_train_batch_size=4,
        use_cpu=True,
        report_to=[],
        disable_tqdm=True,
        # Keep prompt_ids and completion_ids for the collator.
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=examples,
        # Always gives labels (-100 at padding and over the prompt), which
        # Trainer needs to report eval_loss; a custom collator should too.
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
        # Seeds each step from (seed, step, process); keeps a moving average.
        callbacks=[StepSeedCallback(), ema],
    )
    trainer.train()
    # Save the moving average of the weights.
    with ema.ema_weights(model):
        trainer.save_model(directory)
    reloaded = DiffusionLanguageModel.from_pretrained(directory)
```

```python extra=lightning
import tempfile

import lightning as L

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.training import (
    DiffusionLanguageModelCollator,
    DiffusionLanguageModule,
    EMACallback,
)

# Lightning: each step draws from seeds derived from (seed, step, rank), so two
# runs give the same weights and the processes of a DDP run draw differently.
model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
collate = DiffusionLanguageModelCollator(pad_token_id=0)
batch = collate([{"input_ids": [5, 6, 7, 8, 9]}, {"input_ids": [1, 2, 3]}] * 2)
module = DiffusionLanguageModule(model, seed=0, learning_rate=3e-4, warmup_steps=10)
ema = EMACallback(decay=0.999)
with tempfile.TemporaryDirectory() as directory:
    trainer = L.Trainer(
        max_steps=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[ema],
        default_root_dir=directory,
    )
    # Any iterable of batches, such as a DataLoader with collate_fn=collate.
    # Here one fixed batch twice, to show the API; real training batches
    # should come shuffled (the preset's time strata follow the row order).
    trainer.fit(module, iter([batch] * 2), iter([batch]))
    # Save the moving average as a transformers model.
    with ema.ema_weights(module):
        model.save_pretrained(directory)
```

```python extra=peft
import tempfile

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from dlmkit.models import DiffusionLanguageModel, mdlm_config

# LoRA through the PEFT API, with the network's layer names as targets.
base = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
batch = torch.randint(0, 63, (4, 16))
with tempfile.TemporaryDirectory() as directory:
    base.save_pretrained(f"{directory}/base")
    lora = get_peft_model(
        base, LoraConfig(r=8, target_modules=["attn_qkv", "attn_out"])
    )
    lora(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss.backward()
    lora.save_pretrained(f"{directory}/adapter")  # the adapter alone
    reloaded = PeftModel.from_pretrained(
        DiffusionLanguageModel.from_pretrained(f"{directory}/base"),
        f"{directory}/adapter",
    )
    merged = reloaded.merge_and_unload()  # a DiffusionLanguageModel again
```

```python
from dlmkit.models import llada_config

# A port of a published network (LLaDA) with LLaDA's training loss, at a tiny
# size with random weights; nothing is downloaded.
tiny = llada_config(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    max_position_embeddings=64,
    mask_token_id=63,
    pad_token_id=0,
    eos_token_id=0,
)
model = DiffusionLanguageModel(tiny)
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()
```

```python
from dlmkit.evaluation import (
    MaskedLikelihoodBound,
    SudokuInfilling,
    evaluate,
    generate_sudoku,
)
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

# A generation task: Sudoku as fixed-position infilling (the givens are fixed,
# the empty cells generated). The record holds the metrics with what produced
# them: the data's hash, the sampler's configuration, the number of model
# calls, the generator's seed and state, the model and the versions.
puzzles, solutions = generate_sudoku(
    4, blanks=30, generator=torch.Generator().manual_seed(0)
)
digits = DiffusionLanguageModel(
    mdlm_config(vocab_size=11, hidden_size=32, num_layers=2, num_heads=2)
)
result = evaluate(
    digits,
    SudokuInfilling(puzzles, solutions),
    sampler=MaskedAncestralSampler(LinearTimeGrid(8), final_step="argmax"),
    generator=torch.Generator().manual_seed(0),
)
print(result.metrics["solved"], result.conditions["nfe"])
record = result.to_json()

# A model-scoring task, without a sampler: an estimate of an upper bound on
# the negative log-likelihood of held-out sequences under masked diffusion (of
# the model that starts from all masks; the preset's schedule, with
# alpha(1) = 1e-3, is evaluated as trained), in nats per token, with the
# spread of independent replicates.
bound_model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
bound = evaluate(
    bound_model,
    MaskedLikelihoodBound(batch.tolist(), num_time_samples=8, num_replicates=4),
    generator=torch.Generator().manual_seed(0),
)
print(bound.metrics["nelbo"], bound.metrics["nelbo_standard_error"])
```

`DiffusionLanguageModel.from_pretrained` は、DLMKit が保存したモデルと、移植を持つ系統(LLaDA、Dream と DiffuCoder、Nemotron-Labs-Diffusion、BD3-LMs)の配布元のチェックポイントを、`config.json` で見分けて読み、transformers の読み込みの選択肢(`dtype`、`device_map`、`quantization_config`、`revision` など)を受け取る。`revision` を指定しないときは、transformers と同じく最新のファイルを読む。配布元のファイルが表すのはネットワークだけなので、その周りの手法は `preset=` で決まり、なければ既知のリポジトリ、それもなければ系統の既定のプリセットで決まる。`model.checkpoint_origin` は、系統、読んだコミット、ファイルが属する既知のチェックポイント、その出力を配布元と照合したかどうか(`verified`)、手法の決め方を記録する。`load_published(name)` は、既知のチェックポイント(`"llada-8b-base"`、`"llada-8b-instruct"`、`"llada-1.5"`、`"dream-v0-base-7b"`、`"dream-v0-instruct-7b"`、`"diffucoder-7b-base"`、`"diffucoder-7b-instruct"`、`"diffucoder-7b-cpgrpo"`、`"nemotron-labs-diffusion-{3b,8b,14b}-{base,instruct}"`、`"bd3lm-owt-block-size{4,8,16,1024-pretrain}"`)を、固定したリビジョンで読む。そのリビジョンでの出力を配布元と照合したのは、LLaDA-8B-Base と -Instruct、LLaDA 1.5、Dream-v0-Base と -Instruct-7B、DiffuCoder-7B-cpGRPO、Nemotron-Labs-Diffusion 8B Instruct、BD3-LM の4つのチェックポイントである([docs/validation.md](validation.md))。ほかは既知で固定しているが、出力は照合していない。`convert_checkpoint(name, path)` は、transformers の形でない、MDLM、SEDD、ELF の公開のチェックポイント(`"mdlm-owt"`、`"sedd-small"`、`"sedd-noeos-owt"`、`"elf-b"`)を、ローカルのファイルかディレクトリから、CPU の float32 のモデルに読む。次のブロックは公開の重みをダウンロードし(LLaDA-8B は bf16 で約 16 GB、DiffuCoder-7B-cpGRPO は約 15 GB)、生成するものは GPU を要る。

```python downloads
import torch
from transformers import PreTrainedTokenizerFast

from dlmkit.models import DiffusionLanguageModel

# LLaDA-8B-Instruct, read by DLMKit's port of the network (no remote code).
model = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", dtype=torch.bfloat16
).to("cuda")
# The publisher's tokenizer, read without the publisher's code, at the commit
# the weights came from.
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct",
    revision=model.checkpoint_origin.commit,
    padding_side="left",
)

# The published chat template, applied by the transformers tokenizer.
questions = ["What is the capital of France?", "Write a haiku about the sea."]
texts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=False,
    )
    for question in questions
]
prompt = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")

# The default sampler reproduces LLaDA's own routine (128 steps, 128 tokens);
# the padding of the shorter prompt is neither attended to nor generated.
out = model.generate(
    prompt_ids=prompt["input_ids"],
    attention_mask=prompt["attention_mask"],
    seq_len=prompt["input_ids"].shape[1] + 128,
    generator=torch.Generator("cuda").manual_seed(0),
)
answers = tokenizer.batch_decode(
    out.tokens[:, prompt["input_ids"].shape[1] :], skip_special_tokens=True
)
print(answers)
```

```python downloads
import torch

from dlmkit.models import DiffusionLanguageModel, convert_checkpoint, load_published

# A known checkpoint by name: its repository at its pinned revision, with its
# preset. LLaDA-8B-Base's outputs at that revision were compared with the
# publisher's, so the files read are verified.
base = load_published("llada-8b-base", dtype=torch.bfloat16)
assert base.checkpoint_origin.verified

# A local copy of a publisher's files, or a fine-tune saved in a publisher's
# format: the files describe only the network, so name the method's preset
# (without it, the format's default preset is used and recorded as a guess).
coder = DiffusionLanguageModel.from_pretrained(
    "path/to/diffucoder", preset="diffucoder"
)
print(coder.checkpoint_origin.method)  # "preset"

# The published research checkpoints of MDLM, SEDD and ELF, which are not in
# transformers' layout: converted on the CPU in float32.
mdlm = convert_checkpoint("mdlm-owt", "path/to/mdlm-owt/model.safetensors")

# One's own model saved with save_pretrained reads back as it is.
mdlm.save_pretrained("mdlm-owt-dlmkit")
again = DiffusionLanguageModel.from_pretrained("mdlm-owt-dlmkit")
```

```python downloads
import torch
from peft import LoraConfig, get_peft_model
from transformers import BitsAndBytesConfig

from dlmkit.models import DiffusionLanguageModel

# LoRA through PEFT on a port over 4-bit weights (bitsandbytes, on a GPU), as
# checked by hand on both Instruct ports. Offline, pass use_kernels=False:
# transformers otherwise fetches kernels from the Hub.
model = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct",
    dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    device_map={"": 0},
)
lora = get_peft_model(
    model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
)
batch = torch.randint(0, 126336, (2, 64), device="cuda")  # below the mask id
lora(input_ids=batch).loss.backward()
```

```python downloads
import torch
from transformers import Qwen2Tokenizer

from dlmkit.models import DiffusionLanguageModel
from dlmkit.samplers import DreamSampler

# DiffuCoder runs on Dream's port; its known repository gives it DiffuCoder's
# preset. Its routine ends the time grid at 1e-12; these are the model card's
# settings (one token per step).
model = DiffusionLanguageModel.from_pretrained(
    "apple/DiffuCoder-7B-cpGRPO", dtype=torch.bfloat16
).to("cuda")
tokenizer = Qwen2Tokenizer.from_pretrained(
    "apple/DiffuCoder-7B-cpGRPO", revision=model.checkpoint_origin.commit
)
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Write a function that reverses a list."}],
    add_generation_prompt=True,
    tokenize=False,
)
prompt = tokenizer(text, add_special_tokens=False, return_tensors="pt")
sampler = DreamSampler(
    256,
    eps=1e-12,
    algorithm="entropy",
    algorithm_temperature=0.0,
    temperature=0.4,
    top_p=0.95,
    top_k=None,
)
out = sampler.sample(
    model,
    prompt_ids=prompt["input_ids"].to("cuda"),
    seq_len=prompt["input_ids"].shape[1] + 256,
    generator=torch.Generator("cuda").manual_seed(0),
)
answer = tokenizer.decode(out.tokens[0, prompt["input_ids"].shape[1] :])
print(answer.split("<|dlm_pad|>")[0])
```

```python extra=diffusers
import torch
from diffusers.pipelines.llada2.pipeline_llada2 import LLaDA2Pipeline

from dlmkit.integrations.diffusers import DLMKitScheduler, PipelineModel
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

# MDLM's network ignores the time, which Diffusers' text pipelines never pass.
model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
).eval()
sampler = MaskedAncestralSampler(LinearTimeGrid(8))

# DLMKit's step form as the scheduler of an unmodified LLaDA2Pipeline, and the
# model in the call the pipeline makes of its network.
pipe = LLaDA2Pipeline(
    model=PipelineModel(model), scheduler=DLMKitScheduler(sampler.scheduler(model))
)
pipe.set_progress_bar_config(disable=True)
prompt = torch.tensor([[1, 2, 3, 4]])
out = pipe(
    input_ids=prompt,
    gen_length=12,
    block_length=16,  # one block over the prompt and the generated positions
    num_inference_steps=8,
    mask_token_id=63,
    output_type="seq",
    generator=torch.Generator().manual_seed(0),
)

# With one block, the pipeline gives the tokens of DLMKit's own sampler.
own = sampler.sample(
    model, prompt_ids=prompt, seq_len=16, generator=torch.Generator().manual_seed(0)
)
assert torch.equal(out.sequences, own.tokens[:, 4:])
```

```python downloads
import lm_eval
import torch
from transformers import PreTrainedTokenizerFast

from dlmkit.integrations.lm_eval import HarnessLM
from dlmkit.models import load_published
from dlmkit.samplers import LLaDASampler

# LLaDA-8B-Base at its pinned revision, whose outputs were validated.
model = load_published("llada-8b-base", dtype=torch.bfloat16).to("cuda")
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    "GSAI-ML/LLaDA-8B-Base", revision=model.checkpoint_origin.commit
)

# An exit to lm-evaluation-harness's benchmarks: generation with an explicit
# sampler and seed; log-likelihoods are Monte Carlo estimates of a lower bound
# (the masked-diffusion ELBO), not exact. The settings are recorded in
# results["config"]["dlmkit"].
lm = HarnessLM(
    model,
    tokenizer,
    sampler=LLaDASampler(num_steps=64),
    seed=0,
    max_gen_toks=64,
    likelihood_time_samples=128,
)
results = lm_eval.simple_evaluate(model=lm, tasks=["arc_easy"])
print(results["results"]["arc_easy"], results["config"]["dlmkit"]["likelihood"])
```

## 対応する版と検証

- **Python**: 3.11 以上。CI は Python 3.11 でテストを動かし、Python 3.11 と 3.15 で wheel を入れて import する。
- **必須の依存**: torch 2.7 以上、transformers 5.18.0 以上、safetensors 0.8.0 以上、huggingface_hub 1.31.0 以上。テストは `uv.lock` の版(torch 2.15.0、transformers 5.26.0)で動く。下限(torch 2.7.0、transformers 5.18.0)では、CI は wheel の import だけを確かめる。モデル、サンプラー、学習、PEFT、退避、橋渡しのテストは、下限の環境で手で動かした。
- **extra**: accelerate 1.3.0、lightning 2.5、peft 0.22.0、datasets 5.1.0、diffusers 0.43.0、lm-eval 0.4.13 以上。Diffusers と lm-eval は、この版でだけ確かめた。
- **CI**(CPU だけ、ダウンロードなし): すべての extra を入れた全体のテスト(小さなモデルでの記録した参照の出力との比較と、文書のコード例を含む)と、上の wheel の確認。
- **手元で任意に動かす検証**(公開の重みを使う。CI では動かない): mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B の重みでの記録した参照の出力との比較、移植と配布元のネットワークと生成のルーチンとの比較(LLaDA-8B の Base と Instruct、LLaDA 1.5、Dream-v0 の Base と Instruct、DiffuCoder-7B-cpGRPO、GPU)、Nemotron-Labs-Diffusion の移植の2つの注意のモード(8B Instruct。比べたのは CPU の float32 だけで、GPU の bf16 での比較は行っていない)、固定した GPT-2 Large の採点器、GPU での bitsandbytes の読み込みと、2つの Instruct の移植での 4bit の上の LoRA の1ステップの手での確認、LLaDA-8B-Instruct の QLoRA の学習とアダプターの読み戻し。

[docs/validation.md](validation.md) が、それぞれの比較(何を何と比べたか、装置、精度、一致の程度)と、学習と微調整の実行の結果、確かめていないことをまとめる(英語)。

## 制限

- サンプリングは、その間モデルを評価モードにし、終わると各モジュールのモードを戻す。学習中のモデル、または別の呼び出しがサンプリングしているモデルのオブジェクトを、別のスレッドからサンプリングしない。
- 公開モデルの移植での 4bit の重みの上の LoRA: LLaDA-8B-Instruct は、実際の大きさで微調整し(QLoRA、4 × 4 の数独で 2,984 ステップ)、保存したアダプターを新しく読んだ量子化の土台に読み戻すと、ロジットと生成がビット単位で一致した([validation.md](validation.md#qlora-fine-tuning-of-llada-8b-instruct))。この課題の解の盤は学習に繰り返し現れるので、点が示すのは道筋が動くことで、推論の力ではない。Dream-v0-Instruct-7B は、順伝播、逆伝播、最適化の1ステップを確かめただけである。ほかの移植では、アダプターの保存と読み戻しは DLMKit 自身のネットワークでだけテストしている。
- 配布元のルーチンの、特定のトークンのロジットを変える選択肢(LLaDA の `logits_eos_inf`、`confidence_eos_eot_inf`、思考の終わりの後押し)と、LLaDA の `var_generate` は再現していない。Nemotron-Labs-Diffusion の生成のルーチン(因果の接頭のキャッシュを使うブロックの復号、自己投機とその LoRA)と、AR とブロック拡散を合わせた学習の損失は実装していない。Dream の文脈に応じた雑音の再割り当て(CART)は実装していない。論文がそれを定めていない(幾何分布とその母数、損失の正規化)ためである。プリセットの目的関数は、バッチの採点するトークンの数で割る。LLaDA の SFT の正規化(系列ごとに応答の長さで割る)は `MDLMObjective(normalization="sequence")` で選べる。

## 文書

`docs/` の文書は、この README の日本語版を除いて英語で書いてある。

- [concepts/](concepts/index.md): 設計(部品、モデル、サンプラー、ブロック拡散、データ、評価、学習と橋渡し、依存の規則)
- [models/](models/index.md): 公開モデルの移植(読み込み、LLaDA と Dream、Nemotron-Labs-Diffusion、BD3-LMs、移植の足し方)
- [validation.md](validation.md): 何を何と比べたか(記録した参照の出力、配布元のネットワークとルーチン、公開値)、一致の程度、確かめていないこと(英語)
- [licensing.md](licensing.md): ライセンス、DLMKit が読める重みとデータのライセンス、参考実装の扱い(英語)
- [releases/](releases/README.md): リリースノートとリリースの手順

`docs/releases/`(リリースノートとリリースの手順。GitHub にだけ置く)を除く同じ文書は、docstring から作った API リファレンスとともにサイトになり、`main` への push のたびに https://nishide-dev.github.io/dlmkit/ に公開される(英語)。

## 開発

DLMKit は [uv](https://docs.astral.sh/uv/) で開発する。

```bash
git clone https://github.com/nishide-dev/dlmkit.git
cd dlmkit
uv sync --all-extras
uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run pytest -n 24
```

extra を要るテストは `tests/extras/<名前>` にあり、そのライブラリが無いと飛ばされる。`DLMKIT_TEST_EXTRAS=accelerate,datasets,diffusers,lightning,lm-eval,peft`(CI と同じ)を付けると、そのような飛ばしが実行を失敗させる。torchao のテストは `DLMKIT_TEST_EXTRAS=torchao uv run --group torchao pytest tests/extras/torchao` で動かす。DDP のテストは2つのプロセスを起動する。`-m "not ddp"` で外せる。

`bash scripts/check_wheel.sh` は、wheel を作り、extra なしで新しい環境に入れて import する(別の Python は `--python 3.15`、必須の依存の下限は `--lowest`)。

文書のサイト(https://nishide-dev.github.io/dlmkit/)は、`docs/` の文書と docstring から [Zensical](https://zensical.org/) で作る。設定は `zensical.toml`、依存は依存のグループ `docs` にある。`zensical serve` は http://localhost:8000 でサイトを表示し、変更のたびに作り直す。`zensical build` は静的なサイトを `site/` に書き、リンク切れ、無いアンカー、解決できない API の参照があれば失敗する(strict モード)。strict モードは、リンクを壊さずに誤って表示される Markdown を見逃すので、その後に `scripts/check_site_html.py` が、新しく `zensical build --clean` で作ったページを読み(古い `site/` には気づかない)、リストの記号かコードフェンスで始まる行が文字として表示されていれば、またコードブロックと見出しの数が元の文書と違うページがあれば失敗する。意図して記号で始めた文の行も報告する。報告はそれぞれ直し方(コードスパンに入れるか、言い換える)を示す。元の文書を数える処理は、ATX の見出しと、バッククォートかチルダのフェンス(リストの項目の中のものも)を読むが、引用の中のフェンス、setext の見出し、HTML で書いた見出し、字下げのコードブロックは読まない。文書はこれらを使わず、初めの3つはテストが拒む(引用の中の setext の見出しは、どこでも検出しない)。API リファレンスのページは、見出しとコードブロックが docstring から生じるので、文字だけを確かめる。CI はすべての PR でサイトを作って確かめ、`main` から公開する。

```bash
uv run --only-group docs zensical serve
uv run --only-group docs zensical build --clean
uv run --only-group docs python scripts/check_site_html.py
```

CI のジョブ `deploy` は、ジョブが始まった時に `main` の先頭であるコミットの実行からだけサイトを公開する。古いコミットの実行は何も公開しない。先頭の実行が失敗したか取り消された(または `main` の先頭を読めなかった)ときは、その実行をやり直すまで、サイトは古いコミットのままになる。やり直しは GitHub か `gh` で行う。失敗した実行は失敗したジョブをやり直し(`gh run rerun <実行の id> --failed`)、取り消された実行は実行の全体をやり直す(`gh run rerun <実行の id>`)。

## ライセンス

Apache-2.0。[LICENSE](../LICENSE) を参照。
