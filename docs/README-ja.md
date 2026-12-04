# DLMKit

[English](../README.md)(英語版を正とする)

DLMKit は、拡散言語モデルの研究のための PyTorch のライブラリとして作っている途中である。離散(マスク、一様)の拡散と、連続(ガウス、埋め込み空間)の拡散を、同じ形で扱うことを目指す。目指す設計では、モデルは部品(前向きの過程、ネットワーク、パラメータ化、目的関数)を組み立てて作り、ほかを固定したまま、部品を1つだけ1行で差し替えられる。土台は Hugging Face のエコシステムとし、重みを持つ部分はすべて transformers の `PreTrainedModel` にする。そうすることで、保存と読み込み、Hub、PEFT、量子化、`device_map` が、ほかの transformers のモデルと同じように使え、公開されている拡散言語モデルも同じ入口から読み込めるようにする。組み立てたモデル、ネットワーク、サンプラー、学習(transformers の `Trainer`、Lightning、PEFT)、LLaDA と Dream の移植は実装した([現在の状態](#現在の状態)を参照)。

## 現在の状態

プレアルファ。Hugging Face のエコシステムの上に作り直している。数式(`dlmkit.functional`)と、重みを持たない部品はそろった。前向きの過程(`dlmkit.processes`)、ノイズのスケジュールと時刻の分布(`dlmkit.schedules`)、パラメータ化(`dlmkit.parameterizations`)、目的関数(`dlmkit.objectives`)で、どれも素の設定(`dlmkit.registry`)から作り直せる。ネットワーク(DDiT、Transformer、ELF)と表現は transformers の `PreTrainedModel` で、`dlmkit.models` を import すると `AutoConfig` と `AutoModel` に登録される。組み立てたモデル `dlmkit.models.DiffusionLMModel` は、設定が1つで損失を `forward` の中に持つ、1つの `PreTrainedModel` である。プリセットが MDLM、SEDD、ELF を作り、`load_published` が公開の mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B の重みを読む。サンプラー(`dlmkit.samplers`: マスクの祖先サンプリング、確信度による unmasking、補間の祖先サンプリング、SEDD の解析的なサンプラー、ガウスの祖先サンプリング、確率流の ODE、ELF のもの)はモデルの外にあり、呼び方が共通で、生成器を明示して受け取り、吸収の拡散ではプロンプトを固定したまま生成する。どれも Diffusers のスケジューラーの形の1ステップの形を持ち、汎用のループがそれを回すと同じ結果になる。これらはすべて、以前の実装の出力とサンプルに CPU でビット単位で一致する。公開の LLaDA-8B と Dream-7B は、DLMKit が書いたネットワークの移植で読み込む(`load_published("llada-8b-instruct")`。remote code は使わない)。そのロジットは、固定した入力で配布元のネットワークとビット単位で一致する(GPU の bf16 と CPU の float32)。それらを追加学習するためのプリセットもある(`llada_config`、`dream_config`)。その既定のサンプラーは、配布元の生成のルーチンの既定(Dream は、配布元が固定した transformers での実際の設定)で、ルーチンとトークン単位で同じ結果を出す。この既定は、最もよい生成の設定として勧めるものではない。長さの違う問いのバッチは、トークナイザーの詰め物のマスク(`attention_mask`)とともにサンプリングする。学習は、transformers の `Trainer`(派生させない)と、Lightning のモジュール `dlmkit.training.DiffusionLMModule`(extra `lightning`)で行える。Lightning のモジュールの各ステップは、実行の種、ステップ、プロセスから作った種で乱数を引く。LoRA は PEFT の API で、`device_map` による退避と量子化した読み込み(torchao、bitsandbytes)は transformers の仕組みで動く。評価(`dlmkit.evaluation`)は、DLMKit 自身の課題(例をどこから取るか、例をどう生成の依頼にするか、出力をどう採点するか。名前で登録する)、指標を条件(サンプラー、モデルを呼んだ回数、種、モデル、版)とともに記録する実行の関数、生成パープレキシティのための固定した GPT-2 Large の採点器、エントロピー、吸収の拡散の尤度の上界、公開値と比べる規則、位置を固定した穴埋めとしての数独を持つ。指標は、以前の実装の値とビット単位で一致する。`dlmkit.data` は、MDLM、SEDD、ELF の系列の詰め方を純関数で持つ。データセットは Hub の ID とリビジョンで指し、配布しない。任意の2つの橋渡しが、ほかの道具を土台にせずにつなぐ。`dlmkit.integrations.diffusers`(extra `diffusers`。Diffusers 0.43 で確かめた)は、DLMKit のどの1ステップの形も、変更なしの `LLaDA2Pipeline` が受け付ける Diffusers のスケジューラーとして包み、Diffusers のテキストのスケジューラーを DLMKit のモデルで回し、DLMKit のモデルにそのパイプラインがネットワークを呼ぶ形を与える(パイプラインは時刻を渡さないので、時刻を読まないネットワークに限る)。`dlmkit.integrations.lm_eval`(extra `eval`。lm-eval 0.4.13 で確かめた)は、lm-evaluation-harness が DLMKit のモデルを評価できるようにする。生成は DLMKit のサンプラーで行い、その設定を記録する。対数尤度は吸収の拡散の上界の推定で、自己回帰のモデルの正確な対数尤度とは比べられない。段階と、それぞれの終わりの条件は[ロードマップ](roadmap.md)に、目指す設計は [architecture.md](architecture.md) にある。まだリリースしていない。最初のリリースは 0.1.0 になる。

```python
import torch
from dlmkit import processes, registry, schedules

process = processes.MaskedDiffusion(
    schedules.LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id=3
)

# Every component is written to a configuration by its registered name and
# arguments, and rebuilt from it.
config = process.to_config()
assert config["type"] == "masked" and config["schedule"]["type"] == "log_linear"
assert registry.from_config(config).to_config() == config

# Random functions take an explicit generator; t = 0 is data, t = 1 is noise.
x0 = torch.tensor([[0, 1, 2, 1]])
noisy = process.corrupt(
    x0, torch.tensor([0.5]), generator=torch.Generator().manual_seed(0)
)
print(noisy.state.x)
```

```python
import tempfile

from dlmkit.models import DiffusionLMModel, mdlm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.schedules import UniformTimeSampler

# MDLM at a small size: a DDiT network, masked diffusion, SUBS and the MDLM
# objective, as one transformers model with one config.json.
config = mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
model = DiffusionLMModel(config)

# Train: the loss is computed inside forward.
batch = torch.randint(0, 63, (4, 16))
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()

# Swap exactly one component; the saved configuration follows.
model.swap(objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False)))
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    reloaded = DiffusionLMModel.from_pretrained(directory)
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
```

```python
from transformers import Trainer, TrainingArguments

from dlmkit.training import DiffusionLMCollator, StepSeedCallback

# Fine-tune on prompt-completion pairs with transformers' Trainer, unchanged:
# the prompt is context (kept clean, not scored), the completion is noised.
examples = [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]}] * 8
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
        data_collator=DiffusionLMCollator(pad_token_id=0),
        # Seeds each step from (seed, step, process).
        callbacks=[StepSeedCallback()],
    )
    trainer.train()
    trainer.save_model(directory)
    reloaded = DiffusionLMModel.from_pretrained(directory)
```

```python extra=lightning
import tempfile

import lightning as L

from dlmkit.models import DiffusionLMModel, mdlm_config
from dlmkit.training import DiffusionLMCollator, DiffusionLMModule, EMACallback

# Lightning: each step draws from seeds derived from (seed, step, rank), so two
# runs give the same weights and the processes of a DDP run draw differently.
model = DiffusionLMModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
collate = DiffusionLMCollator(pad_token_id=0)
batch = collate([{"input_ids": [5, 6, 7, 8, 9]}, {"input_ids": [1, 2, 3]}] * 2)
module = DiffusionLMModule(model, seed=0, learning_rate=3e-4, warmup_steps=10)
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
    trainer.fit(module, iter([batch] * 2), iter([batch]))
    # Save the moving average as a transformers model.
    with ema.ema_weights(module):
        model.save_pretrained(directory)
```

```python extra=peft
import tempfile

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from dlmkit.models import DiffusionLMModel, mdlm_config

# LoRA through the PEFT API, with the network's layer names as targets.
base = DiffusionLMModel(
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
        DiffusionLMModel.from_pretrained(f"{directory}/base"), f"{directory}/adapter"
    )
    merged = reloaded.merge_and_unload()  # a DiffusionLMModel again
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
model = DiffusionLMModel(tiny)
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
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule

# A generation task: Sudoku as fixed-position infilling (the givens are fixed,
# the empty cells generated). The record holds the metrics with what produced
# them: the data's hash, the sampler's configuration, the number of model
# calls, the generator's seed and state, the model and the versions.
puzzles, solutions = generate_sudoku(
    4, blanks=30, generator=torch.Generator().manual_seed(0)
)
digits = DiffusionLMModel(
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

# A model-scoring task, without a sampler: an upper bound on the negative
# log-likelihood of held-out sequences under masked diffusion (it needs
# alpha(1) = 0), in nats per token, with the spread of independent replicates.
bound_model = DiffusionLMModel(
    mdlm_config(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        schedule=LogLinearInterpolatingSchedule(eps=0.0),
    )
)
bound = evaluate(
    bound_model,
    MaskedLikelihoodBound(batch.tolist(), num_samples=8, num_replicates=4),
    generator=torch.Generator().manual_seed(0),
)
print(bound.metrics["nelbo"], bound.metrics["nelbo_standard_error"])
```

```python downloads
import torch
from transformers import PreTrainedTokenizerFast

from dlmkit.models import load_published
from dlmkit.models.conversion import PORTS
from dlmkit.samplers import default_sampler

# LLaDA-8B-Instruct, read by DLMKit's port of the network (no remote code).
port = PORTS["llada-8b-instruct"]
model = load_published("llada-8b-instruct", dtype=torch.bfloat16).to("cuda")
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    port.repository, revision=port.revision, padding_side="left"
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
out = default_sampler(model).sample(
    model,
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

```python extra=diffusers
import torch
from diffusers.pipelines.llada2.pipeline_llada2 import LLaDA2Pipeline

from dlmkit.integrations.diffusers import DLMKitScheduler, PipelineModel
from dlmkit.models import DiffusionLMModel, mdlm_config
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

# MDLM's network ignores the time, which Diffusers' text pipelines never pass.
model = DiffusionLMModel(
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
from dlmkit.models.conversion import PORTS
from dlmkit.samplers import LLaDASampler

port = PORTS["llada-8b-base"]
model = load_published("llada-8b-base", dtype=torch.bfloat16).to("cuda")
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    port.repository, revision=port.revision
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
    likelihood_samples=128,
)
results = lm_eval.simple_evaluate(model=lm, tasks=["arc_easy"])
print(results["results"]["arc_easy"], results["config"]["dlmkit"]["likelihood"])
```

## 開発用のインストール

Python 3.11 以上と [uv](https://docs.astral.sh/uv/) が要る。

```bash
git clone https://github.com/nishide-dev/dlmkit.git
cd dlmkit
uv sync --all-extras
```

必須の依存は torch、transformers、safetensors、huggingface_hub である。任意の連携は extra で入れ、使う時にだけ import する: `lightning`、`diffusers`、`peft`、`datasets`、`eval`(`--all-extras` を付けない `uv sync` は extra を入れず、そのテストは飛ばされる)。

```python
import dlmkit

print(dlmkit.__version__)
```

## 予定している使い方

次の例は、API のうちまだ実装していない部分(公開モデルの移植での LoRA)の、目指す形を示す。名前と引数は変わりうる。

```python planned
import torch
from dlmkit.models import load_published

model = load_published("llada-8b-instruct", dtype=torch.bfloat16)

# LoRA through PEFT, unchanged.
from peft import LoraConfig, get_peft_model

model = get_peft_model(model, LoraConfig(target_modules=["q_proj", "v_proj"]))

model.save_pretrained("out/my-model")
```

## 文書

- [architecture.md](architecture.md): 設計(部品、モデル、サンプラー、公開モデルの移植、データ、評価、依存の規則)
- [roadmap.md](roadmap.md): 段階と、それぞれの終わりの条件
- [licensing.md](licensing.md): ライセンスと、参考実装の扱い
- [releases/](releases/README.md): リリースノートとリリースの手順

## 開発

```bash
uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run pytest -n 24
```

extra を要るテストは `tests/extras/<名前>` にあり、そのライブラリが無いと飛ばされる。`DLMKIT_TEST_EXTRAS=datasets,diffusers,eval,lightning,peft`(CI と同じ)を付けると、そのような飛ばしが実行を失敗させる。torchao のテストは `DLMKIT_TEST_EXTRAS=torchao uv run --group torchao pytest tests/extras/torchao` で動かす。DDP のテストは2つのプロセスを起動する。`-m "not ddp"` で外せる。

`bash scripts/check_wheel.sh` は、wheel を作り、extra なしで新しい環境に入れて import する(別の Python は `--python 3.15`、必須の依存の下限は `--lowest`)。

## ライセンス

Apache-2.0。[LICENSE](../LICENSE) を参照。
