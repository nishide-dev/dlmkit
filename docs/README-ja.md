# DLMKit

[English](../README.md)(英語版を正とする)

DLMKit は、拡散言語モデルの研究のための PyTorch のライブラリとして作っている途中である。離散(マスク、一様)の拡散と、連続(ガウス、埋め込み空間)の拡散を、同じ形で扱うことを目指す。目指す設計では、モデルは部品(前向きの過程、ネットワーク、パラメータ化、目的関数)を組み立てて作り、ほかを固定したまま、部品を1つだけ1行で差し替えられる。土台は Hugging Face のエコシステムとし、重みを持つ部分はすべて transformers の `PreTrainedModel` にする。そうすることで、保存と読み込み、Hub、PEFT、量子化、`device_map` が、ほかの transformers のモデルと同じように使え、公開されている拡散言語モデルも同じ入口から読み込めるようにする。組み立てたモデル、ネットワーク、サンプラー、LLaDA と Dream の移植は実装した([現在の状態](#現在の状態)を参照)。

## 現在の状態

プレアルファ。Hugging Face のエコシステムの上に作り直している。数式(`dlmkit.functional`)と、重みを持たない部品はそろった。前向きの過程(`dlmkit.processes`)、ノイズのスケジュールと時刻の分布(`dlmkit.schedules`)、パラメータ化(`dlmkit.parameterizations`)、目的関数(`dlmkit.objectives`)で、どれも素の設定(`dlmkit.registry`)から作り直せる。ネットワーク(DDiT、Transformer、ELF)と表現は transformers の `PreTrainedModel` で、`dlmkit.models` を import すると `AutoConfig` と `AutoModel` に登録される。組み立てたモデル `dlmkit.models.DiffusionLMModel` は、設定が1つで損失を `forward` の中に持つ、1つの `PreTrainedModel` である。プリセットが MDLM、SEDD、ELF を作り、`load_published` が公開の mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B の重みを読む。サンプラー(`dlmkit.samplers`: マスクの祖先サンプリング、確信度による unmasking、補間の祖先サンプリング、SEDD の解析的なサンプラー、ガウスの祖先サンプリング、確率流の ODE、ELF のもの)はモデルの外にあり、呼び方が共通で、生成器を明示して受け取り、吸収の拡散ではプロンプトを固定したまま生成する。どれも Diffusers のスケジューラーの形の1ステップの形を持ち、汎用のループがそれを回すと同じ結果になる。これらはすべて、以前の実装の出力とサンプルに CPU でビット単位で一致する。公開の LLaDA-8B と Dream-7B は、DLMKit が書いたネットワークの移植で読み込む(`load_published("llada-8b-instruct")`。remote code は使わない)。そのロジットは、固定した入力で配布元のネットワークとビット単位で一致する(GPU の bf16 と CPU の float32)。それらを追加学習するためのプリセットもある(`llada_config`、`dream_config`)。評価(`dlmkit.evaluation`)は、DLMKit 自身の課題(例をどこから取るか、例をどう生成の依頼にするか、出力をどう採点するか。名前で登録する)、指標を条件(サンプラー、モデルを呼んだ回数、種、モデル、版)とともに記録する実行の関数、生成パープレキシティのための固定した GPT-2 Large の採点器、エントロピー、吸収の拡散の尤度の上界、公開値と比べる規則、位置を固定した穴埋めとしての数独を持つ。指標は、以前の実装の値とビット単位で一致する。`dlmkit.data` は、MDLM、SEDD、ELF の系列の詰め方を純関数で持つ。データセットは Hub の ID とリビジョンで指し、配布しない。段階と、それぞれの終わりの条件は[ロードマップ](roadmap.md)に、目指す設計は [architecture.md](architecture.md) にある。まだリリースしていない。最初のリリースは 0.1.0 になる。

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
)
model = DiffusionLMModel(tiny)
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()
```

```python
from dlmkit.evaluation import (
    SudokuInfilling,
    evaluate,
    generate_sudoku,
    masked_diffusion_nelbo,
)
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule

# A task: Sudoku as fixed-position infilling (the givens are fixed, the empty
# cells generated). The runner records the metrics with the conditions: the
# sampler's configuration, the number of model calls, the seed, the model and
# the versions.
puzzles, solutions = generate_sudoku(
    4, blanks=30, generator=torch.Generator().manual_seed(0)
)
digits = DiffusionLMModel(
    mdlm_config(vocab_size=11, hidden_size=32, num_layers=2, num_heads=2)
)
result = evaluate(
    digits,
    MaskedAncestralSampler(LinearTimeGrid(8), final_step="argmax"),
    SudokuInfilling(puzzles, solutions),
    generator=torch.Generator().manual_seed(0),
)
print(result.metrics["solved"], result.conditions["nfe"])
record = result.to_json()

# An upper bound on the negative log-likelihood of masked diffusion, in nats
# per token, with its Monte Carlo standard error; it needs alpha(1) = 0.
bound_model = DiffusionLMModel(
    mdlm_config(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        schedule=LogLinearInterpolatingSchedule(eps=0.0),
    )
)
bound = masked_diffusion_nelbo(
    bound_model, batch, num_samples=8, generator=torch.Generator().manual_seed(0)
)
print(bound.nelbo, bound.standard_error)
```

```python downloads
from dlmkit.models import load_published

# The published LLaDA-8B-Instruct weights, read by DLMKit's port of the
# network (no remote code), at the revision the port was checked against.
model = load_published("llada-8b-instruct", dtype=torch.bfloat16)
```

## 開発用のインストール

Python 3.11 以上と [uv](https://docs.astral.sh/uv/) が要る。

```bash
git clone https://github.com/nishide-dev/dlmkit.git
cd dlmkit
uv sync
```

必須の依存は torch、transformers、safetensors、huggingface_hub である。任意の連携は extra で入れ、使う時にだけ import する: `lightning`、`diffusers`、`peft`、`datasets`、`eval`。

```python
import dlmkit

print(dlmkit.__version__)
```

## 予定している使い方

次の例は、API のうちまだ実装していない部分(配布元のルーチンと確かめた、公開モデルでの生成、確かめた PEFT の使い方)の、目指す形を示す。名前と引数は変わりうる。

```python planned
import torch
from dlmkit import samplers
from dlmkit.models import load_published

# Load a published model: a DLMKit port of its network reads the published weights.
model = load_published("llada-8b-instruct", dtype=torch.bfloat16)
sampler = samplers.ConfidenceUnmaskingSampler(num_steps=64)
out = sampler.sample(
    model,
    prompt_ids=prompt_ids,
    seq_len=192,
    generator=torch.Generator().manual_seed(0),
)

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

`bash scripts/check_wheel.sh` は、wheel を作り、extra なしで新しい環境に入れて import する(別の Python は `--python 3.15`、必須の依存の下限は `--lowest`)。

## ライセンス

Apache-2.0。[LICENSE](../LICENSE) を参照。
