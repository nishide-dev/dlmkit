# DLMKit

[English](../README.md)(英語版を正とする)

DLMKit は、拡散言語モデルの研究のための PyTorch のライブラリとして作っている途中である。離散(マスク、一様)の拡散と、連続(ガウス、埋め込み空間)の拡散を、同じ形で扱うことを目指す。目指す設計では、モデルは部品(前向きの過程、ネットワーク、パラメータ化、目的関数)を組み立てて作り、ほかを固定したまま、部品を1つだけ1行で差し替えられる。土台は Hugging Face のエコシステムとし、重みを持つ部分はすべて transformers の `PreTrainedModel` にする。そうすることで、保存と読み込み、Hub、PEFT、量子化、`device_map` が、ほかの transformers のモデルと同じように使え、公開されている拡散言語モデルも同じ入口から読み込めるようにする。組み立てたモデル、ネットワーク、LLaDA と Dream の移植は実装した。サンプラーはまだ無い([現在の状態](#現在の状態)を参照)。

## 現在の状態

プレアルファ。Hugging Face のエコシステムの上に作り直している。数式(`dlmkit.functional`)と、重みを持たない部品はそろった。前向きの過程(`dlmkit.processes`)、ノイズのスケジュールと時刻の分布(`dlmkit.schedules`)、パラメータ化(`dlmkit.parameterizations`)、目的関数(`dlmkit.objectives`)で、どれも素の設定(`dlmkit.registry`)から作り直せる。ネットワーク(DDiT、Transformer、ELF)と表現は transformers の `PreTrainedModel` で、`dlmkit.models` を import すると `AutoConfig` と `AutoModel` に登録される。組み立てたモデル `dlmkit.models.DiffusionLMModel` は、設定が1つで損失を `forward` の中に持つ、1つの `PreTrainedModel` である。プリセットが MDLM、SEDD、ELF を作り、`load_published` が公開の mdlm-owt、sedd-small、sedd-noeos-owt、ELF-B の重みを読む。どれも、以前の実装の出力と CPU でビット単位で一致する。公開の LLaDA-8B と Dream-7B は、DLMKit が書いたネットワークの移植で読み込む(`load_published("llada-8b-instruct")`。remote code は使わない)。そのロジットは、固定した入力で配布元のネットワークとビット単位で一致する(GPU の bf16 と CPU の float32)。それらを追加学習するためのプリセットもある(`llada_config`、`dream_config`)。サンプラーはまだ無い。段階と、それぞれの終わりの条件は[ロードマップ](roadmap.md)に、目指す設計は [architecture.md](architecture.md) にある。まだリリースしていない。最初のリリースは 0.1.0 になる。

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

次の例は、API のうちまだ実装していない部分(サンプラー、公開モデルでの生成、確かめた PEFT の使い方)の、目指す形を示す。名前と引数は変わりうる。

```python planned
import torch
from dlmkit import samplers
from dlmkit.models import load_published

# Load a published model: a DLMKit port of its network reads the published weights.
model = load_published("llada-8b-instruct", dtype=torch.bfloat16)

# The sampler lives outside the model and takes an explicit generator.
sampler = samplers.ConfidenceUnmasking(num_steps=64)
generator = torch.Generator().manual_seed(0)
out = sampler.sample(model, prompt_ids, length=128, generator=generator)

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
