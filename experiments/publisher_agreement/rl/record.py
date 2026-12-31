"""Record what the publishers' estimators and losses give on ``inputs.json``.

Run in a publisher's environment (README.md, beside this file), on the CPU::

    python record.py --method d1 --source <clone>/diffu-grpo \
        --inputs inputs.json --output d1.json

The publishers' files are imported as they are, and their methods are called
on an object made without ``__init__`` that holds only the attributes the
methods read: no TRL trainer, tokenizer, generation or optimizer runs. The
masks are the ones the publishers draw from the recorded seeds; they are read
from the return value of their ``forward_process``. The advantages are
computed inside the method that generates completions, which is not called:
the consecutive statements that compute them are compiled from the
publisher's file and executed on the recorded rewards.
"""

import argparse
import ast
import hashlib
import importlib
import platform
import subprocess
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from tiny_network import TinyNetwork, network_from, read, write

METHODS = {
    # method: (module, class, settings of the published configuration)
    "d1": (
        "diffu_grpo_trainer",
        "DiffuGRPOTrainer",
        {"p_mask_prompt": 0.15, "beta": 0.04, "epsilon": 0.5},
    ),
    "wd1": ("rev_grpo_trainer", "RevDiffuGRPOTrainer", {"p_mask_prompt": 0.15}),
    "coupled_grpo": (
        "coupled_grpo",
        "DiffuGRPOTrainer",
        {"beta": 0.01, "epsilon": 0.5, "scale_rewards": False},
    ),
}
ITERATIONS = 2
PACKAGES = ("torch", "transformers", "trl", "accelerate", "peft", "datasets", "numpy")


def trainer_stub(cls: type, inputs: dict, settings: dict, accumulation: int):
    """An instance with the attributes that the called methods read."""
    # The class is imported at run time, so its attributes have no static types.
    stub: Any = object.__new__(cls)
    stub.args = SimpleNamespace(
        p_mask_prompt=settings.get("p_mask_prompt"),
        mask_id=inputs["mask_token_id"],
        cfg_scale=0.0,
        num_iterations=ITERATIONS,
        gradient_accumulation_steps=accumulation,
        report_to=[],
    )
    stub.processing_class = SimpleNamespace(mask_token_id=inputs["mask_token_id"])
    stub.accelerator = SimpleNamespace(gather_for_metrics=lambda value: value)
    stub.control = SimpleNamespace(should_evaluate=False)
    stub.num_iterations = ITERATIONS
    stub.num_generations = inputs["num_generations"]
    stub.scale_rewards = settings.get("scale_rewards")
    stub.beta = settings.get("beta")
    stub.epsilon = stub.epsilon_low = stub.epsilon_high = settings.get("epsilon")
    stub._metrics = defaultdict(lambda: defaultdict(list))
    return stub


def recorded_draws(stub) -> list[dict]:
    """Have ``forward_process`` also append what it returns to a list."""
    draws: list[dict] = []
    original = stub.forward_process

    def forward_process(*args, **kwargs):
        result = original(*args, **kwargs)
        draws.append({"seed": kwargs["seed"], "result": result})
        return result

    stub.forward_process = forward_process
    return draws


def advantages(module, stub, rewards: torch.Tensor) -> torch.Tensor:
    """The publisher's statements from the first about the baseline to the last
    before the count of groups without variance."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    (method,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_generate_and_score_completions"
    ]
    targets = [
        node.targets[0].id
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        else None
        for node in method.body
    ]
    start = min(
        targets.index(name)
        for name in ("leave_one_out", "mean_grouped_rewards")
        if name in targets
    )
    body = method.body[start : targets.index("zero_std_count")]
    names = {"rewards": rewards, "self": stub}
    code = compile(ast.Module(body=body, type_ignores=[]), module.__file__, "exec")
    exec(code, names)
    return names["advantages"]


def loss_and_gradients(stub, network: TinyNetwork, batch: dict) -> dict:
    network.zero_grad()
    loss = stub.compute_loss(network, batch)
    loss.backward()
    grads = {}
    for name, parameter in network.named_parameters():
        assert parameter.grad is not None
        grads[name] = parameter.grad.tolist()
    return {"loss": loss.item(), "gradients": grads}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if torch.cuda.is_available():
        raise SystemExit("run on the CPU: set CUDA_VISIBLE_DEVICES to nothing")
    torch.set_num_threads(1)

    def git(*command: str) -> str:
        call = ["git", "-C", str(options.source), *command]
        return subprocess.run(call, capture_output=True, text=True, check=True).stdout

    if git("status", "--porcelain").strip():
        raise SystemExit("the publisher's clone has local changes")
    commit = git("rev-parse", "HEAD").strip()

    module_name, class_name, settings = METHODS[options.method]
    sys.dont_write_bytecode = True
    sys.path.append(str(options.source))
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)

    inputs = read(options.inputs)
    prompts = torch.tensor(inputs["prompt_ids"])
    completions = torch.tensor(inputs["completion_ids"])
    counted = torch.tensor(inputs["completion_mask"])
    ids = torch.cat([prompts, completions], dim=1)
    seeds = inputs["mask_seeds"]
    size = inputs["num_generations"]
    rows = len(ids)
    networks = {p: network_from(inputs, p) for p in ("current", "old", "reference")}

    # coupled-GRPO splits a rollout batch into micro-batches after computing
    # the old log-probabilities, and repeats the draws of one micro-batch.
    accumulation = 2 if options.method == "coupled_grpo" else 1
    stub = trainer_stub(cls, inputs, settings, accumulation)
    draws = recorded_draws(stub)

    log_probs = {}
    masked = weights = None
    for policy, network in networks.items():
        draws.clear()
        with torch.no_grad():
            values = stub._get_per_token_logps(
                network,
                ids.unsqueeze(0).expand(ITERATIONS, -1, -1),
                completions.shape[1],
                seeds,
            )
        # [iteration, row, token] for every method.
        if options.method == "coupled_grpo":
            values = values.permute(1, 0, 2)
        log_probs[policy] = values
        results = [draw["result"] for draw in draws]
        if options.method == "coupled_grpo":
            seen = [[x.tolist() for x in result[0]] for result in results]
            weights = [result[1] for result in results]
        else:
            seen = [[result[0].tolist()] for result in results]
        if masked is not None and masked != seen:
            raise RuntimeError("the policies were evaluated on different masks")
        masked = seen

    rewards = torch.tensor(inputs["rewards"])
    advantage = advantages(module, stub, rewards)

    # The batches given to compute_loss, as ranges of rows.
    batches = {
        "d1": [(0, rows)],
        "wd1": [(0, size), (size, rows), (0, rows)],
        "coupled_grpo": [(0, size), (size, rows)],
    }[options.method]
    losses = []
    for iteration in range(ITERATIONS):
        for start, end in batches:
            part = slice(start, end)
            batch = {
                "prompt_ids": prompts[part],
                "prompt_mask": torch.ones_like(prompts[part]),
                "completion_ids": completions[part],
                "completion_mask": counted[part],
                "mask_seeds": seeds,
                "advantages": advantage[part],
            }
            old, reference = (
                log_probs[policy][:, part] for policy in ("old", "reference")
            )
            if options.method == "coupled_grpo":
                old, reference = old.permute(1, 0, 2), reference.permute(1, 0, 2)
            batch["old_per_token_logps"] = old
            batch["ref_per_token_logps"] = reference
            stub._step = iteration
            draws.clear()
            result = loss_and_gradients(stub, networks["current"], batch)
            (draw,) = draws
            losses.append(
                {
                    "iteration": iteration,
                    "rows": [start, end],
                    "masked_ids": (
                        [x.tolist() for x in draw["result"][0]]
                        if options.method == "coupled_grpo"
                        else [draw["result"][0].tolist()]
                    ),
                    **result,
                }
            )

    assert module.__file__ is not None
    source = Path(module.__file__)
    write(
        options.output,
        {
            "method": options.method,
            "source": {
                "commit": commit,
                "file": git("ls-files", "--full-name", source.name).strip(),
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "class": class_name,
            },
            "environment": {
                "python": platform.python_version(),
                **{name: version(name) for name in PACKAGES},
            },
            "settings": settings,
            "masked_ids": masked,
            "view_weights": weights,
            "log_probs": {p: v.tolist() for p, v in log_probs.items()},
            "advantages": advantage.tolist(),
            "losses": losses,
            "metrics": {k: dict(v) for k, v in stub._metrics.items()},
        },
    )


if __name__ == "__main__":
    main()
