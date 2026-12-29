"""The fixed inputs, the recording, the guards and the judgement of the
comparison of DLMKit's FLUNG 8B port (``FlungModel`` bound to
its method, and ``FLUNGBlockSampler``) with the
publisher's network and generation routine on the published weights
(``generate_flung_8b_references.py`` and ``compare_flung_8b.py``).

Read by both sides: the reference script, which runs the publisher's code in
a throwaway environment, and the comparison script, in this repository's
environment. It imports only torch, safetensors, the standard library and
two modules of this directory that do the same (``flung_cases.py`` and the
generic helpers of ``diffusion_gemma_validation.py``), so that it loads in
both. It holds none of the publisher's code. Nothing here loads weights.

The judgement. The publisher's code is the reference: every network call is
judged by bitwise equality of its inputs, its logits and the keys and values
it computes in every layer (shape, dtype and SHA-256 of the bytes), and of
the memory layout of the attention's inputs; every generation run by its
tokens, its calls by kind and block, its number of calls and the inputs and
logits of every call. There is no tolerance.
"""

import contextlib
import dataclasses
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import shutil
import subprocess
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard
from unittest import mock

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode

import dlmkit
from tests.models.ports import diffusion_gemma_validation as common
from tests.models.ports import flung_cases as cases
from tests.models.ports.registered_records import (
    Identity,
    is_commit,
    registered_reference,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

SCHEMA = 3
NAME = "flung-8b"
REPOSITORY = cases.REPOSITORY
REVISION = cases.REVISION
# The published model.safetensors at REVISION: its SHA-256 (the Hub's LFS
# record, and the name of its blob in the Hub cache) and its size.
WEIGHT_FILE = "model.safetensors"
WEIGHT_SHA256 = "44328d161fb477538c790425e42eaafe9329225683609fed791f6752a396a43e"
WEIGHT_SIZE = 18_064_204_440
# The SHA-256 of the publisher's files the reference reads at REVISION: its
# code, its configurations and its tokenizer.
PUBLISHER_FILES: dict[str, str] = {
    "configuration_flung.py": (
        "7a5921013a38741a2260a11d9872ae17ef6f580bf94e2e76dfe4e66bf2f1c79b"
    ),
    "modeling_flung.py": (
        "735b43f1221d4116d68f927bbe8e570312fe4ab10b147928b7fcd808719b7eca"
    ),
    "generation_flung.py": (
        "505cac66269a38b748bdfe9f3b6990d34a492d3587fba24e3d3c48389480e8e4"
    ),
    "config.json": "58d962b3a6d88b52ac5aac74b5b85bec4f6855cb5093ae4e676a915a771f2390",
    "generation_config.json": (
        "45a28e5c6169147868f77f350d82cd817977534a9b097750f3a0ec92b4c83e65"
    ),
    "tokenizer_config.json": (
        "3c04ed3ca964ea2f6b2b5faf0dc4d31aec1cb1e8b4bcf63f402d295046b422b5"
    ),
    "tokenizer.json": (
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    ),
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
}
CODE_FILES = ("configuration_flung.py", "modeling_flung.py", "generation_flung.py")

# The files whose content decides what the commands compute. The commands
# refuse a working tree that differs from its commit under these paths
# (unless told otherwise).
CODE_PATHS = (
    "src",
    "uv.lock",
    "tests/models/ports/flung_cases.py",
    "tests/models/ports/diffusion_gemma_validation.py",
    "tests/models/ports/flung_validation.py",
    "tests/models/ports/generate_flung_8b_references.py",
    "tests/models/ports/compare_flung_8b.py",
    "tests/models/ports/registered_records.py",
    "tests/models/ports/references/plain-flung-8b.records-manifest.json",
)

BLOCK = cases.BLOCK
CONTEXT = cases.CONTEXT
# The routine's end token (``<|im_end|>``) and the published padding token,
# which DLMKit's sampler writes after the end.
END_OF_TURN = 151645
PADDING = 151643
# The estimates of the network cases use the routine's default temperature
# and nucleus mass, and their times the grid of its default number of steps.
TEMPERATURE = 0.3
TOP_P = 0.9
GRID_STEPS = 64
# The routine's default seed, which seeds the generator of every run.
SEED = 1973
# The tiny checkpoint of the smoke run: the readout setting of the CPU
# comparisons (its argmax settles, so the early stop takes effect), saved in
# bf16; its end token is inside its vocabulary.
TINY = cases.READOUT
TINY_END = 92
TINY_MAX_NEW_TOKENS = 150

# --- the fixed texts and prompts ----------------------------------------------

PASSAGES = common.PASSAGES
QUESTIONS = common.QUESTIONS
SUMMARY_QUESTION = common.LONG_QUESTION


@dataclasses.dataclass(frozen=True)
class Prompt:
    """A user message of one turn and the publisher's chat prompt of it.

    The message is the question ``question`` (a key of ``QUESTIONS``), or
    the passages ``passages`` joined and followed by ``SUMMARY_QUESTION``.
    With a length (``length`` on the published weights, ``tiny_length`` on
    the tiny checkpoint) the passages are repeated until long enough and the
    message's tokens are cut from the start so that the prompt has exactly
    that length; without one the prompt is the whole chat prompt of the
    message."""

    name: str
    question: str | None = None
    passages: tuple[str, ...] = ()
    length: int | None = None
    tiny_length: int | None = None

    def text(self) -> str:
        if self.question is not None:
            return QUESTIONS[self.question]
        return " ".join(PASSAGES[name] for name in self.passages) + SUMMARY_QUESTION


LONG_PASSAGES = ("harbour", "orchard", "library", "railway", "glacier", "market")

PROMPTS: tuple[Prompt, ...] = (
    Prompt("sky", question="sky"),
    Prompt("bread", question="bread"),
    Prompt("rivers", question="rivers"),
    Prompt("harbour-summary", passages=("harbour", "orchard"), tiny_length=200),
    # Exactly two blocks: the grid is not shifted.
    Prompt(
        "library-256",
        passages=("library", "railway", "glacier"),
        length=256,
        tiny_length=256,
    ),
    # Near the end of the context: the reply's positions reach the top of
    # the routine's range.
    Prompt("long-context", passages=LONG_PASSAGES, length=16100, tiny_length=300),
)
PROMPT_NAMES = {prompt.name: prompt for prompt in PROMPTS}


@dataclasses.dataclass(frozen=True)
class Step:
    """A denoising call of a network case: its block (1 or 2), the index
    ``i`` of the grid step (from ``grid[i]`` to ``grid[i + 1]`` of the
    routine's grid of ``GRID_STEPS`` steps), and whether its
    self-conditioning input is the estimate of the previous call's logits
    (otherwise zeros, the first step's)."""

    name: str
    block: int
    grid_index: int
    estimate: bool


# The calls of a network case after its prompt chunks, in order; the block
# write comes after the steps of block 1.
STEPS_BEFORE_WRITE = (
    Step("block_1_step_0", 1, 0, False),
    Step("block_1_step_1", 1, 1, True),
    Step("block_1_step_62", 1, 62, True),
)
STEPS_AFTER_WRITE = (
    Step("block_2_step_0", 2, 0, False),
    Step("block_2_step_31", 2, 31, True),
)
# The second block is shorter, as the last block of a run is when the
# budget ends inside it.
SECOND_BLOCK = 40


@dataclasses.dataclass(frozen=True)
class NetworkCase:
    """The network calls on one prompt, as the routine makes them, with
    fixed states: the prompt written chunk by chunk, three steps of a first
    block, the block written (the tokens of the passage ``answer``), and two
    steps of a shorter second block. The steps' states are drawn from
    ``seed``."""

    name: str
    prompt: str
    answer: str
    seed: int
    tiny: bool = True


NETWORK_CASES: tuple[NetworkCase, ...] = (
    NetworkCase("sky", "sky", "harbour", 1),
    NetworkCase("harbour-summary", "harbour-summary", "library", 2, tiny=False),
    NetworkCase("library-256", "library-256", "railway", 3),
    NetworkCase("long-context", "long-context", "workshop", 4),
)


@dataclasses.dataclass(frozen=True)
class Setting:
    """The caller's settings of a generation run, as overrides of the
    routine's defaults (``None``: the default, read from the publisher's
    ``generation_config.json``)."""

    name: str
    steps: int | None = None
    stable_stop: int | None = None

    def overrides(self) -> dict[str, int]:
        found = {"steps": self.steps, "stable_stop": self.stable_stop}
        return {key: value for key, value in found.items() if value is not None}


SETTINGS = (
    Setting("default"),
    Setting("steps-32-no-early-stop", steps=32, stable_stop=0),
)


@dataclasses.dataclass(frozen=True)
class GenerationCase:
    name: str
    prompt: str
    setting: Setting
    tiny: bool = False


GENERATION_CASES: tuple[GenerationCase, ...] = tuple(
    GenerationCase(
        f"{prompt}.{setting.name}",
        prompt,
        setting,
        tiny=prompt == "sky"
        or (prompt == "harbour-summary" and setting.name == "default"),
    )
    for prompt in ("sky", "bread", "rivers", "harbour-summary")
    for setting in SETTINGS
)


def network_cases(tiny: bool) -> tuple[NetworkCase, ...]:
    return tuple(case for case in NETWORK_CASES if case.tiny or not tiny)


def generation_cases(tiny: bool) -> tuple[GenerationCase, ...]:
    return tuple(case for case in GENERATION_CASES if case.tiny or not tiny)


def check_names() -> None:
    """Every case has its own name (the records are keyed by it).

    Raises:
        ValueError: If two cases of a kind share a name, or a case names an
            unknown prompt.
    """
    for names in (
        [prompt.name for prompt in PROMPTS],
        [case.name for case in NETWORK_CASES],
        [case.name for case in GENERATION_CASES],
    ):
        if len(names) != len(set(names)):
            raise ValueError("two cases have the same name")
    for case in [*NETWORK_CASES, *GENERATION_CASES]:
        if case.prompt not in PROMPT_NAMES:
            raise ValueError(f"{case.name} names an unknown prompt")


# --- tokenizers and prompts -----------------------------------------------------


class TinyTokenizer(common.TinyTokenizer):
    """The stand-in tokenizer of the tiny checkpoint (one id per byte)."""


def prompt_ids(tokenizer: common.Tokenizer, prompt: Prompt, tiny: bool) -> list[int]:
    """The chat prompt of ``prompt`` (see :class:`Prompt`)."""
    length = prompt.tiny_length if tiny else prompt.length
    if length is None:
        return tokenizer.chat_ids(prompt.text())
    return common.prompt_ids(
        tokenizer, prompt.passages, length, suffix=SUMMARY_QUESTION
    )


def answer_ids(
    tokenizer: common.Tokenizer, answer: str, count: int = BLOCK
) -> list[int]:
    """``count`` tokens of the passage ``answer``, repeated as needed: the
    tokens a network case writes as its first block."""
    ids = tokenizer.text_ids(PASSAGES[answer])
    return [ids[i % len(ids)] for i in range(count)]


def shift(prompt_length: int) -> int:
    """The routine's offset of the block grid: ``(-P) mod 128``."""
    return (-prompt_length) % BLOCK


def chunks(prompt_length: int) -> list[tuple[int, int]]:
    """The prompt's chunks ``(start, end)`` in prompt indices, as the
    routine writes them: cut where the shifted position reaches a multiple
    of 128."""
    first = BLOCK - shift(prompt_length)
    edges = sorted({0, prompt_length, *range(first, prompt_length, BLOCK)})
    return list(itertools.pairwise(edges))


def budget(prompt_length: int, max_new_tokens: int) -> int:
    """The routine's number of positions to generate."""
    return min(max_new_tokens, CONTEXT - prompt_length)


def prompt_record(ids: Sequence[int]) -> dict[str, Any]:
    return {
        "ids": [int(i) for i in ids],
        "length": len(ids),
        "shift": shift(len(ids)),
        "chunks": [list(chunk) for chunk in chunks(len(ids))],
    }


# --- the fixed states of the network cases -------------------------------------


def step_times(grid_index: int) -> tuple[float, float]:
    """The time of a step's call and its target time, as the routine gives
    them: the time ``s`` the state is moved back to from ``grid[i]``
    towards ``grid[i + 1]`` (double precision, then rounded to float32, the
    grid's dtype) and ``grid[i + 1]``; the grid is
    ``linspace(1, 0.01, GRID_STEPS + 1)`` in float32 made on the CPU."""
    grid = cases.grid_times(GRID_STEPS)
    t, target = grid[grid_index], grid[grid_index + 1]
    moved = float(torch.tensor(cases._backtracked(t, target), dtype=torch.float32))
    return moved, target


def step_state(seed: int, step: Step, count: int, width: int) -> Tensor:
    """The state of a step's call ``[1, count, width]``, float32 on the CPU:
    ``(1 - s) c + s z`` at the call's time ``s``, with ``c`` rows of norm
    1.2 and ``z`` standard normal, drawn from a generator seeded by the
    case's seed and the step's block and grid index (so that both sides
    build the same tensor)."""
    generator = torch.Generator().manual_seed(
        seed * 1000 + step.block * 100 + step.grid_index
    )
    rows = torch.randn(1, count, width, generator=generator, dtype=torch.float32)
    clean = cases.ROW_NORM * F.normalize(rows, dim=-1)
    noise = torch.randn(1, count, width, generator=generator, dtype=torch.float32)
    time, _ = step_times(step.grid_index)
    return (1.0 - time) * clean + time * noise


def block_length(block: int) -> int:
    return BLOCK if block == 1 else SECOND_BLOCK


# --- describing tensors ----------------------------------------------------------


def sha256(tensor: Tensor) -> str:
    """SHA-256 of the tensor's bytes in its dtype. The tensor is copied to
    the CPU first and made contiguous there, so that no copy is made on the
    device; the CPU copy is freed on return."""
    data = tensor.detach().to("cpu").contiguous().reshape(-1)
    return hashlib.sha256(memoryview(data.view(torch.uint8).numpy())).hexdigest()


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def describe(tensor: Tensor | None) -> dict[str, Any] | None:
    """Shape, dtype and SHA-256 of the bytes (``None`` for no tensor)."""
    if tensor is None:
        return None
    return {
        "shape": list(tensor.shape),
        "dtype": dtype_name(tensor.dtype),
        "sha256": sha256(tensor),
    }


LOW_PRECISION = (torch.bfloat16, torch.float16)


def describe_presented(tensor: Tensor | None) -> dict[str, Any] | None:
    """A state or self-conditioning input as the port presents it (float32):
    its description, and for each lower precision to which it rounds
    exactly, the description of the rounded tensor (``None`` where rounding
    changes a value), so that it can be compared with an input the routine
    gives in that dtype."""
    if tensor is None:
        return None
    # Rounded on the CPU, so that no copy is made on the device.
    tensor = tensor.detach().to("cpu")
    found: dict[str, Any] = {dtype_name(tensor.dtype): describe(tensor)}
    if tensor.dtype == torch.float32:
        for dtype in LOW_PRECISION:
            rounded = tensor.to(dtype)
            exact = torch.equal(rounded.to(tensor.dtype), tensor)
            found[dtype_name(dtype)] = describe(rounded) if exact else None
    return found


def input_equal(
    reference: Mapping[str, Any] | None, port: Mapping[str, Any] | None
) -> bool:
    """Whether a port's presented input (:func:`describe_presented`) holds
    the routine's input (:func:`describe`): the same shape and bytes in the
    routine's dtype."""
    if reference is None or port is None:
        return reference is None and port is None
    return port.get(reference["dtype"]) == dict(reference)


def layout(tensor: Tensor) -> dict[str, Any]:
    """The memory layout of a tensor as an operation receives it."""
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "contiguous": tensor.is_contiguous(),
        "dtype": dtype_name(tensor.dtype),
    }


def _backend_names() -> dict[int, str]:
    from torch.nn.attention import SDPBackend

    names = (
        "ERROR",
        "MATH",
        "FLASH_ATTENTION",
        "EFFICIENT_ATTENTION",
        "CUDNN_ATTENTION",
        "OVERRIDEABLE",
    )
    return {
        int(getattr(SDPBackend, name)): name
        for name in names
        if hasattr(SDPBackend, name)
    }


def sdpa_backend(
    query: Tensor, key: Tensor, value: Tensor, *args: Any, **kwargs: Any
) -> str | None:
    """The kernel torch's dispatch chooses for a call of
    ``scaled_dot_product_attention`` with these arguments (its own choice
    function, not a public API: ``None`` when it cannot be asked)."""
    names = ("attn_mask", "dropout_p", "is_causal", "scale")
    defaults: dict[str, Any] = {
        "attn_mask": None,
        "dropout_p": 0.0,
        "is_causal": False,
        "scale": None,
    }
    given = {**defaults, **dict(zip(names, args, strict=False)), **kwargs}
    choose = getattr(torch, "_fused_sdp_choice", None)
    if choose is None:
        return None
    try:
        choice = choose(
            query,
            key,
            value,
            given["attn_mask"],
            given["dropout_p"],
            given["is_causal"],
            scale=given["scale"],
        )
    except (RuntimeError, TypeError):
        return None
    return _backend_names().get(int(choice), str(choice))


@contextlib.contextmanager
def attention_layouts(
    projections: Sequence[nn.Module],
) -> Generator[list[dict[str, Any]]]:
    """Record, for every attention of the calls inside, the layouts of the
    queries, keys and values given to
    ``torch.nn.functional.scaled_dot_product_attention``, of its output and
    of the input of the attention's output projection (one module per
    layer, ``projections``), and the kernel torch's dispatch chooses for it
    (an observation)."""
    record: list[dict[str, Any]] = []
    original = F.scaled_dot_product_attention

    def wrapped(
        query: Tensor, key: Tensor, value: Tensor, *args: Any, **kwargs: Any
    ) -> Tensor:
        out = original(query, key, value, *args, **kwargs)
        record.append(
            {
                "query": layout(query),
                "key": layout(key),
                "value": layout(value),
                "output": layout(out),
                "backend": sdpa_backend(query, key, value, *args, **kwargs),
            }
        )
        return out

    def projection_input(_module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        record[-1]["projection_input"] = layout(inputs[0])

    handles = [
        module.register_forward_pre_hook(projection_input) for module in projections
    ]
    try:
        with mock.patch.object(F, "scaled_dot_product_attention", wrapped):
            yield record
    finally:
        for handle in handles:
            handle.remove()


# The functions whose output dtypes are counted in a call (an observation of
# the precision the autocast gives them).
CENSUS = (
    "layer_norm",
    "softmax",
    "normalize",
    "linear",
    "einsum",
    "matmul",
    "scaled_dot_product_attention",
)


class _Census(TorchFunctionMode):
    """Counts the output dtypes of the functions of :data:`CENSUS`."""

    def __init__(self) -> None:
        super().__init__()
        self.counts: dict[str, dict[str, int]] = {}

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: Iterable[type],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        out = func(*args, **dict(kwargs or {}))
        name = getattr(func, "__name__", "")
        if name in CENSUS and isinstance(out, Tensor):
            kinds = self.counts.setdefault(name, {})
            key = dtype_name(out.dtype)
            kinds[key] = kinds.get(key, 0) + 1
        return out


@contextlib.contextmanager
def dtype_census() -> Generator[dict[str, dict[str, int]]]:
    """The output dtypes of the functions of :data:`CENSUS` called inside,
    by function and dtype."""
    census = _Census()
    with census:
        yield census.counts


summarise = common.summarise


# --- the checkpoint -------------------------------------------------------------


def check_weight_file(path: Path) -> dict[str, Any]:
    """The weights file that will be loaded, hashed whole (its bytes,
    streamed) and required to be the pinned ``model.safetensors``; the
    digest and the size computed are returned.

    Raises:
        SystemExit: If its size or its SHA-256 is another.
    """
    size = path.stat().st_size
    if size != WEIGHT_SIZE:
        raise SystemExit(f"{path.name} has {size} bytes, not the pinned {WEIGHT_SIZE}")
    digest = common.file_sha256(path)
    if digest != WEIGHT_SHA256:
        raise SystemExit(f"{path.name} has the SHA-256 {digest}, not the pinned one")
    return {"file": WEIGHT_FILE, "sha256": digest, "size": size, "hashed": True}


def check_publisher_files(directory: Path, names: Iterable[str]) -> dict[str, str]:
    """The SHA-256 of the publisher's files ``names`` in ``directory``, each
    required to be the pinned file's.

    Raises:
        SystemExit: If a file is missing or another.
    """
    found = {}
    for name in names:
        path = directory / name
        if not path.is_file():
            raise SystemExit(f"the publisher's {name} is not in the given directory")
        digest = common.file_sha256(path)
        if digest != PUBLISHER_FILES[name]:
            raise SystemExit(f"the publisher's {name} is not the pinned file")
        found[name] = digest
    return found


# The files of the repository the port's side reads besides the weights:
# the configuration and the tokenizer.
PORT_FILES = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
)


def check_files(paths: Mapping[str, Path]) -> dict[str, str]:
    """The SHA-256 of the files the port's side reads (by name, the path in
    the local Hub cache), each hashed and required to be the pinned file's.

    Raises:
        SystemExit: If a file is missing or another.
    """
    found = {}
    for name in PORT_FILES:
        path = paths.get(name)
        if path is None or not path.is_file():
            raise SystemExit(f"{name} of the pinned revision is not in the Hub cache")
        digest = common.file_sha256(path)
        if digest != PUBLISHER_FILES[name]:
            raise SystemExit(f"{name} in the Hub cache is not the pinned file")
        found[name] = digest
    return found


def tiny_config() -> dict[str, Any]:
    """The published ``config.json`` with the sizes of the tiny checkpoint,
    in bf16."""
    return {
        **json.loads(json.dumps(cases.PUBLISHED_CONFIG)),
        "vocab_size": TINY.vocab,
        "d_model": TINY.hidden,
        "embed_rep_dim": TINY.hidden,
        "depth": TINY.layers,
        "n_heads": TINY.heads,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
    }


def write_tiny_checkpoint(directory: Path, publisher: Path | None = None) -> str:
    """The tiny checkpoint in the publisher's layout in ``directory``: the
    seeded weights of ``flung_cases`` (the readout setting) under the
    published names with the embedding table and the velocity head, rounded
    to bf16, and ``config.json``; with ``publisher``, the publisher's code
    files and ``generation_config.json`` beside them (the reference's side).
    Returns the SHA-256 of ``model.safetensors``."""
    directory.mkdir(parents=True, exist_ok=True)
    state = {
        cases.published_name(name): tensor
        for name, tensor in cases.weights(torch.float32, TINY).items()
    }
    state.update(cases.published_only(torch.float32, TINY))
    rounded = {
        name: tensor.to(torch.bfloat16).contiguous() for name, tensor in state.items()
    }
    path = directory / WEIGHT_FILE
    save_file(rounded, str(path), metadata={"format": "pt"})
    config = tiny_config()
    if publisher is not None:
        # Outside the tiny vocabulary; the publisher's configuration takes
        # none, and nothing the comparison runs reads them.
        config.update(eos_token_id=None, pad_token_id=None)
        for name in (*CODE_FILES, "generation_config.json"):
            shutil.copyfile(publisher / name, directory / name)
    (directory / "config.json").write_text(json.dumps(config, indent=2))
    return common.file_sha256(path)


def tensor_hashes(named: Iterable[tuple[str, Tensor]]) -> dict[str, str]:
    """The SHA-256 of each tensor by name (copied to the CPU one at a
    time)."""
    return {name: sha256(tensor) for name, tensor in named}


def placement(model: nn.Module, device: torch.device) -> dict[str, Any]:
    """Where the model's parameters and buffers are: the count by device and
    dtype, and whether all are on ``device``."""
    counts: dict[str, int] = {}
    elsewhere = []
    tensors = [
        *model.named_parameters(remove_duplicate=False),
        *model.named_buffers(remove_duplicate=False),
    ]
    for name, tensor in tensors:
        key = f"{tensor.device.type}:{dtype_name(tensor.dtype)}"
        counts[key] = counts.get(key, 0) + 1
        if tensor.device.type != device.type or (
            device.index is not None and tensor.device.index != device.index
        ):
            elsewhere.append(name)
    return {
        "all_on_device": not elsewhere,
        "elsewhere": elsewhere[:5],
        "counts": counts,
    }


def check_placed(found: Mapping[str, Any]) -> None:
    """Raises:
    SystemExit: If a parameter or buffer is not on the run's device."""
    if not found["all_on_device"]:
        raise SystemExit(f"tensors are not on the run's device: {found['elsewhere']}")


def autocast_state(device_type: str) -> dict[str, Any]:
    """The autocast in effect where this is called, on ``device_type``."""
    enabled = torch.is_autocast_enabled(device_type)
    dtype = torch.get_autocast_dtype(device_type) if enabled else None
    return {"enabled": enabled, "dtype": None if dtype is None else dtype_name(dtype)}


@contextlib.contextmanager
def loud_out_of_memory(name: str) -> Generator[None]:
    """Stop the command with a message naming ``name`` if the device runs
    out of memory; nothing is written (the record is written at the end)."""
    try:
        yield
    except torch.OutOfMemoryError as error:
        raise SystemExit(f"out of memory in {name}; no record was written") from error


def generator_draw(device: torch.device, seed: int, width: int) -> dict[str, Any]:
    """The first draw of a run: a block's initial noise ``[1, 128, width]``
    in float32 from a generator on ``device`` seeded with ``seed``."""
    generator = torch.Generator(device=device).manual_seed(seed)
    draw = torch.randn(
        1, BLOCK, width, generator=generator, device=device, dtype=torch.float32
    )
    return {"seed": seed, "draw": describe(draw)}


# --- the environment and the guards ---------------------------------------------

# The library versions both sides must share (the publisher's side has no
# DLMKit, and its hub client and other packages need not be the same).
COMPARED_VERSIONS = ("python", "torch", "transformers", "safetensors", "tokenizers")
ENVIRONMENT_FIELDS = (
    "compared_versions",
    "cpu_capability",
    "device_kind",
    "cuda",
    "cudnn",
    "default_dtype",
)


def environment(device: torch.device) -> dict[str, Any]:
    """The library versions, the kind of the device (``cpu`` or the GPU's
    model), CUDA and cuDNN when a GPU is used, the CPU capability and
    torch's default dtype. No host name, path or device number."""
    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "dlmkit": dlmkit.__version__,
    }
    for name in (
        "torch",
        "transformers",
        "safetensors",
        "tokenizers",
        "huggingface_hub",
        "accelerate",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    gpu = device.type == "cuda"
    return {
        "versions": versions,
        "compared_versions": {name: versions[name] for name in COMPARED_VERSIONS},
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "device_kind": torch.cuda.get_device_name(device) if gpu else "cpu",
        "cuda": torch.version.cuda if gpu else None,
        "cudnn": torch.backends.cudnn.version() if gpu else None,
        "default_dtype": dtype_name(torch.get_default_dtype()),
    }


def check_environment(here: Mapping[str, Any], there: Mapping[str, Any]) -> None:
    """Two runs' environments agree on every field of
    :data:`ENVIRONMENT_FIELDS`.

    Raises:
        SystemExit: If a field is missing from either, or differs.
    """
    for field in ENVIRONMENT_FIELDS:
        if field not in here or field not in there:
            raise SystemExit(f"the environment's {field} is not recorded on both sides")
        if here[field] != there[field]:
            raise SystemExit(
                f"the environment's {field} differ from the reference's: "
                f"{here[field]} != {there[field]}"
            )


def check_default_dtype() -> None:
    """Both sides run with torch's default dtype float32 (the routine makes
    its time grid in it).

    Raises:
        SystemExit: Otherwise.
    """
    if torch.get_default_dtype() != torch.float32:
        raise SystemExit(
            f"torch's default dtype is {torch.get_default_dtype()}, not float32"
        )


def set_torch_settings() -> None:
    """Both sides: no TF32 (it changes float32 matmuls only), one intra-op
    thread on the CPU (the tiny run's kernels, and the states built on the
    CPU), torch's defaults otherwise."""
    common.set_torch_settings()
    torch.set_num_threads(1)


torch_settings = common.torch_settings


def check_torch_settings(here: Mapping[str, Any], there: Mapping[str, Any]) -> None:
    """Raises:
    SystemExit: If the two sides ran with other kernel settings."""
    if dict(here) != dict(there):
        raise SystemExit(
            f"torch's settings differ from the reference's: {here} != {there}"
        )


def device_for(tiny: bool) -> torch.device:
    """The CPU for the tiny run; else the one visible GPU.

    Raises:
        SystemExit: Without exactly one visible GPU for a published run.
    """
    if tiny:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise SystemExit("this command needs one GPU (set CUDA_VISIBLE_DEVICES)")
    if torch.cuda.device_count() != 1:
        raise SystemExit(
            "this command runs on one GPU: make exactly one visible with "
            "CUDA_VISIBLE_DEVICES"
        )
    return torch.device("cuda", 0)


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )


def code_state() -> dict[str, Any]:
    """The commit and whether the working tree is clean under
    :data:`CODE_PATHS` (tracked changes and untracked files)."""
    status = _git("status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS)
    return {
        "commit": _git("rev-parse", "HEAD").stdout.strip(),
        "clean": status.returncode == 0 and not status.stdout.strip(),
    }


def check_clean(allow_dirty: bool) -> dict[str, Any]:
    """The code state; refused when the tree is not clean, unless
    ``allow_dirty`` (recorded).

    Raises:
        SystemExit: If the tree is not clean and ``allow_dirty`` is false.
    """
    state = code_state()
    if not state["clean"] and not allow_dirty:
        raise SystemExit(
            "the working tree differs from its commit under "
            f"{', '.join(CODE_PATHS)}; commit first (or pass --allow-dirty)"
        )
    return {**state, "allow_dirty": allow_dirty}


check_output = common.check_output
PeakMemory = common.PeakMemory
check_offline = common.check_offline
write_json = common.write_json
file_sha256 = common.file_sha256
print_progress = common.print_progress


def check_no_token() -> None:
    """Refuse a Hub token in the environment: the commands read the local
    Hub cache only and send nothing.

    Raises:
        SystemExit: If a token variable is set.
    """
    found = [
        name for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if os.environ.get(name)
    ]
    if found:
        raise SystemExit(f"unset {', '.join(found)}: the commands need no credentials")


def load_record(path: Path, kind: str) -> dict[str, Any]:
    """A record of this code's schema and of ``kind``.

    Raises:
        SystemExit: If there is no record, or its schema or kind is another.
    """
    if not path.is_file():
        raise SystemExit(f"no {kind} record at {path.name}")
    return parse_record(path.read_bytes(), kind)


def parse_record(data: bytes, kind: str) -> dict[str, Any]:
    """As :func:`load_record`, from the bytes of the file."""
    record = json.loads(data)
    schema = record.get("schema") if isinstance(record, dict) else None
    if schema != SCHEMA:
        raise SystemExit(
            f"the {kind} record has the schema {schema!r}, and this code reads the "
            f"schema {SCHEMA}; make it again with this code"
        )
    if record.get("kind") != kind:
        raise SystemExit(
            f"the record is a {record.get('kind')!r} record, not a {kind} one"
        )
    return record


# --- the registry -----------------------------------------------------------------

# The prompts' lengths on the published weights with the publisher's chat
# formatting, registered before the run (the comparison checks them).
REGISTERED_LENGTHS = {
    "sky": 19,
    "bread": 18,
    "rivers": 28,
    "harbour-summary": 251,
    "library-256": 256,
    "long-context": 16100,
}
# The tensors the port loads (the published ones but the velocity head's two).
PUBLISHED_TENSORS = 285


def registered_length(prompt: Prompt, tiny: bool) -> int:
    if not tiny:
        return REGISTERED_LENGTHS[prompt.name]
    if prompt.tiny_length is not None:
        return prompt.tiny_length
    return len(TinyTokenizer(TINY.vocab).chat_ids(prompt.text()))


def tensor_count(tiny: bool) -> int:
    if not tiny:
        return PUBLISHED_TENSORS
    return len(cases.weights(torch.float32, TINY)) + 1  # and the embedding table


@dataclasses.dataclass(frozen=True)
class ExpectedCall:
    """A call a network case must make: its kind, the first position and
    the number of positions it computes, and whether an estimate is made
    from its logits."""

    kind: str
    first: int
    count: int

    @property
    def label(self) -> str:
        return f"{self.kind}@{self.first}"


def expected_calls(case: NetworkCase, tiny: bool) -> list[ExpectedCall]:
    """The calls of a network case in order, from the registered prompt
    length: the prompt's chunks, the first block's steps, its write, the
    second block's steps."""
    length = registered_length(PROMPT_NAMES[case.prompt], tiny)
    pad = shift(length)
    calls = [
        ExpectedCall("write", pad + start, end - start) for start, end in chunks(length)
    ]
    first = pad + length
    calls += [ExpectedCall("step", first, BLOCK) for _ in STEPS_BEFORE_WRITE]
    calls.append(ExpectedCall("write", first, BLOCK))
    calls += [
        ExpectedCall("step", first + BLOCK, SECOND_BLOCK) for _ in STEPS_AFTER_WRITE
    ]
    return calls


def answers(tiny: bool) -> list[str]:
    return sorted({case.answer for case in network_cases(tiny)})


def expected_settings(case: GenerationCase, tiny: bool) -> dict[str, int]:
    """The routine's settings of a run: its overrides over the defaults,
    the tiny run's budget, the seed."""
    found = {
        "steps": GRID_STEPS,
        "stable_stop": 4,
        "max_new_tokens": TINY_MAX_NEW_TOKENS if tiny else 2048,
        "seed": SEED,
    }
    found.update(case.setting.overrides())
    return found


CHECK_NAMES_BASE = (
    "end_token",
    "weights_file",
    "files",
    "tensors",
    "generator",
    "autocast",
    "sampler_defaults",
    "determinism/reference/network",
    "determinism/reference/generation",
    "determinism/port/network",
    "determinism/port/generation",
)


def check_names_of(tiny: bool) -> list[str]:
    names = [f"prompt/{prompt.name}" for prompt in PROMPTS]
    names += [f"answer/{name}" for name in answers(tiny)]
    names += list(CHECK_NAMES_BASE)
    if not tiny:
        names.append("clean_code")
    return [f"checks/{name}" for name in names]


def registered_total(tiny: bool) -> int:
    """The number of judged items of the comparison: the checks, one item
    per network call and one per network case (its number of calls), and
    one per generation run."""
    network = sum(len(expected_calls(case, tiny)) + 1 for case in network_cases(tiny))
    return len(check_names_of(tiny)) + network + len(generation_cases(tiny))


# --- well-formed material ---------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Dimensions:
    """The sizes the registered tensors have: the vocabulary, the state's
    width, the network's width, its heads and its layers."""

    vocab: int
    width: int
    model: int
    heads: int
    layers: int

    @property
    def head(self) -> int:
        return self.model // self.heads


def dimensions(tiny: bool) -> Dimensions:
    if tiny:
        return Dimensions(TINY.vocab, TINY.hidden, TINY.hidden, TINY.heads, TINY.layers)
    config = cases.PUBLISHED_CONFIG
    return Dimensions(
        int(config["vocab_size"]),
        int(config["embed_rep_dim"]),
        int(config["d_model"]),
        int(config["n_heads"]),
        int(config["depth"]),
    )


FLOAT_DTYPES = frozenset({"float32", "bfloat16", "float16", "float64"})
HEX_DIGITS = frozenset("0123456789abcdef")
LOW = ("bfloat16", "float16")


def digest_well_formed(value: object) -> bool:
    """A SHA-256: 64 lowercase hexadecimal digits."""
    return isinstance(value, str) and len(value) == 64 and set(value) <= HEX_DIGITS


def _size(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def shape_matches(found: object, shape: Sequence[int | None]) -> bool:
    """A shape of the given rank whose sizes are positive integers, equal
    to those given (``None``: any positive size)."""
    return (
        isinstance(found, list)
        and len(found) == len(shape)
        and all(
            _size(size) and size > 0 and (wanted is None or size == wanted)
            for size, wanted in zip(found, shape, strict=True)
        )
    )


def well_formed(
    description: object,
    shape: Sequence[int | None],
    dtypes: frozenset[str] = FLOAT_DTYPES,
) -> bool:
    """A tensor description of a registered tensor: its shape (rank and
    sizes as given), a dtype of ``dtypes`` and a SHA-256."""
    return (
        isinstance(description, Mapping)
        and shape_matches(description.get("shape"), shape)
        and description.get("dtype") in dtypes
        and digest_well_formed(description.get("sha256"))
    )


def presented_well_formed(description: object, shape: Sequence[int | None]) -> bool:
    """A port's presented input: its float32 description, and for bfloat16
    and float16 either the description of the exact rounding (same shape,
    that dtype) or ``None``."""
    if not (isinstance(description, Mapping) and set(description) == {"float32", *LOW}):
        return False
    if not well_formed(description["float32"], shape, frozenset({"float32"})):
        return False
    return all(
        description[dtype] is None
        or well_formed(description[dtype], shape, frozenset({dtype}))
        for dtype in LOW
    )


LAYOUT_FIELDS = ("query", "key", "value", "output", "projection_input")


def layout_well_formed(found: object, shape: Sequence[int | None]) -> bool:
    """A layout: its shape (as given), strides of the same rank (integers
    of at least zero), the contiguity flag and a dtype."""
    if not isinstance(found, Mapping):
        return False
    stride = found.get("stride")
    return (
        shape_matches(found.get("shape"), shape)
        and isinstance(stride, list)
        and len(stride) == len(shape)
        and all(_size(step) and step >= 0 for step in stride)
        and isinstance(found.get("contiguous"), bool)
        and found.get("dtype") in FLOAT_DTYPES
    )


def _layouts_well_formed(entry: object, count: int, dims: Dimensions) -> bool:
    """The attention's layouts of one layer in a call computing ``count``
    positions: queries and output of those positions, keys and values of
    at least those (the cached ones before them too), and the output
    projection's input."""
    if not isinstance(entry, Mapping):
        return False
    heads, head = dims.heads, dims.head
    shapes: dict[str, Sequence[int | None]] = {
        "query": [1, heads, count, head],
        "key": [1, heads, None, head],
        "value": [1, heads, None, head],
        "output": [1, heads, count, head],
        "projection_input": [1, count, dims.model],
    }
    if not all(layout_well_formed(entry.get(f), s) for f, s in shapes.items()):
        return False
    return all(entry[f]["shape"][2] >= count for f in ("key", "value"))


def _autocast_well_formed(state: object) -> bool:
    return (
        isinstance(state, Mapping)
        and set(state) == {"enabled", "dtype"}
        and isinstance(state["enabled"], bool)
        and (state["dtype"] is None or state["dtype"] in FLOAT_DTYPES)
    )


def call_well_formed(
    call: object,
    expected: ExpectedCall | None,
    presented: bool,
    dims: Dimensions,
    with_cache: bool,
) -> bool:
    """A recorded call: its kind and positions (those of ``expected`` when
    given), every input of its registered shape (the target time for a step
    only), the logits ``[1, count, vocab]``, the autocast observed in it,
    and with ``with_cache`` the keys and values ``[1, heads, count, head]``
    and the attention's layouts of every layer, and an estimate
    ``[1, count, width]`` for a step."""
    if not isinstance(call, Mapping):
        return False
    kind = call.get("kind")
    positions = call.get("positions")
    if kind not in ("write", "step") or not (
        isinstance(positions, list)
        and len(positions) == 2
        and _size(positions[0])
        and positions[0] >= 0
        and _size(positions[1])
        and positions[1] > 0
    ):
        return False
    if expected is not None and (kind, positions) != (
        expected.kind,
        [expected.first, expected.count],
    ):
        return False
    count = positions[1]
    inputs = call.get("inputs")
    if not (
        isinstance(inputs, Mapping)
        and set(inputs) == {"x", "t", "target_time", "self_condition"}
    ):
        return False
    check = presented_well_formed if presented else well_formed
    shapes: dict[str, Sequence[int | None]] = {
        "x": [1, count, dims.width],
        "t": [1, count],
        "self_condition": [1, count, dims.width],
    }
    if not all(check(inputs[field], shape) for field, shape in shapes.items()):
        return False
    if kind == "write" and inputs["target_time"] is not None:
        return False
    if kind == "step" and not check(inputs["target_time"], [1, count]):
        return False
    if not well_formed(call.get("logits"), [1, count, dims.vocab]):
        return False
    if not _autocast_well_formed(call.get("autocast")):
        return False
    if with_cache:
        cache = call.get("cache")
        attention = call.get("attention")
        computed = [1, dims.heads, count, dims.head]
        if not (isinstance(cache, list) and len(cache) == dims.layers):
            return False
        for entry in cache:
            if not (
                isinstance(entry, Mapping)
                and well_formed(entry.get("keys"), computed)
                and well_formed(entry.get("values"), computed)
            ):
                return False
        if not (
            isinstance(attention, list)
            and len(attention) == dims.layers
            and all(_layouts_well_formed(e, count, dims) for e in attention)
        ):
            return False
        estimate = call.get("estimate")
        if kind == "write" and estimate is not None:
            return False
        if kind == "step" and not well_formed(estimate, [1, count, dims.width]):
            return False
    return True


# --- the routine's trace ------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Trace:
    """A legal trace of the routine: the step calls of each block, each
    block's number of positions, and whether the blocks reached the
    budget."""

    steps: tuple[int, ...]
    sizes: tuple[int, ...]
    complete: bool

    @property
    def calls(self) -> int:
        return sum(self.steps) + (len(self.steps) - 1)

    def estimates(self, steps: int) -> list[int]:
        """The number of positions of each estimate the run makes, in
        order: every step of a block but its last when the block runs all
        ``steps`` steps; every step of a block the early stop ends (the
        estimate comes before the stop)."""
        found = []
        for made, size in zip(self.steps, self.sizes, strict=True):
            found += [size] * (steps - 1 if made == steps else made)
        return found


def legal_steps(made: int, steps: int, stable_stop: int) -> bool:
    """A block's number of step calls: all ``steps``, or with the early stop
    on, at least ``stable_stop + 1`` (the first comparison is at the second
    step) and fewer than ``steps``."""
    if made == steps:
        return True
    return stable_stop > 0 and stable_stop + 1 <= made < steps


def routine_trace(
    calls: Sequence[Any], prompt_length: int, settings: Mapping[str, int]
) -> Trace | None:
    """The trace the calls make, if it is one the routine can make for this
    prompt and these settings, else ``None``: the prompt's chunks written
    at their shifted positions; then for each block, at the positions that
    follow, its legal number of steps, then its write unless it is the last
    block (the budget is reached, or the run stops at the end token)."""
    pad = shift(prompt_length)
    total = budget(prompt_length, settings["max_new_tokens"])

    def at(index: int, kind: str, first: int, count: int) -> bool:
        if index >= len(calls) or not isinstance(calls[index], Mapping):
            return False
        call = calls[index]
        return call.get("kind") == kind and call.get("positions") == [first, count]

    index = 0
    for start, end in chunks(prompt_length):
        if not at(index, "write", pad + start, end - start):
            return None
        index += 1
    produced = 0
    made_steps: list[int] = []
    sizes: list[int] = []
    while produced < total:
        first = pad + prompt_length + produced
        size = min(BLOCK, total - produced)
        made = 0
        while at(index, "step", first, size):
            made += 1
            index += 1
        if not legal_steps(made, settings["steps"], settings["stable_stop"]):
            return None
        made_steps.append(made)
        sizes.append(size)
        produced += size
        if index == len(calls):
            break
        if produced >= total or not at(index, "write", first, size):
            return None
        index += 1
    if index != len(calls):
        return None
    return Trace(tuple(made_steps), tuple(sizes), produced >= total)


def _end_in_last_block(
    generated: Sequence[int], trace: Trace, end_id: int
) -> int | None:
    """The index of the first end token among the generated positions,
    required to be in the last block (the routine stops after the block
    that holds it), and present unless the blocks reached the budget;
    ``-1`` when the output does not follow the trace."""
    found = generated.index(end_id) if end_id in generated else None
    last = sum(trace.sizes) - trace.sizes[-1]
    if found is not None and found < last:
        return -1
    if found is None and not trace.complete:
        return -1
    return found


def reference_output_follows(run: Mapping[str, Any], trace: Trace, end_id: int) -> bool:
    """The routine's output against its trace: one id per position of its
    blocks, the end token only in the last block (and there when the run
    stopped before the budget), the reply cut at it, and its forwards per
    block those of the trace."""
    result = run["result"]
    ids = result["ids"]
    if len(ids) != sum(trace.sizes):
        return False
    found = _end_in_last_block(ids, trace, end_id)
    if found == -1:
        return False
    reply = ids if found is None else ids[:found]
    forwards = sum(trace.steps) / len(trace.steps)
    return result["reply_ids"] == reply and result.get("nfe_per_block") == forwards


def port_output_follows(
    run: Mapping[str, Any], trace: Trace, end_id: int, width: int
) -> bool:
    """The port's output against its trace: the prompt and a width of the
    prompt and the budget, the end token only in the last block (and there
    when the run stopped before the budget), the length up to it (or every
    generated position), and one function evaluation per call."""
    tokens = run["tokens"]
    prompt = run["prompt_ids"]
    if len(tokens) != width or tokens[: len(prompt)] != prompt:
        return False
    generated = tokens[len(prompt) : len(prompt) + sum(trace.sizes)]
    found = _end_in_last_block(generated, trace, end_id)
    if found == -1:
        return False
    length = len(prompt) + (sum(trace.sizes) if found is None else found + 1)
    return run["length"] == length and run["nfe"] == trace.calls + len(
        chunks(len(prompt))
    )


# --- the judgement --------------------------------------------------------------


def item(name: str, checks: Mapping[str, bool], **details: Any) -> dict[str, Any]:
    """A judged item: ``pass`` when every check holds (and there is one),
    else ``fail`` with the checks that do not."""
    reasons = [
        f"{check} is false" for check, value in checks.items() if value is not True
    ]
    if not checks:
        reasons = ["no check"]
    return {
        "item": name,
        "checks": dict(checks),
        "role": "judged",
        "verdict": "fail" if reasons else "pass",
        "reasons": reasons,
        **details,
    }


def observation(name: str, **details: Any) -> dict[str, Any]:
    return {
        "item": name,
        "checks": {},
        "role": "observation",
        "verdict": None,
        "reasons": [],
        **details,
    }


def _presented_as(port: Mapping[str, Any], reference: Mapping[str, Any]) -> bool:
    """The port's presented input holds the routine's: the same description
    in the routine's dtype (both well-formed)."""
    return port.get(reference["dtype"]) == dict(reference)


def compare_call(
    reference: object,
    port: object,
    expected: ExpectedCall | None,
    dims: Dimensions,
    with_cache: bool,
) -> dict[str, bool]:
    """The checks of one call: each side well-formed (and the registered
    call when ``expected`` is given), then the same kind and positions,
    every input in the routine's dtype, the logits, the autocast observed,
    and with ``with_cache`` the keys and values, the layouts and the
    estimate."""
    checks = {
        "reference_well_formed": call_well_formed(
            reference, expected, False, dims, with_cache
        ),
        "port_well_formed": call_well_formed(port, expected, True, dims, with_cache),
    }
    if not all(checks.values()):
        return checks
    assert isinstance(reference, Mapping) and isinstance(port, Mapping)
    checks["kind_and_positions_equal"] = (
        reference["kind"] == port["kind"]
        and reference["positions"] == port["positions"]
    )
    for field in ("x", "t", "target_time", "self_condition"):
        a, b = reference["inputs"][field], port["inputs"][field]
        checks[f"{field}_equal"] = (
            a is None and b is None if a is None or b is None else _presented_as(b, a)
        )
    checks["logits_equal"] = reference["logits"] == port["logits"]
    checks["autocast_equal"] = reference["autocast"] == port["autocast"]
    if with_cache:
        checks["keys_and_values_equal"] = reference["cache"] == port["cache"]
        checks["attention_layouts_equal"] = [
            {f: e[f] for f in LAYOUT_FIELDS} for e in reference["attention"]
        ] == [{f: e[f] for f in LAYOUT_FIELDS} for e in port["attention"]]
        checks["estimate_equal"] = reference.get("estimate") == port.get("estimate")
    return checks


def call_counts(calls: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """The number of calls by kind and by the first position of the block or
    chunk they compute (``"<kind>@<position>"``)."""
    counts: dict[str, int] = {}
    for call in calls:
        key = f"{call['kind']}@{call['positions'][0]}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def expected_tokens(
    prompt: Sequence[int],
    ids: Sequence[int],
    reply: Sequence[int],
    end_id: int,
    pad_id: int,
    width: int,
) -> tuple[list[int], int]:
    """The port's ``tokens`` and ``lengths`` that correspond to the routine's
    ``ids`` and ``reply_ids``: the prompt, then the reply and the end token
    and the padding to ``width`` when the routine stopped at its end token;
    the prompt and every generated id when the budget ended it."""
    if end_id in ids:
        head = [*prompt, *reply, end_id]
        return head + [pad_id] * (width - len(head)), len(head)
    return [*prompt, *ids], len(prompt) + len(ids)


def first_difference(reference: Sequence[Any], port: Sequence[Any]) -> int | None:
    return common.first_differing_index(list(reference), list(port))


def _ints(value: object) -> TypeGuard[list[int]]:
    return isinstance(value, list) and all(_size(v) for v in value)


def _estimates_follow(entries: object, sizes: Sequence[int], dims: Dimensions) -> bool:
    """The estimates of a run: as many as its trace makes, each of the
    logits and the estimate of its block's positions."""
    return (
        isinstance(entries, list)
        and len(entries) == len(sizes) > 0
        and all(
            isinstance(e, Mapping)
            and well_formed(e.get("logits"), [1, size, dims.vocab])
            and well_formed(e.get("estimate"), [1, size, dims.width])
            for e, size in zip(entries, sizes, strict=True)
        )
    )


def _tables_well_formed(entries: object, dims: Dimensions) -> bool:
    return (
        isinstance(entries, list)
        and len(entries) > 0
        and all(
            isinstance(e, Mapping)
            and e.get("probabilities_dtype") in FLOAT_DTYPES
            and well_formed(e.get("table"), [dims.vocab, dims.width])
            for e in entries
        )
    )


def _run_record_well_formed(
    run: object, presented: bool, case: GenerationCase, tiny: bool
) -> bool:
    """A side's record of a run: its prompt of the registered length, its
    settings and seed, its output's fields, and every call well-formed."""
    if not isinstance(run, Mapping):
        return False
    length = registered_length(PROMPT_NAMES[case.prompt], tiny)
    if not (_ints(run.get("prompt_ids")) and len(run["prompt_ids"]) == length):
        return False
    settings = expected_settings(case, tiny)
    if presented:
        if not (
            _ints(run.get("tokens"))
            and _size(run.get("length"))
            and _size(run.get("nfe"))
            and run.get("seed") == settings["seed"]
        ):
            return False
    else:
        result = run.get("result")
        if not (
            isinstance(result, Mapping)
            and _ints(result.get("ids"))
            and _ints(result.get("reply_ids"))
            and isinstance(result.get("nfe_per_block"), int | float)
            and run.get("end_id") == registered_end(tiny)
        ):
            return False
        found = result.get("settings")
        if not isinstance(found, Mapping) or any(
            found.get(k) != v for k, v in settings.items()
        ):
            return False
    calls = run.get("calls")
    dims = dimensions(tiny)
    return isinstance(calls, list) and all(
        call_well_formed(c, None, presented, dims, with_cache=False) for c in calls
    )


def registered_end(tiny: bool) -> int:
    return TINY_END if tiny else END_OF_TURN


def run_validity(
    run: object, presented: bool, case: GenerationCase, tiny: bool
) -> tuple[dict[str, bool], Trace | None]:
    """The checks of one side's record of a run on its own: well-formed, a
    legal trace of the routine for the registered prompt and settings, the
    output and the count of evaluations following that trace, the
    estimates the trace makes, and its tables. A later check is false when
    an earlier one is."""
    checks = dict.fromkeys(
        (
            "well_formed",
            "legal_trace",
            "output_follows_trace",
            "estimates_follow_trace",
            "tables_well_formed",
        ),
        False,
    )
    if not _run_record_well_formed(run, presented, case, tiny):
        return checks, None
    assert isinstance(run, Mapping)
    checks["well_formed"] = True
    settings = expected_settings(case, tiny)
    length = len(run["prompt_ids"])
    trace = routine_trace(run["calls"], length, settings)
    if trace is None:
        return checks, None
    checks["legal_trace"] = True
    end_id = registered_end(tiny)
    if presented:
        width = length + budget(length, settings["max_new_tokens"])
        follows = port_output_follows(run, trace, end_id, width)
    else:
        follows = reference_output_follows(run, trace, end_id)
    if not follows:
        return checks, trace
    checks["output_follows_trace"] = True
    dims = dimensions(tiny)
    checks["estimates_follow_trace"] = _estimates_follow(
        run.get("estimates"), trace.estimates(settings["steps"]), dims
    )
    checks["tables_well_formed"] = _tables_well_formed(run.get("tables"), dims)
    return checks, trace


def compare_generation(
    reference: object, port: object, case: GenerationCase, tiny: bool
) -> dict[str, Any]:
    """The item of one generation run: each side on its own (see
    :func:`run_validity`), then the prompt, the tokens and length (mapped
    from the routine's output), the trace, every call, every estimate and
    every table against the other side."""
    ref_checks, ref_trace = run_validity(reference, False, case, tiny)
    port_checks, port_trace = run_validity(port, True, case, tiny)
    checks = {
        **{f"reference_{k}": v for k, v in ref_checks.items()},
        **{f"port_{k}": v for k, v in port_checks.items()},
    }
    name = f"generation/{case.name}"
    if not all(checks.values()):
        return item(name, checks)
    assert isinstance(reference, Mapping) and isinstance(port, Mapping)
    assert ref_trace is not None and port_trace is not None
    prompt = reference["prompt_ids"]
    result = reference["result"]
    settings = expected_settings(case, tiny)
    width = len(prompt) + budget(len(prompt), settings["max_new_tokens"])
    end_id = registered_end(tiny)
    tokens, length = expected_tokens(
        prompt, result["ids"], result["reply_ids"], end_id, PADDING, width
    )
    ref_calls, port_calls = reference["calls"], port["calls"]
    dims = dimensions(tiny)
    paired = [
        compare_call(a, b, None, dims, with_cache=False)
        for a, b in itertools.zip_longest(ref_calls, port_calls)
    ]
    differing = next(
        (index for index, found in enumerate(paired) if not all(found.values())), None
    )
    checks.update(
        {
            "prompt_equal": port["prompt_ids"] == prompt,
            "tokens_equal": port["tokens"] == tokens,
            "length_equal": port["length"] == length,
            "trace_equal": ref_trace == port_trace,
            "calls_equal": differing is None and len(ref_calls) == len(port_calls),
            "estimates_equal": reference["estimates"] == port["estimates"],
            "tables_equal": reference["tables"] == port["tables"],
        }
    )
    steps = settings["steps"]
    return item(
        name,
        checks,
        first_differing_call=differing,
        first_differing_token=first_difference(tokens, port["tokens"]),
        calls={"reference": len(ref_calls), "port": len(port_calls)},
        ended_by="end token" if end_id in result["ids"] else "budget",
        blocks=len(ref_trace.steps),
        early_stopped_blocks=sum(1 for made in ref_trace.steps if made < steps),
    )


def _section(record: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    found = record.get(name)
    return found if isinstance(found, Mapping) else {}


def judge_network(
    reference: Mapping[str, Any], port: Mapping[str, Any], tiny: bool
) -> list[dict[str, Any]]:
    """One item per registered call of every registered network case and
    one per case (its number of calls), from the registry: a call or case
    missing on either side fails."""
    items = []
    dims = dimensions(tiny)
    for case in network_cases(tiny):
        expected = expected_calls(case, tiny)
        sides = []
        for record in (reference, port):
            found = _section(record, "network").get(case.name)
            calls = found.get("calls") if isinstance(found, Mapping) else None
            sides.append(calls if isinstance(calls, list) else None)
        ref_calls, port_calls = sides
        items.append(
            item(
                f"network/{case.name}/calls",
                {
                    "reference_count": ref_calls is not None
                    and len(ref_calls) == len(expected),
                    "port_count": port_calls is not None
                    and len(port_calls) == len(expected),
                },
                registered=len(expected),
                reference=None if ref_calls is None else len(ref_calls),
                port=None if port_calls is None else len(port_calls),
            )
        )
        for index, call in enumerate(expected):
            a = (
                ref_calls[index]
                if ref_calls is not None and index < len(ref_calls)
                else None
            )
            b = (
                port_calls[index]
                if port_calls is not None and index < len(port_calls)
                else None
            )
            items.append(
                item(
                    f"network/{case.name}/{index:03d}/{call.label}",
                    compare_call(a, b, call, dims, with_cache=True),
                )
            )
        ref_found = _section(reference, "network").get(case.name)
        port_found = _section(port, "network").get(case.name)
        items.append(_kernels(case.name, ref_calls or [], port_calls or []))
        items.append(
            observation(
                f"network/{case.name}/dtypes",
                reference=ref_found.get("census")
                if isinstance(ref_found, Mapping)
                else None,
                port=port_found.get("census")
                if isinstance(port_found, Mapping)
                else None,
            )
        )
    return items


def _kernels(name: str, reference: list[Any], port: list[Any]) -> dict[str, Any]:
    def backends(calls: list[Any]) -> list[list[Any]]:
        return [
            [
                entry.get("backend")
                for entry in call.get("attention", [])
                if isinstance(entry, Mapping)
            ]
            for call in calls
            if isinstance(call, Mapping)
        ]

    a, b = backends(reference), backends(port)
    return observation(
        f"network/{name}/kernels",
        backends_equal=a == b,
        reference=sorted({str(x) for row in a for x in row}),
        port=sorted({str(x) for row in b for x in row}),
    )


def judge_generation(
    reference: Mapping[str, Any], port: Mapping[str, Any], tiny: bool
) -> list[dict[str, Any]]:
    """One item per registered generation run, from the registry."""
    return [
        compare_generation(
            _section(reference, "generation").get(case.name),
            _section(port, "generation").get(case.name),
            case,
            tiny,
        )
        for case in generation_cases(tiny)
    ]


def _autocast_states(record: Mapping[str, Any]) -> list[Any] | None:
    """Every autocast state observed inside the calls of a side's record
    (the network cases and the generation runs); None if a call has none."""
    states = []
    for section in ("network", "generation"):
        for entry in _section(record, section).values():
            calls = entry.get("calls") if isinstance(entry, Mapping) else None
            for call in calls if isinstance(calls, list) else []:
                state = call.get("autocast") if isinstance(call, Mapping) else None
                if not (isinstance(state, Mapping) and _autocast_well_formed(state)):
                    return None
                states.append(dict(state))
    return states


def judge_checks(
    reference: Mapping[str, Any],
    port: Mapping[str, Any],
    tiny: bool,
    identity: Identity | None = None,
) -> list[dict[str, Any]]:
    """The registered checks (``check_names_of``), each from both records;
    material missing or malformed on either side fails its check."""
    items: dict[str, dict[str, Any]] = {}
    ref_prompts, port_prompts = (
        _section(reference, "prompts"),
        _section(port, "prompts"),
    )
    for prompt in PROMPTS:
        length = registered_length(prompt, tiny)
        a, b = ref_prompts.get(prompt.name), port_prompts.get(prompt.name)
        a_ids = a.get("ids") if isinstance(a, Mapping) else None
        b_ids = b.get("ids") if isinstance(b, Mapping) else None
        items[f"checks/prompt/{prompt.name}"] = item(
            f"checks/prompt/{prompt.name}",
            {
                "reference_registered_length": _ints(a_ids) and len(a_ids) == length,
                "port_registered_length": _ints(b_ids) and len(b_ids) == length,
                "ids_equal": _ints(a_ids) and a_ids == b_ids,
            },
            registered_length=length,
            first_differing_index=first_difference(a_ids, b_ids)
            if _ints(a_ids) and _ints(b_ids)
            else None,
        )
    ref_answers, port_answers = (
        _section(reference, "answers"),
        _section(port, "answers"),
    )
    for name in answers(tiny):
        a, b = ref_answers.get(name), port_answers.get(name)
        items[f"checks/answer/{name}"] = item(
            f"checks/answer/{name}",
            {
                "reference_block": _ints(a) and len(a) == BLOCK,
                "port_block": _ints(b) and len(b) == BLOCK,
                "ids_equal": _ints(a) and a == b,
            },
        )
    end = TINY_END if tiny else END_OF_TURN
    items["checks/end_token"] = item(
        "checks/end_token",
        {
            "reference": reference.get("end_id") == end,
            "port": port.get("end_id") == end,
        },
    )
    ref_weights, port_weights = (
        _section(reference, "weights"),
        _section(port, "weights"),
    )
    pinned = None if tiny else WEIGHT_SHA256
    items["checks/weights_file"] = item(
        "checks/weights_file",
        {
            "reference_hashed": ref_weights.get("hashed") is True,
            "port_hashed": port_weights.get("hashed") is True,
            "equal": isinstance(ref_weights.get("sha256"), str)
            and ref_weights.get("sha256") == port_weights.get("sha256"),
            "pinned": pinned is None or ref_weights.get("sha256") == pinned,
        },
        reference=ref_weights.get("sha256"),
        port=port_weights.get("sha256"),
    )
    files = {
        "reference_publisher_files": reference.get("publisher_files") == PUBLISHER_FILES
    }
    if not tiny:
        files["port_files"] = port.get("files") == {
            n: PUBLISHER_FILES[n] for n in PORT_FILES
        }
    items["checks/files"] = item("checks/files", files)
    ref_tensors, port_tensors = (
        _section(reference, "tensors"),
        _section(port, "tensors"),
    )
    differing = sorted(n for n, h in port_tensors.items() if ref_tensors.get(n) != h)
    items["checks/tensors"] = item(
        "checks/tensors",
        {
            "port_count": len(port_tensors) == tensor_count(tiny),
            "reference_holds_each": all(n in ref_tensors for n in port_tensors),
            "well_formed": all(
                digest_well_formed(h)
                for h in [*port_tensors.values(), *ref_tensors.values()]
            ),
            "every_tensor_equal": bool(port_tensors) and not differing,
        },
        tensors=len(port_tensors),
        differing=differing[:10],
    )
    a, b = reference.get("generator"), port.get("generator")
    draw = [1, BLOCK, dimensions(tiny).width]
    float32 = frozenset({"float32"})
    items["checks/generator"] = item(
        "checks/generator",
        {
            "reference_well_formed": isinstance(a, Mapping)
            and a.get("seed") == SEED
            and well_formed(a.get("draw"), draw, float32),
            "port_well_formed": isinstance(b, Mapping)
            and b.get("seed") == SEED
            and well_formed(b.get("draw"), draw, float32),
            "first_draw_equal": a == b,
        },
    )
    ref_states, port_states = _autocast_states(reference), _autocast_states(port)
    wanted = {"enabled": True, "dtype": "bfloat16"}
    items["checks/autocast"] = item(
        "checks/autocast",
        {
            "reference_observed": bool(ref_states),
            "port_observed": bool(port_states),
            "reference_bf16_in_every_call": bool(ref_states)
            and all(s == wanted for s in ref_states),
            "port_bf16_in_every_call": bool(port_states)
            and all(s == wanted for s in port_states),
        },
        reference_calls=None if ref_states is None else len(ref_states),
        port_calls=None if port_states is None else len(port_states),
    )
    config = _section(reference, "generation_config")
    defaults = _section(port, "sampler_defaults")
    fields = ("steps", "stable_stop", "temperature", "top_p", "max_new_tokens")
    checks = {f: f in config and config.get(f) == defaults.get(f) for f in fields}
    checks["seed"] = config.get("seed") == SEED
    if not tiny:
        checks["eos_token_id"] = defaults.get("eos_token_id") == END_OF_TURN
        checks["pad_token_id"] = defaults.get("pad_token_id") == PADDING
    items["checks/sampler_defaults"] = item("checks/sampler_defaults", checks)
    registered = {
        "network": network_cases(tiny)[0].name,
        "generation": generation_cases(tiny)[0].name,
    }
    for side, record in (("reference", reference), ("port", port)):
        for kind, case in registered.items():
            items[f"checks/determinism/{side}/{kind}"] = item(
                f"checks/determinism/{side}/{kind}",
                probe_checks(record, kind, case),
            )
    if not tiny:
        ref_code, port_code = _section(reference, "code"), _section(port, "code")
        items["checks/clean_code"] = item(
            "checks/clean_code",
            {
                "reference_clean": ref_code.get("clean") is True
                and ref_code.get("allow_dirty") is False,
                "port_clean": port_code.get("clean") is True
                and port_code.get("allow_dirty") is False,
                "port_commit_recorded": is_commit(port_code.get("commit")),
                "reference_registered": identity == registered_reference(NAME),
            },
        )
    return [items[name] for name in check_names_of(tiny)]


def material_digest(material: object) -> str:
    """The SHA-256 of a record's material as its JSON form holds it (keys
    sorted, no spaces), so that the producer and the judge compute it
    alike."""
    canonical = json.dumps(
        json.loads(json.dumps(material)), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def probe_material(record: Mapping[str, Any], kind: str, case: str) -> object:
    """What a determinism probe repeats: the calls of a network case, or a
    whole generation run, as the record holds them."""
    found = _section(record, kind).get(case)
    if kind == "network":
        return found.get("calls") if isinstance(found, Mapping) else None
    return found


def determinism_probe(
    record: Mapping[str, Any], kind: str, case: str, repeated: object
) -> dict[str, Any]:
    """A producer's probe: the digests of its first recording of ``case``
    (in ``record``) and of the repeat, made by a separate execution in the
    same process."""
    first = material_digest(probe_material(record, kind, case))
    again = material_digest(repeated)
    return {
        "case": case,
        "separate_execution": True,
        "first_sha256": first,
        "repeat_sha256": again,
        "equal": first == again,
    }


def probe_checks(record: Mapping[str, Any], kind: str, case: str) -> dict[str, bool]:
    """The checks of a side's determinism probe: the registered case, the
    first recording's digest recomputed from the record itself, and the
    repeat's digest (the producer's) equal to it, from a separate
    execution."""
    probe = _section(record, "determinism").get(kind)
    if not isinstance(probe, Mapping):
        return {"present": False}
    material = probe_material(record, kind, case)
    first = probe.get("first_sha256")
    return {
        "present": True,
        "registered_case": probe.get("case") == case,
        "material_present": bool(material),
        "first_digest_is_the_records": digest_well_formed(first)
        and material_digest(material) == first,
        "repeat_digest_equal": digest_well_formed(probe.get("repeat_sha256"))
        and probe.get("repeat_sha256") == first,
        "separate_execution": probe.get("separate_execution") is True,
        "marked_equal": probe.get("equal") is True,
    }


def summary_of(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return common.summary_of(items)


def judge(
    reference: Mapping[str, Any],
    port: Mapping[str, Any],
    tiny: bool,
    identity: Identity | None = None,
) -> dict[str, Any]:
    """Every registered item from the two records, and the summary. The
    overall verdict is ``pass`` only if every judged item passes and their
    number is the registered total. ``identity`` is that of the file
    ``reference`` was read from; without it a published comparison cannot
    pass."""
    checks = judge_checks(reference, port, tiny, identity)
    network = judge_network(reference, port, tiny)
    generation = judge_generation(reference, port, tiny)
    overall = summary_of(checks + network + generation)
    total = registered_total(tiny)
    overall["registered"] = total
    if overall["judged"] != total:
        overall["verdict"] = "fail"
    return {
        "checks": checks,
        "network": network,
        "generation": generation,
        "summary": {
            "checks": summary_of(checks),
            "network": summary_of(network),
            "generation": summary_of(generation),
            "overall": overall,
        },
    }


_ITEM = {"item": str, "checks": dict, "role": str, "reasons": list}


def check_result(result: Mapping[str, Any]) -> None:
    """The schema of a comparison record.

    Raises:
        ValueError: If a field is missing or of another type, or a verdict
            is not ``pass``, ``fail`` or ``None``.
    """
    for field in (
        "schema",
        "kind",
        "mode",
        "code",
        "environment",
        "reference",
        "checks",
        "network",
        "generation",
        "summary",
    ):
        if field not in result:
            raise ValueError(f"the record has no {field}")
    if result["schema"] != SCHEMA:
        raise ValueError(f"the record's schema must be {SCHEMA}")
    if result["kind"] != "comparison":
        raise ValueError(f"unknown record kind {result['kind']!r}")
    for section in ("checks", "network", "generation"):
        items = result[section]
        if not isinstance(items, list):
            raise ValueError(f"{section} must be a list")
        for entry in items:
            if not isinstance(entry, dict):
                raise ValueError(f"an item of {section} is not an object")
            for field, kind in _ITEM.items():
                if not isinstance(entry.get(field), kind):
                    raise ValueError(
                        f"{field} of an item of {section} is not {kind.__name__}"
                    )
            if entry.get("verdict") not in ("pass", "fail", None):
                raise ValueError(f"unknown verdict {entry.get('verdict')!r}")
