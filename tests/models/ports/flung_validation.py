"""The fixed inputs, the recording, the guards and the judgement of the
comparison of DLMKit's FLUNG 8B port (``FLUNGModel`` through
``DiffusionLanguageModel.predict``, and ``FLUNGBlockSampler``) with the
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
import importlib.metadata
import itertools
import json
import os
import platform
import shutil
import subprocess
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode

from tests.models.ports import diffusion_gemma_validation as common
from tests.models.ports import flung_cases as cases

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

SCHEMA = 1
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
# (unless told otherwise), and the port's side refuses code that differs from
# the code the reference was made with.
CODE_PATHS = (
    "src",
    "uv.lock",
    "tests/models/ports/flung_cases.py",
    "tests/models/ports/diffusion_gemma_validation.py",
    "tests/models/ports/flung_validation.py",
    "tests/models/ports/generate_flung_8b_references.py",
    "tests/models/ports/compare_flung_8b.py",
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

sha256 = common.sha256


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


def layouts_equal(
    reference: Sequence[Mapping[str, Any]], port: Sequence[Mapping[str, Any]]
) -> bool:
    """The same layouts in every layer (the kernel choice is not compared:
    it is an observation)."""
    fields = ("query", "key", "value", "output", "projection_input")

    def strip(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [{field: entry.get(field) for field in fields} for entry in entries]

    return strip(reference) == strip(port)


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


def device_of(device: str) -> torch.device:
    return torch.device(device)


# --- the checkpoint -------------------------------------------------------------


def blob_chain(path: Path) -> list[str]:
    """The names of the links followed from ``path`` to the file, ``path``'s
    own name first (the Hub cache links a snapshot's file to a blob named by
    the file's SHA-256, which may itself link to shared storage)."""
    names = [path.name]
    current = path
    for _ in range(16):
        if not current.is_symlink():
            return names
        target = Path(os.readlink(current))
        current = target if target.is_absolute() else current.parent / target
        names.append(current.name)
    raise SystemExit(f"{path} links too deep")


def check_weight_file(path: Path) -> dict[str, Any]:
    """The pinned ``model.safetensors``: a link of the Hub cache named by its
    pinned SHA-256 on the way to a file of its pinned size. The content is
    not hashed again: the cache's blob name is taken as the file's SHA-256.

    Raises:
        SystemExit: If the file is another.
    """
    chain = blob_chain(path)
    size = path.stat().st_size
    if WEIGHT_SHA256 not in chain or size != WEIGHT_SIZE:
        raise SystemExit(
            f"{path.name} is not the pinned file ({WEIGHT_SHA256}, {WEIGHT_SIZE} bytes)"
        )
    return {"file": WEIGHT_FILE, "sha256": WEIGHT_SHA256, "size": size}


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


def autocast_in_effect(
    context: contextlib.AbstractContextManager[Any], device: torch.device
) -> dict[str, Any]:
    """Whether the autocast ``context`` enables autocast for the device's
    type inside it, and its dtype, read inside it."""
    with context:
        enabled = torch.is_autocast_enabled(device.type)
        dtype = torch.get_autocast_dtype(device.type)
    return {
        "device_type": device.type,
        "enabled": enabled,
        "dtype": dtype_name(dtype) if enabled else None,
    }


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
    versions: dict[str, Any] = {"python": platform.python_version()}
    for name in (
        "torch",
        "transformers",
        "safetensors",
        "tokenizers",
        "huggingface_hub",
        "accelerate",
        "dlmkit",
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


def check_same_code(commit: str, allow_dirty: bool) -> None:
    """Refuse code under :data:`CODE_PATHS` that differs from ``commit``'s
    (the reference's), unless ``allow_dirty``.

    Raises:
        SystemExit: If it differs.
    """
    if allow_dirty:
        return
    diff = _git("diff", "--quiet", commit, "--", *CODE_PATHS)
    if diff.returncode != 0:
        raise SystemExit(
            f"the code under {', '.join(CODE_PATHS)} differs from the reference's "
            f"commit {commit}; run at that code (or pass --allow-dirty)"
        )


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
    record = json.loads(path.read_text())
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


# --- the judgement --------------------------------------------------------------


def item(name: str, checks: Mapping[str, bool], **details: Any) -> dict[str, Any]:
    """A judged item: ``pass`` when every check holds, else ``fail`` with the
    checks that do not."""
    reasons = [f"{check} is false" for check, value in checks.items() if not value]
    return {
        "item": name,
        "checks": dict(checks),
        "role": "judged",
        "verdict": "fail" if reasons else "pass",
        "reasons": reasons,
        **details,
    }


def caches_equal(reference: Sequence[Any] | None, port: Sequence[Any] | None) -> bool:
    return reference is not None and port is not None and list(reference) == list(port)


def compare_call(
    reference: Mapping[str, Any] | None,
    port: Mapping[str, Any] | None,
    metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The checks of one network call (a missing call on either side fails
    every check): its kind and positions, every input (in the routine's
    dtype), the logits (bitwise, by the SHA-256 of the whole tensor, or
    ``metrics`` of the saved tensor when given), the keys and values of
    every layer and the attention's layouts (when recorded), and the
    estimate made from the logits (when made)."""
    if reference is None or port is None:
        return {"present_on_both_sides": False}
    checks: dict[str, bool] = {
        "present_on_both_sides": True,
        "kind_equal": reference["kind"] == port["kind"],
        "positions_equal": reference["positions"] == port["positions"],
    }
    for field in ("x", "t", "target_time", "self_condition"):
        checks[f"{field}_equal"] = input_equal(
            reference["inputs"][field], port["inputs"][field]
        )
    logits = reference["logits"]
    if metrics is not None:
        checks["logits_bit_equal"] = common.judge_tensor(metrics)["verdict"] == "pass"
    else:
        found = port["logits"]
        checks["logits_bit_equal"] = all(
            logits.get(key) == found.get(key) for key in ("shape", "dtype", "sha256")
        )
    if "cache" in reference or "cache" in port:
        checks["keys_and_values_equal"] = caches_equal(
            reference.get("cache"), port.get("cache")
        )
    if "attention" in reference or "attention" in port:
        checks["attention_layouts_equal"] = layouts_equal(
            reference.get("attention") or [], port.get("attention") or []
        ) and len(reference.get("attention") or []) == len(port.get("attention") or [])
    if reference.get("estimate") is not None or port.get("estimate") is not None:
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


def compare_generation(
    reference: Mapping[str, Any], port: Mapping[str, Any], pad_id: int
) -> dict[str, Any]:
    """The checks of one generation run: the tokens and lengths (mapped from
    the routine's output, :func:`expected_tokens`), the calls by kind and
    block, the number of calls (the port's ``nfe`` and the calls it made),
    every paired call's kind, positions, inputs and logits, the estimates
    and the tables."""
    prompt = reference["prompt_ids"]
    result = reference["result"]
    width = len(prompt) + budget(len(prompt), int(result["settings"]["max_new_tokens"]))
    tokens, length = expected_tokens(
        prompt,
        result["ids"],
        result["reply_ids"],
        int(reference["end_id"]),
        pad_id,
        width,
    )
    ref_calls, port_calls = reference["calls"], port["calls"]
    paired = [
        compare_call(a, b) for a, b in itertools.zip_longest(ref_calls, port_calls)
    ]
    differing = next(
        (index for index, checks in enumerate(paired) if not all(checks.values())), None
    )
    checks = {
        "width_equal": len(port["tokens"]) == width,
        "tokens_equal": list(port["tokens"]) == tokens,
        "length_equal": port["length"] == length,
        "call_counts_equal": call_counts(ref_calls) == call_counts(port_calls),
        "nfe_is_every_call": port["nfe"] == len(port_calls),
        "calls_equal": differing is None,
        "estimates_equal": list(reference["estimates"]) == list(port["estimates"]),
        "tables_equal": list(reference["tables"]) == list(port["tables"]),
    }
    return {
        "checks": checks,
        "first_differing_call": differing,
        "first_differing_token": first_difference(tokens, port["tokens"]),
        "calls": {"reference": len(ref_calls), "port": len(port_calls)},
        "call_counts": {
            "reference": call_counts(ref_calls),
            "port": call_counts(port_calls),
        },
        "ended_by": "end token"
        if int(reference["end_id"]) in result["ids"]
        else "budget",
        "early_stopped_blocks": early_stopped_blocks(
            ref_calls, int(result["settings"]["steps"])
        ),
    }


def early_stopped_blocks(calls: Iterable[Mapping[str, Any]], steps: int) -> int:
    """The number of blocks that made fewer step calls than ``steps`` (the
    early stop ended them)."""
    counts = call_counts(calls)
    return sum(
        1
        for key, number in counts.items()
        if key.startswith("step@") and number < steps
    )


def summary_of(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return common.summary_of(items)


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
