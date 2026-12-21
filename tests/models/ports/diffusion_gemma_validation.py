"""The fixed inputs, the device placement, the metrics, the criterion and the
records of the comparison of the DiffusionGemma port with transformers'
``DiffusionGemmaForBlockDiffusion`` on the published weights
(``generate_diffusion_gemma_references.py`` and ``compare_diffusion_gemma.py``).

Pure functions and constants, shared by the two scripts and tested on the CPU
(``test_diffusion_gemma_validation.py``). Nothing here loads weights.

The window. Every compared tensor belongs to a state whose clean prefix
holds ``P`` positions once the call has written them. It is
*window-inactive* when ``P <= sliding_window - 1`` (the sliding layers of
the publisher's cache drop nothing, and both sides call the same components
on tensors of the same shapes) and *window-active* otherwise. A
window-inactive tensor is judged by bitwise equality; a window-active one by
the criterion registered after the calibration measurement (``Criterion``).
NaN and infinities must sit at the same positions, with the same kind, in
both.

Calibration and judged inputs are disjoint: they are built from different
passages and different seeds (``check_disjoint``), and the calibration
command reads only the calibration set's reference outputs.
"""

import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor, nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

SCHEMA = 1
NAME = "diffusiongemma-26b-a4b-it"
REPOSITORY = "google/diffusiongemma-26B-A4B-it"
REVISION = "f7f5b7f5fa82ffc52addd066915886d497f5517b"
# The safetensors files of REVISION: the SHA-256 of each (the name of its blob
# in the Hub cache, which stores large files under their SHA-256) and its size.
WEIGHT_FILES: dict[str, tuple[str, int]] = {
    "model-00001-of-00011.safetensors": (
        "3efe137998af7d2bde4e3ab04ab3524823699a4ac3130adace5003ef40cceeb6",
        4732780476,
    ),
    "model-00002-of-00011.safetensors": (
        "4a39d68c756fb26bbd2a54f2b8d550047ea98f3152f87ec75db825c8e17934a7",
        4884578006,
    ),
    "model-00003-of-00011.safetensors": (
        "ac6083e3489215ca032501714b78832e5cc4c945a8dbbb905b5292a4e95bc75e",
        4913414742,
    ),
    "model-00004-of-00011.safetensors": (
        "865b66393de5a9c752e67beae1bd2c860c12786b72ad86ca9345c00b7b586e60",
        4884578030,
    ),
    "model-00005-of-00011.safetensors": (
        "a87e01bed77ad9d2234851267d99af583ff79c7a86d7494fe08ae0f9de9cd318",
        4913414814,
    ),
    "model-00006-of-00011.safetensors": (
        "077e841b3b138fbc38df2c36665abdaafa96b8c96f968e2263a7452afaa912ab",
        4884578070,
    ),
    "model-00007-of-00011.safetensors": (
        "13a18b3c04a7f19a16385dd8a0d7fd0b9cc89ef131e4294a063c31c7d90c58ef",
        4913414814,
    ),
    "model-00008-of-00011.safetensors": (
        "aca5d3bdfc84700bd55b475781cb46e5608104c4832d2abe111a119ddcb23ff7",
        4884578070,
    ),
    "model-00009-of-00011.safetensors": (
        "8e2418867354e5cb356c0af8ccfdcc60bc363500674d6cf395991e7d6219eb29",
        4913414814,
    ),
    "model-00010-of-00011.safetensors": (
        "93d564b7dd686464a5c068ff9665cd5d3bca399c2ce320aecd41bd011e3787d5",
        4884578070,
    ),
    "model-00011-of-00011.safetensors": (
        "afec047176bb2a05f078566576aec6bdb71ad4d041275d0d0c89473fda6d6d87",
        2838371118,
    ),
}

# The files whose content decides what the commands compute. The commands
# refuse a working tree that differs from its commit under these paths
# (unless told otherwise), and the port side refuses code that differs from
# the code the reference was made with.
CODE_PATHS = (
    "src",
    "uv.lock",
    "tests/models/ports/diffusion_gemma_validation.py",
    "tests/models/ports/generate_diffusion_gemma_references.py",
    "tests/models/ports/compare_diffusion_gemma.py",
)

SETS = ("calibration", "judged")
FORMS = ("cached", "uncached")
# The temperatures at which the total variation distance between the two
# sides' distributions is measured: 1 and the lowest temperature of the
# publisher's schedule, rounded down (t_min = 0.4).
TV_TEMPERATURES = (1.0, 0.4)
# An end-of-sequence id outside every vocabulary: the publisher's routine
# then never ends a row (runs that are to fill several canvases).
NO_EOS = 10**7
# Values at fixed coordinates kept per summarised tensor.
SAMPLES = 32

# --- the fixed texts ----------------------------------------------------------

# Passages written for this comparison. The calibration and the judged inputs
# use different passages (``check_disjoint``).
PASSAGES: dict[str, str] = {
    "harbour": (
        "The harbour town woke slowly in winter. Before the first ferry left, "
        "the baker on the corner had already sold the morning bread to the "
        "fishermen, who ate it standing by the railings while they argued "
        "about the weather. The tide tables were pinned to the door of the "
        "harbour office, and every child in the town could read them before "
        "they could read a book. When the wind came from the east the boats "
        "stayed in, and the cafe by the slipway filled with people mending "
        "nets, writing letters, or simply watching the grey water fold over "
        "itself against the stones."
    ),
    "orchard": (
        "An old orchard needs patience more than skill. The trees are pruned "
        "in late winter, when the sap is low and the shape of each branch can "
        "be seen against the sky. A good pruner removes the wood that crosses "
        "or grows inward, keeps the centre of the tree open to light and air, "
        "and never takes more than a quarter of the canopy in one year. In "
        "spring the blossom arrives all at once, and for a week the bees do "
        "most of the work. By autumn the branches bend under the fruit, and "
        "the whole family comes out with ladders and baskets."
    ),
    "library": (
        "The reading room of the library had a ceiling painted with stars, "
        "and the long tables beneath it were lit by green lamps. Students "
        "came early to claim the seats near the windows, where the light was "
        "best in the afternoon. The librarians spoke in low voices and moved "
        "between the shelves with carts of returned books, putting each one "
        "back exactly where the catalogue said it belonged. Once a year the "
        "room was closed for a week so that the floors could be polished and "
        "the oldest volumes checked for damp, dust and the small holes left "
        "by insects."
    ),
    "railway": (
        "The branch line ran for thirty kilometres through farmland and "
        "two small forests before it reached the coast. Its single track "
        "meant that trains could only pass each other at the stations, so "
        "the timetable was built around those meetings, and a delay of ten "
        "minutes in the morning could ripple through the whole day. The "
        "signal boxes were staffed until the line was modernised, and the "
        "signallers kept handwritten logs of every train, every fault and "
        "every unusual event, from cattle on the line to a wedding party "
        "that hired the last carriage."
    ),
    "glacier": (
        "A glacier moves even when it seems perfectly still. The ice at the "
        "bottom deforms under the weight above it and slides over a thin "
        "film of meltwater, while the surface cracks into crevasses where "
        "the valley bends or steepens. Researchers measure the motion by "
        "planting stakes in the ice and recording their positions each "
        "season, and by comparing satellite images taken weeks apart. In a "
        "warm summer the meltwater channels grow loud, and the snout of the "
        "glacier retreats a little further up the valley, leaving behind "
        "grey ridges of gravel."
    ),
    "market": (
        "On Saturdays the square became a market. The stalls went up before "
        "dawn, canvas roofs in stripes of red and white, and by eight o'clock "
        "the smell of roasted nuts and fresh coffee reached the side streets. "
        "Farmers sold vegetables still wet from the field, a woman from the "
        "hills sold cheese wrapped in leaves, and an old man repaired clocks "
        "at a folding table with a magnifying glass on a long arm. In the "
        "afternoon the prices fell, the crowd thinned, and the sweepers "
        "followed the last carts out of the square."
    ),
    "observatory": (
        "The observatory stood on a ridge above the clouds for most of the "
        "year. Its dome opened at dusk, and the telescope turned with a low "
        "hum to follow the sky as the earth rotated beneath it. The "
        "astronomers worked through the night in a warm control room, "
        "watching the images arrive one by one and checking each for "
        "satellites, aircraft and the faint trails of meteors. At dawn they "
        "closed the dome, wrote the night's log, and drove down the winding "
        "road for breakfast while the next team slept."
    ),
    "workshop": (
        "The workshop smelled of oil and sawdust. Along one wall hung the "
        "hand tools, each outlined in paint so that a missing chisel or "
        "plane could be noticed at a glance. The lathe stood in the middle "
        "of the room under a bright lamp, and the bench by the window held "
        "a half-finished chair whose joints had been cut by hand. The owner "
        "taught evening classes twice a week, and her students learned to "
        "sharpen a blade before they were allowed to cut anything, because, "
        "as she said, a dull tool is the most dangerous one."
    ),
}

# Short user questions for generation.
QUESTIONS: dict[str, str] = {
    "sky": "Why is the sky blue? Answer in two sentences.",
    "bread": "Give three practical tips for baking bread at home.",
    "rivers": (
        "Write a detailed explanation, of about two hundred words, of how "
        "rivers shape the landscape over time."
    ),
}
LONG_QUESTION = "\n\nSummarise the text above in three sentences."

# --- the cases ----------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LogitsCase:
    """One clean prefix and the network calls made on it.

    ``length`` is the clean prefix's length on the published weights
    (``None``: the whole chat prompt of the question ``question``), and
    ``tiny_length`` its length on the tiny checkpoint of the smoke test.
    The prompt is the publisher's chat template around the passages
    ``passages`` (joined and repeated as needed), cut from the start so that
    the prompt has exactly the length; the canvases are built from the tokens
    of ``answer`` and from ``seed``.
    """

    name: str
    set: str
    length: int | None
    tiny_length: int
    passages: tuple[str, ...]
    answer: str
    seed: int
    question: str | None = None


@dataclasses.dataclass(frozen=True)
class GenerationCase:
    """One run of the publisher's ``generate`` and of ``DiffusionGemmaSampler``.

    The prompt is the chat prompt of ``question`` (``length`` None), or of
    the passages followed by ``LONG_QUESTION`` cut to ``length`` positions.
    ``canvases`` canvases are generated: one with the default generation
    settings; more with the end-of-sequence rule disabled (``NO_EOS``), so
    that every canvas is generated. ``batch`` rows share the prompt.
    """

    name: str
    set: str
    question: str | None
    passages: tuple[str, ...]
    length: int | None
    tiny_length: int
    seed: int
    batch: int = 1
    canvases: int = 1


JUDGED_PASSAGES = ("harbour", "orchard", "library", "railway")
CALIBRATION_PASSAGES = ("glacier", "market", "observatory", "workshop")

LOGITS_CASES: tuple[LogitsCase, ...] = (
    # Calibration: the window-active regime, on other passages and seeds.
    LogitsCase("c1000", "calibration", 1000, 5, ("glacier", "market"), "workshop", 101),
    LogitsCase(
        "c1024", "calibration", 1024, 8, ("market", "observatory"), "glacier", 102
    ),
    LogitsCase(
        "c1025", "calibration", 1025, 9, ("observatory", "workshop"), "market", 103
    ),
    LogitsCase(
        "c1536", "calibration", 1536, 12, ("workshop", "glacier"), "observatory", 104
    ),
    LogitsCase(
        "c2048", "calibration", 2048, 16, ("glacier", "observatory"), "market", 105
    ),
    # Judged: well inside the window, at its boundary, and beyond it.
    LogitsCase("chat", "judged", None, 3, (), "harbour", 1, question="sky"),
    LogitsCase("p512", "judged", 512, 4, ("harbour", "orchard"), "library", 2),
    LogitsCase("p1022", "judged", 1022, 6, ("orchard", "library"), "railway", 3),
    LogitsCase("p1023", "judged", 1023, 7, ("library", "railway"), "harbour", 4),
    LogitsCase("p1024", "judged", 1024, 8, ("railway", "harbour"), "orchard", 5),
    LogitsCase("p1025", "judged", 1025, 9, ("harbour", "library"), "railway", 6),
    LogitsCase("p2048", "judged", 2048, 16, ("orchard", "railway"), "library", 7),
)

GENERATION_CASES: tuple[GenerationCase, ...] = (
    GenerationCase("sky-0", "judged", "sky", (), None, 3, 0),
    GenerationCase("sky-1", "judged", "sky", (), None, 3, 1),
    GenerationCase("bread-0", "judged", "bread", (), None, 3, 0),
    GenerationCase("sky-batch-2", "judged", "sky", (), None, 3, 2, batch=2),
    GenerationCase(
        "rivers-two-canvases", "judged", "rivers", (), None, 3, 3, canvases=2
    ),
    # Observations: the clean prefix goes beyond the window.
    GenerationCase("long-1100", "observation", None, JUDGED_PASSAGES, 1100, 10, 0),
    GenerationCase(
        "long-900-two-canvases",
        "observation",
        None,
        JUDGED_PASSAGES,
        900,
        5,
        0,
        canvases=2,
    ),
)

# The calls made on each logits case, in order: the canvas's noise fraction
# and time, and whether a row holds a self-conditioning estimate.
NOISE_HIGH = 1.0
NOISE_MID = 0.5
NOISE_LOW = 0.1
ESTIMATE_SCALE = 2.0
ESTIMATE_PEAK = 8.0


def logits_cases(which: str) -> list[LogitsCase]:
    return [case for case in LOGITS_CASES if case.set == which]


def check_disjoint(
    cases: Sequence[LogitsCase] = LOGITS_CASES,
) -> None:
    """The calibration cases share no passage and no seed with the judged
    cases (their prompts, canvases and estimates differ).

    Raises:
        ValueError: If they do.
    """

    def texts(case: LogitsCase) -> set[str]:
        return {*case.passages, case.answer} | (
            {f"question:{case.question}"} if case.question else set()
        )

    calibration = [case for case in cases if case.set == "calibration"]
    judged = [case for case in cases if case.set == "judged"]
    shared = set().union(*map(texts, calibration)) & set().union(*map(texts, judged))
    if shared:
        raise ValueError(f"calibration and judged cases share texts: {sorted(shared)}")
    seeds = {case.seed for case in calibration} & {case.seed for case in judged}
    if seeds:
        raise ValueError(f"calibration and judged cases share seeds: {sorted(seeds)}")
    names = [case.name for case in cases]
    if len(names) != len(set(names)):
        raise ValueError("two cases have the same name")


# --- prompts ------------------------------------------------------------------


class Tokenizer(Protocol):
    """What the commands need of a tokenizer: the ids of a one-message chat
    prompt (the publisher's template, with the generation prompt) and of a
    plain text (no special tokens)."""

    def chat_ids(self, text: str) -> list[int]: ...

    def text_ids(self, text: str) -> list[int]: ...


class HubTokenizer:
    """A transformers tokenizer behind :class:`Tokenizer`."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def chat_ids(self, text: str) -> list[int]:
        encoded = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
        )
        return [int(i) for i in encoded["input_ids"]]

    def text_ids(self, text: str) -> list[int]:
        return [
            int(i) for i in self.tokenizer(text, add_special_tokens=False)["input_ids"]
        ]


class TinyTokenizer:
    """A stand-in for the tiny checkpoint of the smoke test: one id per byte
    (from 10 up, within the vocabulary), framed by fixed ids as a chat
    template."""

    HEAD = (2,)
    TAIL = (3,)

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def text_ids(self, text: str) -> list[int]:
        return [10 + byte % (self.vocab_size - 10) for byte in text.encode()]

    def chat_ids(self, text: str) -> list[int]:
        return [*self.HEAD, *self.text_ids(text), *self.TAIL]


def template_parts(tokenizer: Tokenizer) -> tuple[list[int], list[int]]:
    """The ids the chat template puts before and after the message: the
    common prefix and suffix of the prompts of two unrelated messages."""
    first = tokenizer.chat_ids("Alpha beta gamma.")
    second = tokenizer.chat_ids("Quite different words here!")
    head = 0
    while head < min(len(first), len(second)) and first[head] == second[head]:
        head += 1
    tail = 0
    while (
        tail < min(len(first), len(second)) - head
        and first[-1 - tail] == second[-1 - tail]
    ):
        tail += 1
    return first[:head], first[len(first) - tail :]


def prompt_ids(
    tokenizer: Tokenizer,
    passages: Sequence[str],
    length: int | None,
    question: str | None = None,
    suffix: str = "",
) -> list[int]:
    """The chat prompt of a case.

    With ``length`` None: the prompt of ``question``. Otherwise the
    question, or the passages, joined and repeated until long enough and
    followed by ``suffix``, as the user message, its tokens cut from the
    start so that the prompt has exactly ``length`` ids (the template's head
    and tail are kept whole).

    Raises:
        ValueError: If the template alone is longer than ``length``.
    """
    if length is None:
        if question is None:
            raise ValueError("a prompt without a length needs a question")
        return tokenizer.chat_ids(QUESTIONS[question])
    head, tail = template_parts(tokenizer)
    room = length - len(head) - len(tail)
    if room < 1:
        raise ValueError(f"a prompt of {length} ids cannot hold the chat template")
    pieces = (
        [QUESTIONS[question]]
        if question is not None
        else [PASSAGES[name] for name in passages]
    )
    text = ""
    while True:
        text = " ".join([text, *pieces]).strip()
        ids = tokenizer.chat_ids(text + suffix)
        if ids[: len(head)] != head or ids[len(ids) - len(tail) :] != tail:
            raise ValueError("the chat template did not frame the message as expected")
        content = ids[len(head) : len(ids) - len(tail)]
        if len(content) >= room:
            return [*head, *content[len(content) - room :], *tail]


def case_length(case: LogitsCase | GenerationCase, tiny: bool) -> int | None:
    return case.tiny_length if tiny else case.length


def canvas_ids(
    tokenizer: Tokenizer,
    answer: str,
    length: int,
    vocab_size: int,
    noise: float,
    generator: torch.Generator,
) -> list[int]:
    """``length`` tokens of the passage ``answer`` (repeated as needed), each
    replaced with probability ``noise`` by a uniformly drawn id."""
    ids = tokenizer.text_ids(PASSAGES[answer])
    base = torch.tensor([ids[i % len(ids)] for i in range(length)])
    replaced = torch.rand(length, generator=generator) < noise
    drawn = torch.randint(0, vocab_size, (length,), generator=generator)
    return torch.where(replaced, drawn, base).tolist()


def estimate(seed: int, length: int, vocab_size: int) -> Tensor:
    """A synthetic self-conditioning estimate ``[length, vocab_size]`` in
    bfloat16: normal logits with one raised id per position, from ``seed``
    on the CPU (so both processes build the same tensor)."""
    generator = torch.Generator().manual_seed(seed)
    values = ESTIMATE_SCALE * torch.randn(length, vocab_size, generator=generator)
    peaks = torch.randint(0, vocab_size, (length,), generator=generator)
    values[torch.arange(length), peaks] += ESTIMATE_PEAK
    return values.to(torch.bfloat16)


def window_active(clean: int, window: int) -> bool:
    """Whether a state whose clean prefix holds ``clean`` positions is beyond
    the window (``clean > window - 1``)."""
    return clean > window - 1


def generation_window_active(
    prompt: int, canvases: int, canvas: int, window: int
) -> bool:
    """Whether any canvas of a run reads a clean prefix beyond the window."""
    return window_active(prompt + (canvases - 1) * canvas, window)


# --- device placement ---------------------------------------------------------


def layer_device(index: int, layers: int, devices: Sequence[Any], first: int) -> Any:
    """The device of layer ``index`` of ``layers``: the first ``first``
    layers on the first device, the others split in contiguous groups over
    the remaining devices (all on the first with one device)."""
    if len(devices) == 1 or index < first:
        return devices[0]
    rest = devices[1:]
    share = math.ceil((layers - first) / len(rest))
    return rest[min((index - first) // share, len(rest) - 1)]


def _is_text_stack(module: nn.Module) -> bool:
    """A text model: token embeddings and a ``ModuleList`` of layers."""
    children = dict(module.named_children())
    return "embed_tokens" in children and isinstance(
        children.get("layers"), nn.ModuleList
    )


def _holds_text_stack(module: nn.Module) -> bool:
    return any(_is_text_stack(child) for child in module.modules())


def device_map(
    model: nn.Module, devices: Sequence[Any], first_layers: int
) -> dict[str, Any]:
    """A ``device_map`` for transformers' loading.

    The layers of each text stack (a module with ``embed_tokens`` and a
    ``ModuleList`` named ``layers``: the encoder and the decoder) by
    :func:`layer_device`, the same index on the same device in both (their
    weights are tied); a stack's final ``norm`` on the last device;
    everything else (the embeddings and the output layer, tied to each other,
    the rotary embeddings, the self-conditioning, the vision tower, the
    composed model's components) on the first device.
    """
    stacks = [module for module in model.modules() if _is_text_stack(module)]
    layers = max((len(getattr(stack, "layers")) for stack in stacks), default=0)  # noqa: B009
    placement: dict[str, Any] = {}

    def visit(module: nn.Module, prefix: str) -> None:
        stack = _is_text_stack(module)
        for name, child in module.named_children():
            full = prefix + name
            if stack and isinstance(child, nn.ModuleList):
                for index in range(len(child)):
                    placement[f"{full}.{index}"] = layer_device(
                        index, layers, devices, first_layers
                    )
            elif _holds_text_stack(child):
                if any(True for _ in child.parameters(recurse=False)) or any(
                    True for _ in child.buffers(recurse=False)
                ):
                    raise ValueError(f"{full} holds tensors beside its text stack")
                visit(child, full + ".")
            elif stack and name == "norm":
                placement[full] = devices[-1]
            else:
                placement[full] = devices[0]

    visit(model, "")
    return placement


def uncovered(names: Iterable[str], placement: Mapping[str, Any]) -> list[str]:
    """The tensor names that no entry of ``placement`` covers."""
    keys = list(placement)
    return [
        name
        for name in names
        if not any(name == key or name.startswith(key + ".") for key in keys)
    ]


def tensor_names(model: nn.Module) -> list[str]:
    return [
        *(name for name, _ in model.named_parameters(remove_duplicate=False)),
        *(name for name, _ in model.named_buffers(remove_duplicate=False)),
    ]


def bytes_per_device(
    model: nn.Module, placement: Mapping[str, Any], element_size: int
) -> dict[str, int]:
    """The bytes of the model's floating-point parameters and buffers on each
    device of ``placement``, each tensor counted once (tied ones once), at
    ``element_size`` bytes per element; other tensors at their own size."""
    totals: dict[str, int] = {}
    seen: set[int] = set()
    tensors = [
        *model.named_parameters(remove_duplicate=False),
        *model.named_buffers(remove_duplicate=False),
    ]
    for name, tensor in tensors:
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        (device,) = {
            str(placement[key])
            for key in placement
            if name == key or name.startswith(key + ".")
        } or {"uncovered"}
        size = element_size if tensor.is_floating_point() else tensor.element_size()
        totals[device] = totals.get(device, 0) + tensor.numel() * size
    return totals


def on_devices(
    placement: Mapping[str, str], labels: Sequence[str], devices: Sequence[Any]
) -> dict[str, Any]:
    """A placement by device label (:func:`device_labels`) as the devices
    to load on."""
    return {name: devices[labels.index(label)] for name, label in placement.items()}


def _as_device(device: Any) -> torch.device:
    return (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )


def check_placed(model: nn.Module, planned: Mapping[str, Any]) -> None:
    """Every parameter and buffer of the loaded model is on the device that
    ``planned`` (a ``device_map``) gives its module.

    Raises:
        SystemExit: Otherwise.
    """
    tensors = [
        *model.named_parameters(remove_duplicate=False),
        *model.named_buffers(remove_duplicate=False),
    ]
    misplaced = []
    for name, tensor in tensors:
        keys = [key for key in planned if name == key or name.startswith(key + ".")]
        if not keys:
            misplaced.append(f"{name}: not in the device map")
            continue
        wanted = _as_device(planned[max(keys, key=len)])
        if tensor.device != wanted:
            misplaced.append(f"{name}: {tensor.device}, planned {wanted}")
    if misplaced:
        raise SystemExit(f"the model is not placed as planned: {misplaced[:5]}")


def implementation_in_effect(model: nn.Module) -> dict[str, str]:
    """The attention and experts implementations the model's text layers
    run: the ``_attn_implementation`` and ``_experts_implementation`` of the
    configurations its text attention and experts modules read at each call
    (transformers' dispatch raises on an unknown name, so these are what
    runs).

    Raises:
        SystemExit: If the model has no such module, or its modules run more
            than one implementation.
    """
    from transformers.models.diffusion_gemma import modeling_diffusion_gemma as m

    attention_classes = (
        m.DiffusionGemmaEncoderTextAttention,
        m.DiffusionGemmaDecoderTextAttention,
    )
    found: dict[str, set[Any]] = {"attention": set(), "experts": set()}
    for module in model.modules():
        if isinstance(module, attention_classes):
            found["attention"].add(module.config._attn_implementation)
        elif isinstance(module, m.DiffusionGemmaTextExperts):
            # transformers' experts decorator sets the module's configuration.
            config: Any = vars(module)["config"]
            found["experts"].add(config._experts_implementation)
    result: dict[str, str] = {}
    for kind, values in found.items():
        if len(values) != 1 or not isinstance(next(iter(values)), str):
            raise SystemExit(f"the model's text layers run the {kind} {values}")
        result[kind] = next(iter(values))
    return result


class PeakMemory:
    """The largest memory allocated by tensors on each GPU (``None`` for the
    CPU), per segment of the run (:meth:`segment`) and over every segment
    since construction (the scripts construct it before loading the model,
    so the loading is the first segment), by device label."""

    def __init__(self, devices: Sequence[Any]) -> None:
        self.devices = list(devices)
        self.labels = device_labels(len(devices))
        self.overall: dict[str, int | None] = {
            label: None if str(device) == "cpu" else 0
            for label, device in zip(self.labels, self.devices, strict=True)
        }
        if any(str(device) != "cpu" for device in self.devices):
            # Resetting the statistics needs CUDA initialised; it is not
            # before the model is loaded.
            torch.cuda.init()
        self.reset()

    def reset(self) -> None:
        for device in self.devices:
            if str(device) != "cpu":
                torch.cuda.reset_peak_memory_stats(device)

    def segment(self) -> dict[str, int | None]:
        """The peaks since the last segment (or the start), then reset."""
        peaks: dict[str, int | None] = {}
        for label, device in zip(self.labels, self.devices, strict=True):
            if str(device) == "cpu":
                peaks[label] = None
                continue
            peak = int(torch.cuda.max_memory_allocated(device))
            peaks[label] = peak
            self.overall[label] = max(self.overall[label] or 0, peak)
        self.reset()
        return peaks


PORT_TO_PUBLISHER = (
    ("network.encoder.", "model.encoder.language_model."),
    ("network.decoder.", "model.decoder."),
    ("network.lm_head", "lm_head"),
)


def placement_differences(
    port: Mapping[str, Any], publisher: Mapping[str, Any]
) -> list[str]:
    """The port's modules placed on another device than the publisher's
    module of the same weights (the names translated), and the publisher's
    text modules without a port counterpart."""
    translated: dict[str, str] = {}
    differences = []
    for name, device in port.items():
        for ours, theirs in PORT_TO_PUBLISHER:
            if name.startswith(ours) or name == ours.rstrip("."):
                other = theirs + name[len(ours) :]
                translated[other] = name
                if other not in publisher:
                    differences.append(f"{name}: no publisher module {other}")
                elif str(publisher[other]) != str(device):
                    differences.append(
                        f"{name}: {device}, the publisher's {other}: {publisher[other]}"
                    )
    for name in publisher:
        text = name.startswith(("model.decoder.", "model.encoder.language_model."))
        if (text or name == "lm_head") and name not in translated:
            differences.append(f"{name}: no port module")
    return differences


# --- tensors ------------------------------------------------------------------

_BIT_TYPES = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def sha256(tensor: Tensor) -> str:
    """SHA-256 of the tensor's bytes (contiguous, on the CPU, in its dtype)."""
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(memoryview(data.numpy())).hexdigest()


def bit_equal(a: Tensor, b: Tensor) -> bool:
    """The same shape, dtype and bit pattern (``-0.0`` and ``0.0`` differ; a
    NaN equals only a NaN of the same bits)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    bits = _BIT_TYPES[a.element_size()]
    return torch.equal(a.contiguous().view(bits), b.contiguous().view(bits))


def nonfinite_kinds(tensor: Tensor) -> Tensor:
    """``int8`` of the tensor's shape: 0 finite, 1 NaN, 2 ``+inf``, 3 ``-inf``."""
    kinds = torch.zeros(tensor.shape, dtype=torch.int8, device=tensor.device)
    kinds[torch.isnan(tensor)] = 1
    kinds[torch.isposinf(tensor)] = 2
    kinds[torch.isneginf(tensor)] = 3
    return kinds


def softcap(hidden_logits: Tensor, cap: float) -> Tensor:
    """transformers' output path after the output layer: float32, divided by
    the cap, tanh, times the cap (the same operations in the same order)."""
    logits = hidden_logits.to(torch.float32)
    logits = logits / cap
    logits = torch.tanh(logits)
    return logits * cap


# The positions :func:`softcap_to_cpu` computes at a time (the memory plan
# counts the same).
SOFTCAP_CHUNK = 256


def softcap_to_cpu(raw: Tensor, cap: float, chunk: int = SOFTCAP_CHUNK) -> Tensor:
    """:func:`softcap` of ``raw`` ``[..., V]`` computed on ``raw``'s device,
    ``chunk`` rows (positions) at a time, into a float32 tensor on the CPU:
    the same operations entry by entry, so bitwise the whole tensor's
    result on that device, without its full-size temporaries there."""
    flat = raw.reshape(-1, raw.shape[-1])
    result = torch.empty(flat.shape, dtype=torch.float32)
    for start in range(0, flat.shape[0], chunk):
        result[start : start + chunk] = softcap(flat[start : start + chunk], cap).cpu()
    return result.reshape(raw.shape)


def summarise(logits: Tensor, seed: int = 0) -> dict[str, Any]:
    """A record of a ``[B, L, V]`` tensor small enough for JSON: its shape,
    dtype and SHA-256, the argmax at every position, the non-finite
    entries (their kinds' SHA-256, their number and the first 64), and the
    values at ``SAMPLES`` fixed coordinates."""
    batch, length, vocab = logits.shape
    generator = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, batch, (SAMPLES,), generator=generator)
    positions = torch.randint(0, length, (SAMPLES,), generator=generator)
    tokens = torch.randint(0, vocab, (SAMPLES,), generator=generator)
    values = logits[
        rows.to(logits.device), positions.to(logits.device), tokens.to(logits.device)
    ]
    kinds = nonfinite_kinds(logits)
    where = kinds.nonzero()
    return {
        "shape": list(logits.shape),
        "dtype": str(logits.dtype).removeprefix("torch."),
        "sha256": sha256(logits),
        "argmax": logits.argmax(-1).cpu().tolist(),
        "nonfinite": {
            "sha256": sha256(kinds),
            "count": int(where.shape[0]),
            "first": [
                [*index, int(kinds[tuple(index)])] for index in where[:64].tolist()
            ],
        },
        "samples": [
            [int(b), int(p), int(v), float(x)]
            for b, p, v, x in zip(
                rows.tolist(),
                positions.tolist(),
                tokens.tolist(),
                values.float().cpu().tolist(),
                strict=True,
            )
        ],
    }


def _exponent_histogram(differences: Tensor) -> dict[str, int]:
    """Counts of the non-zero absolute differences by binary exponent: the
    key ``e`` counts the differences in ``[2^(e-1), 2^e)``; ``"zero"`` counts
    the exact zeros."""
    counts: dict[str, int] = {"zero": int((differences == 0).sum())}
    nonzero = differences[differences != 0]
    if nonzero.numel():
        _, exponents = torch.frexp(nonzero)
        values, numbers = torch.unique(exponents, return_counts=True)
        for value, number in zip(values.tolist(), numbers.tolist(), strict=True):
            counts[str(int(value))] = int(number)
    return counts


def total_variation(
    reference: Tensor, port: Tensor, temperature: float, chunk: int = 64
) -> float:
    """The largest total variation distance, over the positions whose logits
    are finite on both sides, between the softmax of each side's logits
    divided by ``temperature`` (computed in float32, ``chunk`` positions at a
    time); 0 when no position is finite on both."""
    a = reference.reshape(-1, reference.shape[-1])
    b = port.reshape(-1, port.shape[-1])
    largest = 0.0
    for start in range(0, a.shape[0], chunk):
        x = a[start : start + chunk].to(torch.float32)
        y = b[start : start + chunk].to(torch.float32)
        finite = torch.isfinite(x).all(-1) & torch.isfinite(y).all(-1)
        if not bool(finite.any()):
            continue
        p = torch.softmax(x[finite] / temperature, dim=-1)
        q = torch.softmax(y[finite] / temperature, dim=-1)
        largest = max(largest, float(0.5 * (p - q).abs().sum(-1).max()))
    return largest


def compare_tensors(reference: Tensor, port: Tensor, chunk: int = 64) -> dict[str, Any]:
    """The metrics of a port tensor ``[B, L, V]`` against the reference,
    computed ``chunk`` positions at a time on the tensors' device (the
    scripts pass CPU tensors).

    ``bit_equal``; ``nonfinite_positions_equal`` (the same NaN, ``+inf`` and
    ``-inf`` at the same entries); over the entries finite on both sides,
    ``max_abs_diff`` (with its first ``[b, position, id]``), ``mean_abs_diff``
    and the exponent histogram of the differences; ``fraction_differing``
    (the entries whose bits differ, over all entries); ``argmax_agreement``
    (the positions with the same argmax, over all positions) and the first
    position that differs; ``max_abs_reference`` and ``max_relative_diff``
    (the largest difference over the reference's largest finite magnitude);
    ``max_tv_t<temperature>`` (:func:`total_variation`). Shapes or dtypes
    that differ give only those two fields.
    """
    result: dict[str, Any] = {
        "shape_equal": list(reference.shape) == list(port.shape),
        "dtype_equal": reference.dtype == port.dtype,
    }
    if not (result["shape_equal"] and result["dtype_equal"]):
        return result
    vocab = reference.shape[-1]
    a = reference.reshape(-1, vocab)
    b = port.reshape(-1, vocab)
    bits = _BIT_TYPES[reference.element_size()]
    rows = a.shape[0]
    bit_same = kinds_same = True
    count = differing = agreeing = 0
    total = 0.0
    # Below any difference, so that the first chunk with a finite entry sets
    # it, and a later chunk only with a strictly larger difference.
    maximum = -1.0
    largest = 0.0
    maximum_at = 0
    first_argmax: int | None = None
    histogram: dict[str, int] = {"zero": 0}
    tv = dict.fromkeys(TV_TEMPERATURES, 0.0)
    for start in range(0, rows, chunk):
        x = a[start : start + chunk]
        y = b[start : start + chunk]
        x_bits = x.contiguous().view(bits)
        y_bits = y.contiguous().view(bits)
        bit_same = bit_same and torch.equal(x_bits, y_bits)
        differing += int((x_bits != y_bits).sum())
        x_kinds = nonfinite_kinds(x)
        kinds_same = kinds_same and torch.equal(x_kinds, nonfinite_kinds(y))
        finite = (x_kinds == 0) & torch.isfinite(y)
        found = int(finite.sum())
        differences = torch.where(
            finite, (x.float() - y.float()).abs(), torch.zeros((), device=y.device)
        )
        if found:
            count += found
            total += float(differences.sum(dtype=torch.float64))
            here = float(differences.max())
            if here > maximum:
                maximum = here
                maximum_at = start * vocab + int(differences.argmax())
            largest = max(
                largest, float(torch.where(finite, x.float().abs(), 0.0).max())
            )
            for key, number in _exponent_histogram(differences[finite]).items():
                histogram[key] = histogram.get(key, 0) + number
        agree = x.argmax(-1) == y.argmax(-1)
        agreeing += int(agree.sum())
        if first_argmax is None and not bool(agree.all()):
            first_argmax = start + int((~agree).nonzero()[0, 0])
        for temperature in TV_TEMPERATURES:
            tv[temperature] = max(
                tv[temperature], total_variation(x, y, temperature, chunk=chunk)
            )
    length = reference.shape[-2]
    maximum = max(maximum, 0.0)
    result.update(
        bit_equal=bit_same,
        nonfinite_positions_equal=kinds_same,
        max_abs_diff=maximum,
        max_abs_diff_at=[
            maximum_at // (length * vocab),
            maximum_at // vocab % length,
            maximum_at % vocab,
        ],
        mean_abs_diff=total / count if count else 0.0,
        finite_entries=count,
        fraction_differing=differing / reference.numel(),
        argmax_agreement=agreeing / rows,
        first_argmax_difference=None
        if first_argmax is None
        else [first_argmax // length, first_argmax % length],
        max_abs_reference=largest,
        max_relative_diff=maximum / largest if largest > 0 else 0.0,
        histogram={
            "zero": histogram.pop("zero"),
            **dict(sorted(histogram.items(), key=lambda item: int(item[0]))),
        },
    )
    for temperature in TV_TEMPERATURES:
        result[f"max_tv_t{temperature}"] = tv[temperature]
    return result


def compare_summaries(reference: Mapping[str, Any], port: Tensor) -> dict[str, Any]:
    """What can be said of a port tensor against a reference kept only as a
    summary (:func:`summarise`): shapes, dtype, bitwise equality (by the
    SHA-256), the non-finite entries (by their SHA-256), the argmax
    agreement, and the largest difference at the sampled coordinates."""
    result: dict[str, Any] = {
        "shape_equal": reference["shape"] == list(port.shape),
        "dtype_equal": reference["dtype"] == str(port.dtype).removeprefix("torch."),
        "from_summary": True,
    }
    if not (result["shape_equal"] and result["dtype_equal"]):
        return result
    result["bit_equal"] = reference["sha256"] == sha256(port)
    result["nonfinite_positions_equal"] = reference["nonfinite"]["sha256"] == sha256(
        nonfinite_kinds(port)
    )
    expected = torch.tensor(reference["argmax"])
    agree = expected == port.argmax(-1).cpu()
    first = (~agree).nonzero()
    result["argmax_agreement"] = float(agree.float().mean())
    result["first_argmax_difference"] = first[0].tolist() if first.shape[0] else None
    result["max_abs_diff_at_samples"] = max(
        abs(float(port[b, p, v]) - x) for b, p, v, x in reference["samples"]
    )
    return result


# --- the criterion ------------------------------------------------------------

KINDS = ("canvas", "clean")
# The metrics a criterion may bound, and in which direction.
BOUNDS: dict[str, str] = {
    "max_abs_diff": "le",
    "max_relative_diff": "le",
    "mean_abs_diff": "le",
    "fraction_differing": "le",
    "argmax_agreement": "ge",
    **{f"max_tv_t{temperature}": "le" for temperature in TV_TEMPERATURES},
}


@dataclasses.dataclass(frozen=True)
class Criterion:
    """The criterion for window-active tensors, registered after the
    calibration: per kind of output (``canvas``, ``clean``), a bound on one
    or more metrics of :data:`BOUNDS`. Window-inactive tensors are always
    judged by bitwise equality, and every tensor needs the same shape and
    dtype and the same non-finite entries."""

    bounds: Mapping[str, Mapping[str, float]]

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "Criterion":
        """Read a criterion file.

        Raises:
            ValueError: If the schema is another, a kind is unknown or has no
                bound, or a metric is unknown or its bound not a finite
                number.
        """
        if value.get("schema") != SCHEMA:
            raise ValueError(f"the criterion's schema must be {SCHEMA}")
        window_active = value.get("window_active")
        if not isinstance(window_active, Mapping) or set(window_active) != set(KINDS):
            raise ValueError(f"the criterion bounds exactly the kinds {list(KINDS)}")
        bounds: dict[str, dict[str, float]] = {}
        for kind, metrics in window_active.items():
            if not isinstance(metrics, Mapping) or not metrics:
                raise ValueError(f"the criterion has no bound for {kind}")
            bounds[kind] = {}
            for metric, bound in metrics.items():
                if metric not in BOUNDS:
                    raise ValueError(f"unknown metric {metric!r} for {kind}")
                if isinstance(bound, bool) or not isinstance(bound, int | float):
                    raise ValueError(
                        f"the bound of {metric} for {kind} is not a number"
                    )
                if not math.isfinite(bound):
                    raise ValueError(f"the bound of {metric} for {kind} is not finite")
                bounds[kind][metric] = float(bound)
        return cls(bounds)


def judge_tensor(
    metrics: Mapping[str, Any], kind: str, active: bool, criterion: Criterion | None
) -> dict[str, Any]:
    """The verdict on one compared tensor: ``pass`` or ``fail``, with the
    reasons of a failure. Without ``criterion``, a window-active tensor has
    no verdict (``None``)."""
    reasons = []
    for field in ("shape_equal", "dtype_equal", "nonfinite_positions_equal"):
        if not metrics.get(field, False):
            reasons.append(f"{field} is false")
    if reasons:
        return {"verdict": "fail", "reasons": reasons}
    if not active:
        if metrics["bit_equal"]:
            return {"verdict": "pass", "reasons": []}
        return {"verdict": "fail", "reasons": ["not bit for bit equal"]}
    if criterion is None:
        return {"verdict": None, "reasons": ["no criterion"]}
    for metric, bound in criterion.bounds[kind].items():
        value = metrics.get(metric)
        if value is None:
            reasons.append(f"{metric} was not measured")
        elif BOUNDS[metric] == "le" and not value <= bound:
            reasons.append(f"{metric} = {value} > {bound}")
        elif BOUNDS[metric] == "ge" and not value >= bound:
            reasons.append(f"{metric} = {value} < {bound}")
    return {"verdict": "fail" if reasons else "pass", "reasons": reasons}


def first_differing_index(a: Sequence[Any], b: Sequence[Any]) -> int | None:
    """The first index where ``a`` and ``b`` differ, the end of the shorter
    when one is a prefix of the other, or ``None`` when they are equal."""
    for index, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def judge_generation(
    reference_tokens: Sequence[Sequence[int]],
    port_tokens: Sequence[Sequence[int]],
    reference_nfe: int,
    port_nfe: int,
    active: bool,
) -> dict[str, Any]:
    """Token equality and the number of calls of one run, with the first
    differing ``[row, position]`` and, when the batch size or a row's width
    differs, both shapes (a row's width per row). Inside the window the
    verdict is ``pass`` when both are equal, else ``fail``; beyond it the run
    is an observation (no verdict)."""
    reference = [list(map(int, row)) for row in reference_tokens]
    port = [list(map(int, row)) for row in port_tokens]
    equal = reference == port
    first = None
    if not equal:
        for row in range(max(len(reference), len(port))):
            if row >= len(reference) or row >= len(port):
                first = [row, 0]
                break
            position = first_differing_index(reference[row], port[row])
            if position is not None:
                first = [row, position]
                break
    record: dict[str, Any] = {
        "tokens_equal": equal,
        "first_difference": first,
        "nfe_equal": reference_nfe == port_nfe,
    }
    shapes = {
        "reference": [len(row) for row in reference],
        "port": [len(row) for row in port],
    }
    if shapes["reference"] != shapes["port"]:
        record["shapes"] = shapes
    if active:
        record.update(role="observation", verdict=None)
    else:
        record.update(
            role="judged",
            verdict="pass" if equal and reference_nfe == port_nfe else "fail",
        )
    return record


def item_verdict(
    metrics: Mapping[str, Any],
    kind: str,
    active: bool,
    form: str,
    criterion: Criterion | None,
) -> dict[str, Any]:
    """The role and verdict of one compared output of the comparison.

    A saved reference tensor that could not be recomputed (its SHA-256 not
    reproduced) fails, in either form. Otherwise the cached form is judged
    (:func:`judge_tensor`); the uncached form is an observation, with the
    verdict it would have; and a window-active output kept only as a
    summary is an observation (its numerical difference cannot be bounded),
    unless its shape, dtype or non-finite positions differ, which fails."""
    if metrics.get("reconstruction_failed"):
        return {
            "role": "judged",
            "verdict": "fail",
            "reasons": ["the saved reference tensor did not reconstruct its SHA-256"],
        }
    verdict = judge_tensor(metrics, kind, active, criterion)
    if form != "cached":
        return {"role": "observation", "verdict": None, "would_be": verdict}
    if active and metrics.get("from_summary"):
        structural = [
            f"{field} is false"
            for field in ("shape_equal", "dtype_equal", "nonfinite_positions_equal")
            if not metrics.get(field, False)
        ]
        if structural:
            return {"role": "judged", "verdict": "fail", "reasons": structural}
        return {
            "role": "observation",
            "verdict": None,
            "reasons": ["a window-active output kept as a summary only"],
        }
    return {"role": "judged", **verdict}


def criterion_template(calibration: Mapping[str, Any]) -> dict[str, Any]:
    """A criterion file to fill in from a calibration record: for each kind,
    each boundable metric's extreme over the calibration's window-active
    tensors of the cached form (the largest for an upper bound, the smallest
    for a lower one), as ``observed``, and its bound left ``null``."""
    template: dict[str, Any] = {"schema": SCHEMA, "window_active": {}}
    for kind in KINDS:
        values: dict[str, list[float]] = {metric: [] for metric in BOUNDS}
        for item in calibration["tensors"]:
            if (
                item["kind"] != kind
                or not item["window_active"]
                or item["form"] != "cached"
            ):
                continue
            for metric in BOUNDS:
                if metric in item["metrics"]:
                    values[metric].append(float(item["metrics"][metric]))
        template["window_active"][kind] = {
            metric: {
                "observed": (max if BOUNDS[metric] == "le" else min)(found)
                if found
                else None,
                "bound": None,
            }
            for metric, found in values.items()
        }
    return template


def summary_of(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The overall verdict: ``fail`` if a judged item failed, ``pass`` if every
    judged item passed, with the counts."""
    verdicts = [item["verdict"] for item in items if item.get("verdict") is not None]
    failed = sum(verdict == "fail" for verdict in verdicts)
    return {
        "judged": len(verdicts),
        "passed": len(verdicts) - failed,
        "failed": failed,
        "observations": len(items) - len(verdicts),
        "verdict": "fail" if failed else ("pass" if verdicts else None),
    }


# --- records ------------------------------------------------------------------

_TENSOR_ITEM = {
    "case": str,
    "set": str,
    "call": str,
    "output": str,
    "kind": str,
    "form": str,
    "clean_length": int,
    "window_active": bool,
    "metrics": dict,
}
_GENERATION_ITEM = {
    "case": str,
    "seed": int,
    "form": str,
    "window_active": bool,
    "tokens_equal": bool,
    "nfe": dict,
    "role": str,
}


def _check_items(items: object, fields: Mapping[str, type], what: str) -> None:
    if not isinstance(items, list):
        raise ValueError(f"{what} must be a list")
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"an item of {what} is not an object")
        for field, kind in fields.items():
            if field not in item:
                raise ValueError(f"an item of {what} has no {field}")
            if not isinstance(item[field], kind) or (
                kind is int and isinstance(item[field], bool)
            ):
                raise ValueError(f"{field} of an item of {what} is not {kind.__name__}")


def check_result(result: Mapping[str, Any]) -> None:
    """The schema of a calibration or comparison record.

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
        "tensors",
    ):
        if field not in result:
            raise ValueError(f"the record has no {field}")
    if result["schema"] != SCHEMA:
        raise ValueError(f"the record's schema must be {SCHEMA}")
    if result["kind"] not in ("calibration", "comparison"):
        raise ValueError(f"unknown record kind {result['kind']!r}")
    _check_items(result["tensors"], _TENSOR_ITEM, "tensors")
    for item in result["tensors"]:
        if item["kind"] not in KINDS or item["form"] not in FORMS:
            raise ValueError("an item of tensors has an unknown kind or form")
        if item["set"] != (
            "calibration" if result["kind"] == "calibration" else "judged"
        ):
            raise ValueError(f"the {result['kind']} record holds a {item['set']} case")
    if result["kind"] == "comparison":
        for field in ("criterion", "generation", "summary"):
            if field not in result:
                raise ValueError(f"the comparison has no {field}")
        _check_items(result["generation"], _GENERATION_ITEM, "generation")
        for item in [*result["tensors"], *result["generation"]]:
            if item.get("verdict") not in ("pass", "fail", None):
                raise ValueError(f"unknown verdict {item.get('verdict')!r}")


def write_json(path: Path, value: Any) -> None:
    """Write ``value`` as JSON through a temporary file and a rename; the
    innermost lists of numbers on one line each."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=1)
    text = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: re.sub(r"\s+", "", m.group()), text)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(text + "\n")
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# --- guards and the environment -----------------------------------------------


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


def check_committed(path: Path) -> str:
    """The SHA-256 of a file that git tracks, unchanged since the commit.

    Raises:
        SystemExit: If it is not tracked or has changes.
    """
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT):
        raise SystemExit(f"{path} is not in the repository")
    relative = str(resolved.relative_to(ROOT))
    if _git("ls-files", "--error-unmatch", "--", relative).returncode != 0:
        raise SystemExit(f"{relative} is not committed")
    if _git("status", "--porcelain", "--", relative).stdout.strip():
        raise SystemExit(f"{relative} has changes that are not committed")
    return file_sha256(resolved)


def check_output(path: Path) -> Path:
    """An output directory that is new or empty, and outside the repository
    or ignored by git.

    Raises:
        SystemExit: Otherwise.
    """
    resolved = path.resolve()
    if resolved.is_relative_to(ROOT):
        relative = str(resolved.relative_to(ROOT))
        if _git("check-ignore", "-q", "--", relative).returncode != 0:
            raise SystemExit(f"{relative} is in the repository and not ignored by git")
    if resolved.exists() and any(resolved.iterdir()):
        raise SystemExit(f"{path} is not empty; give a new directory")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def torch_settings() -> dict[str, Any]:
    """The process-wide settings that can change the kernels and their
    results, as they are when read."""
    return {
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_bf16_reduced_precision_reduction": (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
        "matmul_allow_fp16_reduced_precision_reduction": (
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        ),
        "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math_sdp": torch.backends.cuda.math_sdp_enabled(),
        "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def set_torch_settings() -> None:
    """The settings both sides use: no TF32 (it changes float32 matmuls
    only), everything else at torch's defaults."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def device_labels(count: int) -> list[str]:
    """Names of the visible devices by their order (records hold these, not
    device numbers)."""
    names = ("first", "second", "third", "fourth")
    return [names[i] if i < len(names) else f"device-{i + 1}" for i in range(count)]


# The fields of :func:`environment` that two runs must share.
ENVIRONMENT_FIELDS = (
    "versions",
    "cpu_capability",
    "devices",
    "device_kinds",
    "cuda",
    "cudnn",
)


def environment(devices: Sequence[Any]) -> dict[str, Any]:
    """The library versions and the kinds of the devices used, named by
    their order (:func:`device_labels`): ``cpu`` or the GPU's model, for a
    device given as an index, ``cuda:<index>`` or a ``torch.device``. CUDA
    and cuDNN versions are recorded when a GPU is used (``None``
    otherwise). No host name, path or device number."""
    versions: dict[str, Any] = {"python": platform.python_version()}
    for name in (
        "dlmkit",
        "torch",
        "transformers",
        "safetensors",
        "tokenizers",
        "accelerate",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    labels = device_labels(len(devices))
    kinds: dict[str, str] = {}
    for label, device in zip(labels, devices, strict=True):
        cpu = str(device) == "cpu"
        kinds[label] = "cpu" if cpu else torch.cuda.get_device_name(device)
    gpu = any(kind != "cpu" for kind in kinds.values())
    return {
        "versions": versions,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "devices": labels,
        "device_kinds": kinds,
        "cuda": torch.version.cuda if gpu else None,
        "cudnn": torch.backends.cudnn.version() if gpu else None,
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


def check_offline() -> None:
    """Refuse to run against the Hub without ``HF_HUB_OFFLINE=1``.

    Raises:
        SystemExit: If it is not set.
    """
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise SystemExit(
            "set HF_HUB_OFFLINE=1: the commands read the local Hub cache only"
        )


def check_weights(resolve: Callable[[str], Path]) -> dict[str, Any]:
    """The pinned safetensors files: each resolved by ``resolve`` (a file
    name to its path in the Hub cache) to a blob named by its pinned SHA-256
    and of its pinned size. The content is not hashed again: the cache's
    blob name is taken as the file's SHA-256.

    Raises:
        SystemExit: If a file is another.
    """
    found = {}
    for name, (digest, size) in WEIGHT_FILES.items():
        path = resolve(name).resolve()
        if path.name != digest or path.stat().st_size != size:
            raise SystemExit(f"{name} is not the pinned file ({digest}, {size} bytes)")
        found[name] = {"sha256": digest, "size": size}
    return found


def print_progress(*values: object) -> None:
    print(*values, flush=True)
