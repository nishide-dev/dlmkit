"""The fixed inputs, the registry, the recording helpers, the guards and the
judgement of the comparison of DLMKit's Nemotron-Labs-Sigma port
(``NemotronLabsSigmaModel`` bound to its method, and
``NemotronSigmaSampler``) with the publisher's code on the published weights
of ``nvidia/Nemotron-Labs-Sigma-8B-instruct`` and
``nvidia/Nemotron-Labs-Sigma-distill-8B-nfe4``
(``generate_sigma_8b_references.py`` and ``compare_sigma_8b.py``).

Read by both sides: the reference script, which runs the publisher's code in
a throwaway environment, and the comparison script, in this repository's
environment. It imports only torch, safetensors, the standard library and
modules of this directory that do the same, so that it loads in both. It
holds none of the publisher's code and loads no weights.

The judgement. The publisher's code is the reference. Every registered item
is judged by equality with no tolerance: tensors by their shape, dtype and
the SHA-256 of their bytes; ids, counts and layouts exactly. The items come
from the registry below, not from the records: material that is missing,
extra or malformed on either side fails its item. An item is ``pass``,
``fail`` or ``inconclusive`` (the device ran out of memory on a side in the
item's material, or the publisher's routine did not reproduce itself in its
determinism probe). The overall verdict is ``fail`` if any judged item
fails, else ``inconclusive`` if any is inconclusive, else ``pass`` when the
number of judged items is the registered total.
"""

import contextlib
import dataclasses
import functools
import gc
import importlib.metadata
import json
import math
import platform
import subprocess
import tomllib
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, TypeGuard
from unittest import mock

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import Tensor

import dlmkit
from tests.models.ports import diffusion_gemma_validation as common
from tests.models.ports import flung_validation as generic
from tests.models.ports import sigma_cases as cases
from tests.models.ports.registered_records import (
    Identity,
    is_commit,
    registered_reference,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

SCHEMA = 2
NAME = "nemotron-labs-sigma-8b"

# --- the checkpoints ---------------------------------------------------------

CODE_FILES = (
    "configuration_nemotron_labs_sigma.py",
    "modeling_nemotron_labs_sigma.py",
)
# The publisher's code files, the same in both repositories.
CODE_SHA256 = {
    "configuration_nemotron_labs_sigma.py": (
        "1da65f46dc78164da6e95481b17ce370f8487d1ebc82751c1e47d8b047e609ad"
    ),
    "modeling_nemotron_labs_sigma.py": (
        "6307a1ff5904237629401e5abaa27b2a9fd21cffb7a86cffe0c7e39eafd048e3"
    ),
}


@dataclasses.dataclass(frozen=True)
class Checkpoint:
    """A published checkpoint of the comparison: its key in the records,
    its known checkpoint's name, its repository and pinned revision, the
    SHA-256 and size of each weight shard (the Hub's LFS records, checked
    against the downloaded files), the SHA-256 of every other file the
    publisher's side reads (the port's side reads the same files but the
    code), whether a conversational prompt takes its chat template, and
    whether it is distilled."""

    key: str
    name: str
    repository: str
    revision: str
    shards: Mapping[str, tuple[str, int]]
    files: Mapping[str, str]
    chat: bool
    distilled: bool

    @property
    def port_files(self) -> dict[str, str]:
        return {
            name: digest
            for name, digest in self.files.items()
            if name not in CODE_SHA256
        }


INSTRUCT = Checkpoint(
    key="instruct",
    name="nemotron-labs-sigma-8b-instruct",
    repository="nvidia/Nemotron-Labs-Sigma-8B-instruct",
    revision="cd032e1bb5e3890d285b0e30ea189ebd1f889f12",
    shards={
        "model-00001-of-00004.safetensors": (
            "a53b30243feaa3d9c47fce02f681a9fae199d3070dbc717611d728bccad00356",
            5318535320,
        ),
        "model-00002-of-00004.safetensors": (
            "e42d46b790bfb1f91b9f648da92c71278a4e160d223303a54090cce2da2edc12",
            5352158064,
        ),
        "model-00003-of-00004.safetensors": (
            "94e8acca75789b4d91d8dd2b4f37cdd13de91f9df405f65a463e753cf11a531e",
            5234709096,
        ),
        "model-00004-of-00004.safetensors": (
            "4f1b7be7f114e9e04ee273cb53437046d2820452f0f05e7c17bde04fc9ace365",
            1082917720,
        ),
    },
    files={
        **CODE_SHA256,
        "config.json": (
            "6e3d0db4867c9ed28a31672da183baae044aa0395706b7f572e26bfe5b1576c8"
        ),
        "generation_config.json": (
            "99e4903f2d09650aff58f7956df53acea6f683e876b5ba58c3aff48fe23bc313"
        ),
        "model.safetensors.index.json": (
            "19a40cd92787d13729644ebb96fa1d3a131109ce744fe411e46f4d7d7e021c10"
        ),
        "special_tokens_map.json": (
            "e3a4f63da745f02317a45e00e6476c17fc66ac41faf14bb1b0be1f3211b0ca53"
        ),
        "tokenizer.json": (
            "c6021eb6847e682f89aa52d5eb6e8c7d902a23acfc8137e25211cf84828f1592"
        ),
        "tokenizer_config.json": (
            "3d568e506d0905285ae90a3fdd1482be7b6d0bf0b8ca9514d75dad4257b0827a"
        ),
        "chat_template.jinja": (
            "ab7813c3abdd9cb655905a410728b26c7884eca45ddfab8d9f931553485a7862"
        ),
    },
    chat=True,
    distilled=False,
)
DISTILLED = Checkpoint(
    key="distilled",
    name="nemotron-labs-sigma-distill-8b-nfe4",
    repository="nvidia/Nemotron-Labs-Sigma-distill-8B-nfe4",
    revision="a0d7c889d6087e293857748b5a18c7ce37ed2f10",
    shards={
        "model-00001-of-00004.safetensors": (
            "8c619d8b892f31d2d9491316ce80b3abbc850b00387e07bb17d60f153250a996",
            5318535320,
        ),
        "model-00002-of-00004.safetensors": (
            "95c1a86c6954a15e51ea158cdd5131e0faebacdcbec5b38c702e57cf45d22f41",
            5352158064,
        ),
        "model-00003-of-00004.safetensors": (
            "a53bcc0d55d23e1c4d4dfaaa9d8d4a9094b1b7d8b50c9c247317d31de2cd6e32",
            5234709096,
        ),
        "model-00004-of-00004.safetensors": (
            "4fb6e41d8696a720e131348caf63838e2ad824be9b937f0233e8143a39b8193b",
            2156659640,
        ),
    },
    files={
        **CODE_SHA256,
        "config.json": (
            "6c905764d0bf12fdd7de6a72926accc5a26990c60d4c770d0f52674be435084b"
        ),
        "generation_config.json": (
            "ce9f7fcaa8fade226dab7ee0e974c4e01b86c12c874b6182d9747809520a53c8"
        ),
        "model.safetensors.index.json": (
            "5d78c60a13ee8bd974c22b8f8f44aa1a143a5a6b2c319a4dadc0bb638d3c22a6"
        ),
        "special_tokens_map.json": (
            "6fa06efa2785e450051989a6f8fb4416b10149ded485ddd3f127a40734f5cfd0"
        ),
        "tokenizer.json": (
            "3277c00fe5fb3963b3cb7c07b7f183722d2af4d775a4aea7cfb3684d7cccbc2f"
        ),
        "tokenizer_config.json": (
            "282733babeb4f94dd3cbf4a680b7498f971d36e1cbb335339cc161c052f0448a"
        ),
    },
    chat=False,
    distilled=True,
)
CHECKPOINTS = (INSTRUCT, DISTILLED)
CHECKPOINT_KEYS = {checkpoint.key: checkpoint for checkpoint in CHECKPOINTS}

# The tensors the port loads of each published checkpoint (all the
# published ones but the noise schedule's increments, and the distilled
# checkpoint's autoregressive head), by their published names: their number
# and the SHA-256 of their sorted list (:func:`material_digest`), from the
# pinned shard indices. The publisher's loaded model holds exactly these and
# the ignored ones (its state dict's names are the index's).
PUBLISHED_TENSORS = 314
PORT_TENSOR_NAMES = {
    False: "0c3aef1fa26d3f7b5ba011f4f39d86298db27782b19d3cb310c82005fac07bec",
    True: "feff40ae8634cb4bc456cfe55b41ee85b062814dadb9f6ca2db6c8af70a74979",
}
"""The digest of the port's tensor names, by tiny mode (the same for both
checkpoints)."""
IGNORED_TENSORS = {
    "instruct": frozenset({"noise_schedule.increment_values"}),
    "distilled": frozenset({"noise_schedule.increment_values", "ar_head.weight"}),
}

# --- the prompts --------------------------------------------------------------

CHAT_TEXT = (
    "Explain how a refrigerator keeps food cold, in about two hundred words, "
    "for a reader with no background in physics."
)
CODE_TEXT = (
    "def merge_intervals(intervals: list[tuple[int, int]]) -> "
    "list[tuple[int, int]]:\n"
    '    """Merge overlapping closed intervals and return them sorted by '
    "their start.\n"
    "\n"
    "    >>> merge_intervals([(5, 7), (1, 3), (2, 4)])\n"
    "    [(1, 4), (5, 7)]\n"
    '    """\n'
)


@dataclasses.dataclass(frozen=True)
class Prompt:
    """A fixed prompt. A conversational prompt takes the chat template of a
    checkpoint whose model card uses one (the Instruct model: a system
    message with empty content, the text as the user's message, the
    generation prompt, ``enable_thinking=False``, then the tokenizer on the
    rendered text). Every other prompt is the tokenizer on the text with its
    defaults, as the Instruct model card passes a code-completion prompt and
    the distilled model card passes any prompt."""

    name: str
    text: str
    conversational: bool


PROMPTS = (Prompt("chat", CHAT_TEXT, True), Prompt("code", CODE_TEXT, False))
PROMPT_NAMES = {prompt.name: prompt for prompt in PROMPTS}


class Words(Protocol):
    """What the commands need of a tokenizer."""

    def chat(self, text: str) -> list[int]:
        """The ids of the one-turn chat prompt of ``text``."""
        ...

    def plain(self, text: str) -> list[int]:
        """The ids of ``text`` with the tokenizer's defaults (the special
        tokens it adds included)."""
        ...

    def raw(self, text: str) -> list[int]:
        """The ids of ``text`` without special tokens."""
        ...


class HubWords:
    """A transformers tokenizer behind :class:`Words`, used as the model
    cards use it."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def chat(self, text: str) -> list[int]:
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": ""}, {"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.plain(rendered)

    def plain(self, text: str) -> list[int]:
        return [int(i) for i in self.tokenizer(text)["input_ids"]]

    def raw(self, text: str) -> list[int]:
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return [int(i) for i in ids]


class TinyWords:
    """The stand-in tokenizer of the tiny checkpoints (synthetic): one id per
    byte, from 10 up within the vocabulary; a chat prompt framed by the ids
    2 and 3; the default ids led by 1 when ``bos``."""

    def __init__(self, vocab_size: int, bos: bool) -> None:
        self.vocab_size = vocab_size
        self.bos = bos

    def raw(self, text: str) -> list[int]:
        return [10 + byte % (self.vocab_size - 10) for byte in text.encode()]

    def plain(self, text: str) -> list[int]:
        return [1, *self.raw(text)] if self.bos else self.raw(text)

    def chat(self, text: str) -> list[int]:
        return [2, *self.raw(text), 3]


def prompt_ids(words: Words, checkpoint: Checkpoint, prompt: Prompt) -> list[int]:
    """The prompt's ids for ``checkpoint`` (see :class:`Prompt`)."""
    if checkpoint.chat and prompt.conversational:
        return words.chat(prompt.text)
    return words.plain(prompt.text)


def prompt_keys() -> list[str]:
    """The registered prompts, ``<checkpoint>/<prompt>``."""
    return [f"{c.key}/{p.name}" for c in CHECKPOINTS for p in PROMPTS]


# --- the generation runs --------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class GenerationSet:
    """A registered set of generation runs: its checkpoint, the keyword
    arguments the publisher's ``generate`` is given besides the prompt,
    ``max_new_tokens`` and the generator, and the settings the routine
    then runs with (the grid's ends: the checkpoint's)."""

    name: str
    checkpoint: str
    arguments: Mapping[str, Any]
    method: str
    steps: int
    block: int
    guidance: float
    score_temp: float

    @property
    def guided(self) -> bool:
        return self.guidance != 1.0

    def port_sampler(self, max_new_tokens: int) -> dict[str, Any]:
        """The settings of the port's sampler of the set, as its
        ``NemotronSigmaSampler``'s attributes (``sampling_gamma_bounds``
        None: the grid's ends are read from the network)."""
        return {
            "steps": self.steps,
            "method": self.method,
            "block_length": self.block,
            "score_temp": self.score_temp,
            "guidance_scale": self.guidance,
            "sampling_gamma_bounds": None,
            "max_new_tokens": max_new_tokens,
        }


SETS = (
    # The Instruct model card's recommended settings for 32 steps.
    GenerationSet(
        "G1",
        "instruct",
        {
            "steps": 32,
            "block_length": 32,
            "sampler": "ddim",
            "time_schedule": "log_snr",
            "guidance_scale": 3.0,
            "score_temp": 0.3,
        },
        method="ddim",
        steps=32,
        block=32,
        guidance=3.0,
        score_temp=0.3,
    ),
    # The publisher's ``generate`` with its defaults.
    GenerationSet(
        "G2",
        "instruct",
        {},
        method="ddpm",
        steps=32,
        block=64,
        guidance=1.0,
        score_temp=0.75,
    ),
    # The distilled checkpoint with the settings its configuration fixes
    # (four steps, ``fresh_x0``, blocks of 32, the ends -3 and 6).
    GenerationSet(
        "G3",
        "distilled",
        {},
        method="fresh_x0",
        steps=4,
        block=32,
        guidance=1.0,
        score_temp=1.0,
    ),
)
SET_NAMES = {entry.name: entry for entry in SETS}

MAX_NEW_TOKENS = 250
TINY_MAX_NEW_TOKENS = 70
SEED = 2612
"""The seed of the generator of every run, on the run's device."""


@dataclasses.dataclass(frozen=True)
class Run:
    name: str
    set: GenerationSet
    prompt: Prompt

    @property
    def checkpoint(self) -> Checkpoint:
        return CHECKPOINT_KEYS[self.set.checkpoint]

    @property
    def prompt_key(self) -> str:
        return f"{self.checkpoint.key}/{self.prompt.name}"


RUNS = tuple(
    Run(f"{entry.name}.{prompt.name}", entry, prompt)
    for entry in SETS
    for prompt in PROMPTS
)
RUN_NAMES = {run.name: run for run in RUNS}


def max_new_tokens(tiny: bool) -> int:
    return TINY_MAX_NEW_TOKENS if tiny else MAX_NEW_TOKENS


def reference_arguments(run: Run, tiny: bool) -> dict[str, Any]:
    """The keyword arguments the publisher's ``generate`` is given besides
    the prompt and the generator."""
    return {**run.set.arguments, "max_new_tokens": max_new_tokens(tiny)}


# The defaults of the settings in the publisher's ``generate`` signature
# (the routine fills the None ones itself: 32 steps, ``ddpm``, blocks of 64,
# the score temperature 0.75 and the ``log_snr`` grid, or a distilled
# checkpoint's own).
SIGNATURE_DEFAULTS: dict[str, Any] = {
    "max_new_tokens": 128,
    "steps": None,
    "block_length": None,
    "sampler": None,
    "score_temp": None,
    "time_schedule": None,
    "sampling_gamma_bounds": None,
    "guidance_scale": 1.0,
    "last_step_sampling": "argmax",
}


def default_sampler_settings(checkpoint: Checkpoint) -> dict[str, Any]:
    """The registered settings of the port's default sampler of a
    checkpoint: those of G2 (the Instruct model) or G3 (the distilled one),
    with 128 new tokens."""
    return SET_NAMES["G3" if checkpoint.distilled else "G2"].port_sampler(128)


# --- the network case -----------------------------------------------------------

LONG = "long-context"
LONG_PASSAGES = ("harbour", "orchard", "library", "railway", "glacier", "market")
LONG_LENGTH = 8128
"""The prompt of the network case: its two blocks end at the last position
of the Instruct model's context (8192)."""
TINY_LONG_LENGTH = 300
ANSWER = "workshop"
"""The passage whose first 32 ids the network case writes as its first
block."""
BLOCK = 32
NETWORK_SEED = 4093


@dataclasses.dataclass(frozen=True)
class NetworkStep:
    """A denoising call of the network case: its block (1 or 2), its noise
    level ``gamma``, its guidance, and whether it is given a
    self-conditioning estimate."""

    name: str
    block: int
    gamma: float
    guidance: float
    estimate: bool
    index: int


NETWORK_STEPS_BEFORE_WRITE = (
    NetworkStep("block_1_step_1", 1, 4.5, 3.0, False, 1),
    NetworkStep("block_1_step_2", 1, 1.25, 3.0, True, 2),
)
NETWORK_STEPS_AFTER_WRITE = (NetworkStep("block_2_step_1", 2, -2.5, 1.0, True, 3),)
NETWORK_STEPS = (*NETWORK_STEPS_BEFORE_WRITE, *NETWORK_STEPS_AFTER_WRITE)


def long_length(tiny: bool) -> int:
    return TINY_LONG_LENGTH if tiny else LONG_LENGTH


def long_ids(words: Words, tiny: bool) -> list[int]:
    """The network case's prompt: the first ids (no special tokens) of the
    passages :data:`LONG_PASSAGES` joined, repeated as needed."""
    length = long_length(tiny)
    passages = " ".join(common.PASSAGES[name] for name in LONG_PASSAGES)
    text = passages
    while len(ids := words.raw(text)) < length:
        text = f"{text} {passages}"
    return ids[:length]


def answer_ids(words: Words) -> list[int]:
    """The block the network case writes: the first 32 ids of a passage."""
    return words.raw(common.PASSAGES[ANSWER])[:BLOCK]


def network_state(step: NetworkStep) -> Tensor:
    """The seeded state ``z`` of a step ``[1, 32, 16]``, float64 on the CPU
    (synthetic: drawn here, not by a run of the routine)."""
    generator = torch.Generator().manual_seed(NETWORK_SEED * 10 + step.index)
    shape = (1, BLOCK, cases.EMBED_DIM)
    return torch.randn(shape, generator=generator, dtype=torch.float64)


def network_estimate(step: NetworkStep) -> Tensor | None:
    """The seeded self-conditioning estimate of a step (rows inside the unit
    ball), float32 on the CPU, or None (synthetic)."""
    if not step.estimate:
        return None
    generator = torch.Generator().manual_seed(NETWORK_SEED * 10 + 5 + step.index)
    shape = (1, BLOCK, cases.EMBED_DIM)
    rows = torch.randn(shape, generator=generator, dtype=torch.float32)
    return 0.8 * F.normalize(rows, dim=-1)


def network_gamma(step: NetworkStep) -> Tensor:
    """The noise level of a step, ``[1]`` float64 (the routine's form)."""
    return torch.tensor([step.gamma], dtype=torch.float64)


# --- the registry ---------------------------------------------------------------

# The ids of the prompts, the network case's prompt and the block it
# writes: their number and the SHA-256 of the list (:func:`material_digest`),
# registered before the run. The published ones were computed on the CPU
# with the pinned tokenizer files (the publisher's tokenizer and
# ``PreTrainedTokenizerFast`` give the same ids), the tiny ones with the
# stand-in tokenizer.
REGISTERED_PROMPTS: dict[bool, dict[str, tuple[int, str]]] = {
    False: {
        "instruct/chat": (
            40,
            "ee946fccd88a6a8b1cb687e36a29d783f4547f2e8e5ea4af564f4f27b09de359",
        ),
        "instruct/code": (
            78,
            "947c45c084f780f73f383c0ea7ccfe3ccbea7c25d05fcce3b7a9eddccf5191a0",
        ),
        "distilled/chat": (
            25,
            "6fe99174ab28aadd6e914d73cae49985149d8512cfe27fc5d0f3c8a93e75d1d2",
        ),
        "distilled/code": (
            79,
            "479f71420a9e1d838e8c81d384ae96cb013281e0b32de65104780b3effaae93f",
        ),
        LONG: (
            8128,
            "5288d0b05e1d49028517256ea747c8048855937b967f839ba8bfedb33a824e24",
        ),
        ANSWER: (
            32,
            "49233bcbb8fd50df56473069beb971f5e9aa0eda1d7e1033704f3abf579422af",
        ),
    },
    True: {
        "instruct/chat": (
            117,
            "6f0bf52059dd321b42a2aa43e23c168f409c54ee2526d9b472977822be6fbfb4",
        ),
        "instruct/code": (
            241,
            "98a8b0f80959aa11b3e02cc4070b683c3d3aff273a954272d063cb215c15a4c8",
        ),
        "distilled/chat": (
            116,
            "6d7eaf4a134c143898cfb96861d02fb978c59ddc3b00dfb045d0cb4b2df85fa3",
        ),
        "distilled/code": (
            242,
            "c9112a2d4be0179268a52582ce79f4c190b3aa71d59432e96efa02f293609dba",
        ),
        LONG: (
            300,
            "5aceaedf8de7a3e214797de4f9bb2750dfd2b03fba4cc77dc4f14968894e1a01",
        ),
        ANSWER: (
            32,
            "7360d9afa8b6641c1adb3aeae07d800cd298b8d55df9a57df6381b8d3267cb0e",
        ),
    },
}
REGISTERED_LENGTHS = {
    key: length
    for key, (length, _) in REGISTERED_PROMPTS[False].items()
    if key not in (LONG, ANSWER)
}


def _input(shape: list[int], dtype: str, digest: str) -> dict[str, Any]:
    return {"shape": shape, "dtype": dtype, "sha256": digest}


# The network case's seeded inputs of each step, described (:func:`describe`
# of :func:`network_state`, :func:`network_gamma` and
# :func:`network_estimate`), registered before the run; the same in both
# modes.
REGISTERED_NETWORK_INPUTS: dict[str, dict[str, dict[str, Any] | None]] = {
    "block_1_step_1": {
        "z": _input(
            [1, 32, 16],
            "float64",
            "4679d926ea2405b8db21712ed16186d9db67fa8bee4d2c3e02ca4fa59647b171",
        ),
        "gamma": _input(
            [1],
            "float64",
            "8362c6eb29d035757e83abbe9b81e094f4cba6e9d64a3c491075070ad356e096",
        ),
        "self_condition": None,
    },
    "block_1_step_2": {
        "z": _input(
            [1, 32, 16],
            "float64",
            "104ebfb8240544c991fc539ba489c1886aa57d5da3c98abfc38bfe15bfa58707",
        ),
        "gamma": _input(
            [1],
            "float64",
            "dbd4c1a79b2e521053ee9b910f06d6110e7169884cda62d8acf6b5f9dbf4b7dd",
        ),
        "self_condition": _input(
            [1, 32, 16],
            "float32",
            "4d987ada2142407c361dc83bf71ba48dc5f06964f8c1463a74f6d35d3f9d80bc",
        ),
    },
    "block_2_step_1": {
        "z": _input(
            [1, 32, 16],
            "float64",
            "06cf3f39e9e2a7dc5da0e97e34750e91b53e0ed37d6e4f5709f16bce9004c01f",
        ),
        "gamma": _input(
            [1],
            "float64",
            "dde259eb6c7aa5546e9e5baa22259533b30803c98a29ad3a48682d44d8503549",
        ),
        "self_condition": _input(
            [1, 32, 16],
            "float32",
            "4ccce8a8440de297638b23a1b1c159bb645b92b41dc2519c20d57034166e1178",
        ),
    },
}

PROBES = ("network", "G1.chat", "G3.chat")
"""The determinism probes of each side: the network case and the first run
of G1 and of G3, each made a second time in the same process."""
SIDES = ("reference", "port")


def check_names_of(tiny: bool) -> list[str]:
    """The registered checks."""
    names = [f"prompt/{key}" for key in prompt_keys()]
    names += [f"prompt/instruct/{LONG}", f"answer/instruct/{ANSWER}"]
    for kind in ("weights", "files", "tensors"):
        names += [f"{kind}/{checkpoint.key}" for checkpoint in CHECKPOINTS]
    names += ["generator", "sampler_defaults", "sections"]
    names += [f"determinism/{side}/{probe}" for side in SIDES for probe in PROBES]
    if not tiny:
        names.append("clean_code")
    return [f"checks/{name}" for name in names]


@dataclasses.dataclass(frozen=True)
class CallKey:
    """What a network call is: its kind (``write``, ``conditional`` or
    ``unconditional``), the first position and the number of positions it
    computes, and the cache's length before it (None without a cache)."""

    kind: str
    first: int
    count: int
    context: int | None

    @property
    def label(self) -> str:
        return f"{self.kind}@{self.first}"


@dataclasses.dataclass(frozen=True)
class StepKey:
    """What a denoising step is: its number of network calls, and whether
    it is given a self-conditioning estimate."""

    calls: int
    estimate: bool


def _step_calls(first: int, count: int, guided: bool) -> list[CallKey]:
    calls = [CallKey("conditional", first, count, first)]
    if guided:
        calls.append(CallKey("unconditional", first, count, None))
    return calls


def network_trace(tiny: bool) -> tuple[list[CallKey], list[StepKey]]:
    """The calls and steps of the network case, in order."""
    length = long_length(tiny)
    calls = [CallKey("write", 0, length, 0)]
    steps = []
    for step in NETWORK_STEPS_BEFORE_WRITE:
        calls += _step_calls(length, BLOCK, step.guidance != 1.0)
        steps.append(StepKey(2 if step.guidance != 1.0 else 1, step.estimate))
    calls.append(CallKey("write", length, BLOCK, length))
    for step in NETWORK_STEPS_AFTER_WRITE:
        calls += _step_calls(length + BLOCK, BLOCK, step.guidance != 1.0)
        steps.append(StepKey(2 if step.guidance != 1.0 else 1, step.estimate))
    return calls, steps


def blocks(new_tokens: int, block: int) -> int:
    return math.ceil(new_tokens / block)


def routine_trace(
    entry: GenerationSet, prompt_length: int, new_tokens: int
) -> tuple[list[CallKey], list[StepKey]]:
    """The calls and steps the routine makes for a prompt of
    ``prompt_length`` tokens and ``new_tokens`` new ones: the prompt written
    in one call; for each block, at the positions after what is written,
    ``steps + 1`` conditional calls (each followed with guidance by the
    unconditional call of the block alone), the first without a
    self-conditioning estimate; then the block written, but not the last
    block, which is cut."""
    calls = [CallKey("write", 0, prompt_length, 0)]
    steps = []
    count = blocks(new_tokens, entry.block)
    for index in range(count):
        first = prompt_length + index * entry.block
        for step in range(entry.steps + 1):
            calls += _step_calls(first, entry.block, entry.guided)
            steps.append(StepKey(2 if entry.guided else 1, step > 0))
        if index + 1 < count:
            calls.append(CallKey("write", first, entry.block, first))
    return calls, steps


def network_item_names(tiny: bool) -> list[str]:
    """The judged items of the network case."""
    calls, _ = network_trace(tiny)
    prefix = f"network/{LONG}"
    return [
        f"{prefix}/trace",
        *(f"{prefix}/call/{i:02d}/{key.label}" for i, key in enumerate(calls)),
        *(f"{prefix}/step/{step.name}" for step in NETWORK_STEPS),
    ]


def registered_total(tiny: bool) -> int:
    """The number of judged items: the checks, the network case's trace and
    one item per call and per step of it, and one item per generation
    run."""
    return len(check_names_of(tiny)) + len(network_item_names(tiny)) + len(RUNS)


# --- the tiny checkpoints ---------------------------------------------------------

TINY_SIZES = {
    "vocab": 384,
    "hidden": 64,
    "intermediate": 128,
    "layers": 2,
    "heads": 4,
    "kv_heads": 2,
    "head_dim": 16,
    "prompt": 0,
    "block": BLOCK,
}
TINY_SETTINGS = {
    "instruct": cases.Setting(
        "validation-tiny-instruct", max_positions=8192, **TINY_SIZES
    ),
    "distilled": cases.Setting(
        "validation-tiny-distilled", max_positions=4096, **TINY_SIZES
    ),
}
TINY_WEIGHT_FILE = "model.safetensors"


def tiny_config(checkpoint: Checkpoint) -> dict[str, Any]:
    """The published ``config.json`` with the tiny sizes and context (and
    the distilled checkpoint's fields with four steps), in bf16."""
    config = cases.published_config(TINY_SETTINGS[checkpoint.key])
    if checkpoint.distilled:
        config.update(cases.DISTILLED_FIELDS)
        config["native_nfe"] = SET_NAMES["G3"].steps
    config["torch_dtype"] = "bfloat16"
    return config


def write_tiny_checkpoint(
    directory: Path, checkpoint: Checkpoint, code: Path | None = None
) -> dict[str, Any]:
    """Write the tiny checkpoint of ``checkpoint`` into ``directory`` in the
    published layout: DLMKit's seeded weights of ``sigma_cases.py``
    (synthetic, not the published weights) under the published names, in
    bf16 but the three tensors the published checkpoints store in float32,
    the distilled checkpoint's autoregressive head, and ``config.json``;
    with ``code``, the publisher's code files from that directory. Returns
    the weight file's SHA-256 and size."""
    directory.mkdir(parents=True, exist_ok=True)
    setting = TINY_SETTINGS[checkpoint.key]
    state = cases.published_checkpoint(torch.bfloat16, setting)
    if checkpoint.distilled:
        state[cases.AR_HEAD] = cases.ar_head(setting).to(torch.bfloat16)
    path = directory / TINY_WEIGHT_FILE
    save_file(
        {name: tensor.contiguous() for name, tensor in state.items()},
        str(path),
        metadata={"format": "pt"},
    )
    if code is not None:
        for name in CODE_FILES:
            (directory / name).write_bytes((code / name).read_bytes())
    config = json.dumps(tiny_config(checkpoint), indent=2)
    (directory / "config.json").write_text(config)
    found = {"sha256": file_sha256(path), "size": path.stat().st_size}
    return {TINY_WEIGHT_FILE: found}


def tiny_words(checkpoint: Checkpoint) -> TinyWords:
    return TinyWords(TINY_SETTINGS[checkpoint.key].vocab, bos=checkpoint.distilled)


def tensor_count(checkpoint: Checkpoint, tiny: bool) -> int:
    if tiny:
        return len(cases.weights(torch.float32, TINY_SETTINGS[checkpoint.key]))
    return PUBLISHED_TENSORS


def registered_length(key: str, tiny: bool) -> int:
    """The registered length of the ids ``key`` (a prompt
    ``<checkpoint>/<prompt>``, the network case's prompt or its block)."""
    return REGISTERED_PROMPTS[tiny][key][0]


def ids_summary(ids: Sequence[int]) -> dict[str, Any]:
    """Token or position ids as a record holds them: their number, first
    and last, and the SHA-256 of the list (:func:`material_digest`)."""
    ids = [int(i) for i in ids]
    return {
        "count": len(ids),
        "first": ids[0] if ids else None,
        "last": ids[-1] if ids else None,
        "sha256": material_digest(ids),
    }


def registered_ids(key: str, tiny: bool) -> dict[str, Any]:
    """The registered ids ``key`` as :func:`ids_summary` gives them, but for
    their first and last (only the number and the digest are registered)."""
    length, digest = REGISTERED_PROMPTS[tiny][key]
    return {"count": length, "sha256": digest}


def matches_registered(ids: object, key: str, tiny: bool) -> bool:
    """Ids (a list) of the registered number and digest of ``key``."""
    return _ids(ids) and {
        "count": len(ids),
        "sha256": material_digest(ids),
    } == registered_ids(key, tiny)


def observed_ids(tensor: Tensor) -> dict[str, Any]:
    """The ids of a ``[1, n]`` tensor, observed: its shape and
    :func:`ids_summary` of its row."""
    return {"shape": list(tensor.shape), **ids_summary(tensor.reshape(-1).tolist())}


def expected_ids(ids: Sequence[int]) -> dict[str, Any]:
    """What :func:`observed_ids` gives for the row ``ids``."""
    return {"shape": [1, len(ids)], **ids_summary(ids)}


# --- describing tensors and calls ---------------------------------------------------

sha256 = generic.sha256
dtype_name = generic.dtype_name
describe = generic.describe
layout = generic.layout
material_digest = generic.material_digest
file_sha256 = common.file_sha256


def describe_layers(layers: Iterable[tuple[Tensor, Tensor]]) -> list[dict[str, Any]]:
    """The keys and values of every layer of a cache, described."""
    return [{"keys": describe(k), "values": describe(v)} for k, v in layers]


def new_call(
    kind: str, first: int, count: int, context: int | None, attention: bool
) -> dict[str, Any]:
    """A call's record before its values are observed."""
    call: dict[str, Any] = {
        "kind": kind,
        "positions": [first, count],
        "context": context,
        "position_ids": None,
        "ids": None,
        "backbone_input": None,
        "backbone_output": None,
        "head_output": None,
        "cache": None,
    }
    if attention:
        call["attention"] = []
    return call


def step_record(
    z: Tensor,
    gamma: Tensor,
    self_condition: Tensor | None,
    outputs: tuple[Tensor, Tensor, Tensor],
    calls: int,
) -> dict[str, Any]:
    """A denoising step's record: its state, noise level and
    self-conditioning estimate, and what it returns (the conditional
    logits, the guided and the conditional estimate)."""
    logits, guided, mean = outputs
    return {
        "z": describe(z),
        "gamma": describe(gamma),
        "self_condition": describe(self_condition),
        "logits": describe(logits),
        "guided": describe(guided),
        "mean": describe(mean),
        "calls": calls,
    }


@contextlib.contextmanager
def attention_layouts(calls: list[dict[str, Any]]) -> Generator[None]:
    """For every call of ``scaled_dot_product_attention`` inside, append to
    the last call of ``calls`` (its ``attention``) the layouts of the query,
    key, value, mask and output, and the kernel torch's dispatch chooses for
    it (an observation; inside the callers' kernel restriction)."""
    original = F.scaled_dot_product_attention

    def wrapped(
        query: Tensor, key: Tensor, value: Tensor, *args: Any, **kwargs: Any
    ) -> Tensor:
        out = original(query, key, value, *args, **kwargs)
        mask = kwargs.get("attn_mask", args[0] if args else None)
        calls[-1]["attention"].append(
            {
                "query": layout(query),
                "key": layout(key),
                "value": layout(value),
                "mask": None if mask is None else layout(mask),
                "output": layout(out),
                "backend": generic.sdpa_backend(query, key, value, *args, **kwargs),
            }
        )
        return out

    with mock.patch.object(F, "scaled_dot_product_attention", wrapped):
        yield


def generator_draw(device: torch.device) -> dict[str, Any]:
    """The first draw of a run: a block's initial state ``[1, 32, 16]`` in
    float64 from a generator on ``device`` seeded with :data:`SEED`."""
    generator = torch.Generator(device=device).manual_seed(SEED)
    shape = (1, BLOCK, cases.EMBED_DIM)
    draw = torch.randn(shape, generator=generator, device=device, dtype=torch.float64)
    return {"seed": SEED, "draw": describe(draw)}


# --- the guards and the environment ---------------------------------------------

# The library versions both sides must share (the publisher's side has no
# DLMKit, and its Hub client and other packages need not be the same).
COMPARED_VERSIONS = (
    "python",
    "torch",
    "transformers",
    "safetensors",
    "tokenizers",
    "jinja2",
)
ENVIRONMENT_FIELDS = generic.ENVIRONMENT_FIELDS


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
        "jinja2",
        "huggingface_hub",
        "accelerate",
        "kernels",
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


LOCKED_VERSIONS = ("torch", "transformers", "safetensors", "tokenizers", "jinja2")
"""The compared libraries whose installed release the port's side checks
against this repository's lock file (Python is compared between the sides
only)."""


def locked_versions(lock: Path = ROOT / "uv.lock") -> dict[str, str]:
    """The release of each of :data:`LOCKED_VERSIONS` in the lock file.

    Raises:
        SystemExit: If a library is not locked to exactly one release.
    """
    packages = tomllib.loads(lock.read_text())["package"]
    found = {}
    for name in LOCKED_VERSIONS:
        versions = {entry["version"] for entry in packages if entry["name"] == name}
        if len(versions) != 1:
            raise SystemExit(f"the lock file does not hold one release of {name}")
        (found[name],) = versions
    return found


def check_locked(environment: Mapping[str, Any]) -> None:
    """Refuse installed releases of :data:`LOCKED_VERSIONS` other than the
    lock file's (a local version label, such as torch's CUDA build, is
    ignored).

    Raises:
        SystemExit: Otherwise.
    """
    installed = environment.get("versions", {})
    for name, locked in locked_versions().items():
        found = installed.get(name)
        if not isinstance(found, str) or found.split("+")[0] != locked:
            raise SystemExit(f"{name} {found} is installed; the lock file has {locked}")


check_environment = generic.check_environment
check_default_dtype = generic.check_default_dtype
check_no_token = generic.check_no_token
check_offline = common.check_offline
check_output = common.check_output
check_torch_settings = generic.check_torch_settings
device_for = generic.device_for
placement = generic.placement
check_placed = generic.check_placed
print_progress = common.print_progress
set_torch_settings = generic.set_torch_settings
torch_settings = common.torch_settings
write_json = common.write_json
PeakMemory = common.PeakMemory


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )


def code_state() -> dict[str, Any]:
    """The commit and whether the whole working tree is clean: no change to
    a tracked file (staged or not) and no untracked file that git does not
    ignore."""
    status = _git("status", "--porcelain", "--untracked-files=all")
    return {
        "commit": _git("rev-parse", "HEAD").stdout.strip(),
        "clean": status.returncode == 0 and not status.stdout.strip(),
    }


def check_clean(tiny: bool) -> dict[str, Any]:
    """The code state. A published run refuses a tree that is not clean; a
    tiny run records the state and runs.

    Raises:
        SystemExit: If a published run's tree is not clean.
    """
    state = code_state()
    if not tiny and not state["clean"]:
        raise SystemExit(
            "the working tree differs from its commit (a changed tracked file or "
            "an untracked file that git does not ignore); commit first"
        )
    return state


def check_shards(
    resolve: Callable[[str], Path], checkpoint: Checkpoint
) -> dict[str, Any]:
    """Every weight shard of ``checkpoint`` (by name, its path), each hashed
    whole and required to be the pinned file; returns what was computed.

    Raises:
        SystemExit: If a shard is missing, or its size or SHA-256 is another.
    """
    found = {}
    for name, (digest, size) in checkpoint.shards.items():
        path = resolve(name)
        if not path.is_file():
            raise SystemExit(f"{checkpoint.repository}: {name} is not there")
        actual = path.stat().st_size
        if actual != size:
            raise SystemExit(f"{checkpoint.repository}: {name} has {actual} bytes")
        computed = file_sha256(path)
        if computed != digest:
            raise SystemExit(f"{checkpoint.repository}: {name} is not the pinned file")
        found[name] = {"sha256": computed, "size": actual}
        print_progress("hashed", checkpoint.key, name)
    return found


def check_files(
    resolve: Callable[[str], Path], checkpoint: Checkpoint, pins: Mapping[str, str]
) -> dict[str, str]:
    """The SHA-256 of the files ``pins`` names (by name, its path), each
    required to be the pinned file.

    Raises:
        SystemExit: If a file is missing or another.
    """
    found = {}
    for name, digest in pins.items():
        path = resolve(name)
        if not path.is_file():
            raise SystemExit(f"{checkpoint.repository}: {name} is not there")
        computed = file_sha256(path)
        if computed != digest:
            raise SystemExit(f"{checkpoint.repository}: {name} is not the pinned file")
        found[name] = computed
    return found


def check_code_files(directory: Path) -> dict[str, str]:
    """The publisher's code files in ``directory``, each the pinned one.

    Raises:
        SystemExit: Otherwise.
    """
    return check_files(lambda name: directory / name, INSTRUCT, CODE_SHA256)


OUT_OF_MEMORY = {"out_of_memory": True}


def release(device: torch.device) -> None:
    """Free what the collector can and, on a GPU, the cached blocks."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def or_out_of_memory(device: torch.device, name: str, make: Callable[[], Any]) -> Any:
    """``make()``, or :data:`OUT_OF_MEMORY` when the device runs out of
    memory in it (printed; the memory is released and the side goes on)."""
    try:
        return make()
    except torch.OutOfMemoryError:
        print_progress(f"out of memory in {name}: recorded as such")
    release(device)
    return dict(OUT_OF_MEMORY)


def is_out_of_memory(*entries: object) -> bool:
    """Whether any of ``entries`` is a side's mark that the device ran out
    of memory in that material."""
    return any(entry == OUT_OF_MEMORY for entry in entries)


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


def determinism_probe(material: object, repeated: object) -> dict[str, Any]:
    """A producer's probe: the digests of its first recording and of the
    repeat, made by a separate execution in the same process, or the mark of
    the device running out of memory in the repeat."""
    if is_out_of_memory(repeated):
        return dict(OUT_OF_MEMORY)
    first = material_digest(material)
    again = material_digest(repeated)
    return {
        "separate_execution": True,
        "first_sha256": first,
        "repeat_sha256": again,
        "equal": first == again,
    }


def check_names() -> None:
    """Every run has its own name, and the probes name registered material.

    Raises:
        ValueError: Otherwise.
    """
    if len(RUN_NAMES) != len(RUNS):
        raise ValueError("two runs have the same name")
    for probe in PROBES:
        if probe != "network" and probe not in RUN_NAMES:
            raise ValueError(f"the probe {probe} names no run")


NetworkCase = Callable[[Any, list[int], list[int], torch.device], dict[str, Any]]
GenerationRun = Callable[[Any, Run, list[int], torch.device, bool], dict[str, Any]]


class Side:
    """What a side records, checkpoint by checkpoint: the prompts, the
    network case, the generation runs and the determinism probes, made with
    the side's ``network_case`` and ``generation_run``, and the largest
    memory allocated on the device per material. Material in which the
    device runs out of memory (or of a checkpoint that could not be loaded)
    is recorded as :data:`OUT_OF_MEMORY`."""

    def __init__(
        self,
        tiny: bool,
        device: torch.device,
        network_case: NetworkCase,
        generation_run: GenerationRun,
    ) -> None:
        self.tiny = tiny
        self.device = device
        self.network_case = network_case
        self.generation_run = generation_run
        self.peak = PeakMemory([device])
        self.segments: dict[str, Any] = {}
        self.record: dict[str, Any] = {name: {} for name in SECTIONS}

    def measured(self, name: str, make: Callable[[], Any]) -> Any:
        """``make()`` (or the mark of running out of memory in it), and the
        largest memory allocated while it ran."""
        found = or_out_of_memory(self.device, name, make)
        self.segments[name] = self.peak.segment()
        return found

    def prompts(self, checkpoint: Checkpoint, words: Words) -> dict[str, list[int]]:
        """Record the checkpoint's prompts; all the prompts so far."""
        prompts = self.record["prompts"]
        for prompt in PROMPTS:
            ids = prompt_ids(words, checkpoint, prompt)
            prompts[f"{checkpoint.key}/{prompt.name}"] = ids
        if checkpoint is INSTRUCT:
            prompts[LONG] = long_ids(words, self.tiny)
            prompts[ANSWER] = answer_ids(words)
        return prompts

    def _maker(self, model: Any, material: str) -> Callable[[], Any]:
        """What makes the material ``material`` (``network`` or a run's
        name) on ``model``."""
        prompts = self.record["prompts"]
        if material == "network":
            return functools.partial(
                self.network_case, model, prompts[LONG], prompts[ANSWER], self.device
            )
        run = RUN_NAMES[material]
        return functools.partial(
            self.generation_run,
            model,
            run,
            prompts[run.prompt_key],
            self.device,
            self.tiny,
        )

    def material(self, checkpoint: Checkpoint, model: Any) -> None:
        """Record the network case (on the Instruct model), the runs and the
        probes of ``checkpoint`` on ``model`` (or the mark of running out of
        memory, when ``model`` is that mark)."""
        lost = is_out_of_memory(model)
        made = [
            *(["network"] if checkpoint is INSTRUCT else []),
            *(run.name for run in RUNS if run.checkpoint is checkpoint),
        ]
        for name in made:
            kind = "network" if name == "network" else "generation"
            key = LONG if name == "network" else name
            label = f"{kind}/{key}"
            self.record[kind][key] = (
                dict(OUT_OF_MEMORY)
                if lost
                else self.measured(label, self._maker(model, name))
            )
        for probe in PROBES:
            if probe not in made:
                continue
            if lost:
                self.record["determinism"][probe] = dict(OUT_OF_MEMORY)
                continue
            repeated = self.measured(f"determinism/{probe}", self._maker(model, probe))
            first = probe_material(self.record, probe)
            self.record["determinism"][probe] = determinism_probe(first, repeated)

    def result(self) -> dict[str, Any]:
        return {
            **self.record,
            "peak_memory": {"segments": self.segments, "overall": self.peak.overall},
        }


# --- well-formed material ---------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Dimensions:
    """The sizes of the registered tensors of a checkpoint."""

    vocab: int
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    embed: int = cases.EMBED_DIM


PUBLISHED_DIMENSIONS = Dimensions(131072, 4096, 34, 32, 8, 128)


def dimensions(checkpoint: Checkpoint, tiny: bool) -> Dimensions:
    if not tiny:
        return PUBLISHED_DIMENSIONS
    setting = TINY_SETTINGS[checkpoint.key]
    return Dimensions(
        setting.vocab,
        setting.hidden,
        setting.layers,
        setting.heads,
        setting.kv_heads,
        setting.head_dim,
    )


BF16 = frozenset({"bfloat16"})
F32 = frozenset({"float32"})
F64 = frozenset({"float64"})
BOOL = frozenset({"bool"})
digest_well_formed = generic.digest_well_formed
shape_matches = generic.shape_matches


def _size(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _ids(value: object) -> TypeGuard[list[int]]:
    return isinstance(value, list) and all(_size(v) for v in value)


def well_formed(
    description: object, shape: Sequence[int | None], dtypes: frozenset[str]
) -> bool:
    """A tensor description with exactly its fields: its shape (rank and
    sizes as given), a dtype of ``dtypes`` and a SHA-256 of 64 lowercase
    hexadecimal digits."""
    return (
        isinstance(description, Mapping)
        and set(description) == {"shape", "dtype", "sha256"}
        and generic.well_formed(description, shape, dtypes)
    )


def contiguous(shape: Sequence[int], stride: Sequence[int]) -> bool:
    """Whether a tensor of ``shape`` and ``stride`` is contiguous, by
    torch's rule: empty, or each dimension of more than one element has the
    stride of the elements after it."""
    if any(size == 0 for size in shape):
        return True
    expected = 1
    for size, step in zip(reversed(shape), reversed(stride), strict=True):
        if size != 1 and step != expected:
            return False
        expected *= size
    return True


def layout_well_formed(
    found: object, shape: Sequence[int | None], dtypes: frozenset[str]
) -> bool:
    """A layout with exactly its fields: its shape (as given), strides of
    the same rank (integers of at least 0), the contiguity flag, which must
    be what the shape and strides give (:func:`contiguous`), and a dtype of
    ``dtypes``."""
    if not (
        isinstance(found, Mapping)
        and set(found) == {"shape", "stride", "contiguous", "dtype"}
    ):
        return False
    stride = found["stride"]
    return (
        shape_matches(found["shape"], shape)
        and isinstance(stride, list)
        and len(stride) == len(shape)
        and all(_size(step) and step >= 0 for step in stride)
        and isinstance(found["contiguous"], bool)
        and found["contiguous"] is contiguous(found["shape"], stride)
        and found["dtype"] in dtypes
    )


IDS_FIELDS = {"count", "first", "last", "sha256"}


def _ids_well_formed(found: object, count: int) -> bool:
    """:func:`ids_summary` of ``count`` ids, with exactly its fields."""
    return (
        isinstance(found, Mapping)
        and set(found) == IDS_FIELDS
        and found["count"] == count
        and _size(found["first"])
        and _size(found["last"])
        and digest_well_formed(found["sha256"])
    )


def _position_ids_well_formed(found: object) -> bool:
    """:func:`observed_ids` with exactly its fields."""
    if not (isinstance(found, Mapping) and set(found) == {"shape", *IDS_FIELDS}):
        return False
    shape = found["shape"]
    return (
        _ids(shape)
        and len(shape) > 0
        and all(size > 0 for size in shape)
        and _ids_well_formed(
            {name: found[name] for name in IDS_FIELDS}, math.prod(shape)
        )
    )


def positions_observed(call: Mapping[str, Any]) -> bool:
    """The position ids the call passed to the backbone are those of its
    registered positions, ``first`` to ``first + count - 1``, in one row."""
    first, count = call["positions"]
    return call["position_ids"] == expected_ids(range(first, first + count))


KINDS = ("write", "conditional", "unconditional")
CALL_FIELDS = (
    "kind",
    "positions",
    "context",
    "position_ids",
    "ids",
    "backbone_input",
    "backbone_output",
    "head_output",
    "cache",
)
COMPARED_CALL_FIELDS = (
    "position_ids",
    "ids",
    "backbone_input",
    "backbone_output",
    "head_output",
    "cache",
)
LAYOUT_FIELDS = ("query", "key", "value", "mask", "output")
STEP_FIELDS = ("z", "gamma", "self_condition", "logits", "guided", "mean", "calls")


def _attention_well_formed(
    entries: object, count: int, keys: int, masked: bool, dims: Dimensions
) -> bool:
    """The attention's layouts of every layer of a call computing ``count``
    positions against ``keys`` keys: the query and output of those
    positions, the keys and values repeated to the query heads, the boolean
    mask ``[1, 1, count, keys]`` (none for the call without a cache), and the
    kernel observed (a name or None)."""
    if not (isinstance(entries, list) and len(entries) == dims.layers):
        return False
    shapes = {
        "query": [1, dims.heads, count, dims.head_dim],
        "key": [1, dims.heads, keys, dims.head_dim],
        "value": [1, dims.heads, keys, dims.head_dim],
        "output": [1, dims.heads, count, dims.head_dim],
    }
    for entry in entries:
        if not (
            isinstance(entry, Mapping) and set(entry) == {*LAYOUT_FIELDS, "backend"}
        ):
            return False
        if not all(
            layout_well_formed(entry[name], shape, BF16)
            for name, shape in shapes.items()
        ):
            return False
        if masked:
            if not layout_well_formed(entry["mask"], [1, 1, count, keys], BOOL):
                return False
        elif entry["mask"] is not None:
            return False
        if not (entry["backend"] is None or isinstance(entry["backend"], str)):
            return False
    return True


def call_well_formed(call: object, dims: Dimensions, attention: bool) -> bool:
    """A recorded network call with exactly its fields: its kind, positions
    and cache length (the first position, or None exactly for the
    unconditional call); the position ids passed to the backbone
    (:func:`observed_ids`); for a write, the token ids it writes
    (:func:`ids_summary` of ``count`` ids), none otherwise; the backbone's
    bf16 input and output ``[1, count, hidden]``; the output layer's bf16
    output ``[1, count, vocab]`` for a denoising call and none for a
    write; for a write, the bf16 keys and values of every layer after it
    ``[1, kv_heads, first + count, head_dim]``, none otherwise; and with
    ``attention`` the attention's layouts of every layer."""
    fields = {*CALL_FIELDS, *(("attention",) if attention else ())}
    if not (isinstance(call, Mapping) and set(call) == fields):
        return False
    kind, positions, context = call["kind"], call["positions"], call["context"]
    if kind not in KINDS or not (_ids(positions) and len(positions) == 2):
        return False
    first, count = positions
    if first < 0 or count < 1:
        return False
    if kind == "unconditional":
        if context is not None:
            return False
    elif not (_size(context) and context == first):
        return False
    if not _position_ids_well_formed(call["position_ids"]):
        return False
    if kind == "write":
        if not _ids_well_formed(call["ids"], count):
            return False
    elif call["ids"] is not None:
        return False
    hidden = [1, count, dims.hidden]
    if not (
        well_formed(call["backbone_input"], hidden, BF16)
        and well_formed(call["backbone_output"], hidden, BF16)
    ):
        return False
    if kind == "write":
        cache = call["cache"]
        shape = [1, dims.kv_heads, first + count, dims.head_dim]
        if call["head_output"] is not None:
            return False
        if not (isinstance(cache, list) and len(cache) == dims.layers):
            return False
        for entry in cache:
            if not (
                isinstance(entry, Mapping)
                and set(entry) == {"keys", "values"}
                and well_formed(entry["keys"], shape, BF16)
                and well_formed(entry["values"], shape, BF16)
            ):
                return False
    elif call["cache"] is not None or not well_formed(
        call["head_output"], [1, count, dims.vocab], BF16
    ):
        return False
    if attention:
        keys = count if kind == "unconditional" else first + count
        masked = kind != "unconditional"
        return _attention_well_formed(call["attention"], count, keys, masked, dims)
    return True


def step_well_formed(step: object, block: int, dims: Dimensions) -> bool:
    """A recorded denoising step of a block of ``block`` positions, with
    exactly its fields: its float64 state ``[1, block, 16]`` and noise level
    ``[1]``, its float32 self-conditioning estimate ``[1, block, 16]`` or
    none, its float32 conditional logits ``[1, block, vocab]``, its float32
    guided and conditional estimates ``[1, block, 16]``, and its number of
    calls (1 or 2)."""
    if not (isinstance(step, Mapping) and set(step) == set(STEP_FIELDS)):
        return False
    state = [1, block, dims.embed]
    hint = step["self_condition"]
    return (
        well_formed(step["z"], state, F64)
        and well_formed(step["gamma"], [1], F64)
        and (hint is None or well_formed(hint, state, F32))
        and well_formed(step["logits"], [1, block, dims.vocab], F32)
        and well_formed(step["guided"], state, F32)
        and well_formed(step["mean"], state, F32)
        and _size(step["calls"])
        and step["calls"] in (1, 2)
    )


def call_key(call: Mapping[str, Any]) -> CallKey:
    first, count = call["positions"]
    return CallKey(call["kind"], first, count, call["context"])


def step_key(step: Mapping[str, Any]) -> StepKey:
    return StepKey(step["calls"], step["self_condition"] is not None)


def calls_and_steps(
    material: object, dims: Dimensions, block: int, attention: bool
) -> tuple[list[Any], list[Any]] | None:
    """A side's calls and steps, all well-formed, or None."""
    if not (isinstance(material, Mapping) and set(material) == {"calls", "steps"}):
        return None
    calls, steps = material["calls"], material["steps"]
    if not (isinstance(calls, list) and isinstance(steps, list)):
        return None
    if not all(call_well_formed(call, dims, attention) for call in calls):
        return None
    if not all(step_well_formed(step, block, dims) for step in steps):
        return None
    return calls, steps


# --- the judgement -----------------------------------------------------------------

OUT_OF_MEMORY_REASON = "the device ran out of memory on a side"


def item(
    name: str,
    checks: Mapping[str, bool],
    inconclusive: str | None = None,
    **details: Any,
) -> dict[str, Any]:
    """A judged item: ``inconclusive`` with its reason when one is given;
    else ``pass`` when it has checks and every one holds, else ``fail`` with
    the checks that do not."""
    if inconclusive is not None:
        verdict, reasons = "inconclusive", [inconclusive]
    else:
        reasons = [
            f"{check} is false" for check, value in checks.items() if value is not True
        ]
        if not checks:
            reasons = ["no check"]
        verdict = "fail" if reasons else "pass"
    return {
        "item": name,
        "checks": dict(checks),
        "role": "judged",
        "verdict": verdict,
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


def section(record: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    found = record.get(name)
    return found if isinstance(found, Mapping) else {}


def _at(found: Sequence[Any], index: int) -> Any:
    return found[index] if index < len(found) else None


def compare_network(
    reference: Mapping[str, Any], port: Mapping[str, Any], tiny: bool
) -> list[dict[str, Any]]:
    """The items of the network case: each side's trace on its own (its
    calls and steps those registered, in order, each call with the position
    ids of its registered positions), then one item per registered call and
    per registered step, each well-formed, bound to the registered inputs
    (the ids each write writes, each step's state, noise level and estimate)
    and equal on both sides; the kernels observed."""
    expected_calls, expected_steps = network_trace(tiny)
    dims = dimensions(INSTRUCT, tiny)
    names = network_item_names(tiny)
    a = section(reference, "network").get(LONG)
    b = section(port, "network").get(LONG)
    if is_out_of_memory(a, b):
        return [item(name, {}, OUT_OF_MEMORY_REASON) for name in names]
    sides = [calls_and_steps(found, dims, BLOCK, attention=True) for found in (a, b)]

    def follows(found: tuple[list[Any], list[Any]] | None) -> bool:
        return (
            found is not None
            and [call_key(call) for call in found[0]] == expected_calls
            and all(positions_observed(call) for call in found[0])
            and [step_key(step) for step in found[1]] == expected_steps
        )

    # The registered ids of each write: the prompt, then the block.
    written = iter((LONG, ANSWER))
    writes = {
        index: next(written)
        for index, key in enumerate(expected_calls)
        if key.kind == "write"
    }

    def bound(call: Mapping[str, Any], index: int) -> bool:
        if index not in writes:
            return True
        registered = registered_ids(writes[index], tiny)
        return {name: call["ids"][name] for name in registered} == registered

    items = [
        item(
            names[0],
            {"reference_trace": follows(sides[0]), "port_trace": follows(sides[1])},
        )
    ]
    ref_calls, ref_steps = sides[0] or ([], [])
    port_calls, port_steps = sides[1] or ([], [])
    for index, key in enumerate(expected_calls):
        x, y = _at(ref_calls, index), _at(port_calls, index)
        checks = {
            f"{side}_registered": found is not None
            and call_key(found) == key
            and positions_observed(found)
            and bound(found, index)
            for side, found in (("reference", x), ("port", y))
        }
        if all(checks.values()):
            for field in COMPARED_CALL_FIELDS:
                checks[f"{field}_equal"] = x[field] == y[field]
            checks["attention_layouts_equal"] = [
                [entry[f] for f in LAYOUT_FIELDS] for entry in x["attention"]
            ] == [[entry[f] for f in LAYOUT_FIELDS] for entry in y["attention"]]
        items.append(item(names[1 + index], checks))
    offset = 1 + len(expected_calls)
    for index, key in enumerate(expected_steps):
        x, y = _at(ref_steps, index), _at(port_steps, index)
        inputs = REGISTERED_NETWORK_INPUTS[NETWORK_STEPS[index].name]
        checks = {
            f"{side}_registered": found is not None
            and step_key(found) == key
            and all(found[name] == value for name, value in inputs.items())
            for side, found in (("reference", x), ("port", y))
        }
        if all(checks.values()):
            for field in STEP_FIELDS:
                checks[f"{field}_equal"] = x[field] == y[field]
        items.append(item(names[offset + index], checks))

    def kernels(calls: list[Any]) -> list[list[Any]]:
        return [[entry["backend"] for entry in call["attention"]] for call in calls]

    a_kernels, b_kernels = kernels(ref_calls), kernels(port_calls)
    items.append(
        observation(
            f"network/{LONG}/kernels",
            equal=a_kernels == b_kernels,
            reference=sorted({str(k) for row in a_kernels for k in row}),
            port=sorted({str(k) for row in b_kernels for k in row}),
        )
    )
    return items


RUN_CHECKS = (
    "well_formed",
    "prompt_registered",
    "legal_trace",
    "output_cut",
    "writes_registered",
    "nfe_follows_trace",
)


def run_checks(
    material: object, side: str, run: Run, tiny: bool, prompt: object
) -> tuple[dict[str, bool], Mapping[str, Any] | None]:
    """One side's record of a run judged on its own, each check false when
    an earlier one is: well-formed (exactly its fields, its prompt of the
    registered length, the run's registered settings, every call and step
    well-formed); its prompt the registered ids (:data:`REGISTERED_PROMPTS`)
    and the side's recorded prompt ``prompt``; its calls and steps those the
    routine makes for the prompt and settings (:func:`routine_trace`: the
    prompt's write, ``steps + 1`` conditional calls per block with
    guidance's unconditional calls, the first step of a block without an
    estimate, the writes of every block but the last, the number of blocks
    from ``max_new_tokens``), each call with the position ids of its
    positions; its output cut to ``max_new_tokens`` ids of the vocabulary;
    the ids each write writes those of the prompt and then of each block of
    the output in turn; and its count of function evaluations from its
    trace (the publisher's: its denoising calls; the port's: every call)."""
    checks = dict.fromkeys(RUN_CHECKS, False)
    settings = "arguments" if side == "reference" else "sampler"
    fields = {"prompt_ids", "calls", "steps", "tokens", "nfe", settings}
    if not (isinstance(material, Mapping) and set(material) == fields):
        return checks, None
    dims = dimensions(run.checkpoint, tiny)
    new_tokens = max_new_tokens(tiny)
    length = registered_length(run.prompt_key, tiny)
    if side == "reference":
        registered = material[settings] == reference_arguments(run, tiny)
    else:
        registered = material[settings] == run.set.port_sampler(new_tokens)
    found = calls_and_steps(
        {"calls": material["calls"], "steps": material["steps"]},
        dims,
        run.set.block,
        attention=False,
    )
    if not (
        registered
        and found is not None
        and _ids(material["prompt_ids"])
        and len(material["prompt_ids"]) == length
        and _ids(material["tokens"])
        and _size(material["nfe"])
    ):
        return checks, None
    checks["well_formed"] = True
    ids = material["prompt_ids"]
    if not (matches_registered(ids, run.prompt_key, tiny) and ids == prompt):
        return checks, material
    checks["prompt_registered"] = True
    calls, steps = found
    expected_calls, expected_steps = routine_trace(run.set, length, new_tokens)
    if (
        [call_key(c) for c in calls] != expected_calls
        or not all(positions_observed(c) for c in calls)
        or [step_key(s) for s in steps] != expected_steps
    ):
        return checks, material
    checks["legal_trace"] = True
    tokens = material["tokens"]
    if len(tokens) != new_tokens or not all(0 <= t < dims.vocab for t in tokens):
        return checks, material
    checks["output_cut"] = True
    block = run.set.block
    written = [
        ids,
        *(tokens[k * block : (k + 1) * block] for k in range(len(tokens) // block)),
    ]
    found_writes = [call["ids"] for call in calls if call["kind"] == "write"]
    if found_writes != [ids_summary(w) for w in written[: len(found_writes)]]:
        return checks, material
    checks["writes_registered"] = True
    denoising = sum(call["kind"] != "write" for call in calls)
    checks["nfe_follows_trace"] = material["nfe"] == (
        denoising if side == "reference" else len(calls)
    )
    return checks, material


def compare_run(
    reference: Mapping[str, Any], port: Mapping[str, Any], run: Run, tiny: bool
) -> dict[str, Any]:
    """The item of a generation run: each side on its own
    (:func:`run_checks`), then the prompt, the tokens, every call and every
    step equal on both sides, and the port's count of function evaluations
    equal to the publisher's plus one write per block."""
    name = f"generation/{run.name}"
    a = section(reference, "generation").get(run.name)
    b = section(port, "generation").get(run.name)
    if is_out_of_memory(a, b):
        return item(name, {}, OUT_OF_MEMORY_REASON)
    a_prompt = section(reference, "prompts").get(run.prompt_key)
    b_prompt = section(port, "prompts").get(run.prompt_key)
    a_checks, x = run_checks(a, "reference", run, tiny, a_prompt)
    b_checks, y = run_checks(b, "port", run, tiny, b_prompt)
    checks = {
        **{f"reference_{check}": value for check, value in a_checks.items()},
        **{f"port_{check}": value for check, value in b_checks.items()},
    }
    if not all(checks.values()) or x is None or y is None:
        return item(name, checks)
    count = blocks(max_new_tokens(tiny), run.set.block)
    differing_call = common.first_differing_index(x["calls"], y["calls"])
    differing_step = common.first_differing_index(x["steps"], y["steps"])
    checks.update(
        {
            "prompt_equal": x["prompt_ids"] == y["prompt_ids"],
            "tokens_equal": x["tokens"] == y["tokens"],
            "calls_equal": differing_call is None,
            "steps_equal": differing_step is None,
            "nfe_is_the_publishers_and_one_write_per_block": (
                y["nfe"] == x["nfe"] + count
            ),
        }
    )
    return item(
        name,
        checks,
        first_differing_call=differing_call,
        first_differing_step=differing_step,
        first_differing_token=common.first_differing_index(x["tokens"], y["tokens"]),
        calls=len(x["calls"]),
        blocks=count,
    )


def _ends_well_formed(found: object) -> bool:
    return (
        isinstance(found, list)
        and len(found) == 2
        and all(well_formed(end, [], F64) for end in found)
    )


def _checkpoint_items(
    reference: Mapping[str, Any],
    port: Mapping[str, Any],
    checkpoint: Checkpoint,
    tiny: bool,
) -> dict[str, dict[str, Any]]:
    """The weights, files and tensors items of a checkpoint."""
    key = checkpoint.key
    a = section(section(reference, "checkpoints"), key)
    b = section(section(port, "checkpoints"), key)
    a_weights, b_weights = section(a, "weights"), section(b, "weights")
    if tiny:
        weights = {
            "reference_hashed": set(a_weights) == {TINY_WEIGHT_FILE},
            "port_hashed": set(b_weights) == {TINY_WEIGHT_FILE},
            "equal": a_weights == b_weights,
            "well_formed": all(
                isinstance(entry, Mapping)
                and set(entry) == {"sha256", "size"}
                and digest_well_formed(entry["sha256"])
                and _size(entry["size"])
                for entry in (*a_weights.values(), *b_weights.values())
            ),
        }
        files = {
            "reference_code": a.get("files") == CODE_SHA256,
            "port_none": b.get("files") == {},
        }
    else:
        pinned = {
            name: {"sha256": digest, "size": size}
            for name, (digest, size) in checkpoint.shards.items()
        }
        weights = {
            "pins_registered": bool(pinned),
            "reference_pinned": a_weights == pinned,
            "port_pinned": b_weights == pinned,
        }
        files = {
            "reference_pinned": a.get("files") == dict(checkpoint.files),
            "port_pinned": b.get("files") == checkpoint.port_files,
        }
    names = [f"checks/{kind}/{key}" for kind in ("weights", "files", "tensors")]
    items = {names[0]: item(names[0], weights), names[1]: item(names[1], files)}
    found_a, found_b = a.get("tensors"), b.get("tensors")
    if is_out_of_memory(found_a, found_b):
        items[names[2]] = item(names[2], {}, OUT_OF_MEMORY_REASON)
        return items
    a_tensors = found_a if isinstance(found_a, Mapping) else {}
    b_tensors = found_b if isinstance(found_b, Mapping) else {}
    dims = dimensions(checkpoint, tiny)
    table = [dims.vocab, dims.embed]
    differing = sorted(n for n, d in b_tensors.items() if a_tensors.get(n) != d)
    items[names[2]] = item(
        names[2],
        {
            "port_count": len(b_tensors) == tensor_count(checkpoint, tiny),
            "port_names_registered": material_digest(sorted(b_tensors))
            == PORT_TENSOR_NAMES[tiny],
            "reference_names_are_the_ports_and_the_ignored": set(a_tensors)
            == set(b_tensors) | IGNORED_TENSORS[key],
            "well_formed": all(
                digest_well_formed(d)
                for d in (*a_tensors.values(), *b_tensors.values())
            ),
            "every_tensor_equal": bool(b_tensors) and not differing,
            "table_well_formed": well_formed(a.get("table"), table, F32)
            and well_formed(b.get("table"), table, F32),
            "table_equal": a.get("table") == b.get("table"),
            "gamma_endpoints_well_formed": _ends_well_formed(a.get("gamma_endpoints"))
            and _ends_well_formed(b.get("gamma_endpoints")),
            "gamma_endpoints_equal": a.get("gamma_endpoints")
            == b.get("gamma_endpoints"),
        },
        tensors=len(b_tensors),
        differing=differing[:10],
    )
    return items


def probe_material(record: Mapping[str, Any], probe: str) -> object:
    """What a determinism probe repeats, as the record holds it: the network
    case, or a whole generation run."""
    if probe == "network":
        return section(record, "network").get(LONG)
    return section(record, "generation").get(probe)


PROBE_FIELDS = {"separate_execution", "first_sha256", "repeat_sha256", "equal"}


def probe_item(
    name: str, record: Mapping[str, Any], probe: str, side: str
) -> dict[str, Any]:
    """The item of a side's determinism probe. The first recording's digest
    is recomputed from the record; the repeat's digest and the mark of a
    separate execution are the producer's. Inconclusive when the device ran
    out of memory in the material or the repeat, and when only the
    publisher's repeat differs from its first recording (its routine does
    not reproduce itself, so a difference between the sides cannot be laid
    on the port); a port's repeat that differs fails."""
    found = section(record, "determinism").get(probe)
    material = probe_material(record, probe)
    if is_out_of_memory(found, material):
        return item(name, {}, OUT_OF_MEMORY_REASON)
    if not (isinstance(found, Mapping) and set(found) == PROBE_FIELDS):
        return item(name, {"present": False})
    first, again = found["first_sha256"], found["repeat_sha256"]
    checks = {
        "present": True,
        "material_present": bool(material),
        "first_digest_is_the_records": digest_well_formed(first)
        and material_digest(material) == first,
        "repeat_digest_well_formed": digest_well_formed(again),
        "separate_execution": found["separate_execution"] is True,
        "marked_as_computed": found["equal"] is (again == first),
        "repeat_digest_equal": again == first,
    }
    only_the_repeat = not checks["repeat_digest_equal"] and all(
        value for check, value in checks.items() if check != "repeat_digest_equal"
    )
    if side == "reference" and only_the_repeat:
        reason = "the publisher's routine gave another result when repeated"
        return item(name, checks, reason)
    return item(name, checks)


SECTIONS = ("checkpoints", "prompts", "network", "generation", "determinism")
RECORD_FIELDS = {
    "reference": {
        "schema",
        "kind",
        "name",
        "mode",
        "code",
        "environment",
        "torch_settings",
        "generator",
        "generate_defaults",
        *SECTIONS,
        "peak_memory",
    },
    "port": {
        "schema",
        "kind",
        "name",
        "mode",
        "code",
        "environment",
        "torch_settings",
        "generator",
        *SECTIONS,
        "peak_memory",
    },
}
CHECKPOINT_FIELDS = {
    "reference": {
        "weights",
        "files",
        "placement",
        "tensors",
        "table",
        "gamma_endpoints",
    },
    "port": {
        "weights",
        "files",
        "placement",
        "tensors",
        "table",
        "gamma_endpoints",
        "sampler_defaults",
    },
}


def fields_exact(record: Mapping[str, Any], side: str) -> bool:
    """A side's record has exactly its fields, and so do its code state and
    each checkpoint's entry (only its weights, files and the mark of running
    out of memory when the checkpoint could not be loaded)."""
    entries = section(record, "checkpoints").values()
    lost = {"weights", "files", "tensors"}
    fields = set(record)
    if (
        side == "reference"
        and entries
        and all(
            isinstance(entry, Mapping) and is_out_of_memory(entry.get("tensors"))
            for entry in entries
        )
    ):
        # No model was loaded, so the publisher's defaults were not read.
        fields.add("generate_defaults")
    return (
        fields == RECORD_FIELDS[side]
        and set(section(record, "code")) == {"commit", "clean"}
        and all(
            isinstance(entry, Mapping)
            and (
                set(entry) == CHECKPOINT_FIELDS[side]
                or (set(entry) == lost and is_out_of_memory(entry["tensors"]))
            )
            for entry in entries
        )
    )


def section_keys(name: str) -> set[str]:
    """The keys a record's section must have."""
    return {
        "checkpoints": set(CHECKPOINT_KEYS),
        "prompts": {*prompt_keys(), LONG, ANSWER},
        "network": {LONG},
        "generation": set(RUN_NAMES),
        "determinism": set(PROBES),
    }[name]


def _prompt_items(
    reference: Mapping[str, Any], port: Mapping[str, Any], tiny: bool
) -> dict[str, dict[str, Any]]:
    """The items of the prompts' ids: on each side the registered number of
    ids and the registered digest (:data:`REGISTERED_PROMPTS`), and equal
    ids."""
    a_prompts, b_prompts = section(reference, "prompts"), section(port, "prompts")
    registered = {
        *((f"checks/prompt/{key}", key) for key in prompt_keys()),
        (f"checks/prompt/instruct/{LONG}", LONG),
        (f"checks/answer/instruct/{ANSWER}", ANSWER),
    }
    items = {}
    for name, key in sorted(registered):
        a, b = a_prompts.get(key), b_prompts.get(key)
        items[name] = item(
            name,
            {
                "reference_registered": matches_registered(a, key, tiny),
                "port_registered": matches_registered(b, key, tiny),
                "ids_equal": _ids(a) and a == b,
            },
            registered=registered_ids(key, tiny),
        )
    return items


def _drawn(found: object) -> bool:
    return (
        isinstance(found, Mapping)
        and set(found) == {"seed", "draw"}
        and found["seed"] == SEED
        and well_formed(found["draw"], [1, BLOCK, cases.EMBED_DIM], F64)
    )


def judge_checks(
    reference: Mapping[str, Any],
    port: Mapping[str, Any],
    tiny: bool,
    identity: Identity | None = None,
) -> list[dict[str, Any]]:
    """The registered checks (:func:`check_names_of`), each from both
    records; material missing or malformed on either side fails its
    check."""
    items = _prompt_items(reference, port, tiny)
    for checkpoint in CHECKPOINTS:
        items.update(_checkpoint_items(reference, port, checkpoint, tiny))
    a, b = reference.get("generator"), port.get("generator")
    items["checks/generator"] = item(
        "checks/generator",
        {
            "reference_well_formed": _drawn(a),
            "port_well_formed": _drawn(b),
            "first_draw_equal": _drawn(a) and a == b,
        },
    )
    defaults = {
        "reference_signature": reference.get("generate_defaults") == SIGNATURE_DEFAULTS
    }
    loaded = True
    for checkpoint in CHECKPOINTS:
        found = section(section(port, "checkpoints"), checkpoint.key)
        loaded &= not is_out_of_memory(found.get("tensors"))
        defaults[f"port_{checkpoint.key}"] = found.get(
            "sampler_defaults"
        ) == default_sampler_settings(checkpoint)
    items["checks/sampler_defaults"] = item(
        "checks/sampler_defaults",
        defaults,
        None if loaded else OUT_OF_MEMORY_REASON,
    )
    items["checks/sections"] = item(
        "checks/sections",
        {
            **{
                f"{side}_{name}": set(section(record, name)) == section_keys(name)
                for side, record in (("reference", reference), ("port", port))
                for name in SECTIONS
            },
            **{
                f"{side}_fields": fields_exact(record, side)
                for side, record in (("reference", reference), ("port", port))
            },
        },
    )
    for side, record in (("reference", reference), ("port", port)):
        for probe in PROBES:
            name = f"checks/determinism/{side}/{probe}"
            items[name] = probe_item(name, record, probe, side)
    if not tiny:
        a_code, b_code = section(reference, "code"), section(port, "code")
        items["checks/clean_code"] = item(
            "checks/clean_code",
            {
                "reference_clean": a_code.get("clean") is True,
                "port_clean": b_code.get("clean") is True,
                "port_commit_recorded": is_commit(b_code.get("commit")),
                "reference_registered": identity == registered_reference(NAME),
            },
        )
    return [items[name] for name in check_names_of(tiny)]


def summary_of(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The counts of the judged items and their verdict: ``fail`` if one
    failed, else ``inconclusive`` if one is, else ``pass`` (None without
    judged items)."""
    verdicts = [entry["verdict"] for entry in items if entry["role"] == "judged"]
    failed = verdicts.count("fail")
    inconclusive = verdicts.count("inconclusive")
    if failed:
        verdict: str | None = "fail"
    elif inconclusive:
        verdict = "inconclusive"
    else:
        verdict = "pass" if verdicts else None
    return {
        "judged": len(verdicts),
        "passed": verdicts.count("pass"),
        "failed": failed,
        "inconclusive": inconclusive,
        "observations": len(items) - len(verdicts),
        "verdict": verdict,
    }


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
    network = compare_network(reference, port, tiny)
    generation = [compare_run(reference, port, run, tiny) for run in RUNS]
    overall = summary_of(checks + network + generation)
    overall["registered"] = registered_total(tiny)
    if overall["judged"] != overall["registered"]:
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


_ITEM_FIELDS = {"item": str, "checks": dict, "role": str, "reasons": list}
RESULT_FIELDS = (
    "schema",
    "kind",
    "name",
    "mode",
    "code",
    "environment",
    "reference",
    "port",
    "checks",
    "network",
    "generation",
    "summary",
)


def check_result(result: Mapping[str, Any]) -> None:
    """The schema of a comparison record.

    Raises:
        ValueError: If a field is missing or of another type, or a verdict
            is not ``pass``, ``fail``, ``inconclusive`` or None.
    """
    for field in RESULT_FIELDS:
        if field not in result:
            raise ValueError(f"the record has no {field}")
    if result["schema"] != SCHEMA:
        raise ValueError(f"the record's schema must be {SCHEMA}")
    if result["kind"] != "comparison":
        raise ValueError(f"unknown record kind {result['kind']!r}")
    for name in ("checks", "network", "generation"):
        entries = result[name]
        if not isinstance(entries, list):
            raise ValueError(f"{name} must be a list")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"an item of {name} is not an object")
            for field, kind in _ITEM_FIELDS.items():
                if not isinstance(entry.get(field), kind):
                    raise ValueError(
                        f"{field} of an item of {name} is not {kind.__name__}"
                    )
            if entry.get("verdict") not in ("pass", "fail", "inconclusive", None):
                raise ValueError(f"unknown verdict {entry.get('verdict')!r}")
