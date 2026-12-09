"""The zero-shot prompt-completion form shared by the tasks in the convention
of Zhao et al. (2025), "d1: Scaling Reasoning in Diffusion Large Language
Models via Reinforcement Learning" (arXiv:2504.12216): an instruction and a
question in one user message, the chat template with its generation prompt,
a prefilled ``<reasoning>`` tag, and a fixed number of free positions for
the answer, which is decoded to text and scored."""

import hashlib
import inspect
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import torch
from torch import Tensor

from dlmkit.evaluation._tasks import GenerationRequest, GenerationTask, TaskScores

PREFILL = "<reasoning>"
"""The text appended after the chat template's generation prompt: the
convention starts every answer with its reasoning tag."""


class ChatTokenizer(Protocol):
    """What the prompted tasks need of a tokenizer (a transformers tokenizer
    has it)."""

    def apply_chat_template(self, conversation: Any, /, **kwargs: Any) -> Any: ...

    def encode(self, text: str, /, **kwargs: Any) -> list[int]: ...

    def decode(self, token_ids: Any, /, **kwargs: Any) -> str: ...


def sha256_text(text: str) -> str:
    """The SHA-256 of ``text`` in UTF-8, in hexadecimal."""
    return hashlib.sha256(text.encode()).hexdigest()


def _takes_length(answer_text: Any) -> bool:
    """Whether a bound ``answer_text`` takes a second argument, the row's
    end."""
    try:
        inspect.signature(answer_text).bind(None, 0)
    except TypeError:
        return False
    return True


def _check_answer_text(task: "PromptedTask") -> None:
    """Refuse a prompted task whose ``answer_text`` takes no length, for
    rows that end at different lengths.

    Raises:
        ValueError: If ``task.answer_text`` takes no second argument.
    """
    if not _takes_length(task.answer_text):
        raise ValueError(
            f"{type(task).__name__}.answer_text takes no length, so it would read "
            "each row past its end; give it answer_text(self, tokens, "
            "length=None), or evaluate with a fixed-length sampler"
        )


def positive_length(gen_length: object) -> int:
    if isinstance(gen_length, bool) or not isinstance(gen_length, int):
        raise TypeError(f"gen_length must be an integer, got {gen_length!r}")
    if gen_length < 1:
        raise ValueError(f"gen_length must be positive, got {gen_length}")
    return gen_length


class PromptedTask(GenerationTask):
    """A task whose request is a chat prompt and ``gen_length`` free
    positions after it, scored on the decoded text of the free positions.

    The prompt is ``tokenizer.apply_chat_template`` applied to one user
    message, ``system_prompt + "\\n\\n" + question``, with the generation
    prompt added (``add_generation_prompt=True``), followed by ``prefill``,
    encoded without adding special tokens (the template writes them). The
    answer is ``tokenizer.decode`` of the free positions with
    ``skip_special_tokens=False``; with a sampler whose rows end at
    different lengths (``lengths`` passed to :meth:`score`), of the free
    positions up to the row's end (its EOS included). A subclass gives
    :meth:`examples` (each with a ``"question"``), :meth:`score_answer` and
    its own :meth:`config` entries.
    """

    def __init__(
        self,
        *,
        tokenizer: ChatTokenizer,
        gen_length: int,
        system_prompt: str,
        prefill: str = PREFILL,
    ) -> None:
        self.tokenizer = tokenizer
        self.gen_length = positive_length(gen_length)
        self.system_prompt = system_prompt
        self.prefill = prefill
        self._source: dict[str, Any] | None = None

    def prompt_text(self, example: Mapping[str, Any]) -> str:
        """The prompt of one example, as text."""
        messages = [
            {
                "role": "user",
                "content": self.system_prompt + "\n\n" + example["question"],
            }
        ]
        text = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        return str(text) + self.prefill

    def prompt_ids(self, example: Mapping[str, Any]) -> list[int]:
        """The token ids of :meth:`prompt_text`."""
        ids = list(
            self.tokenizer.encode(self.prompt_text(example), add_special_tokens=False)
        )
        if not ids:
            raise ValueError("the prompt encodes to no token")
        return ids

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        prompt = self.prompt_ids(example)
        length = len(prompt) + self.gen_length
        # The free positions' tokens are not read; a token of the prompt is a
        # token of the vocabulary other than the mask.
        ids = torch.tensor(prompt + [prompt[0]] * self.gen_length)
        mask = torch.zeros(length, dtype=torch.bool)
        mask[: len(prompt)] = True
        return GenerationRequest(seq_len=length, prompt_ids=ids, prompt_mask=mask)

    def answer_text(self, tokens: Tensor, length: int | None = None) -> str:
        """The text of one generated sequence's free positions (its last
        ``gen_length`` tokens), up to ``length`` (the sequence's end, in its
        own coordinates) when given."""
        if length is None:
            span = tokens[-self.gen_length :]
        else:
            start = max(0, tokens.shape[-1] - self.gen_length)
            span = tokens[start : int(length)]
        return self.tokenizer.decode(span.tolist(), skip_special_tokens=False)

    @abstractmethod
    def score_answer(self, example: Mapping[str, Any], answer: str) -> dict[str, float]:
        """The per-example metrics of one decoded answer."""

    def score(
        self,
        examples: Sequence[Mapping[str, Any]],
        tokens: Tensor,
        *,
        lengths: Tensor | None = None,
    ) -> TaskScores:
        """Score the answers: the free positions of each row, up to its end
        ``lengths[i]`` when given (see
        :meth:`dlmkit.evaluation.GenerationTask.score`).

        Without ``lengths``, :meth:`answer_text` is called with the row only,
        as before, so a subclass's own ``answer_text(self, tokens)`` keeps
        working. With ``lengths``, it is called with the row and its end; a
        subclass whose ``answer_text`` takes no second argument is refused
        then (``ValueError``) rather than scored on the full width. This is
        found before generating by :func:`dlmkit.evaluation.evaluate` when
        the task's ``score`` is this method, and otherwise (a subclass's own
        ``score`` that calls it) when the first batch is scored.

        Raises:
            ValueError: With ``lengths``, if ``answer_text`` takes no length.
        """
        if lengths is None:
            # The one-argument call, which a subclass's own answer_text takes;
            # each row is decoded and then scored, one row at a time.
            return TaskScores(
                per_example=[
                    self.score_answer(example, self.answer_text(sequence))
                    for example, sequence in zip(examples, tokens, strict=True)
                ]
            )
        _check_answer_text(self)
        return TaskScores(
            per_example=[
                self.score_answer(example, self.answer_text(sequence, int(end)))
                for example, sequence, end in zip(
                    examples, tokens, lengths.tolist(), strict=True
                )
            ]
        )

    def provenance(self) -> dict[str, Any]:
        """The number and SHA-256 of the examples used and, for a task read
        from rows or the Hub, its columns and (Hub) repository, revision,
        split and number of rows read."""
        return {**super().provenance(), **(self._source or {})}

    def prompt_config(self) -> dict[str, Any]:
        """The prompt's part of :meth:`config`: the length, the hashes of the
        instruction and the chat template, the prefill, the decoding and the
        tokenizer's class and ``name_or_path``."""
        template = getattr(self.tokenizer, "chat_template", None)
        name = getattr(self.tokenizer, "name_or_path", None)
        cls = type(self.tokenizer)
        return {
            "gen_length": self.gen_length,
            "system_prompt_sha256": sha256_text(self.system_prompt),
            "prefill": self.prefill,
            "decoding": "tokenizer.decode(free positions, skip_special_tokens=False)",
            "tokenizer": {
                "class": f"{cls.__module__}.{cls.__qualname__}",
                "name_or_path": name if isinstance(name, str) else None,
                "chat_template_sha256": sha256_text(template)
                if isinstance(template, str)
                else None,
            },
        }
