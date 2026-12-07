"""Code infilling on a fixed canvas: HumanEval single-line infilling.

The benchmark is that of Fried et al. (2022), "InCoder: A Generative Model
for Code Infilling and Synthesis" (arXiv:2204.05999, section 4.1): each
non-blank line of a HumanEval function's canonical implementation is masked
in turn, and the model fills it given the code before (the prompt with the
docstring, and the lines above) and after it. The released set of Bavarian
et al. (2022), "Efficient Training of Language Models to Fill in the Middle"
(arXiv:2207.14255), has 1,033 such examples (``HumanEval-SingleLineInfilling``
with the fields ``task_id``, ``prompt``, ``suffix``, ``canonical_solution``,
``test`` and ``entry_point``); diffusion language models report it, for
example Gong et al. (2024), "Scaling Diffusion Language Models via
Adaptation from Autoregressive Models" (arXiv:2410.17891).

The request is the infilling form a diffusion model takes directly: the
prefix and the suffix are fixed positions and the middle is free, with as
many free positions as the reference middle has tokens (the oracle length).
The metric computed here is the exact match of the infilled line; the
functional pass rate, which needs the generated code to be executed against
the tests, is not computed by DLMKit (the generated middles can be kept and
run by the benchmark's own harness).
"""

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch

from dlmkit.evaluation._tasks import (
    GenerationRequest,
    GenerationTask,
    TaskScores,
    register_task,
)

HUMANEVAL_INFILLING = {
    "repo_id": "loubnabnl/humaneval_infilling",
    "revision": "ad46002f24b153968a3d0949e6fa9576780530ba",
    "data_file": "data/HumanEval-SingleLineInfilling.jsonl",
}
"""A Hub copy (MIT licence, as the original) of the single-line set at a fixed
commit. Its rows were checked to equal those of
``data/HumanEval-SingleLineInfilling.jsonl.gz`` in GitHub
``openai/human-eval-infilling`` (``docs/concepts/evaluation/benchmarks.md``,
"Code infilling")."""

_COMMIT = re.compile(r"[0-9a-f]{40}")


def normalise_lines(text: str) -> str:
    """``text`` with the trailing whitespace of every line and the trailing
    empty lines removed; the comparison of :class:`HumanEvalInfilling`'s
    ``exact_match``."""
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


@register_task("humaneval_infilling")
class HumanEvalInfilling(GenerationTask):
    """HumanEval single-line infilling (Fried et al., 2022; the set of
    Bavarian et al., 2022) as fixed-position infilling.

    Each example is a prefix (``prompt``), the reference middle
    (``canonical_solution``, one line) and a suffix. The request is the
    canvas ``leading_ids + encode(prefix) + [free] * n + encode(suffix)``,
    where ``n`` is the number of tokens of ``encode(middle)`` (the oracle
    length; each part is encoded alone, without special tokens). The free
    positions are decoded with ``decode`` and compared with the reference.
    Metrics per example, averaged by the task:

    - ``exact_match``: 1 if the decoded middle equals the reference middle
      after :func:`normalise_lines` (trailing whitespace of each line and
      trailing empty lines removed; leading indentation is compared).
    - ``middle_tokens``: the number of free positions.

    Encoding the parts apart can tokenise the boundaries differently from
    the whole text; ``reference_roundtrip_failures`` in the configuration counts the
    examples whose reference middle does not survive
    ``decode(encode(middle))`` after normalisation (those cannot be
    matched).

    Args:
        problems: Rows with ``prompt``, ``suffix`` and ``canonical_solution``
            (and optionally ``task_id``), as in the released set.
        encode: Text to token ids without special tokens (for a
            transformers tokenizer, ``lambda s: tok.encode(s,
            add_special_tokens=False)``).
        decode: Token ids to text.
        tokenization: A description of ``encode`` and ``decode`` for the
            record (required: the canvas and the decoded text depend on it).
        leading_ids: Tokens fixed before the prefix (a beginning-of-sequence
            token, for a model trained with one).
        limit: Use only the first ``limit`` problems.

    Raises:
        ValueError: If a row lacks a field, the description is empty, or a
            part encodes to no token where one is needed (the middle, or
            both the prefix and the leading ids).
    """

    def __init__(
        self,
        problems: Iterable[Mapping[str, Any]],
        *,
        encode: Callable[[str], Sequence[int]],
        decode: Callable[[list[int]], str],
        tokenization: str,
        leading_ids: Sequence[int] = (),
        limit: int | None = None,
    ) -> None:
        if not isinstance(tokenization, str) or not tokenization.strip():
            raise ValueError("tokenization must describe encode and decode")
        rows: list[dict[str, Any]] = []
        for index, row in enumerate(list(problems)[:limit]):
            missing = {"prompt", "suffix", "canonical_solution"} - set(row)
            if missing:
                raise ValueError(f"problem {index} lacks {sorted(missing)}")
            rows.append(
                {
                    "index": index,
                    "task_id": str(row.get("task_id", index)),
                    "prefix": str(row["prompt"]),
                    "middle": str(row["canonical_solution"]),
                    "suffix": str(row["suffix"]),
                }
            )
        self.problems = rows
        self.encode = encode
        self.decode = decode
        self.tokenization = tokenization
        self.leading_ids = [int(i) for i in leading_ids]
        self._source: dict[str, Any] | None = None
        self._canvases: dict[int, tuple[list[int], int, list[int]]] = {}

    @classmethod
    def from_hub(
        cls,
        repo_id: str = HUMANEVAL_INFILLING["repo_id"],
        *,
        revision: str = HUMANEVAL_INFILLING["revision"],
        data_file: str = HUMANEVAL_INFILLING["data_file"],
        **kwargs: Any,
    ) -> "HumanEvalInfilling":
        """The task on a JSON-lines file of a dataset repository on the Hub,
        read with ``datasets`` (extra ``datasets``) at a fixed revision (a
        commit id). The default is the single-line set of
        :data:`HUMANEVAL_INFILLING`. The file is read as JSON lines (the
        repository's loading script, which ``datasets`` no longer runs, is
        not used). ``kwargs`` go to the task.

        Raises:
            ValueError: If ``revision`` is not a full lower-case commit id.
        """
        if not isinstance(revision, str) or not _COMMIT.fullmatch(revision):
            raise ValueError(
                f"revision must be a full lower-case commit id, got {revision!r}"
            )
        from dlmkit._optional import import_optional

        datasets = import_optional("datasets")
        dataset = datasets.load_dataset(
            "json",
            data_files=f"hf://datasets/{repo_id}@{revision}/{data_file}",
            split="train",
        )
        rows = [dict(row) for row in dataset]
        task = cls(rows, **kwargs)
        task._source = {
            "repo_id": repo_id,
            "revision": revision,
            "data_file": data_file,
            "num_rows": len(rows),
        }
        return task

    def provenance(self) -> dict[str, Any]:
        """The number and SHA-256 of the examples used and, for a task read
        from the Hub, its repository, revision, file and rows read."""
        return {**super().provenance(), **(self._source or {})}

    def examples(self) -> list[dict[str, Any]]:
        return [dict(problem) for problem in self.problems]

    def _canvas(self, example: Mapping[str, Any]) -> tuple[list[int], int, list[int]]:
        index = int(example["index"])
        if index not in self._canvases:
            head = self.leading_ids + list(self.encode(example["prefix"]))
            middle = len(self.encode(example["middle"]))
            tail = list(self.encode(example["suffix"]))
            if not head or middle == 0:
                raise ValueError(
                    f"problem {index}: the prefix (with leading_ids) and the "
                    "middle must encode to at least one token"
                )
            self._canvases[index] = (head, middle, tail)
        return self._canvases[index]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        head, middle, tail = self._canvas(example)
        length = len(head) + middle + len(tail)
        # The free positions' tokens are not read; a prefix token is a token
        # of the vocabulary other than the mask.
        ids = torch.tensor(head + [head[-1]] * middle + tail)
        mask = torch.ones(length, dtype=torch.bool)
        mask[len(head) : len(head) + middle] = False
        return GenerationRequest(seq_len=length, prompt_ids=ids, prompt_mask=mask)

    def middle_text(self, example: Mapping[str, Any], tokens: torch.Tensor) -> str:
        """The decoded free positions of one generated canvas."""
        head, middle, _ = self._canvas(example)
        return self.decode(tokens[len(head) : len(head) + middle].tolist())

    def score(
        self, examples: Sequence[Mapping[str, Any]], tokens: torch.Tensor
    ) -> TaskScores:
        rows = []
        for example, sequence in zip(examples, tokens, strict=True):
            generated = self.middle_text(example, sequence)
            match = normalise_lines(generated) == normalise_lines(example["middle"])
            rows.append(
                {
                    "exact_match": float(match),
                    "middle_tokens": float(self._canvas(example)[1]),
                }
            )
        return TaskScores(per_example=rows)

    def config(self) -> dict[str, Any]:
        roundtrip = sum(
            normalise_lines(self.decode(list(self.encode(p["middle"]))))
            != normalise_lines(p["middle"])
            for p in self.problems
        )
        return {
            "num_problems": len(self.problems),
            "middle_length": "oracle (tokens of the reference middle)",
            "tokenization": self.tokenization,
            "leading_ids": self.leading_ids,
            "reference_roundtrip_failures": roundtrip,
            "metric": "exact_match after normalise_lines; pass rate not computed",
        }
