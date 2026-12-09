"""Unconditional generation scored by a fixed scorer and by entropy."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import torch
from torch import Tensor

from dlmkit.evaluation._tasks import (
    GenerationRequest,
    GenerationTask,
    TaskScores,
    register_task,
)
from dlmkit.evaluation.metrics.entropy import sequence_unigram_entropy


@register_task("unconditional_generation")
class UnconditionalGeneration(GenerationTask):
    """Generate ``num_samples`` sequences of ``seq_len`` tokens from nothing,
    and score them: the generative perplexity under a fixed scorer, and the
    unigram entropy of each sequence.

    The examples are generated (their indices); the requests have no prompt.
    Each generated sequence is decoded to text with ``decode`` and, when a
    ``scorer`` is given, re-tokenised and scored by it
    (:func:`dlmkit.evaluation.score_texts`, with ``eos_targets`` and
    ``max_length``). Metrics:

    - ``generative_perplexity`` (with a scorer): the perplexity of the scored
      targets over all samples, token-weighted (``reduction="tokens"``) or the
      mean of the per-sample perplexities (``"samples"``), as
      :func:`dlmkit.evaluation.perplexity_from_nll` computes it. A value that
      is not finite is reported, not raised, with either reduction, so that a
      finished run is not lost at its last step: ``inf`` where the exponential
      overflows or a sample's negative log-likelihood is ``inf``, ``nan``
      where one is ``nan``. :func:`dlmkit.evaluation.generative_perplexity`
      and ``perplexity_from_nll`` raise ``ValueError`` there instead.
    - ``scored_tokens`` (with a scorer): the number of scored targets; samples
      without one count in ``samples_without_targets``.
    - ``truncated_texts`` and ``dropped_tokens`` (with a scorer): the texts
      longer than ``max_length`` scorer ids, scored on a prefix only, and the
      ids cut off. With ``truncation="error"`` (the default) a truncated
      text stops the run instead.
    - ``entropy``: the mean over samples of the unigram entropy of each
      sequence's generated token ids, in nats
      (:func:`dlmkit.evaluation.sequence_unigram_entropy`).

    Per example: ``nll_sum`` and ``scored_tokens`` (with a scorer) and
    ``entropy``.

    With a sampler whose rows end at different lengths, :meth:`score` takes
    them (``lengths``): each row is read, for the entropy and the decoding,
    only up to its end (its EOS included).

    Args:
        num_samples: The number of sequences.
        seq_len: The canvas length.
        decode: Turns one sequence's token ids into text (for example a
            tokenizer's ``decode``); required with a scorer.
        decoding: A human-readable description of ``decode`` and its options
            (for example ``"gpt2 tokenizer.decode, skip_special_tokens=False"``),
            recorded with the result; required with a scorer, since the
            decoding decides what the scorer sees.
        scorer: A loaded scorer (:func:`dlmkit.evaluation.load_scorer`), or
            ``None`` for the entropy only.
        eos_targets: Which end-of-text targets the scorer counts
            (``"exclude"`` or ``"first"``, see ``score_texts``).
        reduction: ``"tokens"`` or ``"samples"``.
        max_length: The scorer's truncation of each text.
        truncation: ``"error"`` (default) or ``"allow"``: whether a text
            longer than ``max_length`` scorer ids is an error or is scored on
            its prefix (and counted).
    """

    def __init__(
        self,
        num_samples: int,
        seq_len: int,
        *,
        decode: Callable[[list[int]], str] | None = None,
        scorer: Any = None,
        eos_targets: Literal["exclude", "first"] = "exclude",
        reduction: Literal["tokens", "samples"] = "tokens",
        max_length: int = 1024,
        decoding: str | None = None,
        truncation: Literal["error", "allow"] = "error",
    ) -> None:
        if (
            isinstance(num_samples, bool)
            or not isinstance(num_samples, int)
            or num_samples < 1
        ):
            raise ValueError(
                f"num_samples must be a positive integer, got {num_samples!r}"
            )
        if scorer is not None and decode is None:
            raise ValueError("a scorer needs decode, to turn tokens into text")
        if scorer is not None and (
            not isinstance(decoding, str) or not decoding.strip()
        ):
            raise ValueError(
                "a scorer needs decoding, a description of decode and its options "
                "for the record"
            )
        if truncation not in ("error", "allow"):
            raise ValueError(
                f"truncation must be 'error' or 'allow', got {truncation!r}"
            )
        if eos_targets not in ("exclude", "first"):
            raise ValueError(
                f"eos_targets must be 'exclude' or 'first', got {eos_targets!r}"
            )
        if reduction not in ("tokens", "samples"):
            raise ValueError(
                f"reduction must be 'tokens' or 'samples', got {reduction!r}"
            )
        GenerationRequest(seq_len=seq_len)  # checks seq_len
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.decode = decode
        self.scorer = scorer
        self.eos_targets = eos_targets
        self.reduction = reduction
        self.max_length = max_length
        self.decoding = decoding
        self.truncation = truncation

    def examples(self) -> list[dict[str, Any]]:
        return [{"index": i} for i in range(self.num_samples)]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        return GenerationRequest(seq_len=self.seq_len)

    def score(
        self,
        examples: Sequence[Mapping[str, Any]],
        tokens: Tensor,
        *,
        lengths: Tensor | None = None,
    ) -> TaskScores:
        """Score the generated rows, each up to its end ``lengths[i]`` when
        given (see :meth:`dlmkit.evaluation.GenerationTask.score`), or whole."""
        if lengths is None:
            outputs = list(tokens)
            entropy = sequence_unigram_entropy(tokens.to(torch.int64)).tolist()
        else:
            outputs = [
                row[: int(end)] for row, end in zip(tokens, lengths, strict=True)
            ]
            entropy = [
                float(sequence_unigram_entropy(row[None].to(torch.int64))[0])
                for row in outputs
            ]
        rows: list[dict[str, float]] = [{"entropy": value} for value in entropy]
        if self.scorer is None or self.decode is None:
            return TaskScores(per_example=rows)
        from dlmkit.evaluation.metrics.perplexity import check_truncation
        from dlmkit.evaluation.metrics.scoring import score_texts

        texts = [self.decode(row.tolist()) for row in outputs]
        scored = score_texts(
            self.scorer, texts, max_length=self.max_length, eos_targets=self.eos_targets
        )
        check_truncation(scored, self.truncation, self.max_length)
        dropped = (scored.encoded_lengths - scored.lengths).tolist()
        for row, nll_sum, count, cut in zip(
            rows, scored.nll_sum.tolist(), scored.count.tolist(), dropped, strict=True
        ):
            row["nll_sum"] = nll_sum
            row["scored_tokens"] = float(count)
            row["dropped_tokens"] = float(cut)
        return TaskScores(per_example=rows)

    def aggregate(self, scores: Sequence[TaskScores]) -> dict[str, float]:
        import math

        rows = [row for batch in scores for row in batch.per_example]
        metrics = {"entropy": sum(row["entropy"] for row in rows) / len(rows)}
        if self.scorer is None:
            return metrics
        counted = [row for row in rows if row["scored_tokens"] > 0]
        tokens = sum(row["scored_tokens"] for row in counted)
        metrics["scored_tokens"] = tokens
        metrics["samples_without_targets"] = float(len(rows) - len(counted))
        metrics["truncated_texts"] = float(
            sum(row["dropped_tokens"] > 0 for row in rows)
        )
        metrics["dropped_tokens"] = sum(row["dropped_tokens"] for row in rows)
        if not counted:
            metrics["generative_perplexity"] = math.nan
        elif self.reduction == "tokens":
            nll = torch.tensor([row["nll_sum"] for row in counted], dtype=torch.float64)
            metrics["generative_perplexity"] = float(torch.exp(nll.sum() / tokens))
        else:
            from dlmkit.evaluation.metrics.perplexity import mean_perplexity

            row_means = torch.tensor(
                [row["nll_sum"] / row["scored_tokens"] for row in counted],
                dtype=torch.float64,
            )
            metrics["generative_perplexity"] = float(mean_perplexity(row_means))
        return metrics

    def config(self) -> dict[str, Any]:
        pin = getattr(self.scorer, "pin", None)
        return {
            "num_samples": self.num_samples,
            "seq_len": self.seq_len,
            "scorer": None
            if pin is None
            else {"repository": pin.repository, "revision": pin.revision},
            "eos_targets": self.eos_targets,
            "reduction": self.reduction,
            "max_length": self.max_length,
            "decoding": self.decoding,
            "truncation": self.truncation,
        }
