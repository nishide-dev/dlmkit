"""The option of LLaDA's step and sampler that takes end-of-sequence tokens
out of the low-confidence ranking (``confidence_eos_token_id``).

LLaDA's paper (Nie et al., 2025, arXiv:2502.09992, Appendix B.4) sets the
confidence of the EOS token to zero during sampling of LLaDA 8B Instruct;
the option sets the logits of the given tokens to ``-inf`` in the softmax
that gives the confidence, after the candidates are chosen.
"""

from collections.abc import Sequence
from typing import Any

import pytest
import torch

from dlmkit.functional.remasking import llada_step
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import LLaDASampler, Sampler, StepSampler
from tests.samplers.test_published_samplers import MODELS, PROMPT, SEQ_LEN, VALID

MASK = 7
EOT = 6


def _logits(probabilities: list[list[float]]) -> torch.Tensor:
    """Logits ``[1, L, 8]`` whose softmax is the given distributions."""
    return torch.tensor([probabilities], dtype=torch.float64).log().float()


def _row(token: int, p: float, eot: float) -> list[float]:
    """A distribution with ``p`` on ``token``, ``eot`` on EOT and the rest
    spread evenly over the other non-mask tokens (none on the mask)."""
    others = [i for i in range(MASK) if i not in (token, EOT)]
    rest = (1 - p - (eot if token != EOT else 0.0)) / len(others)
    row = [rest if i in others else 0.0 for i in range(MASK + 1)]
    row[EOT] = eot
    row[token] = p
    row[MASK] = 1e-30
    return row


X = torch.tensor([[MASK, MASK]])
BEYOND = torch.zeros(1, 2, dtype=torch.bool)


def _step(
    logits: torch.Tensor, count: int, ids: int | Sequence[int] | None
) -> list[int]:
    out = llada_step(
        logits, X, torch.tensor([count]), BEYOND, MASK, confidence_eos_token_id=ids
    )
    return out[0].tolist()


def test_a_suppressed_candidate_ranks_last_and_keeps_its_token() -> None:
    # Position 0 predicts EOT with probability 0.9, position 1 predicts 0
    # with 0.3. Without the option position 0 is revealed first; with it,
    # its confidence is 0 and position 1 goes first. Revealed, a position
    # still receives its candidate, EOT included.
    logits = _logits([_row(EOT, 0.9, 0.0), _row(0, 0.3, 0.0)])
    assert _step(logits, 1, None) == [EOT, MASK]
    assert _step(logits, 1, (EOT,)) == [MASK, 0]
    assert _step(logits, 2, (EOT,)) == [EOT, 0]


def test_the_other_confidences_are_taken_without_the_suppressed_tokens() -> None:
    # Position 0: candidate 0 with 0.5, EOT 0.4. Position 1: candidate 1
    # with 0.6, EOT 0. Without the option 0.6 > 0.5 reveals position 1;
    # with it, position 0's confidence is 0.5 / (1 - 0.4) = 0.83 > 0.6.
    logits = _logits([_row(0, 0.5, 0.4), _row(1, 0.6, 0.0)])
    assert 0.5 / (1 - 0.4) > 0.6
    assert _step(logits, 1, None) == [MASK, 1]
    assert _step(logits, 1, (EOT,)) == [0, MASK]


def test_without_ids_the_step_is_unchanged() -> None:
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 10, 16, generator=generator, dtype=torch.float32)
    x = torch.where(torch.rand(3, 10, generator=generator) < 0.6, 15, 2)
    beyond = torch.zeros_like(x, dtype=torch.bool)
    counts = torch.tensor([2, 1, 3])
    for temperature in (0.0, 0.8):
        g = torch.Generator().manual_seed(1)
        outputs = [
            llada_step(
                logits, x, counts, beyond, 15, temperature=temperature, generator=g
            )
        ]
        states = [g.get_state()]
        for ids in (None,):
            g = torch.Generator().manual_seed(1)
            outputs.append(
                llada_step(
                    logits,
                    x,
                    counts,
                    beyond,
                    15,
                    temperature=temperature,
                    generator=g,
                    confidence_eos_token_id=ids,
                )
            )
            states.append(g.get_state())
        for output, state in zip(outputs[1:], states[1:], strict=True):
            assert torch.equal(output, outputs[0])
            assert torch.equal(state, states[0])


def test_the_option_does_not_change_the_draws_or_random_remasking() -> None:
    # The option only changes the softmax of the confidence: the candidates
    # and the generator's state are those without it, and random remasking,
    # which draws its confidences, is not affected.
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 6, 8, generator=generator)
    x = torch.tensor([[1, MASK, MASK, MASK, MASK, MASK]] * 2)
    beyond = torch.zeros_like(x, dtype=torch.bool)
    for remasking in ("low_confidence", "random"):
        states, outputs = [], []
        for ids in (None, (EOT, 5)):
            g = torch.Generator().manual_seed(2)
            outputs.append(
                llada_step(
                    logits,
                    x,
                    torch.tensor([5, 5]),
                    beyond,
                    MASK,
                    temperature=0.5,
                    remasking=remasking,
                    generator=g,
                    confidence_eos_token_id=ids,
                )
            )
            states.append(g.get_state())
        assert torch.equal(states[0], states[1])
        # All five positions are revealed: the same candidates either way.
        assert torch.equal(outputs[0], outputs[1])


def _sample(runner: Any, model: Any) -> Any:
    return runner.sample_bound(
        model,
        generator=torch.Generator().manual_seed(5),
        prompt_ids=PROMPT,
        attention_mask=VALID,
        seq_len=SEQ_LEN,
    )


def test_the_sampler_passes_the_option_to_its_step_in_both_forms() -> None:
    model = MODELS["llada"]()
    plain = _sample(LLaDASampler(8), model)
    # The most frequent generated token of the default run.
    generated = plain.tokens[:, 5:]
    common = int(generated.flatten().mode().values)
    sampler = LLaDASampler(8, confidence_eos_token_id=common)
    loop = _sample(sampler, model)
    steps = _sample(StepSampler(sampler.scheduler_bound(model)), model)
    assert torch.equal(loop.tokens, steps.tokens)
    assert not torch.equal(loop.tokens, plain.tokens)


def test_the_default_is_none_and_left_out_of_the_configuration() -> None:
    sampler = LLaDASampler()
    assert sampler.confidence_eos_token_id is None
    assert "confidence_eos_token_id" not in to_config(sampler)
    assert LLaDASampler._config_omitted_defaults == ("confidence_eos_token_id",)


@pytest.mark.parametrize("ids", [126081, [126081, 126348]])
def test_the_option_round_trips_through_the_registry(ids: int | list[int]) -> None:
    config = to_config(LLaDASampler(confidence_eos_token_id=ids))
    assert config["confidence_eos_token_id"] == ids
    rebuilt = from_config(config, kind=Sampler)
    assert isinstance(rebuilt, LLaDASampler)
    assert rebuilt.confidence_eos_token_id == ids


@pytest.mark.parametrize(
    ("ids", "error"),
    [(-1, ValueError), ([], ValueError), (True, TypeError), (1.5, TypeError)],
)
def test_an_invalid_id_is_rejected(ids: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="confidence_eos_token_id"):
        LLaDASampler(confidence_eos_token_id=ids)  # ty: ignore[invalid-argument-type]


def test_the_step_takes_one_id_or_a_sequence_and_refuses_an_empty_one() -> None:
    # The same contract as the sampler (transformers' eos_token_id form).
    logits = _logits([_row(EOT, 0.9, 0.0), _row(0, 0.3, 0.0)])
    assert _step(logits, 1, EOT) == _step(logits, 1, (EOT,)) == [MASK, 0]
    assert _step(logits, 1, [EOT]) == [MASK, 0]
    with pytest.raises(ValueError, match="confidence_eos_token_id"):
        _step(logits, 1, ())
    with pytest.raises(TypeError, match="confidence_eos_token_id"):
        _step(logits, 1, (1.5,))  # ty: ignore[invalid-argument-type]
