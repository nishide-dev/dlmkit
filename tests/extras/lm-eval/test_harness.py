"""The exit to lm-evaluation-harness: ``HarnessLM`` answers the harness's
requests with a DLMKit model.

A tiny random LLaDA and a word-level tokenizer built in the test; the
harness runs two small tasks defined here on a JSON Lines file written to
``tmp_path`` (no dataset or model is downloaded). The request methods are
also checked directly against the sampler and the likelihood bound they
use.
"""

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from lm_eval import simple_evaluate
from lm_eval.api.instance import Instance
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from dlmkit.evaluation import masked_diffusion_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.integrations.lm_eval import HarnessLM
from dlmkit.models import (
    DiffusionLanguageModel,
    bd3lm_config,
    llada_config,
    mdlm_config,
    sedd_config,
)
from dlmkit.registry import to_config
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

WORDS = [
    "<pad>",
    "<eos>",
    "<unk>",
    *"0123456789",
    "=",
    "+",
    "yes",
    "no",
    "is",
    "<mask>",
]
VOCAB = len(WORDS)
MASK = VOCAB - 1


def _tokenizer() -> PreTrainedTokenizerFast:
    model = models.WordLevel(
        {word: i for i, word in enumerate(WORDS)}, unk_token="<unk>"
    )
    tokenizer = Tokenizer(model)
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        mask_token="<mask>",
    )


def _model() -> DiffusionLanguageModel:
    """A tiny LLaDA (masked diffusion with alpha(t) = 1 - t, to which the
    bound applies) with a length limit of 24 positions."""
    config = llada_config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_position_embeddings=24,
        mask_token_id=MASK,
        pad_token_id=0,
        eos_token_id=1,
    )
    model = DiffusionLanguageModel(config)
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    return model.eval()


def _sampler() -> MaskedAncestralSampler:
    return MaskedAncestralSampler(LinearTimeGrid(4))


def _harness(model: DiffusionLanguageModel | None = None, **options: Any) -> HarnessLM:
    options.setdefault("max_gen_toks", 6)
    return HarnessLM(
        _model() if model is None else model,
        _tokenizer(),
        sampler=_sampler(),
        seed=3,
        **options,
    )


def _request(kind: str, *arguments: Any) -> Instance:
    return Instance(request_type=kind, doc={}, arguments=arguments, idx=0)  # ty: ignore[invalid-argument-type]  # the harness's own literal


def test_generation_is_the_samplers_with_a_left_padded_prompt() -> None:
    lm = _harness(max_gen_toks=5, batch_size=2)
    tokenizer = _tokenizer()
    requests = [
        _request("generate_until", "1 + 2 =", {"until": ["no"], "max_gen_toks": 6}),
        _request("generate_until", "3 =", {"until": "no", "max_gen_toks": 6}),
    ]
    before = torch.random.get_rng_state()
    texts = lm.generate_until(requests)
    assert torch.equal(torch.random.get_rng_state(), before)

    ids = torch.tensor([[4, 14, 5, 13], [0, 0, 6, 13]])
    valid = torch.tensor([[True] * 4, [False, False, True, True]])
    out = _sampler().sample(
        lm.model,
        prompt_ids=ids,
        attention_mask=valid,
        seq_len=10,
        generator=torch.Generator().manual_seed(3),
    )
    expected = []
    for row in out.tokens[:, 4:].tolist():
        text = tokenizer.decode(row, skip_special_tokens=True)
        assert isinstance(text, str)
        expected.append(text.split("no")[0])
    assert texts == expected
    assert lm.generate_until(requests) == texts  # a new generator per call
    assert lm.get_model_info()["dlmkit"]["counts"]["generation_nfe"] == 8


def test_requests_with_other_lengths_are_generated_apart() -> None:
    lm = _harness(batch_size=4)
    requests = [
        _request("generate_until", "1 =", {"max_gen_toks": 3}),
        _request("generate_until", "2 =", {"max_gen_toks": 5}),
        _request("generate_until", "", {"max_gen_toks": 3}),
    ]
    texts = lm.generate_until(requests)
    assert len(texts) == 3
    assert all(
        len(text.split()) <= length
        for text, length in zip(texts, [3, 5, 3], strict=True)
    )


def test_unread_generation_arguments_are_refused_unless_ignored() -> None:
    request = _request("generate_until", "1 =", {"until": ["no"], "temperature": 0.0})
    with pytest.raises(ValueError, match="temperature"):
        _harness().generate_until([request])
    lm = _harness(ignored_generation_kwargs=("temperature",))
    lm.generate_until([request])
    assert lm.get_model_info()["dlmkit"]["ignored_generation_kwargs"] == ["temperature"]


def test_a_context_longer_than_the_limit_is_cut_from_the_left() -> None:
    lm = _harness(max_gen_toks=4)
    lm.generate_until([_request("generate_until", " ".join(["1"] * 30), {})])
    assert lm.get_model_info()["dlmkit"]["counts"]["cut_contexts"] == 1
    with pytest.raises(ValueError, match="limit"):
        lm.generate_until([_request("generate_until", "1", {"max_gen_toks": 25})])


def test_loglikelihood_is_the_negative_bound_of_the_continuation() -> None:
    lm = _harness(likelihood_time_samples=8, likelihood_replicates=2, batch_size=2)
    requests = [
        _request("loglikelihood", "1 + 2 = ", "3"),
        _request("loglikelihood", "", "yes no"),
    ]
    before = torch.random.get_rng_state()
    results = lm.loglikelihood(requests)
    assert torch.equal(torch.random.get_rng_state(), before)

    # The context's trailing space moves to the continuation; right padding.
    ids = torch.tensor([[4, 14, 5, 13, 6], [15, 16, 0, 0, 0]])
    valid = torch.tensor([[True] * 5, [True, True, False, False, False]])
    target = torch.tensor([[False] * 4 + [True], [True, True, False, False, False]])
    bound = masked_diffusion_nelbo(
        lm.model,
        ids,
        valid,
        target_mask=target,
        num_time_samples=8,
        num_replicates=2,
        generator=torch.Generator().manual_seed(3),
    )
    expected = (-bound.sequence_nll.mean(dim=0)).tolist()
    assert results == [(expected[0], False), (expected[1], False)]
    assert all(value < 0 for value, _ in results)


def test_rolling_likelihood_scores_the_whole_text() -> None:
    lm = _harness(likelihood_time_samples=4)
    (value,) = lm.loglikelihood_rolling([_request("loglikelihood_rolling", "1 2 3")])
    bound = masked_diffusion_nelbo(
        lm.model,
        torch.tensor([[4, 5, 6]]),
        torch.ones(1, 3, dtype=torch.bool),
        num_time_samples=4,
        num_replicates=1,
        generator=torch.Generator().manual_seed(3),
    )
    assert value == -float(bound.sequence_nll.mean())
    with pytest.raises(ValueError, match="rolling windows"):
        lm.loglikelihood_rolling([_request("loglikelihood_rolling", "1 " * 30)])


def test_likelihood_requests_need_the_bounds_settings() -> None:
    with pytest.raises(ValueError, match="likelihood_time_samples"):
        _harness().loglikelihood([_request("loglikelihood", "1", " 2")])
    with pytest.raises(ValueError, match="likelihood_time_samples"):
        _harness().loglikelihood_rolling([_request("loglikelihood_rolling", "1")])


def test_a_model_the_bound_does_not_apply_to_is_refused() -> None:
    # SEDD predicts a log-score, not the log-probabilities the bound reads.
    config = sedd_config(
        graph="absorbing",
        vocab_size=VOCAB,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
    )
    with pytest.raises(IncompatibleComponentsError, match="log_probs"):
        _harness(DiffusionLanguageModel(config), likelihood_time_samples=4)


def test_the_mdlm_preset_is_bounded_as_trained() -> None:
    # Its schedule keeps tokens unmasked at t = 1 (eps = 1e-3); the bound is
    # then conditioned on the all-mask end.
    config = mdlm_config(
        vocab_size=VOCAB, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8
    )
    _harness(DiffusionLanguageModel(config), likelihood_time_samples=4)


def _task_file(tmp_path: Path) -> Path:
    path = tmp_path / "sums.jsonl"
    rows = [
        {"question": "1 + 2 =", "answer": "3", "wrong": "4"},
        {"question": "2 + 2 =", "answer": "4", "wrong": "5"},
        {"question": "3 + 4 =", "answer": "7", "wrong": "1"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_the_harness_runs_tasks_and_records_the_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    data = {
        "dataset_path": "json",
        "dataset_kwargs": {
            "data_files": {"test": str(_task_file(tmp_path))},
            "cache_dir": str(tmp_path / "cache"),
        },
        "test_split": "test",
        "doc_to_text": "{{question}}",
    }
    generation = {
        "task": "dlmkit_test_sums_generation",
        **data,
        "output_type": "generate_until",
        "doc_to_target": " {{answer}}",
        "generation_kwargs": {"until": ["no"], "max_gen_toks": 3},
        "metric_list": [
            {"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}
        ],
    }
    choice = {
        "task": "dlmkit_test_sums_choice",
        **data,
        "output_type": "multiple_choice",
        "doc_to_target": 0,
        "doc_to_choice": "{{[answer, wrong]}}",
        "metric_list": [
            {"metric": "acc", "aggregation": "mean", "higher_is_better": True}
        ],
    }
    lm = _harness(likelihood_time_samples=4, batch_size=2)
    results = simple_evaluate(
        model=lm, tasks=[generation, choice], bootstrap_iters=0, log_samples=False
    )
    assert results is not None
    assert set(results["results"]) == {
        "dlmkit_test_sums_generation",
        "dlmkit_test_sums_choice",
    }
    assert 0.0 <= results["results"]["dlmkit_test_sums_choice"]["acc,none"] <= 1.0
    recorded = results["config"]["dlmkit"]
    assert recorded["seed"] == 3
    assert recorded["sampler"]["config"]["type"] == "masked_ancestral"
    assert recorded["likelihood"]["num_time_samples"] == 4
    assert recorded["counts"]["generate_until"] == 3
    assert recorded["counts"]["loglikelihood"] == 6
    json.dumps(recorded, allow_nan=False)


def _bpe_tokenizer() -> PreTrainedTokenizerFast:
    """A character BPE without pre-tokenization whose merge ``a b -> ab``
    crosses the boundary of a context ending in ``a`` and a continuation
    starting with ``b``."""
    vocab = {"<pad>": 0, "<eos>": 1, "a": 2, "b": 3, "c": 4, "ab": 5}
    tokenizer = Tokenizer(models.BPE(vocab, [("a", "b")]))
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>"
    )


def test_a_pair_is_encoded_whole_and_split_at_the_contexts_length() -> None:
    tokenizer = _bpe_tokenizer()
    assert tokenizer("cab", add_special_tokens=False)["input_ids"] == [4, 5]
    lm = HarnessLM(_model(), tokenizer, seed=3, likelihood_time_samples=4)
    # As the harness does: the joined text "cabc" is [c, ab, c]; the context
    # "ca" alone is [c, a] (2 tokens), so the continuation is [c], what
    # follows the first 2 tokens of the joined text; the model sees the
    # context's own tokens followed by it.
    (result,) = lm.loglikelihood([_request("loglikelihood", "ca", "bc")])
    bound = masked_diffusion_nelbo(
        lm.model,
        torch.tensor([[4, 2, 4]]),
        torch.ones(1, 3, dtype=torch.bool),
        target_mask=torch.tensor([[False, False, True]]),
        num_time_samples=4,
        num_replicates=1,
        generator=torch.Generator().manual_seed(3),
    )
    assert result == (-float(bound.sequence_nll.mean()), False)
    # A continuation that the split leaves without a token is refused.
    with pytest.raises(ValueError, match="no token"):
        lm.loglikelihood([_request("loglikelihood", "ca", "b")])


def test_the_harness_response_cache_is_refused(tmp_path: Path) -> None:
    from lm_eval.api.model import CachingLM

    with pytest.raises(ValueError, match="cache"):
        CachingLM(_harness(), str(tmp_path / "cache.db"))


def _block_model() -> DiffusionLanguageModel:
    config = bd3lm_config(
        block_size=2,
        vocab_size=VOCAB,
        mask_token_id=MASK,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
    )
    return DiffusionLanguageModel(config).eval()


def test_a_model_trained_under_an_attention_structure_is_refused() -> None:
    # Its predictions hold only under the structure its objective builds,
    # which neither the bound nor the masked sampler builds.
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        HarnessLM(_block_model(), _tokenizer(), likelihood_time_samples=4, seed=3)
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        HarnessLM(_block_model(), _tokenizer(), sampler=_sampler(), seed=3)


def test_the_model_info_holds_the_components_in_clear() -> None:
    lm = _harness()
    model = lm.get_model_info()["dlmkit"]["model"]
    objective = model["components"]["objective"]
    assert objective["class"] == f"{type(lm.model.objective).__module__}." + (
        type(lm.model.objective).__qualname__
    )
    assert objective["config"] == to_config(lm.model.objective)
    assert "unavailable" not in objective
    assert set(model["parameter_dtypes"]) == {"float32"}


class EndingSampler:
    """The masked sampler, with each row ended two positions after the
    prompt; the positions after the end hold a visible word ("yes"), as a
    sampler's output may (only ``lengths`` tells where a row ends)."""

    def __init__(self) -> None:
        self.inner = _sampler()

    def check(self, model: Any) -> None:
        self.inner.check(model)

    def sample(self, model: Any, **options: Any) -> Any:
        from dlmkit.samplers import SamplerOutput

        out = self.inner.sample(model, **options)
        width = options["prompt_ids"].shape[1]
        tokens = out.tokens.clone()
        tokens[:, width + 2 :] = WORDS.index("yes")
        lengths = torch.full((tokens.shape[0],), width + 2, dtype=torch.long)
        return SamplerOutput(tokens=tokens, nfe=out.nfe, lengths=lengths)


def test_generation_decodes_each_row_up_to_its_end() -> None:
    lm = HarnessLM(
        _model(), _tokenizer(), sampler=EndingSampler(), seed=3, batch_size=2
    )
    requests = [
        _request("generate_until", "1 + 2 =", {"max_gen_toks": 6}),
        _request("generate_until", "3 =", {"max_gen_toks": 6}),
    ]
    texts = lm.generate_until(requests)
    assert all("yes" not in text.split() for text in texts)
    # The masked sampler's samples, read only up to the end.
    tokenizer = _tokenizer()
    ids = torch.tensor([[4, 14, 5, 13], [0, 0, 6, 13]])
    valid = torch.tensor([[True] * 4, [False, False, True, True]])
    out = _sampler().sample(
        lm.model,
        prompt_ids=ids,
        attention_mask=valid,
        seq_len=10,
        generator=torch.Generator().manual_seed(3),
    )
    expected = [
        tokenizer.decode(row, skip_special_tokens=True)
        for row in out.tokens[:, 4:6].tolist()
    ]
    assert texts == expected


def test_the_block_sampler_with_the_end_of_sequence_rule() -> None:
    # The block sampler takes no padding, so a batch is served only when its
    # contexts encode to the same number of tokens (or one request at a
    # time). The digits are EOS ids too, so that rows of this random model
    # end early.
    from dlmkit.samplers import BlockDiffusionSampler

    eos = [WORDS.index("<eos>"), *range(WORDS.index("0"), WORDS.index("9") + 1)]
    sampler = BlockDiffusionSampler(2, eos_token_id=eos, pad_token_id=0)
    model = _block_model()
    lm = HarnessLM(model, _tokenizer(), sampler=sampler, seed=3, batch_size=2)
    requests = [
        _request("generate_until", "1 + 2 =", {"max_gen_toks": 6}),
        _request("generate_until", "3 + 4 =", {"max_gen_toks": 6}),
    ]
    texts = lm.generate_until(requests)
    tokenizer = _tokenizer()
    ids = torch.tensor([[4, 14, 5, 13], [6, 14, 7, 13]])
    out = sampler.sample(
        model, prompt_ids=ids, seq_len=10, generator=torch.Generator().manual_seed(3)
    )
    assert out.lengths is not None
    assert int(out.lengths.min()) < 10  # some row ends before the canvas's end
    expected = [
        tokenizer.decode(row[4:end], skip_special_tokens=True)
        for row, end in zip(out.tokens.tolist(), out.lengths.tolist(), strict=True)
    ]
    assert texts == expected
    # Contexts of different lengths in one batch are left-padded: refused.
    with pytest.raises(IncompatibleComponentsError, match="padding"):
        lm.generate_until(
            [
                _request("generate_until", "1 + 2 =", {"max_gen_toks": 6}),
                _request("generate_until", "3 =", {"max_gen_toks": 6}),
            ]
        )
