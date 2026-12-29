"""The exit to lm-evaluation-harness: ``HarnessLM`` answers the harness's
requests with a model bound to its method.

A small random LLaDA and a word-level tokenizer built in the test answer the
request methods, which are checked directly against the sampler and the
likelihood bound they use; the harness runs two small tasks defined here on a
JSON Lines file written to ``tmp_path`` (no dataset or model is downloaded).

The same is then checked for each family of :data:`FAMILIES`: the
publisher-named LLaDA, Dream, Nemotron-Labs-Diffusion, MDLM and SEDD
(absorbing), and DiffusionGemma. The
last two only generate: the adapter's likelihood bound needs the
log-probabilities of masked diffusion, SEDD predicts a log-score, and
DiffusionGemma is no masked diffusion and has no loss. The model's identity in
the adapter's record is checked in ``tests/evaluation/test_evaluation.py``.
"""

import copy
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest
import torch
from lm_eval import simple_evaluate
from lm_eval.api.instance import Instance
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.nn.parallel import DataParallel
from transformers import PreTrainedTokenizerFast

from dlmkit.evaluation import masked_diffusion_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.integrations.lm_eval import HarnessLM
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    bd3lm_method,
    diffusion_gemma_method,
    dream_method,
    dream_sampler,
    flung_method,
    llada_method,
    llada_sampler,
    mdlm_method,
    nemotron_diffusion_method,
    nemotron_sigma_method,
    sedd_method,
)
from dlmkit.models import (
    BD3LM,
    MDLM,
    SEDD,
    BD3LMConfig,
    DreamConfig,
    DreamModel,
    FlungConfig,
    FlungModel,
    LLaDAModelLM,
    MDLMConfig,
    NemotronLabsDiffusionConfig,
    NemotronLabsDiffusionModel,
    NemotronLabsSigmaConfig,
    NemotronLabsSigmaModel,
)
from dlmkit.models.ddit.configuration_published_ddit import SEDDConfig
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.registry import to_config
from dlmkit.samplers import (
    AnalyticScoreSampler,
    BlockDiffusionSampler,
    DiffusionGemmaSampler,
    DreamSampler,
    FLUNGBlockSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    NemotronDiffusionSampler,
    NemotronSigmaSampler,
    SamplerOutput,
)
from dlmkit.schedules import LinearTimeGrid
from tests.baseline import inputs
from tests.support import bound_families
from tests.support import small_diffusion_gemma as small
from tests.support.bits import same_values
from tests.support.bound_methods import Counter

# --- the request methods, on a small vocabulary --------------------------------------

FEW_WORDS = [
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
FEW = len(FEW_WORDS)
FEW_MASK = FEW - 1


def _few_words() -> PreTrainedTokenizerFast:
    model = models.WordLevel(
        {word: i for i, word in enumerate(FEW_WORDS)}, unk_token="<unk>"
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


def _model() -> BoundMethod:
    """A tiny LLaDA (masked diffusion with alpha(t) = 1 - t, to which the
    bound applies) with a length limit of 24 positions."""
    config = LLaDAConfig(
        d_model=32, n_layers=1, n_heads=4, n_kv_heads=4, mlp_hidden_size=48,
        embedding_size=FEW, vocab_size=FEW, max_sequence_length=24,
        mask_token_id=FEW_MASK, pad_token_id=0, eos_token_id=1,
    )  # fmt: skip
    model = LLaDAModelLM(config)
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    return llada_method(mask_token_id=FEW_MASK).bind(model).eval()


def _sampler() -> MaskedAncestralSampler:
    return MaskedAncestralSampler(LinearTimeGrid(4))


def _adapter(model: BoundMethod | None = None, **options: Any) -> HarnessLM:
    options.setdefault("max_gen_toks", 6)
    bound = _model() if model is None else model
    return HarnessLM(
        bound.model,
        _few_words(),
        method=bound.method,
        sampler=_sampler(),
        seed=3,
        **options,
    )


def _request(kind: str, *arguments: Any) -> Instance:
    return Instance(request_type=kind, doc={}, arguments=arguments, idx=0)  # ty: ignore[invalid-argument-type]  # the harness's own literal


def test_generation_is_the_samplers_with_a_left_padded_prompt() -> None:
    lm = _adapter(max_gen_toks=5, batch_size=2)
    tokenizer = _few_words()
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
        method=lm.method,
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
    lm = _adapter(batch_size=4)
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
        _adapter().generate_until([request])
    lm = _adapter(ignored_generation_kwargs=("temperature",))
    lm.generate_until([request])
    assert lm.get_model_info()["dlmkit"]["ignored_generation_kwargs"] == ["temperature"]


def test_a_context_longer_than_the_limit_is_cut_from_the_left() -> None:
    lm = _adapter(max_gen_toks=4)
    lm.generate_until([_request("generate_until", " ".join(["1"] * 30), {})])
    assert lm.get_model_info()["dlmkit"]["counts"]["cut_contexts"] == 1
    with pytest.raises(ValueError, match="limit"):
        lm.generate_until([_request("generate_until", "1", {"max_gen_toks": 25})])


def test_loglikelihood_is_the_negative_bound_of_the_continuation() -> None:
    lm = _adapter(likelihood_time_samples=8, likelihood_replicates=2, batch_size=2)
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
        method=lm.method,
        target_mask=target,
        num_time_samples=8,
        num_replicates=2,
        generator=torch.Generator().manual_seed(3),
    )
    expected = (-bound.sequence_nll.mean(dim=0)).tolist()
    assert results == [(expected[0], False), (expected[1], False)]
    assert all(value < 0 for value, _ in results)


def test_rolling_likelihood_scores_the_whole_text() -> None:
    lm = _adapter(likelihood_time_samples=4)
    (value,) = lm.loglikelihood_rolling([_request("loglikelihood_rolling", "1 2 3")])
    bound = masked_diffusion_nelbo(
        lm.model,
        torch.tensor([[4, 5, 6]]),
        torch.ones(1, 3, dtype=torch.bool),
        method=lm.method,
        num_time_samples=4,
        num_replicates=1,
        generator=torch.Generator().manual_seed(3),
    )
    assert value == -float(bound.sequence_nll.mean())
    with pytest.raises(ValueError, match="rolling windows"):
        lm.loglikelihood_rolling([_request("loglikelihood_rolling", "1 " * 30)])


def test_likelihood_requests_need_the_bounds_settings() -> None:
    with pytest.raises(ValueError, match="likelihood_time_samples"):
        _adapter().loglikelihood([_request("loglikelihood", "1", " 2")])
    with pytest.raises(ValueError, match="likelihood_time_samples"):
        _adapter().loglikelihood_rolling([_request("loglikelihood_rolling", "1")])


def test_a_model_the_bound_does_not_apply_to_is_refused() -> None:
    # SEDD predicts a log-score, not the log-probabilities the bound reads.
    config = SEDDConfig(
        vocab_size=FEW, hidden_dim=16, n_blocks=1, n_heads=2, cond_dim=8
    )
    method = sedd_method(mask_token_id=FEW_MASK, time_range=None)
    with pytest.raises(IncompatibleComponentsError, match="log_probs"):
        _adapter(method.bind(SEDD(config)), likelihood_time_samples=4)


def test_the_mdlm_preset_is_bounded_as_trained() -> None:
    # Its schedule keeps tokens unmasked at t = 1 (eps = 1e-3); the bound is
    # then conditioned on the all-mask end.
    config = MDLMConfig(
        vocab_size=FEW, hidden_dim=16, n_blocks=1, n_heads=2, cond_dim=8
    )
    bound = mdlm_method(mask_token_id=FEW_MASK).bind(MDLM(config))
    _adapter(bound, likelihood_time_samples=4)


def _tasks(tmp_path: Path, max_gen_toks: int = 6) -> dict[str, dict[str, Any]]:
    """A generation task and a multiple-choice task on one local file."""
    path = tmp_path / "sums.jsonl"
    rows = [
        {"question": "1 + 2 =", "answer": "3", "wrong": "4"},
        {"question": "2 + 2 =", "answer": "4", "wrong": "5"},
        {"question": "3 + 4 =", "answer": "7", "wrong": "1"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    data = {
        "dataset_path": "json",
        "dataset_kwargs": {
            "data_files": {"test": str(path)},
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
        "generation_kwargs": {"until": ["no"], "max_gen_toks": max_gen_toks},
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
    return {"generation": generation, "choice": choice}


def test_the_harness_runs_tasks_and_records_the_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    tasks = _tasks(tmp_path, max_gen_toks=3)
    lm = _adapter(likelihood_time_samples=4, batch_size=2)
    results = simple_evaluate(
        model=lm, tasks=list(tasks.values()), bootstrap_iters=0, log_samples=False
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


# --- the model, its method and its defaults ------------------------------------------


class Declaring(LLaDAModelLM):
    """A class that declares both defaults, others than LLaDA's."""

    built: ClassVar[list[str]] = []

    def default_method(self) -> DiffusionMethod:
        self.built.append("method")
        return llada_method(mask_token_id=FEW_MASK)

    def default_sampler(self, **settings: Any) -> Any:
        self.built.append("sampler")
        return _sampler()


class Unfit(Declaring):
    def default_sampler(self, **settings: Any) -> Any:
        # It reads a score, which LLaDA does not give.
        return AnalyticScoreSampler(LinearTimeGrid(3))


class WithoutASampler(LLaDAModelLM):
    default_sampler = None


class WithoutDefaults(WithoutASampler):
    default_method = None


def _of(cls: type[LLaDAModelLM]) -> LLaDAModelLM:
    """The small LLaDA as an instance of ``cls``."""
    model = cast(LLaDAModelLM, _model().model)
    made = cls(model.config).eval()
    made.load_state_dict(model.state_dict())
    return made


GENERATE = [
    _request("generate_until", text, {"max_gen_toks": 5}) for text in ("1 + 2 =", "3 =")
]
SCORE = [_request("loglikelihood", "1 + 2 =", " 3")]


@pytest.mark.parametrize("wrap", [lambda model: model, DataParallel])
def test_declared_components_give_what_given_ones_give(
    wrap: Callable[[torch.nn.Module], torch.nn.Module],
) -> None:
    """The answers and the whole record. The model is bound once, and the
    default sampler is built once, at the first generation request."""
    options: dict[str, Any] = {
        "seed": 3,
        "batch_size": 2,
        "likelihood_time_samples": 4,
    }
    method = llada_method(mask_token_id=FEW_MASK)
    model = wrap(_of(Declaring))
    Declaring.built.clear()
    given = HarnessLM(model, _few_words(), method=method, sampler=_sampler(), **options)
    assert given.model is model and given.method is method
    assert Declaring.built == []
    declared = HarnessLM(model, _few_words(), **options)
    assert Declaring.built == ["method"]
    assert declared.sampler is None
    assert declared.loglikelihood(SCORE) == given.loglikelihood(SCORE)
    assert Declaring.built == ["method"]
    for _ in range(2):
        texts = declared.generate_until(GENERATE)
        assert texts == given.generate_until(GENERATE)
        assert any(texts)
    assert Declaring.built == ["method", "sampler"]
    assert same_values(declared.get_model_info(), given.get_model_info())


def test_lladas_own_defaults_give_what_given_ones_give() -> None:
    model = _of(LLaDAModelLM)
    options: dict[str, Any] = {"seed": 3, "likelihood_time_samples": 2}
    given = HarnessLM(
        model,
        _few_words(),
        method=llada_method(mask_token_id=FEW_MASK),
        sampler=llada_sampler(),
        **options,
    )
    declared = HarnessLM(model, _few_words(), **options)
    assert declared.loglikelihood(SCORE) == given.loglikelihood(SCORE)
    texts = declared.generate_until(GENERATE)
    assert texts == given.generate_until(GENERATE)
    assert any(texts)
    info = declared.get_model_info()
    assert same_values(info, given.get_model_info())
    assert info["dlmkit"]["sampler"]["config"]["type"] == "llada"


def test_nemotron_diffusions_own_defaults_give_what_given_ones_give() -> None:
    """The default sampler has blocks of 32: a request for another number of
    tokens than a multiple of it is refused before the model is called."""
    config = NemotronLabsDiffusionConfig(
        vocab_size=FEW, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=64, mask_token_id=FEW_MASK, eos_token_id=1,
    )  # fmt: skip
    torch.manual_seed(1)
    model = NemotronLabsDiffusionModel(config).eval()
    options: dict[str, Any] = {"seed": 3, "likelihood_time_samples": 2}
    given = HarnessLM(
        model,
        _few_words(),
        method=nemotron_diffusion_method(mask_token_id=FEW_MASK),
        sampler=NemotronDiffusionSampler(
            32, threshold=0.9, eos_token_id=1, pad_token_id=1, use_cache=True
        ),
        **options,
    )
    declared = HarnessLM(model, _few_words(), **options)
    assert declared.loglikelihood(SCORE) == given.loglikelihood(SCORE)
    requests = [_request("generate_until", "1 + 2 =", {"max_gen_toks": 32})]
    texts = declared.generate_until(requests)
    assert texts == given.generate_until(requests)
    assert any(texts)
    assert same_values(declared.get_model_info(), given.get_model_info())
    counted = Counter(model)
    with pytest.raises(ValueError, match="whole number of blocks"):
        declared.generate_until(GENERATE)
    assert counted.calls == 0


@pytest.mark.parametrize("distilled", [False, True])
def test_sigmas_sampler_is_asked_for_with_its_length(distilled: bool) -> None:
    """The sampler generates one number of tokens, so it is asked for with that
    number: a generation request without one is refused in the words of
    ``default_sampler()``, with the adapter's own default length, a request's or
    any other, before the model is called; likelihood requests do not reach it.
    Built with the length, it takes requests of that length, one at a time."""
    fields: dict[str, Any] = (
        {"native_family": "phased_dmd", "native_nfe": 2} if distilled else {}
    )
    config = NemotronLabsSigmaConfig(
        vocab_size=FEW, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, **fields,
    )  # fmt: skip
    torch.manual_seed(1)
    model = NemotronLabsSigmaModel(config).eval()
    counted = Counter(model)
    with pytest.raises(TypeError, match="needs max_new_tokens") as wanted:
        model.default_sampler()
    requests = [
        _request("generate_until", text, {"until": []}) for text in ("1 + 2 =", "3")
    ]
    short = _request("generate_until", "3", {"max_gen_toks": 9})
    for alone in (
        HarnessLM(model, _few_words()),
        HarnessLM(model, _few_words(), max_gen_toks=128),
    ):
        for asked in (requests, [short]):
            with pytest.raises(TypeError) as raised:
                alone.generate_until(asked)
            assert str(raised.value) == str(wanted.value)
    # The method, which the class declares, has no likelihood; no sampler is
    # asked for.
    with pytest.raises(IncompatibleComponentsError, match="HasMaskingSchedule"):
        HarnessLM(model, _few_words(), likelihood_time_samples=2).loglikelihood(SCORE)
    assert counted.calls == 0

    options: dict[str, Any] = {"seed": 3, "max_gen_toks": 9}
    sampler = (
        NemotronSigmaSampler(
            2, method="fresh_x0", block_length=32, score_temp=1.0, max_new_tokens=9
        )
        if distilled
        else NemotronSigmaSampler(
            32, method="ddpm", block_length=64, score_temp=0.75, max_new_tokens=9
        )
    )
    method = nemotron_sigma_method()
    given = HarnessLM(model, _few_words(), method=method, sampler=sampler, **options)
    own = model.default_sampler(max_new_tokens=9)
    declared = HarnessLM(model, _few_words(), sampler=own, **options)
    texts = declared.generate_until(requests)
    assert texts == given.generate_until(requests)
    assert all(texts)
    assert same_values(declared.get_model_info(), given.get_model_info())
    calls = counted.calls
    other = _request("generate_until", "3", {"max_gen_toks": 64})
    with pytest.raises(ValueError, match="max_new_tokens positions after it"):
        declared.generate_until([other])
    batched = HarnessLM(model, _few_words(), sampler=own, batch_size=2, max_gen_toks=9)
    same = [_request("generate_until", "3", {"until": []})] * 2
    with pytest.raises(ValueError, match="generates one row"):
        batched.generate_until(same)
    assert counted.calls == calls


def test_flungs_sampler_is_asked_for_with_its_length() -> None:
    """A generation request without a sampler is refused in the words of
    ``default_sampler()``, whatever its length, before the model is called.
    Built with the length, the declared sampler takes requests of that length,
    one at a time."""
    torch.manual_seed(1)
    model = FlungModel(
        FlungConfig(vocab_size=FEW, d_model=8, depth=1, n_heads=1)
    ).eval()
    with torch.no_grad():
        model.output_head.proj.bias[7] = 5.0  # a word, not a special token
    counted = Counter(model)
    with pytest.raises(TypeError, match="FlungModel needs max_new_tokens") as wanted:
        model.default_sampler()
    requests = [_request("generate_until", text, {}) for text in ("1 + 2 =", "3 =")]
    for alone in (
        HarnessLM(model, _few_words()),
        HarnessLM(model, _few_words(), max_gen_toks=2048),
    ):
        for asked in (requests, GENERATE):
            with pytest.raises(TypeError) as raised:
                alone.generate_until(asked)
            assert str(raised.value) == str(wanted.value)
    # Likelihoods are refused for the method, which has no masked bound, when
    # the adapter is built: no sampler is asked for.
    with pytest.raises(IncompatibleComponentsError, match="HasMaskingSchedule"):
        HarnessLM(model, _few_words(), likelihood_time_samples=2)
    assert counted.calls == 0

    options: dict[str, Any] = {"seed": 3, "max_gen_toks": 9}
    given = HarnessLM(
        model,
        _few_words(),
        method=flung_method(),
        sampler=FLUNGBlockSampler(
            64, max_new_tokens=9, eos_token_id=151645, pad_token_id=151643
        ),
        **options,
    )
    own = model.default_sampler(max_new_tokens=9)
    declared = HarnessLM(model, _few_words(), sampler=own, **options)
    texts = declared.generate_until(requests)
    assert texts == given.generate_until(requests)
    assert len(texts[0].split()) == 9
    assert same_values(declared.get_model_info(), given.get_model_info())
    calls = counted.calls
    with pytest.raises(ValueError, match="give seq_len 13"):
        declared.generate_until(GENERATE[:1])
    batched = HarnessLM(model, _few_words(), sampler=own, batch_size=2, **options)
    with pytest.raises(ValueError, match="generates one row"):
        batched.generate_until([requests[0]] * 2)
    assert counted.calls == calls


def test_dreams_sampler_is_asked_for_and_its_method_is_not() -> None:
    """Dream and DiffuCoder share the class and not the sampler: a generation
    request without one is refused in the words of ``generate`` without
    ``eps``, before the model is called; likelihood requests need none."""
    config = DreamConfig(
        vocab_size=FEW, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
        mask_token_id=FEW_MASK, pad_token_id=0, bos_token_id=1, eos_token_id=1,
    )  # fmt: skip
    torch.manual_seed(0)
    model = DreamModel(config).eval()
    options: dict[str, Any] = {"seed": 3, "likelihood_time_samples": 2}
    alone = HarnessLM(model, _few_words(), **options)
    counted = Counter(model)
    with pytest.raises(TypeError, match="for DiffuCoder") as raised:
        alone.generate_until(GENERATE)
    with pytest.raises(TypeError) as wanted:
        model.generate(torch.tensor([[3, 4]]), max_new_tokens=2)
    assert str(raised.value) == str(wanted.value)
    assert counted.calls == 0

    options["sampler"] = dream_sampler()
    declared = HarnessLM(model, _few_words(), **options)
    method = dream_method(mask_token_id=FEW_MASK)
    given = HarnessLM(model, _few_words(), method=method, **options)
    scores = given.loglikelihood(SCORE)
    assert alone.loglikelihood(SCORE) == declared.loglikelihood(SCORE) == scores
    texts = declared.generate_until(GENERATE)
    assert texts == given.generate_until(GENERATE)
    assert any(texts)
    assert same_values(declared.get_model_info(), given.get_model_info())


def test_diffusion_gemmas_own_defaults_give_what_given_ones_give() -> None:
    """The canvas is the model's configured one, of which a request takes two."""
    model = small.own(small.upstream(torch.float32, vocab_size=inputs.VOCAB))
    method = diffusion_gemma_method(vocab_size=inputs.VOCAB)
    sampler = DiffusionGemmaSampler(canvas_length=small.C)
    given = HarnessLM(model, _tokenizer(), method=method, sampler=sampler, seed=3)
    declared = HarnessLM(model, _tokenizer(), seed=3)
    assert declared.sampler is None
    length = {"max_gen_toks": 2 * small.C}
    requests = [_request("generate_until", text, length) for text in ("1 + 2 =", "3 =")]
    texts = declared.generate_until(requests)
    assert texts == given.generate_until(requests)
    assert any(texts)
    info = declared.get_model_info()
    assert same_values(info, given.get_model_info())
    assert info["dlmkit"]["sampler"]["config"] == to_config(sampler)


def test_the_adapter_binds_the_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    bindings: list[Any] = []
    original = DiffusionMethod.bind

    def bind(self: DiffusionMethod, given: torch.nn.Module) -> BoundMethod:
        bindings.append(given)
        return original(self, given)

    model = _of(Declaring)
    monkeypatch.setattr(DiffusionMethod, "bind", bind)
    lm = HarnessLM(model, _few_words(), seed=3, likelihood_time_samples=2)
    for _ in range(2):
        lm.generate_until(GENERATE)  # one batch per request
        lm.loglikelihood(SCORE * 2)
        lm.loglikelihood_rolling([_request("loglikelihood_rolling", "1 + 2 = 3")])
    lm.get_model_info()
    assert bindings == [model]


def test_a_generation_request_without_a_sampler_is_refused_before_the_model() -> None:
    """The adapter is built, and answers likelihood requests, without one."""
    model = _of(WithoutASampler)
    lm = HarnessLM(
        model,
        _few_words(),
        method=llada_method(mask_token_id=FEW_MASK),
        seed=3,
        likelihood_time_samples=2,
    )
    counted = Counter(model)
    with pytest.raises(TypeError, match=r"^HarnessLM needs sampler=.*WithoutASampler"):
        lm.generate_until(GENERATE)
    assert counted.calls == 0
    lm.loglikelihood(SCORE)
    assert counted.calls > 0


def test_a_default_sampler_is_checked_before_the_model_is_called() -> None:
    model = _of(Unfit)
    lm = HarnessLM(model, _few_words(), seed=3)
    counted = Counter(model)
    for _ in range(2):  # it is not kept
        with pytest.raises(IncompatibleComponentsError, match="log_score"):
            lm.generate_until(GENERATE)
    assert lm.sampler is None
    assert counted.calls == 0


def test_the_adapter_takes_the_model_and_not_a_bound_object() -> None:
    bound = _model()
    for given in (bound, DataParallel(bound)):
        with pytest.raises(TypeError, match="not a model bound to a method") as raised:
            HarnessLM(given, _few_words(), method=bound.method)
        assert "HarnessLM(model, tokenizer, method=method)" in str(raised.value)
        assert "_bound" not in str(raised.value)  # it has no such form
    with pytest.raises(TypeError, match=r"takes the model as an nn\.Module, got str"):
        HarnessLM("llada", _few_words())
    with pytest.raises(TypeError, match=r"HarnessLM needs method=.*: WithoutDefaults"):
        HarnessLM(_of(WithoutDefaults), _few_words())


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
    model = _model()
    lm = HarnessLM(
        model.model, tokenizer, method=model.method, seed=3, likelihood_time_samples=4
    )
    # As the harness does: the joined text "cabc" is [c, ab, c]; the context
    # "ca" alone is [c, a] (2 tokens), so the continuation is [c], what
    # follows the first 2 tokens of the joined text; the model sees the
    # context's own tokens followed by it.
    (result,) = lm.loglikelihood([_request("loglikelihood", "ca", "bc")])
    bound = masked_diffusion_nelbo(
        lm.model,
        torch.tensor([[4, 2, 4]]),
        torch.ones(1, 3, dtype=torch.bool),
        method=lm.method,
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
        CachingLM(_adapter(), str(tmp_path / "cache.db"))


def _block_model() -> BoundMethod:
    config = BD3LMConfig(
        vocab_size=FEW, hidden_dim=16, n_blocks=1, n_heads=2, cond_dim=8, dropout=0.0,
        block_size=2,
    )  # fmt: skip
    method = bd3lm_method(mask_token_id=FEW_MASK, block_size=2, time_range=None)
    return method.bind(BD3LM(config)).eval()


def test_a_model_trained_under_an_attention_structure_is_refused() -> None:
    # Its predictions hold only under the structure its objective builds,
    # which neither the bound nor the masked sampler builds.
    model, method = _block_model().model, _block_model().method
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        HarnessLM(model, _few_words(), method=method, likelihood_time_samples=4, seed=3)
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        HarnessLM(model, _few_words(), method=method, sampler=_sampler(), seed=3)


def test_the_model_info_holds_the_components_in_clear() -> None:
    lm = _adapter()
    model = lm.get_model_info()["dlmkit"]["model"]
    objective = model["components"]["objective"]
    assert objective["class"] == f"{type(lm.method.objective).__module__}." + (
        type(lm.method.objective).__qualname__
    )
    assert objective["config"] == to_config(lm.method.objective)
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

    def sample_bound(self, model: Any, **options: Any) -> Any:
        out = self.inner.sample_bound(model, **options)
        width = options["prompt_ids"].shape[1]
        tokens = out.tokens.clone()
        tokens[:, width + 2 :] = FEW_WORDS.index("yes")
        lengths = torch.full((tokens.shape[0],), width + 2, dtype=torch.long)
        return SamplerOutput(tokens=tokens, nfe=out.nfe, lengths=lengths)


def test_generation_decodes_each_row_up_to_its_end() -> None:
    model = _model()
    lm = HarnessLM(
        model.model,
        _few_words(),
        method=model.method,
        sampler=EndingSampler(),
        seed=3,
        batch_size=2,
    )
    requests = [
        _request("generate_until", "1 + 2 =", {"max_gen_toks": 6}),
        _request("generate_until", "3 =", {"max_gen_toks": 6}),
    ]
    texts = lm.generate_until(requests)
    assert all("yes" not in text.split() for text in texts)
    # The masked sampler's samples, read only up to the end.
    tokenizer = _few_words()
    ids = torch.tensor([[4, 14, 5, 13], [0, 0, 6, 13]])
    valid = torch.tensor([[True] * 4, [False, False, True, True]])
    out = _sampler().sample(
        lm.model,
        method=lm.method,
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
    digits = range(FEW_WORDS.index("0"), FEW_WORDS.index("9") + 1)
    eos = [FEW_WORDS.index("<eos>"), *digits]
    sampler = BlockDiffusionSampler(2, eos_token_id=eos, pad_token_id=0)
    model = _block_model()
    lm = HarnessLM(
        model.model,
        _few_words(),
        method=model.method,
        sampler=sampler,
        seed=3,
        batch_size=2,
    )
    requests = [
        _request("generate_until", "1 + 2 =", {"max_gen_toks": 6}),
        _request("generate_until", "3 + 4 =", {"max_gen_toks": 6}),
    ]
    texts = lm.generate_until(requests)
    tokenizer = _few_words()
    ids = torch.tensor([[4, 14, 5, 13], [6, 14, 7, 13]])
    out = sampler.sample_bound(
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


# --- every family -------------------------------------------------------------------

SPECIAL = ["<pad>", "<eos>", "<unk>"]
SYMBOLS = [*"0123456789", "=", "+", "yes", "no", "is"]
WORDS = [
    *SPECIAL,
    *SYMBOLS,
    *(f"w{i}" for i in range(len(SPECIAL) + len(SYMBOLS), inputs.MASK)),
    "<mask>",
]
"""One word per id of the models' vocabulary, with the padding, the
end-of-sequence and the mask token at the models' ids."""


def _tokenizer() -> PreTrainedTokenizerFast:
    assert len(WORDS) == inputs.VOCAB
    assert [WORDS.index(w) for w in ("<pad>", "<eos>", "<mask>")] == [
        inputs.PAD,
        inputs.EOS,
        inputs.MASK,
    ]
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        mask_token="<mask>",
    )


@dataclass(frozen=True)
class Family:
    """The sampler given to the adapter, the requests per
    batch (more than one only where the sampler takes the left padding of
    contexts of different lengths) and whether the bound applies."""

    sampler: Any
    batch_size: int
    likelihood: bool = True


FAMILIES = {
    "llada": Family(LLaDASampler(num_steps=4, block_length=6), 2),
    "dream": Family(DreamSampler(4), 2),
    "nemotron": Family(
        NemotronDiffusionSampler(
            3,
            threshold=0.2,
            temperature=0.8,
            eos_token_id=[inputs.EOS, 3, 4],
            pad_token_id=inputs.PAD,
            use_cache=True,
        ),
        1,
    ),
    "diffusion_gemma": Family(
        DiffusionGemmaSampler(4, canvas_length=inputs.CANVAS, eos_token_id=None),
        1,
        likelihood=False,
    ),
    "mdlm": Family(MaskedAncestralSampler(LinearTimeGrid(4)), 1),
    "sedd": Family(
        AnalyticScoreSampler(LinearTimeGrid(4, t_end=1e-5), final_step="denoise"),
        1,
        likelihood=False,
    ),
}
LIKELIHOOD = [name for name, family in FAMILIES.items() if family.likelihood]


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    """One intra-op thread, for the bitwise comparisons."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _harness(family: Family, model: Any) -> HarnessLM:
    return HarnessLM(
        model.model,
        _tokenizer(),
        method=model.method,
        sampler=copy.deepcopy(family.sampler),
        seed=3,
        max_gen_toks=6,
        batch_size=family.batch_size,
        likelihood_time_samples=4 if family.likelihood else None,
        likelihood_replicates=2,
    )


def _bound(name: str, seed: int = 8) -> BoundMethod:
    return bound_families.bound(name, seed).eval()


def _record(lm: HarnessLM) -> dict[str, Any]:
    """The adapter's record; of the model's identity, only the process and
    the parameterization."""
    info = lm.get_model_info()["dlmkit"]
    components = info.pop("model")["components"]
    parts = {name: components[name] for name in ("process", "parameterization")}
    assert all(parts.values())
    return {**info, **parts}


GENERATION: list[tuple[str, dict[str, Any]]] = [
    ("1 + 2 =", {"until": ["no"], "max_gen_toks": 6}),
    ("3 =", {"until": "no", "max_gen_toks": 6}),
    ("4 + 5 = 9 is yes", {"max_gen_toks": 12}),
]


def _encoded(text: str) -> list[int]:
    ids = _tokenizer()(text, add_special_tokens=False)["input_ids"]
    assert isinstance(ids, list)
    return [int(token) for token in ids]


def _batches(family: Family, count: int) -> list[list[int]]:
    """The requests that one batch of the adapter holds."""
    size = family.batch_size
    return [list(range(i, min(i + size, count))) for i in range(0, count, size)]


def _sampled_texts(
    family: Family, bound: BoundMethod, batches: list[list[int]]
) -> list[str]:
    """The texts of :data:`GENERATION` from direct calls of the sampler, one per
    batch, with one generator for all of them and the contexts padded on the
    left."""
    generator = torch.Generator().manual_seed(3)
    texts = []
    for batch in batches:
        contexts = [_encoded(GENERATION[i][0]) for i in batch]
        (length,) = {GENERATION[i][1]["max_gen_toks"] for i in batch}
        width = max(map(len, contexts))
        ids = torch.tensor([[inputs.PAD] * (width - len(c)) + c for c in contexts])
        mask = torch.tensor(
            [[j >= width - len(c) for j in range(width)] for c in contexts]
        )
        out = copy.deepcopy(family.sampler).sample_bound(
            bound,
            prompt_ids=ids,
            attention_mask=None if bool(mask.all()) else mask,
            seq_len=width + length,
            generator=generator,
        )
        for row, i in enumerate(batch):
            end = None if out.lengths is None else int(out.lengths[row])
            text = _tokenizer().decode(
                out.tokens[row, width:end].tolist(), skip_special_tokens=True
            )
            assert isinstance(text, str)
            stops = GENERATION[i][1].get("until", ())
            for stop in [stops] if isinstance(stops, str) else stops:
                text = text.split(stop)[0]
            texts.append(text)
    return texts


@pytest.mark.parametrize("name", list(FAMILIES))
def test_generation_requests_get_the_samplers_texts(name: str) -> None:
    """One generator serves every request of a call, so a request's text depends
    on those before it and in its batch: the reference of a call with several
    requests is the sampler on the same batches, not each request alone."""
    family, bound = FAMILIES[name], _bound(name)
    lm = _harness(family, bound)
    requests = [_request("generate_until", *arguments) for arguments in GENERATION]
    before = torch.random.get_rng_state()
    actual = lm.generate_until(requests)
    assert same_values(torch.random.get_rng_state(), before)
    assert any(actual)
    counts = _record(lm)["counts"]
    assert counts["generate_until"] == 3 and counts["generation_nfe"] > 0
    # The lengths are 6, 6 and 12, and a batch holds requests of one length.
    assert actual == _sampled_texts(family, bound, _batches(family, 3))
    # The batches are the same in another order of the requests, and each text
    # is returned at its request's place.
    first, second, third = requests
    assert lm.generate_until([first, third, second]) == [
        actual[0],
        actual[2],
        actual[1],
    ]
    for i, request in enumerate(requests):
        assert lm.generate_until([request]) == _sampled_texts(family, bound, [[i]])
    # The texts are the weights': another model's differ.
    assert _harness(family, _bound(name, seed=9)).generate_until(requests) != actual


def _bounds(
    family: Family, bound: BoundMethod, rows: list[tuple[list[int], int]]
) -> list[float]:
    """The bound of each row (its tokens and how many are context) from direct
    calls, one per batch, with one generator for all of them and the rows padded
    on the right."""
    generator = torch.Generator().manual_seed(3)
    values: list[float] = []
    for batch in _batches(family, len(rows)):
        chunk = [rows[i] for i in batch]
        width = max(len(tokens) for tokens, _ in chunk)
        ids = [tokens + [inputs.PAD] * (width - len(tokens)) for tokens, _ in chunk]
        estimate = masked_diffusion_nelbo(
            bound.model,
            torch.tensor(ids),
            torch.tensor(
                [[j < len(tokens) for j in range(width)] for tokens, _ in chunk]
            ),
            method=bound.method,
            target_mask=torch.tensor(
                [[n <= j < len(tokens) for j in range(width)] for tokens, n in chunk]
            ),
            num_time_samples=4,
            num_replicates=2,
            generator=generator,
        )
        values += [-float(value) for value in estimate.sequence_nll.mean(dim=0)]
    return values


@pytest.mark.parametrize("name", LIKELIHOOD)
def test_likelihood_requests_get_the_bounds_values(name: str) -> None:
    """The reference of a call with several requests is the bound on the same
    batches: one generator serves the whole call."""
    family, bound = FAMILIES[name], _bound(name)
    lm = _harness(family, bound)
    pairs = [("1 + 2 = ", "3"), ("", "yes no"), ("4 =", " 5 is no")]
    rows = [(_encoded(a + b), len(a.split())) for a, b in pairs]
    requests = [_request("loglikelihood", *pair) for pair in pairs]
    texts = ["1 2 3", "yes"]
    whole = [(_encoded(text), 0) for text in texts]
    rolling = [_request("loglikelihood_rolling", text) for text in texts]

    actual = lm.loglikelihood(requests)
    assert actual == [(value, False) for value in _bounds(family, bound, rows)]
    assert all(value < 0 for value, _ in actual)
    rolled = lm.loglikelihood_rolling(rolling)
    assert rolled == _bounds(family, bound, whole)
    assert all(value < 0 for value in rolled)
    # Each request alone.
    for request, row in zip(requests, rows, strict=True):
        assert lm.loglikelihood([request]) == [(*_bounds(family, bound, [row]), False)]
    for request, row in zip(rolling, whole, strict=True):
        assert lm.loglikelihood_rolling([request]) == _bounds(family, bound, [row])
    assert _record(lm)["counts"]["likelihood_nfe"] > 0
    assert _harness(family, _bound(name, seed=9)).loglikelihood(requests) != actual


def test_the_length_limit_is_read_from_the_model_inside() -> None:
    lm = _harness(FAMILIES["dream"], _bound("dream"))
    assert lm.max_length == 160
    request = _request("generate_until", " ".join(["1"] * 170), {})
    lm.generate_until([request])
    assert _record(lm)["counts"]["cut_contexts"] == 1


@pytest.mark.parametrize(
    ("name", "options", "reason"),
    [
        ("dream", {"sampler": NemotronDiffusionSampler(3)}, "attention_structure"),
        ("diffusion_gemma", {"likelihood_time_samples": 4}, "HasMaskingSchedule"),
    ],
    ids=["dream", "diffusion_gemma"],
)
def test_what_the_model_cannot_do_is_refused_when_the_adapter_is_built(
    name: str, options: dict[str, Any], reason: str
) -> None:
    """Dream's shift takes no attention structure, which Nemotron's sampler
    builds, and DiffusionGemma is not masked diffusion."""
    bound = _bound(name)
    with pytest.raises(IncompatibleComponentsError, match=reason):
        HarnessLM(
            bound.model, _tokenizer(), method=bound.method, **copy.deepcopy(options)
        )


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("sedd", "log_probs"),
        ("udlm", "HasMaskingSchedule"),
        ("duo", "HasMaskingSchedule"),
    ],
)
def test_the_likelihood_bound_is_refused_when_the_adapter_is_built(
    name: str, reason: str
) -> None:
    """SEDD's parameterization gives a log-score and not log-probabilities;
    UDLM's and Duo's uniform process is not an absorbing one."""
    model = _bound(name)
    HarnessLM(model.model, _tokenizer(), method=model.method)
    with pytest.raises(IncompatibleComponentsError, match=reason):
        HarnessLM(
            model.model, _tokenizer(), method=model.method, likelihood_time_samples=4
        )


@pytest.mark.parametrize("name", list(FAMILIES))
def test_the_harness_runs_the_tasks(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    tasks = _tasks(tmp_path)
    if not FAMILIES[name].likelihood:
        del tasks["choice"]
    lm = _harness(FAMILIES[name], _bound(name))
    results = simple_evaluate(
        model=lm,
        tasks=copy.deepcopy(list(tasks.values())),
        bootstrap_iters=0,
        log_samples=True,
    )
    assert results is not None
    metrics, samples, record = results["results"], results["samples"], _record(lm)
    assert set(metrics) == set(samples) == {task["task"] for task in tasks.values()}
    assert all(len(rows) == 3 for rows in samples.values())
    assert record["counts"]["generate_until"] == 3
    assert record["counts"]["loglikelihood"] == (6 if "choice" in tasks else 0)
