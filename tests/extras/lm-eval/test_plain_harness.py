"""``HarnessLM`` with a plain model bound to its method, and a sampler given
explicitly, answers lm-evaluation-harness's requests as it does with the
composed model that holds the same weights.

The families are the publisher-named LLaDA, Dream, Nemotron-Labs-Diffusion,
MDLM and SEDD (absorbing), and transformers' DiffusionGemma in the private
wrapper. The last two only generate: the adapter's likelihood bound needs the
log-probabilities of masked diffusion, SEDD predicts a log-score, and
DiffusionGemma is no masked diffusion and has no loss. The answers are
compared exactly: the generated texts, the likelihood bounds as floats, and the
harness's metrics and samples. The adapter's record is compared too, with the
process and the parameterization; the rest of the model's identity is checked in
``tests/evaluation/test_plain_evaluation.py``.

The adapter, the samplers and the bound are the same code on both sides, so
these comparisons do not catch a regression of that code; ``test_harness.py``
compares the adapter with direct calls of the sampler and the bound. What
differs between the sides is the network's class and configuration, and the
bound object in place of the composed model.

The tasks are defined here and read a JSON Lines file written to
``tmp_path``; nothing is downloaded.
"""

import copy
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import torch
from lm_eval import simple_evaluate
from lm_eval.api.instance import Instance
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from dlmkit._methods.method import BoundMethod
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.integrations.lm_eval import HarnessLM
from dlmkit.models import DiffusionLanguageModel
from dlmkit.samplers import (
    AnalyticScoreSampler,
    DiffusionGemmaSampler,
    DreamSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    NemotronDiffusionSampler,
)
from dlmkit.schedules import LinearTimeGrid
from tests.evaluation.test_plain_evaluation import diffusion_gemma_pair
from tests.plain import test_dream_method as dream
from tests.plain import test_llada_method as llada
from tests.plain import test_mdlm_method as mdlm
from tests.plain import test_nemotron_method as nemotron
from tests.plain import test_sedd_method as sedd
from tests.plain import test_udlm_duo_method as udlm_duo
from tests.plain.baseline import cases
from tests.support.bits import same_values
from tests.support.copies import on_copies

SPECIAL = ["<pad>", "<eos>", "<unk>"]
SYMBOLS = [*"0123456789", "=", "+", "yes", "no", "is"]
WORDS = [
    *SPECIAL,
    *SYMBOLS,
    *(f"w{i}" for i in range(len(SPECIAL) + len(SYMBOLS), cases.MASK)),
    "<mask>",
]
"""One word per id of the models' vocabulary, with the padding, the
end-of-sequence and the mask token at the models' ids."""


def _tokenizer() -> PreTrainedTokenizerFast:
    assert len(WORDS) == cases.VOCAB
    assert [WORDS.index(w) for w in ("<pad>", "<eos>", "<mask>")] == [
        cases.PAD,
        cases.EOS,
        cases.MASK,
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


Pair = tuple[DiffusionLanguageModel, BoundMethod]


@dataclass(frozen=True)
class Family:
    """A pair of models, the sampler given to the adapter, the requests per
    batch (more than one only where the sampler takes the left padding of
    contexts of different lengths) and whether the bound applies."""

    pair: Callable[..., Pair]
    sampler: Any
    batch_size: int
    likelihood: bool = True


FAMILIES = {
    "llada": Family(llada.pair, LLaDASampler(num_steps=4, block_length=6), 2),
    "dream": Family(dream.pair, DreamSampler(4), 2),
    "nemotron": Family(
        nemotron.pair,
        NemotronDiffusionSampler(
            3,
            threshold=0.2,
            temperature=0.8,
            eos_token_id=[cases.EOS, 3, 4],
            pad_token_id=cases.PAD,
            use_cache=True,
        ),
        1,
    ),
    "diffusion_gemma": Family(
        diffusion_gemma_pair,
        DiffusionGemmaSampler(4, canvas_length=cases.CANVAS, eos_token_id=None),
        1,
        likelihood=False,
    ),
    "mdlm": Family(mdlm.pair, MaskedAncestralSampler(LinearTimeGrid(4)), 1),
    "sedd": Family(
        partial(sedd.pair, "sedd-absorbing"),
        AnalyticScoreSampler(LinearTimeGrid(4, t_end=1e-5), final_step="denoise"),
        1,
        likelihood=False,
    ),
}
LIKELIHOOD = [name for name, family in FAMILIES.items() if family.likelihood]


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    """One intra-op thread, as in the bitwise comparisons of the two
    DiffusionGemma models."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _harness(family: Family, model: Any) -> HarnessLM:
    return HarnessLM(
        model,
        _tokenizer(),
        sampler=copy.deepcopy(family.sampler),
        seed=3,
        max_gen_toks=6,
        batch_size=family.batch_size,
        likelihood_time_samples=4 if family.likelihood else None,
        likelihood_replicates=2,
    )


def _harnesses(name: str, seed: int = 8) -> tuple[HarnessLM, HarnessLM]:
    """The adapter around the composed model and around the bound one, each
    with a sampler of its own."""
    family = FAMILIES[name]
    composed, bound = family.pair(seed=seed)
    assert type(bound) is BoundMethod
    return _harness(family, composed), _harness(family, bound)


def _request(kind: str, *arguments: Any) -> Instance:
    return Instance(request_type=kind, doc={}, arguments=arguments, idx=0)  # ty: ignore[invalid-argument-type]  # the harness's own literal


def _record(lm: HarnessLM) -> dict[str, Any]:
    """The adapter's record; of the model's identity, only the process and
    the parameterization (the bound DiffusionGemma's objective is another)."""
    info = lm.get_model_info()["dlmkit"]
    components = info.pop("model")["components"]
    parts = {name: components[name] for name in ("process", "parameterization")}
    assert all(parts.values())
    return {**info, **parts}


def _assert_same_records(
    name: str, bound: dict[str, Any], composed: dict[str, Any]
) -> None:
    """The records are equal, but for one difference of the published MDLM
    and SEDD: the configuration states a context, which bounds a request's
    length, and the network of the composed preset states none. No request
    here is as long."""
    lengths = bound.pop("max_length"), composed.pop("max_length")
    if name in ("mdlm", "sedd"):
        assert lengths == (1024, None)
    else:
        assert lengths[0] == lengths[1]
    assert same_values(bound, composed), (bound, composed)


GENERATION = [
    ("1 + 2 =", {"until": ["no"], "max_gen_toks": 6}),
    ("3 =", {"until": "no", "max_gen_toks": 6}),
    ("4 + 5 = 9 is yes", {"max_gen_toks": 12}),
]


@pytest.mark.parametrize("name", list(FAMILIES))
def test_generation_requests_get_the_composed_models_texts(name: str) -> None:
    requests = [_request("generate_until", *arguments) for arguments in GENERATION]
    composed, bound = _harnesses(name)
    before = torch.random.get_rng_state()
    expected, actual = on_copies(
        requests, composed.generate_until, bound.generate_until
    )
    assert same_values(torch.random.get_rng_state(), before)
    assert actual == expected
    assert any(actual)
    _assert_same_records(name, _record(bound), _record(composed))
    counts = _record(bound)["counts"]
    assert counts["generate_until"] == 3 and counts["generation_nfe"] > 0
    # The texts are the weights': another model's differ.
    _, other = _harnesses(name, seed=9)
    assert other.generate_until(requests) != actual


@pytest.mark.parametrize("name", LIKELIHOOD)
def test_likelihood_requests_get_the_composed_models_bounds(name: str) -> None:
    pairs = [
        _request("loglikelihood", "1 + 2 = ", "3"),
        _request("loglikelihood", "", "yes no"),
        _request("loglikelihood", "4 =", " 5 is no"),
    ]
    texts = [_request("loglikelihood_rolling", text) for text in ("1 2 3", "yes")]
    composed, bound = _harnesses(name)
    expected, actual = zip(
        on_copies(pairs, composed.loglikelihood, bound.loglikelihood),
        on_copies(texts, composed.loglikelihood_rolling, bound.loglikelihood_rolling),
        strict=True,
    )
    assert same_values(actual, expected), (actual, expected)
    assert all(value < 0 for value, _ in actual[0])
    assert all(value < 0 for value in actual[1])
    _assert_same_records(name, _record(bound), _record(composed))
    assert _record(bound)["counts"]["likelihood_nfe"] > 0
    _, other = _harnesses(name, seed=9)
    assert other.loglikelihood(pairs) != actual[0]


def test_the_length_limit_is_read_from_the_model_inside() -> None:
    composed, bound = _harnesses("dream")
    assert bound.max_length == composed.max_length == 160
    request = _request("generate_until", " ".join(["1"] * 170), {})
    actual, expected = on_copies(
        [request], bound.generate_until, composed.generate_until
    )
    assert actual == expected
    assert _record(bound)["counts"]["cut_contexts"] == 1


def test_what_the_composed_model_is_refused_for_the_bound_one_is_too() -> None:
    """Dream's shift takes no attention structure, which Nemotron's sampler
    builds, and DiffusionGemma is not masked diffusion."""
    refused: dict[str, dict[str, Any]] = {
        "dream": {"sampler": NemotronDiffusionSampler(3)},
        "diffusion_gemma": {"likelihood_time_samples": 4},
    }
    for name, options in refused.items():
        messages = []
        for model in FAMILIES[name].pair(seed=8):
            with pytest.raises(IncompatibleComponentsError) as raised:
                HarnessLM(model, _tokenizer(), **copy.deepcopy(options))
            messages.append(str(raised.value))
        assert messages[0] == messages[1], name


@pytest.mark.parametrize(
    ("models", "reason"),
    [
        (partial(sedd.pair, "sedd-absorbing"), "log_probs"),
        (partial(udlm_duo.pair, "udlm"), "HasMaskingSchedule"),
        (partial(udlm_duo.pair, "duo"), "HasMaskingSchedule"),
    ],
    ids=["sedd", "udlm", "duo"],
)
def test_the_likelihood_bound_is_refused_when_the_adapter_is_built(
    models: Callable[..., Pair], reason: str
) -> None:
    """SEDD's parameterization gives a log-score and not log-probabilities;
    UDLM's and Duo's uniform process is not an absorbing one."""
    messages = []
    for model in models():
        HarnessLM(model, _tokenizer())
        with pytest.raises(IncompatibleComponentsError, match=reason) as raised:
            HarnessLM(model, _tokenizer(), likelihood_time_samples=4)
        messages.append(str(raised.value))
    assert messages[0] == messages[1]


def _tasks(tmp_path: Path) -> dict[str, dict[str, Any]]:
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
        "task": "dlmkit_test_plain_sums_generation",
        **data,
        "output_type": "generate_until",
        "doc_to_target": " {{answer}}",
        "generation_kwargs": {"until": ["no"], "max_gen_toks": 6},
        "metric_list": [
            {"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}
        ],
    }
    choice = {
        "task": "dlmkit_test_plain_sums_choice",
        **data,
        "output_type": "multiple_choice",
        "doc_to_target": 0,
        "doc_to_choice": "{{[answer, wrong]}}",
        "metric_list": [
            {"metric": "acc", "aggregation": "mean", "higher_is_better": True}
        ],
    }
    return {"generation": generation, "choice": choice}


@pytest.mark.parametrize("name", list(FAMILIES))
def test_the_harness_gives_the_composed_models_results(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    tasks = _tasks(tmp_path)
    if not FAMILIES[name].likelihood:
        del tasks["choice"]
    outcomes = []
    for lm in _harnesses(name):
        results = simple_evaluate(
            model=lm,
            tasks=copy.deepcopy(list(tasks.values())),
            bootstrap_iters=0,
            log_samples=True,
        )
        assert results is not None
        outcomes.append((results["results"], results["samples"], _record(lm)))
    (metrics, samples, record), theirs = outcomes[1], outcomes[0]
    assert set(metrics) == set(samples) == {task["task"] for task in tasks.values()}
    assert all(len(rows) == 3 for rows in samples.values())
    assert same_values(metrics, theirs[0]), (metrics, theirs[0])
    assert same_values(samples, theirs[1])
    _assert_same_records(name, record, theirs[2])
    assert record["counts"]["generate_until"] == 3
    assert record["counts"]["loglikelihood"] == (6 if "choice" in tasks else 0)
