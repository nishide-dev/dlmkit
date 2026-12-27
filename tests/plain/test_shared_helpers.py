"""The helpers under ``tests/support`` that build a model bound to its method,
against those that build the composed model: with the same weights, the two
give the same values, bit for bit. Both compute with the same operations in
the same order, so no pair needs a tolerance.

What is compared are the models. The states, the example data, the published
settings, the comparison functions, and the Nemotron routine and its recorder
of calls are one piece of code that both sides use: that they agree on it is no
evidence about it, and no test here claims so.

The golden outputs are the exception in form: the bound models of the tiny
cases are compared with the recorded values themselves, under the goldens' own
rule (bit for bit with the torch release that recorded them)."""

import copy
import dataclasses
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

from dlmkit.methods import diffusion_gemma_method
from dlmkit.methods.method import BoundMethod
from dlmkit.models import DiffusionLanguageModel, TransformerModel
from dlmkit.models.diffusion_gemma._plain_modeling import DiffusionGemmaWrapper
from dlmkit.objectives import ELFState
from dlmkit.registry import to_config
from dlmkit.samplers import NemotronDiffusionSampler, Sampler
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.models.ports import test_diffusion_gemma as gemma_port
from tests.models.ports import test_flung as flung_port
from tests.models.ports import test_nemotron_diffusion as nemotron_port
from tests.models.ports import test_ports as ports
from tests.plain import (
    elf_layout,
    test_d3pm_method,
    test_diffusion_gemma_upstream,
    test_dream_method,
    test_llada_method,
    test_mdlm_method,
    test_nemotron_method,
    test_transformer_mdlm,
)
from tests.plain.baseline import cases, inputs
from tests.plain.ddit_layouts import files, udlm_duo
from tests.plain.test_weighted_baseline import _composed, _reached
from tests.support import (
    bound_families,
    bound_methods,
    class_conditional,
    conditioning,
    elf_checkpoint,
    evaluated_training,
    golden_methods,
    golden_models,
    nemotron_reference,
    nemotron_routine,
    published,
    published_checkpoints,
    published_families,
    published_layouts,
    score_and_embedding_families,
    small_diffusion_gemma,
    state_fields,
    target_time,
    training_evaluation,
    udlm_duo_checkpoint,
)
from tests.support.bits import assert_same_bits, same_values
from tests.support.comparisons import assert_same_prediction, assert_same_samples
from tests.support.copies import on_copies

pytestmark = pytest.mark.filterwarnings("error")


# --- what is compared --------------------------------------------------------------


def _components(model: Any) -> list[Any]:
    parts = (model.process, model.parameterization, model.objective)
    return [to_config(part) for part in parts]


def _predict(model: Any) -> Callable[[DiffusionState], Any]:
    def call(state: DiffusionState) -> Any:
        torch.manual_seed(7)  # the dropout of a model in training mode
        with torch.no_grad():
            return model.predict(state)

    return call


def _loss(model: Any) -> Callable[[dict[str, Tensor]], Any]:
    def call(batch: dict[str, Tensor]) -> Any:
        torch.manual_seed(8)
        generator = torch.Generator().manual_seed(9)
        output = model(**batch, generator=generator)
        return output.loss.detach(), output.metrics, generator.get_state()

    return call


def _assert_same_model(
    bound: Any,
    composed: Any,
    inputs_of: dict[str, DiffusionState],
    batch: dict[str, Tensor] | None,
) -> None:
    """The components, the mode, the predictions and, on ``batch``, the
    training loss with its draws."""
    assert isinstance(bound, BoundMethod)
    assert isinstance(composed, DiffusionLanguageModel)
    # The composed presets for inference only have a training objective.
    kept = 3 if batch is not None else 2
    assert same_values(_components(bound)[:kept], _components(composed)[:kept])
    assert bound.training == composed.training
    assert inputs_of
    for name, state in inputs_of.items():
        mine, theirs = on_copies(state, _predict(bound), _predict(composed))
        assert_same_prediction(mine, theirs, name)
    if batch is None:
        return
    training = bound.training
    bound.train()
    composed.train()
    mine, theirs = on_copies(batch, _loss(bound), _loss(composed))
    bound.train(training)
    composed.train(training)
    assert theirs[0].isfinite()
    assert same_values(mine, theirs)


def _tokens(high: int, rows: int = 4, length: int = 8) -> Tensor:
    generator = torch.Generator().manual_seed(6)
    return torch.randint(3, high, (rows, length), generator=generator)


# --- the families ------------------------------------------------------------------


def _gemma_pair(seed: int) -> tuple[DiffusionLanguageModel, BoundMethod]:
    composed, probed = test_diffusion_gemma_upstream._baseline_pair(seed)
    network: Any = probed.network
    wrapper = DiffusionGemmaWrapper(network.upstream)
    method = diffusion_gemma_method(vocab_size=inputs.VOCAB)
    return composed, method.bind(wrapper)


OLD: dict[str, Callable[..., tuple[DiffusionLanguageModel, BoundMethod]]] = {
    "transformer": test_transformer_mdlm.pair,
    "mdlm": test_mdlm_method.pair,
    "bd3lm": published_families.bd3lm_pair,
    "llada": test_llada_method.pair,
    "dream": test_dream_method.pair,
    "nemotron": test_nemotron_method.pair,
    "diffusion_gemma": _gemma_pair,
    "flung": published_families.flung_pair,
    "sigma": published_families.sigma_pair,
    "d3pm": partial(test_d3pm_method.pair, "absorbing"),
    "d3pm_uniform": partial(test_d3pm_method.pair, "uniform"),
    **{
        name: family.pair
        for name, family in score_and_embedding_families.FAMILIES.items()
    },
}
"""The composed model of each family with, beside it, the bound model that the
earlier helper gives the same weights to."""

NO_LOSS = {"diffusion_gemma", "flung", "sigma"}
"""The families whose preset is for inference only."""

WITH_DROPOUT = [
    "transformer",
    "mdlm",
    "bd3lm",
    "sedd",
    "sedd_uniform",
    "sedd_noeos",
    "udlm",
    "duo",
    "gaussian",
    "gaussian_velocity",
    "embedding_flow",
    "d3pm",
    "d3pm_uniform",
]


def _copy_weights(theirs: BoundMethod, mine: BoundMethod) -> None:
    """Give ``mine`` the composed model's weights, which ``theirs`` holds
    under the publisher's names. DiffusionGemma's vision part, which nothing
    runs, is the only one that the two draw differently."""
    weights = theirs.network.state_dict()
    before = mine.network.state_dict()
    assert list(before) == list(weights)
    for name, value in weights.items():
        if "vision" not in name:
            assert_same_bits(before[name], value, name)
    mine.network.load_state_dict(
        {name: value.clone() for name, value in weights.items()}, strict=True
    )


def _family_batch(name: str) -> dict[str, Tensor]:
    return inputs.collator()(bound_families.FAMILIES[name].examples()[:4])


def test_every_family_has_its_composed_counterpart() -> None:
    assert set(OLD) == set(bound_families.FAMILIES)
    assert set(WITH_DROPOUT) < set(OLD)


@pytest.mark.parametrize("name", list(OLD))
def test_the_families_are_the_composed_ones(name: str) -> None:
    composed, theirs = OLD[name](seed=3)
    mine = bound_families.bound(name, 3)
    assert type(mine.network) is type(theirs.network)
    _copy_weights(theirs, mine)
    family = bound_families.FAMILIES[name]
    batch = None if name in NO_LOSS else _family_batch(name)
    _assert_same_model(mine, composed, family.states(), batch)


@pytest.mark.parametrize("name", WITH_DROPOUT)
def test_the_families_with_dropout_are_the_composed_ones(name: str) -> None:
    composed, theirs = OLD[name](seed=3, dropout=0.25)
    mine = bound_families.bound(name, 3, dropout=0.25)
    _copy_weights(theirs, mine)
    family = bound_families.FAMILIES[name]
    _assert_same_model(mine, composed, family.states(), _family_batch(name))
    # The dropout acts: without it the loss is another number.
    without = bound_families.bound(name, 3).train()
    batch = _family_batch(name)
    assert _loss(without)(batch)[0] != _loss(mine.train())(batch)[0]


@pytest.mark.parametrize("name", sorted(set(OLD) - set(WITH_DROPOUT)))
def test_the_other_families_ignore_the_dropout(name: str) -> None:
    mine = bound_families.bound(name, 3, dropout=0.25)
    config: Any = mine.network.config
    without: Any = bound_families.bound(name, 3).network.config
    assert same_values(config.to_dict(), without.to_dict())


def _settings(task: Any) -> dict[str, Any]:
    return {
        key: to_config(value) if isinstance(value, Sampler) else value
        for key, value in vars(task).items()
    }


@pytest.mark.parametrize("name", list(score_and_embedding_families.EVALUATED))
def test_the_families_have_the_same_samplers_and_tasks(name: str) -> None:
    mine = bound_families.FAMILIES[name]
    theirs = score_and_embedding_families.EVALUATED[name]
    for old in (theirs.sampler, theirs.composed_sampler):
        assert same_values(to_config(mine.sampler()), to_config(old()))
    assert mine.takes_a_prompt == theirs.takes_a_prompt
    tasks, composed_tasks = mine.tasks(), theirs.tasks()
    assert set(tasks) == set(composed_tasks)
    for key, task in tasks.items():
        assert type(task) is type(composed_tasks[key])
        assert same_values(_settings(task), _settings(composed_tasks[key])), key


@pytest.mark.parametrize("name", list(OLD))
def test_the_families_sample_as_the_composed_ones(name: str) -> None:
    family = bound_families.FAMILIES[name]
    composed, theirs = OLD[name](seed=3)
    mine = bound_families.bound(name, 3)
    _copy_weights(theirs, mine)
    sampler: Any = family.sampler()
    # Whole blocks and canvases for the samplers that generate them; two of the
    # samplers have a length of their own and take one row.
    new = getattr(sampler, "max_new_tokens", None) or 3 * inputs.BLOCK
    prompt = inputs.tokens(1 if name in ("flung", "sigma") else 2, 4, seed=10)

    def draw(model: Any) -> tuple[Any, Tensor]:
        generator = torch.Generator().manual_seed(11)
        torch.manual_seed(12)
        options: dict[str, Any] = (
            {"prompt_ids": prompt.clone()}
            if family.takes_a_prompt
            else {"batch_size": 2}
        )
        output = sampler.sample(
            model.eval(), seq_len=4 + new, generator=generator, **options
        )
        return output, generator.get_state()

    assert_same_samples(draw(mine), draw(composed))


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("bd3lm_trainer", "bd3lm"),
        ("udlm", "udlm"),
        ("sedd_uniform_ddp", "sedd_uniform"),
        ("diffusion_gemma", "diffusion_gemma"),
        ("flung", "flung"),
        ("sigma", "sigma"),
    ],
)
def test_a_test_gets_its_familys_inputs(
    name: str, family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = inputs.examples, inputs.training_tasks, inputs.ancestral_sampler
    assert bound_families.family_of(name) == family
    assert bound_families.family_of("seddless") is None
    bound_families.give_its_inputs(family, monkeypatch.setattr)
    given = bound_families.FAMILIES[family]
    assert inputs.examples is given.examples
    assert inputs.training_tasks is given.tasks
    assert inputs.ancestral_sampler is given.sampler
    batch = inputs.batches()[0]
    expected = inputs.collator()(given.examples()[:4])
    assert same_values(dict(batch), dict(expected))
    monkeypatch.undo()
    after = inputs.examples, inputs.training_tasks, inputs.ancestral_sampler
    assert after == before


def test_the_small_transformer_of_the_bound_methods() -> None:
    expected = TransformerModel(cases.transformer_network(0.3))
    cases.randomize(expected, seed=4)
    actual = bound_methods.network()
    assert same_values(actual.config.to_dict(), expected.config.to_dict())
    assert same_values(dict(actual.state_dict()), dict(expected.state_dict()))


# --- the golden cases --------------------------------------------------------------


def _golden_state(case: golden.GoldenCase, key: str) -> DiffusionState:
    fields = case.with_prefix(f"predict/{key}/state")
    return (ELFState if case.name == "elf" else DiffusionState)(**fields)


@pytest.mark.parametrize("name", golden.tiny_case_names())
def test_the_golden_methods_give_the_recorded_values(golden_case, name: str) -> None:
    """Every tiny case, the predictions and the losses of the case's own
    objective, against the recorded values and against the composed model."""
    case = golden_case(name)
    bound, composed = (
        golden_methods.golden_method(case),
        golden_models.golden_model(case),
    )
    assert not bound.training
    cases_states = {key: _golden_state(case, key) for key in ("a", "b", "c")}
    for key, state in cases_states.items():
        prediction = _predict(bound)(copy.deepcopy(state))
        recorded = case.with_prefix(f"predict/{key}/prediction")
        assert recorded
        for field in ("log_probs", "x0", "log_score"):
            value = getattr(prediction, field)
            assert (value is None) == (field not in recorded)
            if value is not None:
                golden.assert_matches(value, recorded[field], what=f"{key} {field}")
    batches = {}
    for key in ("plain", "padded"):
        batches[key] = case.with_prefix(f"batch/{key}")
        bound.train()
        torch.manual_seed(0)
        generator = torch.Generator().manual_seed(3)
        output = bound(**copy.deepcopy(batches[key]), generator=generator)
        prefix = f"loss/model/{key}"
        golden.assert_matches(output.loss, case.tensor(f"{prefix}/loss"), what=prefix)
        assert output.metrics is not None
        for metric, value in output.metrics.items():
            golden.assert_matches(
                value, case.tensor(f"{prefix}/metrics/{metric}"), what=metric
            )
        bound.eval()
    _assert_same_model(bound, composed, cases_states, batches["padded"])


def test_every_golden_case_has_a_method() -> None:
    assert set(golden_methods.CASES) == set(golden.tiny_case_names())
    assert set(golden_methods.CASES) == set(golden_models.CASES)


def test_a_recorded_state_dict_with_another_tensor_is_refused(golden_case) -> None:
    case = golden_case("mdlm_ddit")
    model = golden_methods.golden_method(case).network
    recorded = dict(case.state_dict)
    name = next(iter(recorded))
    with pytest.raises(ValueError, match="names that differ"):
        golden_methods.load_recorded(model, recorded | {"more": recorded[name]})
    del recorded[name]
    with pytest.raises(ValueError, match="names that differ"):
        golden_methods.load_recorded(model, recorded)


# --- the models of single helpers --------------------------------------------------


@pytest.mark.parametrize("dropout", [0.0, 0.1])
def test_the_tiny_mdlm_of_the_training_evaluation(dropout: float) -> None:
    mine = evaluated_training.tiny_mdlm(dropout, seed=4)
    composed = training_evaluation.tiny_mdlm(dropout, seed=4)
    weights = {f"network.{k}": v for k, v in _ddit_names(mine).items()}
    # The seed gives the two classes other initial weights, so they are copied.
    composed.load_state_dict(weights, strict=True)
    state = _masked_state(64, 63)
    batch = {"input_ids": evaluated_training.sequences(4)}
    _assert_same_model(mine, composed, {"state": state}, batch)


def _ddit_names(bound: BoundMethod) -> dict[str, Tensor]:
    """The tensors of a DDiT with a publisher's names, under those of
    ``DDiTModel``."""
    return {
        published_families.ddit_network_name(name): value
        for name, value in bound.network.state_dict().items()
        # Computed, and stored under the publisher's layout only.
        if not name.endswith("rotary_emb.inv_freq")
    }


def _load_or_match(
    composed: DiffusionLanguageModel, weights: dict[str, Tensor]
) -> None:
    """The seed gives the two the same weights, before they are copied."""
    before = composed.state_dict()
    assert sorted(before) == sorted(weights)
    for name, value in weights.items():
        assert_same_bits(before[name], value, name)
    composed.load_state_dict(
        {name: value.clone() for name, value in weights.items()}, strict=True
    )


def _masked_state(vocab_size: int, mask: int) -> DiffusionState:
    generator = torch.Generator().manual_seed(5)
    x = torch.randint(0, vocab_size, (2, 8), generator=generator)
    x[:, ::3] = mask
    return DiffusionState(x=x, t=torch.tensor([0.3, 0.8]))


def test_the_class_conditional_model() -> None:
    mine = class_conditional.conditional_method()
    composed = conditioning.conditional_model()
    weights = {f"network.{k}": v for k, v in mine.network.state_dict().items()}
    _load_or_match(composed, weights)
    labels = torch.tensor([0, 1, 1, 0])
    generator = torch.Generator().manual_seed(1)
    batch = {
        "input_ids": class_conditional.letters(labels, generator),
        "label": labels,
    }
    x = batch["input_ids"].clone()
    x[:, ::2] = class_conditional.MASK
    state = class_conditional.LabeledState(x=x, t=torch.full((4,), 0.5), label=labels)
    _assert_same_model(mine, composed, {"labelled": state}, batch)
    accuracy = class_conditional.second_letter_accuracy
    for given in (labels, None):
        assert accuracy(mine, labels, given) == accuracy(composed, labels, given)


def test_the_nemotron_model_and_the_routine_on_either_network() -> None:
    """The model is compared with the composed one. The routine is one function
    behind both helpers: its runs show that each helper hands it the backbone
    and the output layer of its own network, not that the routine is right."""
    mine, composed = nemotron_reference.bound(seed=2), nemotron_routine.model(seed=2)
    held = test_nemotron_method.bound_of(composed)
    _copy_weights(held, mine)
    network, port = (
        nemotron_reference.network_of(mine),
        nemotron_routine.network_of(composed),
    )
    assert network.encoder.config._attn_implementation == "sdpa"
    state = _masked_state(nemotron_reference.VOCAB, nemotron_reference.MASK)
    batch = {"input_ids": _tokens(nemotron_reference.MASK)}
    _assert_same_model(mine, composed, {"state": state}, batch)
    prompt = _tokens(nemotron_reference.MASK, rows=2, length=5)
    bias = nemotron_reference.Bias()
    found, expected = on_copies(
        prompt,
        lambda ids: nemotron_reference.reference(network, ids, 8, 4, bias=bias),
        lambda ids: nemotron_routine.reference(port, ids, 8, 4, bias=bias),
    )
    assert same_values(vars(found), vars(expected))


def test_the_recorded_calls_of_the_nemotron_model() -> None:
    """Under the sampler of its own generation, which writes the cache with a
    causal attention and denoises a block with another. One recorder is behind
    both helpers: this checks that each hooks its own network."""
    bound, composed = nemotron_reference.bound(), nemotron_routine.model()
    network = nemotron_reference.network_of(bound)
    kinds, handle = nemotron_reference.record_calls(network)
    theirs, other = nemotron_routine.record_calls(composed)
    sampler = NemotronDiffusionSampler(4, use_cache=True)
    prompt = _tokens(nemotron_reference.MASK, rows=1, length=5)
    for model in (bound, composed):
        sampler.sample(
            model,
            prompt_ids=prompt.clone(),
            seq_len=13,
            generator=torch.Generator().manual_seed(1),
        )
    handle.remove()
    other.remove()
    assert kinds == theirs
    assert set(kinds) == {"causal", "block"}


def test_the_small_elf_checkpoint(tmp_path: Path) -> None:
    source = elf_checkpoint.save_encoder(tmp_path)
    tensors = elf_checkpoint.random_tensors(3)
    mine = elf_checkpoint.model(tensors, tmp_path)
    composed = elf_layout.composed(tensors, tmp_path)
    held = composed.state_dict()
    assert {elf_checkpoint.composed_name(n) for n in mine.state_dict()} == set(held)
    for name, value in mine.state_dict().items():
        assert_same_bits(value, held[elf_checkpoint.composed_name(name)], name)
    elf_layout.assert_same_predictions(mine, composed)
    elf_checkpoint.assert_same_predictions(
        mine, elf_checkpoint.model(tensors, tmp_path)
    )
    elf_checkpoint.assert_same_encoder(mine, source)
    other = elf_checkpoint.model(elf_checkpoint.random_tensors(4), tmp_path)
    with pytest.raises(AssertionError, match="call 0"):
        elf_checkpoint.assert_same_predictions(mine, other)


@pytest.mark.parametrize("name", ["udlm-lm1b", "duo"])
def test_the_small_udlm_and_duo_checkpoints(tmp_path: Path, name: str) -> None:
    tensors, mine = udlm_duo_checkpoint.write(tmp_path / "new", name)
    expected, theirs = udlm_duo.write(tmp_path / "old", name)
    assert same_values(tensors, expected)
    assert same_values(mine.state_dict(), theirs.state_dict())
    # The composed model wrote its dtype into its network's configuration.
    composed_config = theirs.config.to_dict() | {"dtype": None}
    assert same_values(mine.config.to_dict() | {"dtype": None}, composed_config)
    files_of = [
        sorted(p.name for p in (tmp_path / d).iterdir()) for d in ("new", "old")
    ]
    assert files_of[0] == files_of[1]
    for file in files_of[0]:
        written = [(tmp_path / d / file).read_bytes() for d in ("new", "old")]
        assert written[0] == written[1], file
    ids = _tokens(udlm_duo_checkpoint.VOCAB[name])

    def logits(network: Any) -> Callable[[Tensor], Tensor]:
        return lambda x: network(x, torch.full((4,), 0.4)).logits.detach()

    assert_same_bits(*on_copies(ids, logits(mine), logits(theirs)), name)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
def test_the_small_diffusion_gemma(dtype: torch.dtype) -> None:
    composed = gemma_port._model(dtype)
    mine = small_diffusion_gemma.bound(dtype)
    network: Any = mine.network
    upstream = gemma_port._publisher(cast(Any, composed.network))
    network.upstream.load_state_dict(upstream.state_dict(), strict=True)
    # The composed model has the training objective of the port's tests; the
    # preset, which the bound model has, refuses the loss.
    assert same_values(_components(mine)[:2], _components(composed)[:2])
    x = small_diffusion_gemma.tokens(2, 10, seed=1)
    state = small_diffusion_gemma.state(x, 6)
    assert_same_prediction(
        *on_copies(state, _predict(mine), _predict(composed)), "canvas"
    )


# --- the published layouts ---------------------------------------------------------

LAYOUTS: dict[str, tuple[str, Callable[..., Any]]] = {
    "llada": ("llada-8b-instruct", partial(ports._write_published, name="llada")),
    "dream": ("dream-v0-instruct-7b", partial(ports._write_published, name="dream")),
    "nemotron": ("nemotron-labs-diffusion-8b-instruct", nemotron_port._write_published),
}


@pytest.mark.parametrize("family", list(LAYOUTS))
def test_the_published_layouts(tmp_path: Path, family: str) -> None:
    name, write = LAYOUTS[family]
    old, new = tmp_path / "old", tmp_path / "new"
    theirs, _ = write(old)
    mine, model = published_layouts.write_published(new, family)
    # The same names, shapes and dtypes. The seed gives other values where the
    # two classes create their layers in another order.
    assert {k: (v.shape, v.dtype) for k, v in mine.items()} == {
        k: (v.shape, v.dtype) for k, v in theirs.items()
    }
    assert (old / "config.json").read_bytes() == (new / "config.json").read_bytes()
    # The files name another dtype than that of the weights.
    dtype = {"dtype": torch.float32}
    again = published_checkpoints.read(name, new, **dtype)
    assert type(again) is type(model)
    assert same_values(again.state_dict(), model.state_dict())

    # The checkpoint of the old helper, read by either way.
    network = published_checkpoints.read(name, old, **dtype).eval()
    composed = published.from_directory(name, old, **dtype).eval()
    assert same_values(network.state_dict(), theirs)
    ids = _tokens(60)

    def logits(module: nn.Module) -> Callable[[Tensor], Tensor]:
        def call(x: Tensor) -> Tensor:
            with torch.no_grad():
                return module(input_ids=x).logits

        return call

    assert_same_bits(*on_copies(ids, logits(network), logits(composed.network)), name)


def test_a_model_of_the_ddit_family_is_read_as_its_row_says(tmp_path: Path) -> None:
    files.write(tmp_path / "bd3lm", "bd3lm")
    name = "bd3lm-owt-block-size4"
    model = published_checkpoints.read(name, tmp_path / "bd3lm")
    composed = published.from_directory(name, tmp_path / "bd3lm")
    ids = _tokens(files.VOCAB - 1)

    def logits(network: Any) -> Callable[[Tensor], Tensor]:
        def call(x: Tensor) -> Tensor:
            with torch.no_grad():
                return network.eval()(x, torch.zeros(4)).logits

        return call

    assert_same_bits(*on_copies(ids, logits(model), logits(composed.network)), name)
    # The row has the mask token of the full vocabulary.
    method = published_checkpoints.method_of(name, model)
    process, theirs = to_config(method.process), to_config(composed.process)
    assert process.pop("mask_token_id") == 50257
    assert theirs.pop("mask_token_id") == files.VOCAB - 1
    assert same_values(process, theirs)


def test_diffusion_gemma_is_read_as_its_row_says(tmp_path: Path) -> None:
    upstream = small_diffusion_gemma.upstream(torch.float32)
    upstream.save_pretrained(tmp_path)
    name = "diffusiongemma-26b-a4b-it"
    model = published_checkpoints.read(name, tmp_path)
    assert isinstance(model, DiffusionGemmaWrapper)
    assert same_values(model.upstream.state_dict(), upstream.state_dict())
    composed = published.from_directory(name, tmp_path)
    x = small_diffusion_gemma.tokens(2, 10, seed=1)
    state = small_diffusion_gemma.state(x, 6)
    state = dataclasses.replace(state, t=state.t.float())
    bound = diffusion_gemma_method(vocab_size=small_diffusion_gemma.V).bind(model)
    assert_same_prediction(
        *on_copies(state, _predict(bound.eval()), _predict(composed.eval())), name
    )


# --- the checks of the state's fields ----------------------------------------------


def _outcome(check: Callable[[], None]) -> str:
    try:
        check()
    except AssertionError as error:
        return f"refused: {error}"
    return "passed"


def _read_the_target_everywhere(network: nn.Module, args: Any, kwargs: Any) -> Any:
    """A fault: every position sees the target times at clean positions, where
    the field has no meaning."""
    assert not args
    target = kwargs.get("target_time")
    if target is None:
        return args, kwargs
    estimate = kwargs["self_condition"] + target.sum()
    return args, kwargs | {"self_condition": estimate}


@pytest.mark.parametrize("broken", [False, True], ids=["as_it_is", "broken"])
def test_the_checks_of_the_state_take_both_forms(broken: bool) -> None:
    """A network that follows the rule passes in either form, and one that does
    not is refused in either form with the same message."""
    composed, bound = published_families.flung_pair()
    composed.eval()
    bound.eval()
    given = flung_port._mixed_state()
    shape = (*given.t.shape, published_families.FLUNG_WIDTH)
    generator = torch.Generator().manual_seed(3)
    given = dataclasses.replace(
        given,
        x=torch.randn(shape, generator=generator),
        self_condition=torch.randn(shape, generator=generator),
    )
    outcomes = []
    for model in (bound, composed):
        if broken:
            model.network.register_forward_pre_hook(
                _read_the_target_everywhere, with_kwargs=True
            )
        try:
            target_time.check_target_time_rule(
                model,
                copy.deepcopy(given),
                prefix=6,
                target_forms=("per position",),
            )
            state_fields.check_field_rule(
                model,
                copy.deepcopy(given),
                "target_time",
                prefix=6,
                meaningful=state_fields.POSITIVE,
                replacements=state_fields.time_replacements,
                taken_forms=("per position",),
            )
        except AssertionError as error:
            outcomes.append(str(error))
        else:
            outcomes.append("passed")
    assert outcomes[0] == outcomes[1]
    assert (outcomes[0] == "passed") != broken


# --- the replaced modules ----------------------------------------------------------

NEW = [
    "bound_families",
    "bound_methods",
    "class_conditional",
    "comparisons",
    "elf_checkpoint",
    "evaluated_training",
    "golden_methods",
    "golden_samplers",
    "nemotron_reference",
    "published_checkpoints",
    "published_layouts",
    "small_diffusion_gemma",
    "state_fields",
    "states",
    "stored_frequencies",
    "stored_time_range",
    "target_time",
    "udlm_duo_checkpoint",
    "weighted_methods",
]


@pytest.mark.parametrize("name", NEW)
def test_the_new_helpers_reach_no_replaced_module(name: str) -> None:
    assert _composed(_reached(f"tests.support.{name}")) == []
