"""The evaluation entries that take the model: ``evaluate(model, task,
method=method, sampler=sampler, ...)``, ``sweep_samplers``, the likelihood
functions and their checks. They bind the model once and give, record for
record, what ``evaluate_bound`` gives with the same model and method bound; a
class may declare a default method and a default sampler, and one that does not
is refused before the model runs."""

import copy
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest
import torch
from torch import nn
from torch.nn.parallel import DataParallel

from dlmkit.evaluation import (
    CountdownPrompted,
    DiscreteTimeLikelihoodBound,
    EvaluationResult,
    HeldOutBatchOneLoss,
    HumanEvalInfilling,
    MaskedLikelihoodBound,
    ScoreEntropyLikelihoodBound,
    Sudoku4x4Prompted,
    SudokuInfilling,
    Task,
    UnconditionalGeneration,
    check_discrete_time_bound,
    check_masked_bound,
    check_score_entropy_bound,
    discrete_time_nelbo,
    evaluate,
    evaluate_bound,
    generate_sudoku,
    generate_sudoku_4x4,
    masked_diffusion_nelbo,
    registered_tasks,
    score_entropy_nelbo,
    sweep_samplers,
    task_class,
)
from dlmkit.evaluation.metrics import discrete_time, likelihood, score_entropy
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    diffusion_gemma_method,
    mdlm_method,
)
from dlmkit.models import TransformerModel
from dlmkit.objectives import MDLMObjective
from dlmkit.samplers import (
    DiffusionGemmaSampler,
    FLUNGBlockSampler,
    MaskedAncestralSampler,
    NemotronSigmaSampler,
)
from dlmkit.schedules import LinearTimeGrid
from tests.baseline import inputs
from tests.support import small_diffusion_gemma as small
from tests.support.bits import same_values
from tests.support.bound_families import FAMILIES
from tests.support.bound_methods import Counter


def _generator(seed: int = 7) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --- every built-in task on every family that it applies to -------------------------


def _human_eval() -> Task:
    tokenizer = inputs.CharacterTokenizer()
    problem = {"prompt": "abc ", "canonical_solution": "abcdefgh", "suffix": " d"}
    return HumanEvalInfilling(
        [
            {"task_id": "a", **problem},
            {**problem, "task_id": "b", "prompt": "ab "},
        ],
        encode=lambda text: tokenizer.encode(text, add_special_tokens=False),
        decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
        tokenization="characters",
    )


def _sudoku_4x4() -> Task:
    puzzles, solutions = generate_sudoku_4x4(3, blanks=6, generator=_generator(1))
    return Sudoku4x4Prompted(
        puzzles, solutions, tokenizer=inputs.CharacterTokenizer(), gen_length=12
    )


def _countdown() -> Task:
    return CountdownPrompted(
        [([3, 5, 7], 8), ([2, 4, 6], 12)],
        tokenizer=inputs.CharacterTokenizer(),
        gen_length=12,
        system_prompt="Solve.",
    )


BLOCKS = [list(range(3, 15)), list(range(4, 12))]
"""Rows of whole blocks."""

TASKS: dict[str, Callable[[], Task]] = {
    "masked": lambda: MaskedLikelihoodBound(
        inputs.evaluation_sequences(), num_time_samples=2, num_replicates=2
    ),
    "masked blocks": lambda: MaskedLikelihoodBound(
        inputs.evaluation_sequences(),
        num_time_samples=2,
        num_replicates=2,
        block_size=inputs.BLOCK,
    ),
    "score entropy": lambda: ScoreEntropyLikelihoodBound(
        inputs.evaluation_sequences(), num_time_samples=2, num_replicates=2
    ),
    "discrete time": lambda: DiscreteTimeLikelihoodBound(
        inputs.evaluation_sequences(), sampler=inputs.bound_sampler(), num_replicates=2
    ),
    "held-out loss": lambda: HeldOutBatchOneLoss(BLOCKS, num_replicates=2),
    "unconditional": lambda: UnconditionalGeneration(num_samples=5, seq_len=8),
    "countdown": _countdown,
    "sudoku": lambda: SudokuInfilling(
        *generate_sudoku(3, blanks=20, generator=_generator(1))
    ),
    "sudoku 4x4": _sudoku_4x4,
    "human eval": _human_eval,
}

WITHOUT_A_PROMPT = ("d3pm_uniform", "duo", "elf", "embedding_flow", "gaussian")
WITHOUT_A_PROMPT += ("gaussian_velocity", "sedd_uniform", "udlm")
MASKED = ("d3pm", "dream", "llada", "mdlm", "nemotron", "transformer")
SEDD = ("sedd", "sedd_noeos")
APPLIES: dict[str, tuple[str, ...]] = {
    "masked": MASKED,
    "masked blocks": ("bd3lm",),
    "score entropy": ("duo", "sedd_uniform", "udlm", *SEDD),
    "discrete time": ("d3pm", "d3pm_uniform", "duo", "mdlm", "transformer", "udlm"),
    "held-out loss": ("bd3lm", *MASKED, *SEDD, *WITHOUT_A_PROMPT),
    "unconditional": ("bd3lm", *MASKED, *SEDD, *WITHOUT_A_PROMPT),
    "countdown": ("diffusion_gemma", "flung", "sigma", *MASKED, *SEDD),
    "sudoku": (*MASKED, *SEDD),
    "sudoku 4x4": ("d3pm", "diffusion_gemma", "mdlm", "transformer", *SEDD),
    "human eval": (*MASKED, *SEDD),
}
CASES = [(task, family) for task, families in APPLIES.items() for family in families]


def test_the_cases_cover_every_built_in_task_and_every_family() -> None:
    classes = {task_class(name) for name in registered_tasks()}
    built_in = {cls for cls in classes if cls.__module__.startswith("dlmkit.")}
    assert {type(make()) for make in TASKS.values()} == built_in
    assert {family for _, family in CASES} == FAMILIES.keys()


FILLING: dict[str, Callable[[], Any]] = {
    "flung": lambda: FLUNGBlockSampler(
        4,
        max_new_tokens=12,
        eos_token_id=inputs.ABSENT,
        pad_token_id=inputs.PAD,
        temperature=1.0,
        top_p=1.0,
    ),
    "sigma": lambda: NemotronSigmaSampler(
        4, block_length=inputs.BLOCK, guidance_scale=1.5, max_new_tokens=12
    ),
}
"""The samplers that generate a number of tokens of their own, with the number
that the prompted task asks for."""


def _options(task: Task, family: str) -> dict[str, Any]:
    options: dict[str, Any] = {"batch_size": 2}
    if task.kind == "generation":
        sampler = FILLING.get(family, FAMILIES[family].sampler)()
        options |= {"sampler": sampler, "keep_tokens": True}
    return options


def _run(call: Callable[..., EvaluationResult], *given: Any, **options: Any) -> Any:
    """The whole record and the state in which the generator is left."""
    generator = _generator()
    record = call(*given, generator=generator, **options).to_json()
    return record, generator.get_state().tolist()


@pytest.fixture
def bindings(monkeypatch: pytest.MonkeyPatch) -> list[nn.Module]:
    """The models given to ``DiffusionMethod.bind``, in order."""
    found: list[nn.Module] = []
    original = DiffusionMethod.bind

    def bind(self: DiffusionMethod, given: nn.Module) -> BoundMethod:
        found.append(given)
        return original(self, given)

    monkeypatch.setattr(DiffusionMethod, "bind", bind)
    return found


@pytest.mark.parametrize(
    ("task", "family"), CASES, ids=[f"{task}-{family}" for task, family in CASES]
)
def test_the_record_is_that_of_evaluate_bound(
    task: str, family: str, bindings: list[nn.Module]
) -> None:
    """The whole record as JSON and the generator's state, with as many calls
    of the model, one binding, and the model's mode restored; the models are
    two of the same seed."""
    mine, theirs = FAMILIES[family].build(3), FAMILIES[family].build(3)
    network, method = mine.model.train(), mine.method
    theirs.train()
    counted, reference = Counter(network), Counter(theirs.model)
    made = TASKS[task]()
    bindings.clear()

    actual = _run(evaluate, network, made, method=method, **_options(made, family))
    assert bindings == [network]
    expected = _run(evaluate_bound, theirs, made, **_options(made, family))
    assert bindings == [network]  # evaluate_bound binds nothing

    assert actual == expected
    assert counted.calls == reference.calls > 0
    assert network.training


@pytest.mark.parametrize(
    ("wrap", "canvas"),
    [
        (lambda model: model, small.C),
        (DataParallel, small.C),
        (lambda model: model, 256),
    ],
    ids=["model", "DataParallel", "published canvas"],
)
def test_diffusion_gemma_is_evaluated_with_the_defaults_of_its_class(
    wrap: Callable[[nn.Module], nn.Module], canvas: int
) -> None:
    """The whole record, with the tokens, and the generator's state are those of
    the preset method and a sampler of the configured canvas given, whichever is
    left out."""
    model = small.own(small.upstream(torch.float32, vocab_size=inputs.VOCAB))
    model.config.canvas_length = canvas
    task = CountdownPrompted(
        [([3, 5, 7], 8)],
        tokenizer=inputs.CharacterTokenizer(),
        gen_length=canvas if canvas == 256 else 2 * canvas,
        system_prompt="Solve.",
    )
    method = {"method": diffusion_gemma_method(vocab_size=inputs.VOCAB)}
    sampler = {"sampler": DiffusionGemmaSampler(canvas_length=canvas)}
    counted = Counter(model)
    given = _run(evaluate, model, task, keep_tokens=True, **method, **sampler)
    calls = counted.calls
    assert calls > 0
    for named in ({}, method, sampler):
        actual = _run(evaluate, wrap(model), task, keep_tokens=True, **named)
        assert actual == given
    assert counted.calls == 4 * calls


def test_the_padding_token_and_the_device_are_passed_on() -> None:
    """A ``pad_token_id`` puts the two prompts of different lengths in one
    batch, which the number of calls shows; a device that is not the
    generator's is refused."""
    bound, task = FAMILIES["llada"].build(3), _countdown()
    options = _options(task, "llada")
    padded = {**options, "pad_token_id": inputs.PAD}
    network, method = bound.model, bound.method
    actual = _run(evaluate, network, task, method=method, **padded)
    assert actual == _run(evaluate_bound, bound, task, **padded)
    assert actual != _run(evaluate, network, task, method=method, **options)
    with pytest.raises(ValueError, match="generator"):
        _run(evaluate, network, task, method=method, device="meta", **options)


# --- small models with and without declarations -------------------------------------


def _method() -> DiffusionMethod:
    return mdlm_method(mask_token_id=inputs.MASK)


def _sampler(steps: int = 4) -> MaskedAncestralSampler:
    return MaskedAncestralSampler(LinearTimeGrid(steps))


class Declaring(TransformerModel):
    """A class that declares both defaults."""

    built: ClassVar[list[str]] = []

    def default_method(self) -> DiffusionMethod:
        self.built.append("method")
        return _method()

    def default_sampler(self) -> MaskedAncestralSampler:
        self.built.append("sampler")
        return _sampler()


class Inheriting(Declaring):
    """The same computation: the declarations hold."""


class Overriding(Declaring):
    """Another ``forward`` than the one the declarations were made for."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)


class DeclaringAgain(Overriding):
    def default_method(self) -> DiffusionMethod:
        return super().default_method()

    def default_sampler(self) -> MaskedAncestralSampler:
        return super().default_sampler()


class OptingOut(Declaring):
    default_method = None  # the opt-outs
    default_sampler = None


class Misdeclaring(TransformerModel):
    def default_method(self) -> Any:
        return "mdlm"

    def default_sampler(self) -> Any:
        return "ancestral"


class NeedingEps(TransformerModel):
    """A sampler with a setting that the model cannot tell."""

    def default_sampler(self, *, eps: float, steps: int = 4) -> Any:
        raise AssertionError("not called")


class Refusing(TransformerModel):
    """A class that refuses in its own words."""

    def default_sampler(self) -> Any:
        raise TypeError("pass eps: the recipes of this model use different ones")


def _small(cls: type[TransformerModel] = TransformerModel) -> TransformerModel:
    torch.manual_seed(0)
    return cls(inputs.transformer_network()).eval()


def _uncond(samples: int = 5) -> UnconditionalGeneration:
    return UnconditionalGeneration(num_samples=samples, seq_len=6)


IDS = inputs.tokens(2, 8, seed=2)
BOUND: dict[str, Any] = {"num_time_samples": 2, "num_replicates": 2}

FUNCTIONS: dict[str, Callable[..., Any]] = {
    "check_masked_bound": check_masked_bound,
    "masked_diffusion_nelbo": lambda model, **given: masked_diffusion_nelbo(
        model, IDS, **BOUND, generator=_generator(), **given
    ),
    "check_score_entropy_bound": check_score_entropy_bound,
    "score_entropy_nelbo": lambda model, **given: score_entropy_nelbo(
        model, IDS, **BOUND, generator=_generator(), **given
    ),
    "check_discrete_time_bound": lambda model, **given: check_discrete_time_bound(
        model, sampler=inputs.bound_sampler(), **given
    ),
    "discrete_time_nelbo": lambda model, **given: discrete_time_nelbo(
        model, IDS, sampler=inputs.bound_sampler(), generator=_generator(), **given
    ),
}
"""The likelihood functions and their checks, on fixed inputs."""

ENTRIES: dict[str, Callable[..., Any]] = {
    "evaluate": lambda model, **given: evaluate(
        model, _uncond(), sampler=_sampler(), generator=_generator(), **given
    ),
    "evaluate a scoring task": lambda model, **given: evaluate(
        model, TASKS["masked"](), generator=_generator(), **given
    ),
    "sweep_samplers": lambda model, **given: sweep_samplers(
        model, _uncond(), {"a": _sampler()}, seed=3, **given
    ),
    **FUNCTIONS,
}
INSTEAD = {
    "evaluate": "evaluate_bound",
    "sweep_samplers": "evaluate_bound, once per setting",
    "masked": "evaluate_bound with the task MaskedLikelihoodBound",
    "score": "evaluate_bound with the task ScoreEntropyLikelihoodBound",
    "discrete": "evaluate_bound with the task DiscreteTimeLikelihoodBound",
}


def _name(entry: str) -> str:
    return entry.split()[0]


def _instead(entry: str) -> str:
    """What takes the bound object in the place of ``entry``."""
    name = _name(entry)
    return INSTEAD.get(name) or INSTEAD[name.removeprefix("check_").split("_")[0]]


# --- the likelihood functions -------------------------------------------------------


def _values(result: Any) -> Any:
    return vars(result) if hasattr(result, "to_dict") else type(result)


PRIVATE: dict[str, Callable[..., Any]] = {
    "check_masked_bound": likelihood._check_masked_bound,
    "masked_diffusion_nelbo": lambda bound: likelihood._masked_diffusion_nelbo(
        bound, IDS, **BOUND, generator=_generator()
    ),
    "check_score_entropy_bound": score_entropy._check_score_entropy_bound,
    "score_entropy_nelbo": lambda bound: score_entropy._score_entropy_nelbo(
        bound, IDS, **BOUND, generator=_generator()
    ),
    "check_discrete_time_bound": lambda bound: discrete_time._check_discrete_time_bound(
        bound, inputs.bound_sampler()
    ),
    "discrete_time_nelbo": lambda bound: discrete_time._discrete_time_nelbo(
        bound, IDS, sampler=inputs.bound_sampler(), generator=_generator()
    ),
}
"""The same with the functions that the built-in tasks call."""


@pytest.mark.parametrize("name", list(FUNCTIONS))
def test_a_likelihood_function_binds_once_and_gives_what_the_tasks_read(
    name: str, bindings: list[nn.Module]
) -> None:
    task = {"masked": "masked", "score": "score entropy", "discrete": "discrete time"}
    kind = name.removeprefix("check_").split("_")[0]
    for family in APPLIES[task[kind]]:
        mine, theirs = FAMILIES[family].build(3), FAMILIES[family].build(3)
        bindings.clear()
        actual = FUNCTIONS[name](mine.model, method=mine.method)
        assert bindings == [mine.model]
        assert same_values(_values(actual), _values(PRIVATE[name](theirs))), family
        if name.startswith("check_"):
            assert actual is mine.method.process


def test_the_options_of_the_likelihood_functions_are_passed_on() -> None:
    """Each argument that has a default, set to another value, gives what the
    bound object gives with it, and something else than the default."""
    masked, score = FAMILIES["mdlm"].build(3), FAMILIES["sedd"].build(3)
    blocks, target = FAMILIES["bd3lm"].build(3), torch.ones_like(IDS, dtype=torch.bool)
    target[:, :3] = False
    valid = torch.ones_like(target)
    valid[1, -2:] = False
    cases: list[tuple[Any, Any, BoundMethod, dict[str, Any], dict[str, Any]]] = []
    for options in (
        {"attention_mask": valid, "target_mask": target & valid},
        {"target_mask": target},
        {"num_replicates": 3},
        {"t_min": 0.1},
    ):
        cases.append(
            (
                masked_diffusion_nelbo,
                likelihood._masked_diffusion_nelbo,
                masked,
                BOUND,
                options,
            )
        )
        if "attention_mask" not in options:
            cases.append(
                (
                    score_entropy_nelbo,
                    score_entropy._score_entropy_nelbo,
                    score,
                    BOUND,
                    options,
                )
            )
    chain = {"sampler": inputs.bound_sampler(), "num_replicates": 2}
    for options in (
        {"target_mask": target},
        {"num_step_samples": 2},
        {"num_replicates": 3},
    ):
        cases.append(
            (
                discrete_time_nelbo,
                discrete_time._discrete_time_nelbo,
                masked,
                chain,
                options,
            )
        )
    for public, private, bound, base, options in cases:
        changed = {**base, **options}
        actual = public(
            bound.model, IDS, method=bound.method, generator=_generator(), **changed
        )
        expected = private(bound, IDS, generator=_generator(), **changed)
        assert same_values(vars(actual), vars(expected)), (public, options)
        plain = private(bound, IDS, generator=_generator(), **base)
        assert not same_values(vars(actual), vars(plain)), (public, options)
    given: dict[str, Any] = {**BOUND, "block_size": inputs.BLOCK}
    actual = masked_diffusion_nelbo(
        blocks.model, IDS, method=blocks.method, generator=_generator(), **given
    )
    expected = likelihood._masked_diffusion_nelbo(
        blocks, IDS, generator=_generator(), **given
    )
    assert same_values(vars(actual), vars(expected))
    process = check_masked_bound(
        blocks.model, method=blocks.method, block_size=inputs.BLOCK
    )
    assert process is blocks.process
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        check_masked_bound(blocks.model, method=blocks.method)


# --- how often the model is bound ---------------------------------------------------


@pytest.mark.parametrize("batch_size", [1, 2, 5])
@pytest.mark.parametrize("task", ["unconditional", "masked", "held-out loss"])
def test_an_evaluation_binds_once_for_any_number_of_batches(
    task: str, batch_size: int, bindings: list[nn.Module]
) -> None:
    model, made = _small(), TASKS[task]()
    sampler = _sampler() if made.kind == "generation" else None
    evaluate(
        model,
        made,
        method=_method(),
        sampler=sampler,
        generator=_generator(),
        batch_size=batch_size,
    )
    assert bindings == [model]


@pytest.mark.parametrize("settings", [1, 3])
def test_a_sweep_binds_once_for_any_number_of_settings(
    settings: int, bindings: list[nn.Module]
) -> None:
    model = _small()
    samplers = {str(steps): _sampler(steps) for steps in range(1, settings + 1)}
    options: dict[str, Any] = {"batch_size": 2, "keep_tokens": True}
    swept = sweep_samplers(
        model, _uncond(), samplers, method=_method(), seed=3, **options
    )
    assert bindings == [model]
    bound = _method().bind(_small())
    for label, sampler in samplers.items():
        alone = evaluate_bound(
            bound, _uncond(), sampler=sampler, generator=_generator(3), **options
        )
        assert swept.results[label].to_json() == alone.to_json()


# --- the defaults that a class declares ---------------------------------------------


@pytest.mark.parametrize("cls", [Declaring, Inheriting, DeclaringAgain])
@pytest.mark.parametrize("wrap", [lambda model: model, DataParallel])
def test_the_record_is_the_same_for_given_and_for_declared_components(
    cls: type[Declaring], wrap: Callable[[nn.Module], nn.Module]
) -> None:
    """The record does not say which way the components came: it holds the
    components. The calls go through the wrapper, and the model keeps
    nothing."""
    inner = _small(cls)
    model = wrap(inner)
    names = set(vars(inner)) | set(inner.state_dict())
    given = {"method": _method(), "sampler": _sampler()}
    options: dict[str, Any] = {
        "batch_size": 2,
        "keep_tokens": True,
        "weights_sha256": True,
    }
    expected = _run(evaluate, model, _uncond(), **given, **options)
    counted = Counter(model)

    assert _run(evaluate, model, _uncond(), **options) == expected
    assert counted.calls > 0
    for name in given:
        only = {name: given[name]}
        assert _run(evaluate, model, _uncond(), **only, **options) == expected
    bound = _method().bind(model)
    assert (
        _run(evaluate_bound, bound, _uncond(), sampler=_sampler(), **options)
        == expected
    )
    assert set(vars(inner)) | set(inner.state_dict()) == names


@pytest.mark.parametrize("entry", ENTRIES)
def test_every_entry_uses_the_default_method(entry: str) -> None:
    if "score_entropy" in entry:  # MDLM's method has no log-score
        with pytest.raises(IncompatibleComponentsError) as given:
            ENTRIES[entry](_small(Declaring), method=_method())
        with pytest.raises(IncompatibleComponentsError) as found:
            ENTRIES[entry](_small(Declaring))
        assert str(found.value) == str(given.value)
        return
    expected = ENTRIES[entry](_small(Declaring), method=_method())
    actual = ENTRIES[entry](_small(Declaring))
    if hasattr(expected, "to_json"):
        assert actual.to_json() == expected.to_json()
    elif hasattr(expected, "to_dict"):
        assert same_values(actual.to_dict(), expected.to_dict())
    else:
        assert type(actual) is type(expected)


def test_only_what_is_left_out_and_used_is_built() -> None:
    """The method given is used, and a task that generates nothing, a sweep and
    a likelihood function build no sampler."""
    model = _small(Declaring)
    built = Declaring.built
    options: dict[str, Any] = {"generator": _generator(), "batch_size": 2}
    built.clear()
    evaluate(model, _uncond(), method=_method(), sampler=_sampler(), **options)
    assert built == []
    evaluate(model, _uncond(), method=_method(), **options)
    assert built == ["sampler"]
    built.clear()
    evaluate(model, _uncond(), sampler=_sampler(), **options)
    assert built == ["method"]
    built.clear()
    evaluate(model, TASKS["masked"](), **options)
    sweep_samplers(model, _uncond(), {"a": _sampler()}, seed=0)
    FUNCTIONS["discrete_time_nelbo"](model)
    assert built == ["method"] * 3
    with pytest.raises(TypeError, match="sampler"):
        cast(Any, discrete_time_nelbo)(model, IDS, generator=_generator())
    with pytest.raises(TypeError, match="sampler"):
        cast(Any, check_discrete_time_bound)(model)
    with pytest.raises(TypeError, match="samplers"):
        cast(Any, sweep_samplers)(model, _uncond(), seed=0)


def test_the_held_out_loss_of_a_model_without_a_method_is_the_defaults() -> None:
    """The objective evaluated is that of the default method, whatever the
    model was trained with; another one is given by its method."""
    model, task = _small(Declaring), HeldOutBatchOneLoss(BLOCKS, num_replicates=2)
    other = _method().swap(objective=MDLMObjective(normalization="masked"))
    default = evaluate(model, task, generator=_generator())
    assert (
        default.to_json()
        == evaluate(model, task, method=_method(), generator=_generator()).to_json()
    )
    given = evaluate(model, task, method=other, generator=_generator())
    assert (
        given.to_json()
        == evaluate_bound(other.bind(model), task, generator=_generator()).to_json()
    )

    def objective(result: EvaluationResult) -> Any:
        return result.conditions["model"]["components"]["objective"]["config"]

    assert objective(default) != objective(given)


WHY = [
    (TransformerModel, "TransformerModel declares no {} on its class"),
    (Overriding, "Overriding overrides forward after Declaring declared"),
    (OptingOut, "OptingOut has no default {}"),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(("cls", "why"), WHY)
def test_a_class_without_a_default_method_is_refused_before_the_model_is_called(
    entry: str, cls: type[TransformerModel], why: str
) -> None:
    model = _small(cls)
    counted = Counter(model)
    name = _name(entry)
    with pytest.raises(TypeError, match=rf"^{name} needs method=\.\.\.: ") as raised:
        ENTRIES[entry](model)
    message = str(raised.value)
    word = "default_method" if "declares" in why else "method"
    assert why.format(word) in message
    assert "none is guessed from the configuration or the checkpoint" in message
    assert f"{name}(model" in message
    assert counted.calls == 0


@pytest.mark.parametrize(("cls", "why"), WHY)
@pytest.mark.parametrize("wrap", [lambda model: model, DataParallel])
def test_a_class_without_a_default_sampler_is_refused_before_the_model_is_called(
    cls: type[TransformerModel], why: str, wrap: Callable[[nn.Module], nn.Module]
) -> None:
    model = _small(cls)
    counted = Counter(model)
    generator = _generator()
    before = generator.get_state()
    with pytest.raises(TypeError, match=r"^evaluate needs sampler=\.\.\. ") as raised:
        evaluate(wrap(model), _uncond(), method=_method(), generator=generator)
    message = str(raised.value)
    word = "default_sampler" if "declares" in why else "sampler"
    assert why.format(word) in message
    assert "none is guessed from the configuration or the checkpoint" in message
    assert "evaluate(model, task, sampler=sampler)" in message
    assert counted.calls == 0
    assert torch.equal(generator.get_state(), before)
    # A task that generates nothing needs none.
    evaluate(model, TASKS["masked"](), method=_method(), generator=generator)
    assert counted.calls > 0


def test_a_default_sampler_on_the_instance_declares_nothing() -> None:
    model = _small()
    model.__dict__["default_sampler"] = _sampler
    counted = Counter(model)
    with pytest.raises(TypeError, match="attribute on the instance"):
        evaluate(model, _uncond(), method=_method(), generator=_generator())
    assert counted.calls == 0


@pytest.mark.parametrize(
    ("cls", "reason"),
    [
        (Misdeclaring, r"default_sampler\(\) must return a sampler .* got str"),
        (NeedingEps, r"sampler=\.\.\. .*NeedingEps\.default_sampler needs eps, which"),
        (Refusing, "^pass eps: the recipes of this model use different ones$"),
    ],
)
def test_a_default_sampler_that_gives_none_is_refused_before_the_model_is_called(
    cls: type[TransformerModel], reason: str
) -> None:
    """What it returns is no sampler; it needs a setting, which the entry does
    not take and does not guess; or it refuses itself, in its own words."""
    model = _small(cls)
    counted = Counter(model)
    with pytest.raises(TypeError, match=reason):
        evaluate(model, _uncond(), method=_method(), generator=_generator())
    assert counted.calls == 0
    evaluate(
        model, _uncond(), method=_method(), sampler=_sampler(), generator=_generator()
    )


def test_a_default_sampler_is_checked_against_the_method_given() -> None:
    """The default is the class's for any method, and the sampler's own check
    refuses a pair that does not fit, as when both are given."""
    network = FAMILIES["gaussian"].build(3)

    network.model.__class__ = type(
        "Declaring",
        (type(network.model),),
        {"default_sampler": lambda self: _sampler()},
    )
    options: dict[str, Any] = {"method": network.method, "generator": _generator()}
    counted = Counter(network.model)
    with pytest.raises(IncompatibleComponentsError) as given:
        evaluate(network.model, _uncond(), sampler=_sampler(), **options)
    with pytest.raises(IncompatibleComponentsError) as found:
        evaluate(network.model, _uncond(), **options)
    assert str(found.value) == str(given.value)
    assert counted.calls == 0


# --- what the entries refuse --------------------------------------------------------


class HandMade:
    """The four members of ``SamplingModel`` and nothing else."""

    def __init__(self, bound: BoundMethod) -> None:
        self.process = bound.process
        self.representation = bound.representation
        self.parameterization = bound.parameterization
        self.predict = bound.predict


class HandMadeModule(nn.Module):
    def __init__(self, bound: BoundMethod) -> None:
        super().__init__()
        self.process = bound.process
        self.representation = bound.representation
        self.parameterization = bound.parameterization

    def predict(self, state: Any) -> Any:
        raise AssertionError("not called")


NOT_A_MODEL: dict[str, Callable[[BoundMethod], Any]] = {
    "bound": lambda bound: bound,
    "wrapped": DataParallel,
    "compiled": lambda bound: torch.compile(bound, backend="eager"),
    "hand-made": HandMade,
    "name": lambda bound: "llada",
}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("given", [True, False], ids=["method", "no method"])
@pytest.mark.parametrize("kind", NOT_A_MODEL)
def test_what_is_not_a_model_is_sent_to_evaluate_bound(
    entry: str, given: bool, kind: str
) -> None:
    bound = _method().bind(_small(Declaring))
    counted = Counter(bound.model)
    options = {"method": _method()} if given else {}
    with pytest.raises(TypeError, match=rf"^{_name(entry)} takes the model") as raised:
        ENTRIES[entry](NOT_A_MODEL[kind](bound), **options)
    assert _instead(entry) in str(raised.value)
    assert counted.calls == 0


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_hand_made_module_without_a_method_is_sent_to_evaluate_bound(
    entry: str,
) -> None:
    made = HandMadeModule(_method().bind(_small(Declaring)))
    with pytest.raises(TypeError, match=f"needs method=.*{_instead(entry)}"):
        ENTRIES[entry](made)


@pytest.mark.parametrize(
    "task", ["unconditional", "masked", "score entropy", "discrete time"]
)
@pytest.mark.parametrize("wrap", [lambda model: model, DataParallel])
def test_evaluate_bound_sends_a_model_that_is_not_bound_to_evaluate(
    task: str, wrap: Callable[[nn.Module], nn.Module]
) -> None:
    """Also one whose class declares the defaults: it chooses none."""
    model, made = _small(Declaring), TASKS[task]()
    counted = Counter(model)
    options: dict[str, Any] = {}
    if made.kind == "generation":
        options["sampler"] = _sampler()
    with pytest.raises(
        TypeError, match=r"call evaluate\(model, task, method=method\)"
    ) as raised:
        evaluate_bound(cast(Any, wrap(model)), made, generator=_generator(), **options)
    assert "method.bind(model)" in str(raised.value)
    assert counted.calls == 0


def test_evaluate_bound_takes_no_method_and_chooses_no_sampler() -> None:
    bound = _method().bind(_small(Declaring))
    with pytest.raises(TypeError, match="method"):
        cast(Any, evaluate_bound)(
            bound, _uncond(), method=_method(), generator=_generator()
        )
    with pytest.raises(ValueError, match="needs a sampler"):
        evaluate_bound(bound, _uncond(), generator=_generator())


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_checks_of_the_method_are_those_of_bind(entry: str) -> None:
    model = _small(Declaring)
    with pytest.raises(TypeError, match="method must be a DiffusionMethod, got str"):
        ENTRIES[entry](model, method="mdlm")
    wrong = mdlm_method(mask_token_id=inputs.VOCAB + 5)
    with pytest.raises(IncompatibleComponentsError) as expected:
        wrong.bind(model)
    with pytest.raises(IncompatibleComponentsError) as found:
        ENTRIES[entry](model, method=wrong)
    assert str(found.value) == str(expected.value)


def test_the_method_and_the_sampler_are_given_by_keyword() -> None:
    model = _small(Declaring)
    with pytest.raises(TypeError, match="positional argument"):
        cast(Any, evaluate)(model, _uncond(), _method(), generator=_generator())
    with pytest.raises(TypeError, match="positional argument"):
        cast(Any, sweep_samplers)(model, _uncond(), {}, _method(), seed=0)
    with pytest.raises(TypeError, match="positional argument"):
        cast(Any, check_masked_bound)(model, _method())
    with pytest.raises(TypeError, match="positional argument"):
        cast(Any, check_discrete_time_bound)(model, inputs.bound_sampler())


# --- hand-made and compiled models --------------------------------------------------


@pytest.mark.parametrize("task", ["unconditional", "masked"])
def test_a_hand_made_model_gives_the_scores_of_the_bound_one(task: str) -> None:
    bound = _method().bind(_small())
    made = TASKS[task]()
    options: dict[str, Any] = {}
    if made.kind == "generation":
        options["sampler"] = _sampler()
    models: tuple[Any, ...] = (bound, HandMade(bound))
    results = [
        evaluate_bound(model, made, generator=_generator(), **copy.deepcopy(options))
        for model in models
    ]
    assert results[0].metrics == results[1].metrics
    assert results[0].per_example == results[1].per_example


COMPILED = """
import torch

from dlmkit.evaluation import (
    HeldOutBatchOneLoss,
    MaskedLikelihoodBound,
    UnconditionalGeneration,
    evaluate,
    evaluate_bound,
)
from dlmkit.methods import mdlm_method
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from tests.baseline import inputs, weighted

model = weighted.transformer_mdlm(seed=0).network.eval()
compiled = torch.compile(model, backend="eager")
calls = []
model.head.register_forward_hook(lambda *_: calls.append(None))
method = mdlm_method(mask_token_id=inputs.MASK)
sampler = MaskedAncestralSampler(LinearTimeGrid(4))
rows = [list(range(3, 11)), list(range(4, 12))]
tasks = {
    "generation": (UnconditionalGeneration(num_samples=2, seq_len=6), sampler),
    "bound": (MaskedLikelihoodBound(rows, num_time_samples=2), None),
    "loss": (HeldOutBatchOneLoss(rows, num_replicates=2), None),
}


def values(call, given, task, chosen, **options):
    generator = torch.Generator().manual_seed(7)
    result = call(given, task, sampler=chosen, generator=generator, **options)
    return result.metrics, result.per_example, generator.get_state().tolist()


for name, (task, chosen) in tasks.items():
    expected = values(evaluate_bound, method.bind(model), task, chosen)
    assert values(evaluate, model, task, chosen, method=method) == expected, name
    calls.clear()
    assert values(evaluate, compiled, task, chosen, method=method) == expected, name
    assert calls, name

result = evaluate(
    compiled, tasks["loss"][0], method=method, generator=torch.Generator()
)
recorded = result.conditions["model"]["components"]
assert recorded["parameterization"]["config"] == {"type": "subs"}, recorded
assert all("unavailable" not in each for each in recorded.values()), recorded
"""


def test_a_compiled_model_is_evaluated_with_a_method() -> None:
    """The scores are those of the model inside, and the record holds the
    configurations of the method's components. In a process of its own: the
    first call of a compiled module replaces ``nn.Module.__init__`` for the
    rest of the process."""
    root = Path(__file__).parents[2]
    path = os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])
    run = subprocess.run(
        [sys.executable, "-c", COMPILED],
        env={**os.environ, "PYTHONPATH": path.rstrip(os.pathsep)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr


def test_a_compiled_wrapper_has_no_defaults() -> None:
    """The wrapper is not removed."""
    model = _small(Declaring)
    counted = Counter(model)
    compiled = cast(nn.Module, torch.compile(model, backend="eager"))
    with pytest.raises(TypeError, match=r"needs method=.*OptimizedModule"):
        evaluate(compiled, _uncond(), generator=_generator())
    with pytest.raises(TypeError, match=r"needs sampler=.*OptimizedModule"):
        evaluate(compiled, _uncond(), method=_method(), generator=_generator())
    assert counted.calls == 0
