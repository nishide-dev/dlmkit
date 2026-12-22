"""The bridge to Diffusers: a step form as a Diffusers scheduler inside an
unmodified ``LLaDA2Pipeline``, a DLMKit model in the pipeline's network call,
and Diffusers' built-in text schedulers driven by a DLMKit sampler.

Tiny random models on the CPU, nothing downloaded. Randomness: every run is
checked to draw only from the generator it is given (the global generator's
state is unchanged, and perturbing it changes nothing).
"""

from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from diffusers import (
    BlockRefinementScheduler,
    DiscreteDDIMScheduler,
    EntropyBoundScheduler,
)
from diffusers.pipelines.llada2.pipeline_llada2 import LLaDA2Pipeline
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.integrations.diffusers import (
    DiffusersSchedulerSampler,
    DLMKitScheduler,
    PipelineModel,
)
from dlmkit.models import (
    DDiTConfig,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    bd3lm_config,
    llada_config,
    mdlm_config,
)
from dlmkit.objectives import ELFState, ScoreEntropyObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.samplers import (
    BlockDiffusionSampler,
    Canvas,
    ConfidenceUnmaskingSampler,
    ConfidenceUnmaskingScheduler,
    LLaDASampler,
    MaskedAncestralSampler,
    ReMDMSampler,
    Sampler,
    SamplerOutput,
    SamplingModel,
    StepOutput,
    StepSampler,
)
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState

VOCAB = 24
MASK = VOCAB - 1


def _randomize(model: DiffusionLanguageModel, seed: int = 7) -> DiffusionLanguageModel:
    """Random values for every parameter: the DDiT's output layer starts at
    zero, and a model with one output for every input would not tell a wrong
    state or step from a right one."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    model.eval()
    return model


def _mdlm(time_conditioning: bool = False) -> DiffusionLanguageModel:
    config = mdlm_config(
        vocab_size=VOCAB,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
        time_conditioning=time_conditioning,
    )
    return _randomize(DiffusionLanguageModel(config))


def _llada() -> DiffusionLanguageModel:
    config = llada_config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_position_embeddings=64,
        mask_token_id=MASK,
        pad_token_id=0,
        eos_token_id=1,
    )
    return _randomize(DiffusionLanguageModel(config))


def _uniform() -> DiffusionLanguageModel:
    config = DiffusionLanguageModelConfig(
        network=DDiTConfig(
            vocab_size=VOCAB,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            dropout=0.0,
            time_conditioning=True,
        ),
        process=UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), VOCAB),
        parameterization=SoftmaxParameterization(),
        objective=ScoreEntropyObjective(),
    )
    return _randomize(DiffusionLanguageModel(config))


def _same_global_generator(run: Callable[[], Tensor]) -> Tensor:
    """Run twice, perturbing torch's global generator in between; check that
    the run neither reads nor advances it, and return the tokens."""
    before = torch.random.get_rng_state()
    first = run()
    assert torch.equal(torch.random.get_rng_state(), before)
    torch.manual_seed(12345)
    torch.rand(1000)
    second = run()
    assert torch.equal(first, second)
    return first


# --- A researcher's scheduler, and the loop-owning sampler it corresponds to ---


class TopKAncestralScheduler:
    """A researcher's step, written with the one-step protocol only: masked
    ancestral sampling of a log-linear schedule, each revealed token drawn
    from the ``top_k`` most likely ones."""

    prediction = "log_probs"
    supports_prompt = True

    def __init__(self, mask_token_id: int, num_steps: int, top_k: int) -> None:
        self.mask_token_id = mask_token_id
        self.num_steps = num_steps
        self.top_k = top_k
        self.timesteps = torch.empty(0)

    def set_timesteps(
        self, num_inference_steps: int | None = None, device: Any = None
    ) -> None:
        steps = num_inference_steps or self.num_steps
        grid = torch.linspace(1.0, 0.0, steps + 1, device=device)
        self._alpha = 1 - grid
        self.timesteps = grid[:-1]
        self._index = 0

    def step(
        self,
        model_output: Tensor,
        timestep: Tensor,
        sample: Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> StepOutput | tuple[Tensor]:
        i = self._index
        self._index += 1
        kth = model_output.topk(self.top_k, dim=-1).values[..., -1:]
        probs = model_output.masked_fill(model_output < kth, -torch.inf).softmax(-1)
        drawn = torch.multinomial(probs.flatten(0, 1), 1, generator=generator)
        tokens = drawn.view(sample.shape)
        a = self._alpha
        reveal = 1.0 if i == len(self.timesteps) - 1 else (a[i + 1] - a[i]) / (1 - a[i])
        u = torch.rand(sample.shape, generator=generator, device=sample.device)
        x = torch.where((sample == self.mask_token_id) & (u < reveal), tokens, sample)
        return StepOutput(prev_sample=x) if return_dict else (x,)


class TopKAncestralSampler(Sampler):
    """The same method as a sampler that owns its loop."""

    requires_prediction = ("log_probs",)
    supports_prompt = True

    def __init__(self, num_steps: int, top_k: int) -> None:
        self.num_steps = num_steps
        self.top_k = top_k

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        mask = cast(HasMaskingSchedule, model.process).mask_token_id
        grid = torch.linspace(1.0, 0.0, self.num_steps + 1, device=canvas.device)
        alpha = 1 - grid
        shape = (canvas.batch_size, canvas.seq_len)
        x = canvas.place(
            model.process.sample_prior(shape, device=canvas.device, generator=generator)
        )
        for i in range(self.num_steps):
            state = DiffusionState(x=x, t=grid[i].expand(canvas.batch_size))
            log_probs = model.predict(state).log_probs
            assert log_probs is not None
            kth = log_probs.topk(self.top_k, dim=-1).values[..., -1:]
            probs = log_probs.masked_fill(log_probs < kth, -torch.inf).softmax(-1)
            drawn = torch.multinomial(probs.flatten(0, 1), 1, generator=generator)
            last = i == self.num_steps - 1
            reveal = 1.0 if last else (alpha[i + 1] - alpha[i]) / (1 - alpha[i])
            u = torch.rand(x.shape, generator=generator, device=x.device)
            x = torch.where((x == mask) & (u < reveal), drawn.view(x.shape), x)
            x = canvas.place(x)
        return SamplerOutput(tokens=x, nfe=self.num_steps)


def _pipeline(
    model: DiffusionLanguageModel, scheduler: Any, prediction: str = "log_probs"
):
    pipe = LLaDA2Pipeline(model=PipelineModel(model, prediction), scheduler=scheduler)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _run_pipeline(
    pipe: Any,
    prompt: Tensor,
    gen_length: int,
    block_length: int,
    steps: int,
    seed: int,
    **options: Any,
) -> Tensor:
    return pipe(
        input_ids=prompt,
        gen_length=gen_length,
        block_length=block_length,
        num_inference_steps=steps,
        mask_token_id=MASK,
        output_type="seq",
        generator=torch.Generator().manual_seed(seed),
        **options,
    ).sequences


PROMPT = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_one_researcher_scheduler_runs_in_both_loops(seed: int) -> None:
    model = _mdlm()
    generator = torch.Generator().manual_seed(seed)
    own = TopKAncestralSampler(num_steps=6, top_k=4).sample(
        model, prompt_ids=PROMPT, seq_len=16, generator=generator
    )
    scheduler = TopKAncestralScheduler(MASK, num_steps=6, top_k=4)
    loop = StepSampler(scheduler).sample(
        model,
        prompt_ids=PROMPT,
        seq_len=16,
        generator=torch.Generator().manual_seed(seed),
    )
    # In DLMKit's generic loop: bit for bit the loop-owning sampler.
    assert torch.equal(loop.tokens, own.tokens)
    assert loop.nfe == own.nfe == 6

    # The same object, wrapped, in an unmodified LLaDA2Pipeline: one block
    # over prompt and generation calls the network on the whole canvas.
    pipe = _pipeline(model, DLMKitScheduler(scheduler))
    sequences = _run_pipeline(pipe, PROMPT, 12, 16, 6, seed)
    assert torch.equal(sequences, loop.tokens[:, 4:])


def test_the_researcher_scheduler_fills_several_blocks_after_a_prompt() -> None:
    model = _mdlm()
    calls: list[int] = []
    model.network.register_forward_hook(lambda *args: calls.append(1))
    scheduler = DLMKitScheduler(TopKAncestralScheduler(MASK, 4, 4), block_length=8)
    pipe = _pipeline(model, scheduler)

    def run() -> Tensor:
        return pipe(
            input_ids=PROMPT,
            gen_length=20,
            num_inference_steps=4,
            mask_token_id=MASK,
            output_type="seq",
            generator=torch.Generator().manual_seed(0),
        ).sequences

    sequences = _same_global_generator(run)
    assert sequences.shape == (2, 20)
    assert not bool((sequences == MASK).any())
    # The prompt fills half of the first block; three blocks of four steps
    # (block_length from the scheduler's configuration), per run.
    assert len(calls) == 2 * 3 * 4


STEP_FORMS: dict[
    str, tuple[Callable[[], DiffusionLanguageModel], Callable[[], Any], str]
] = {
    "masked_ancestral_mdlm": (
        _mdlm,
        lambda: MaskedAncestralSampler(LinearTimeGrid(5)),
        "log_probs",
    ),
    "masked_ancestral_llada": (
        _llada,
        lambda: MaskedAncestralSampler(LinearTimeGrid(5)),
        "log_probs",
    ),
    "confidence_mdlm": (_mdlm, lambda: ConfidenceUnmaskingSampler(5), "log_probs"),
    "llada_sampler": (
        _llada,
        lambda: LLaDASampler(num_steps=5, temperature=0.5),
        "logits",
    ),
}


@pytest.mark.parametrize("name", sorted(STEP_FORMS))
def test_a_built_in_step_form_in_the_pipeline_gives_its_samplers_tokens(
    name: str,
) -> None:
    build_model, build_sampler, prediction = STEP_FORMS[name]
    model = build_model()
    sampler = build_sampler()
    expected = sampler.sample(
        model, prompt_ids=PROMPT, seq_len=14, generator=torch.Generator().manual_seed(3)
    )
    pipe = _pipeline(model, DLMKitScheduler(sampler.scheduler(model)), prediction)

    def run() -> Tensor:
        return _run_pipeline(pipe, PROMPT, 10, 14, 5, seed=3)

    assert torch.equal(_same_global_generator(run), expected.tokens[:, 4:])


def test_a_mask_token_other_than_the_step_forms_is_refused() -> None:
    model = _mdlm()
    scheduler = DLMKitScheduler(
        MaskedAncestralSampler(LinearTimeGrid(3)).scheduler(model)
    )
    pipe = _pipeline(model, scheduler)
    with pytest.raises(ValueError, match="mask token"):
        pipe(
            input_ids=PROMPT,
            gen_length=4,
            block_length=8,
            num_inference_steps=3,
            mask_token_id=MASK - 1,
            output_type="seq",
        )


def test_the_scheduler_configuration_holds_its_settings_only() -> None:
    scheduler = DLMKitScheduler(TopKAncestralScheduler(MASK, 4, 2), block_length=8)
    assert scheduler.config.block_length == 8
    assert scheduler.config.num_inference_steps == 32
    assert "scheduler" not in scheduler.config


def test_the_pipeline_model_refuses_a_time_conditioned_network() -> None:
    with pytest.raises(IncompatibleComponentsError, match="reads the time"):
        PipelineModel(_mdlm(time_conditioning=True))


def test_the_pipeline_model_refuses_uniform_diffusion() -> None:
    with pytest.raises(IncompatibleComponentsError, match="absorbing diffusion"):
        PipelineModel(_uniform())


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
    # Neither the pipeline nor the scheduler sampler builds the structure
    # under which the block objective trained the network.
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        PipelineModel(_block_model())
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        DiffusersSchedulerSampler(BlockRefinementScheduler(), 4).check(_block_model())


def test_a_step_form_that_builds_structured_states_is_refused() -> None:
    # The pipeline calls its network on the block alone, without a structure
    # or positions; the block-diffusion step form declares that its states
    # carry both (model_state_fields), so it is refused when built.
    config = bd3lm_config(
        block_size=4, vocab_size=VOCAB, mask_token_id=MASK, hidden_size=16,
        num_layers=1, num_heads=2, cond_dim=8, dropout=0.0,
    )  # fmt: skip
    model = DiffusionLanguageModel(config).eval()
    with pytest.raises(ValueError, match="attention structure"):
        DLMKitScheduler(BlockDiffusionSampler(4).scheduler(model))


class _DeclaringScheduler(ConfidenceUnmaskingScheduler):
    """A researcher's scheduler that declares a network capability (the
    network takes position ids) but returns plain states."""

    requires_network = ("position_ids",)


def test_a_step_form_declaring_a_capability_with_plain_states_is_accepted() -> None:
    model = _mdlm()
    sampler = ConfidenceUnmaskingSampler(4)
    bridge = DLMKitScheduler(_DeclaringScheduler(sampler, model), 4, 4)
    sample = torch.full((1, 4), MASK)
    output = torch.randn(1, 4, VOCAB, generator=torch.Generator().manual_seed(0))
    result = bridge.step(
        output.log_softmax(-1),
        0,
        sample,
        mask_token_id=MASK,
        generator=torch.Generator().manual_seed(1),
    )
    assert not isinstance(result, tuple)
    assert int(result.transfer_index.sum()) == 1


def test_the_pipeline_model_refuses_a_missing_prediction_field() -> None:
    with pytest.raises(IncompatibleComponentsError, match="not logits"):
        PipelineModel(_mdlm(), prediction="logits")


def test_the_pipeline_model_returns_the_prediction() -> None:
    model = _llada()
    wrapped = PipelineModel(model, "logits")
    tokens = torch.tensor([[1, 2, MASK, MASK, 5, MASK]])
    valid = torch.tensor([[0, 1, 1, 1, 1, 1]])
    out = wrapped(tokens, attention_mask=valid, position_ids=torch.arange(6)[None])
    state = DiffusionState(
        x=tokens, t=torch.tensor([0.6]), attention_mask=valid.to(torch.bool)
    )
    with torch.no_grad():
        expected = model.predict(state).logits
    assert expected is not None and out.logits is not None
    assert torch.equal(out.logits, expected)
    assert wrapped.device == torch.device("cpu")
    with pytest.raises(ValueError, match="position_ids"):
        wrapped(tokens, position_ids=torch.arange(1, 7)[None])


# --- Diffusers' built-in schedulers driven by a DLMKit sampler ---


def test_block_refinement_unmasks_a_masked_diffusion_model() -> None:
    model = _mdlm()
    sampler = DiffusersSchedulerSampler(
        BlockRefinementScheduler(), 6, step_options={"temperature": 1.0}
    )

    def run() -> Tensor:
        out = sampler.sample(
            model, batch_size=2, seq_len=12, generator=torch.Generator().manual_seed(0)
        )
        assert out.nfe is not None and 1 <= out.nfe <= 6
        return out.tokens

    tokens = _same_global_generator(run)
    assert not bool((tokens == MASK).any())
    other = sampler.sample(
        model, batch_size=2, seq_len=12, generator=torch.Generator().manual_seed(1)
    )
    assert not torch.equal(other.tokens, tokens)


@pytest.mark.parametrize(
    "scheduler",
    [DiscreteDDIMScheduler, EntropyBoundScheduler],
    ids=lambda c: c.__name__,
)
def test_uniform_schedulers_run_on_a_uniform_diffusion_model(scheduler: type) -> None:
    model = _uniform()
    options = {"temperature": 1.0} if scheduler is DiscreteDDIMScheduler else {}
    sampler = DiffusersSchedulerSampler(scheduler(), 4, step_options=options)
    times: list[Tensor] = []
    model.network.register_forward_hook(
        lambda module, args, kwargs, output: times.append(kwargs["timestep"]),
        with_kwargs=True,
    )

    def run() -> Tensor:
        out = sampler.sample(
            model, batch_size=2, seq_len=10, generator=torch.Generator().manual_seed(0)
        )
        assert out.nfe == 4
        return out.tokens

    tokens = _same_global_generator(run)
    assert tokens.shape == (2, 10)
    # The model is called where its own schedule has the scheduler's alpha.
    process = model.process
    assert isinstance(process, UniformDiffusion)
    schedule = process.schedule
    for i, time in enumerate(times[:4]):
        fraction = torch.full((2,), 1.0 - i / 4)
        assert torch.equal(time, schedule.time_at_masked_fraction(fraction))


def test_the_sampler_refuses_a_scheduler_on_another_process() -> None:
    with pytest.raises(IncompatibleComponentsError, match="uniform diffusion"):
        DiffusersSchedulerSampler(DiscreteDDIMScheduler(), 4).sample(
            _mdlm(), batch_size=1, seq_len=4
        )
    with pytest.raises(IncompatibleComponentsError, match="masked diffusion"):
        DiffusersSchedulerSampler(BlockRefinementScheduler(), 4).sample(
            _uniform(), batch_size=1, seq_len=4
        )


def test_the_sampler_refuses_other_schedulers_and_unknown_options() -> None:
    with pytest.raises(TypeError, match="BlockRefinementScheduler"):
        DiffusersSchedulerSampler(object(), 4)
    with pytest.raises(TypeError, match="mask_token_id"):
        DiffusersSchedulerSampler(
            BlockRefinementScheduler(), 4, step_options={"mask_token_id": 3}
        )
    with pytest.raises(TypeError, match="top_k"):
        DiffusersSchedulerSampler(DiscreteDDIMScheduler(), 4, step_options={"top_k": 3})


def test_a_step_form_that_doubles_the_batch_is_refused() -> None:
    model = _llada()
    sampler = LLaDASampler(num_steps=3, cfg_scale=1.0)
    pipe = _pipeline(model, DLMKitScheduler(sampler.scheduler(model)), "logits")
    with pytest.raises(ValueError, match="guidance"):
        _run_pipeline(pipe, PROMPT, 6, 10, 3, seed=0)


# --- What the pipeline cannot reproduce is refused ---


class _Altered(TopKAncestralScheduler):
    """The researcher's scheduler with one change the pipeline cannot follow."""

    def __init__(self, change: str) -> None:
        super().__init__(MASK, num_steps=4, top_k=4)
        self.change = change

    def model_state(
        self, sample: Tensor, timestep: Tensor, *, generator: Any = None
    ) -> DiffusionState:
        t = timestep.expand(sample.shape[0])
        if self.change == "tokens":
            return DiffusionState(x=sample.roll(1, dims=-1), t=t)
        if self.change == "self_condition":
            return DiffusionState(
                x=sample, t=t, self_condition=torch.zeros(*sample.shape, 4)
            )
        if self.change == "target_time":
            return DiffusionState(x=sample, t=t, target_time=torch.zeros_like(t))
        if self.change == "clean_tokens":
            return DiffusionState(x=sample, t=t, clean_tokens=sample.clone())
        if self.change == "log_snr":
            return DiffusionState(x=sample, t=t, log_snr=torch.zeros_like(t))
        if self.change == "inputs":
            return ELFState(
                x=sample,
                t=t,
                decode=torch.zeros(sample.shape[0], dtype=torch.bool),
                self_condition=torch.zeros(*sample.shape, 4),
                guidance_scale=torch.ones(sample.shape[0]),
            )
        return DiffusionState(x=sample, t=t)

    def step(self, model_output, timestep, sample, *, generator=None, return_dict=True):
        (x,) = super().step(
            model_output, timestep, sample, generator=generator, return_dict=False
        )
        if self.change == "prompt":
            x = x.clone()
            x[:, 0] = 1
        if self.change == "committed" and self._index > 1:
            committed = sample != MASK
            committed[:, :4] = False  # the prompt
            x = torch.where(committed, (sample + 1) % MASK, x)
        return StepOutput(prev_sample=x)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("tokens", "token values"),
        ("inputs", "inputs"),
        ("self_condition", "inputs"),
        ("target_time", "target time"),
        ("clean_tokens", "clean tokens"),
        ("log_snr", "log-SNR"),
        ("prompt", "not a mask"),
        ("committed", "not a mask"),
    ],
)
def test_what_the_pipeline_cannot_reproduce_is_refused(
    change: str, message: str
) -> None:
    pipe = _pipeline(_mdlm(), DLMKitScheduler(_Altered(change)))
    with pytest.raises(ValueError, match=message):
        _run_pipeline(pipe, PROMPT, 12, 16, 4, seed=0)


@pytest.mark.parametrize(
    "option",
    [
        {"temperature": 0.5},
        {"top_k": 3},
        {"top_p": 0.9},
        {"sampling_method": "greedy"},
        {"threshold": 0.9},
        {"editing_threshold": 0.1},
        {"minimal_topk": 2},
        {"max_post_steps": 4},
    ],
    ids=lambda option: next(iter(option)),
)
def test_a_pipeline_option_the_step_form_cannot_honour_is_refused(
    option: dict[str, Any],
) -> None:
    pipe = _pipeline(_mdlm(), DLMKitScheduler(TopKAncestralScheduler(MASK, 4, 4)))
    with pytest.raises(ValueError, match=next(iter(option))):
        _run_pipeline(pipe, PROMPT, 12, 16, 4, seed=0, **option)


def test_the_pipelines_defaults_pass_and_eos_stopping_is_refused() -> None:
    pipe = _pipeline(_mdlm(), DLMKitScheduler(TopKAncestralScheduler(MASK, 4, 4)))
    defaults = {
        "temperature": 0.0,
        "threshold": 0.7,
        "editing_threshold": 0.5,
        "minimal_topk": 1,
        "max_post_steps": 16,
        "sampling_method": "multinomial",
    }
    _run_pipeline(pipe, PROMPT, 12, 16, 4, seed=0, **defaults)
    with pytest.raises(ValueError, match="eos_early_stop"):
        _run_pipeline(pipe, PROMPT, 12, 16, 4, seed=0, eos_token_id=1)
    _run_pipeline(pipe, PROMPT, 12, 16, 4, seed=0, eos_token_id=1, eos_early_stop=False)


class _FixedCount(TopKAncestralScheduler):
    """A step form that keeps its own number of steps."""

    def set_timesteps(self, num_inference_steps=None, device=None):
        super().set_timesteps(None, device)


def test_a_step_count_the_step_form_does_not_take_is_refused() -> None:
    scheduler = DLMKitScheduler(_FixedCount(MASK, num_steps=6, top_k=4))
    pipe = _pipeline(_mdlm(), scheduler)
    # LLaDA2Pipeline runs min(num_inference_steps, gen_length // minimal_topk)
    # steps: 4 here, where the step form keeps 6.
    with pytest.raises(ValueError, match="gen_length // minimal_topk"):
        _run_pipeline(pipe, PROMPT, 4, 8, 6, seed=0)


def test_a_configured_ddim_corrector_is_refused() -> None:
    with pytest.raises(ValueError, match="corrector_steps"):
        DiffusersSchedulerSampler(DiscreteDDIMScheduler(corrector_steps=2), 4)


def test_a_step_form_with_the_end_of_sequence_rule_is_refused() -> None:
    # The pipeline owns the loop and does not read the step form's row ends.
    class Ending(TopKAncestralScheduler):
        eos_token_id: int | None = 1
        pad_token_id = 0

        def row_ends(self, sample: Tensor) -> tuple[Tensor, Tensor]:
            raise AssertionError("not called")

    with pytest.raises(ValueError, match="eos_token_id"):
        DLMKitScheduler(Ending(MASK, 4, 4))
    # Without the rule (eos_token_id None) it is taken.
    unset = Ending(MASK, 4, 4)
    unset.eos_token_id = None
    DLMKitScheduler(unset)


def test_a_step_form_that_remasks_is_refused_and_one_that_does_not_runs() -> None:
    # The pipeline cannot tell an edit of a decoded token from a reveal, so a
    # step form that declares edits_decoded_positions is refused when built.
    model = _mdlm()
    with pytest.raises(ValueError, match="remask"):
        DLMKitScheduler(ReMDMSampler(LinearTimeGrid(4), eta=0.5).scheduler(model))
    DLMKitScheduler(ReMDMSampler(LinearTimeGrid(4), eta=0.0).scheduler(model))
