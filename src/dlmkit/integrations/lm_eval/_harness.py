"""A DLMKit model as a model of lm-evaluation-harness.

This module imports the harness when it is imported; its package imports it
only when one of its names is first used.
"""

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any

from dlmkit._optional import import_optional

# Imported through import_optional first, so that a missing harness names the
# extra to install.
import_optional("lm_eval")

import torch  # noqa: E402
from lm_eval.api.model import LM  # noqa: E402

from dlmkit._validation import positive_int  # noqa: E402
from dlmkit.evaluation._records import to_json_value  # noqa: E402
from dlmkit.evaluation._runner import (  # noqa: E402
    _sampler_config,
    environment,
    model_identity,
)
from dlmkit.evaluation.metrics.likelihood import (  # noqa: E402
    _check_masked_bound,
    _masked_diffusion_nelbo,
)
from dlmkit.samplers.base import sampling_device  # noqa: E402

if TYPE_CHECKING:
    from dlmkit.methods.method import DiffusionMethod


class HarnessLM(LM):
    """A DLMKit model for lm-evaluation-harness (extra ``lm-eval``).

    Pass it to ``lm_eval.simple_evaluate(model=HarnessLM(...), tasks=...)``.
    ``model`` is bound to ``method`` once, when the adapter is built.
    It answers the harness's three request types:

    - ``generate_until``: the context, encoded, is a prefix prompt; the
      sampler fills ``max_gen_toks`` positions after it (the request's value,
      or the adapter's default) with the adapter's generator, and the
      generated positions are decoded (``skip_special_tokens=True``) and cut
      at the first of the request's ``until`` strings. With a sampler whose
      rows end at different lengths (``SamplerOutput.lengths``), only the
      generated positions before each row's end are decoded. The whole canvas is
      generated before the cut: unlike an autoregressive model, the tokens
      before a stop string can depend on the length of the canvas. The
      sampler's own settings decide everything else: a request's other
      generation arguments (``do_sample``, ``temperature``, ...) are refused
      unless their names are in ``ignored_generation_kwargs``.
    - ``loglikelihood``: the pair is encoded as the harness encodes it for
      its own models: trailing whitespace of the context moves to the
      continuation, the joined text is encoded, and the continuation's tokens
      are those after as many tokens as the context alone encodes to; the
      model sees the context's own tokens followed by them. Where a
      tokenizer merges across the boundary, these are not exactly the tokens
      of the joined text (the harness does the same), and a continuation
      left with no token is refused (``ValueError``). With an empty context,
      the continuation alone is scored, with no prefix token.
      With ``likelihood_time_samples`` set, the log-likelihood
      of the continuation given the context is estimated by the negative of
      the masked-diffusion bound (:func:`~dlmkit.evaluation.masked_diffusion_nelbo`,
      context positions kept clean): a Monte Carlo estimate of a lower bound
      on the log-likelihood, not the log-likelihood. Multiple-choice tasks
      then compare bounds. The greedy flag is not computed and is always
      False, so a metric built on it (the ``acc`` of ``loglikelihood`` tasks
      such as LAMBADA) is not meaningful. Without ``likelihood_time_samples`` such
      requests are refused (``ValueError``).
    - ``loglikelihood_rolling``: the same bound for the whole text, with no
      context and no prefix token; a text longer than the model's length
      limit is refused (no rolling windows).

    Randomness: every call of a request method draws from a new generator on
    the sampling device seeded with ``seed``; the requests are taken in the
    order the harness gives, ``batch_size`` at a time (generation requests
    with the same ``max_gen_toks`` together), so the results depend on the
    seed, the batch size and that order. Contexts are left-padded in a
    generation batch (the sampler must take a prompt and padding) and the
    texts right-padded in a likelihood batch. A context that does not fit
    the model's length limit (``max_position_embeddings`` of its network)
    with the positions to generate or score is cut from the left, and the
    cuts are counted.

    The harness's response cache (``simple_evaluate(use_cache=...)``) is
    refused (``ValueError``): the responses depend on the seed, the order and
    batching of the requests and the sampler's settings, none of which is in
    the cache's key, so a cached response could come from other conditions.

    :meth:`get_model_info` puts the settings in the harness results
    (``results["config"]["dlmkit"]``): the model's identity, the sampler's
    configuration, the seed, the batch size, the length default, the
    likelihood settings, the request and NFE counts, the cuts, the ignored
    generation arguments and the versions.

    Args:
        model: The model, as ``method.bind`` takes it (a training wrapper
            included). A model already bound to a method is refused, and so is
            an object made by hand, for which there is no form of the adapter.
        tokenizer: A transformers tokenizer of the model's vocabulary.
        method: The method to run the model with, used as given. When it is
            left out, the one that the model's class declares
            (``default_method()``); a class that declares none is refused.
        sampler: The sampler of ``generate_until`` requests (it must take a
            prompt). When it is left out, the one that the model's class
            declares (``default_sampler()``), built and checked at the first
            such request: the adapter answers likelihood requests without a
            sampler, and a class that declares none is refused only when a
            ``generate_until`` request comes, before the model is called for
            it. In a run that mixes both kinds of request, that can be after
            the likelihood requests have been computed: pass ``sampler`` here,
            where it is checked at once, for a run with generation tasks.
        seed: The seed of each call's generator.
        max_gen_toks: The positions to generate when a request does not say.
        batch_size: Requests per sampler call or bound estimate.
        device: The device; by default the model's.
        add_special_tokens: Passed to the tokenizer for contexts and whole
            texts (a continuation never gets them).
        likelihood_time_samples: ``K``, the time strata of the bound estimate
            (the estimator's ``num_time_samples``); ``None`` refuses likelihood
            requests.
        likelihood_replicates: ``R``, the replicates of the bound estimate
            (the estimator's ``num_replicates``).
        ignored_generation_kwargs: Generation arguments of a request that are
            ignored rather than refused.

    Raises:
        TypeError: If the model is already bound to a method or is not an
            ``nn.Module``, or ``method`` is left out and the model's class
            declares no default.
        ValueError: If the tokenizer has neither a padding nor an end token.
        IncompatibleComponentsError: If the model and the method do not fit,
            the sampler given cannot sample the model, or (with
            ``likelihood_time_samples``) the bound does not apply to it.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        method: "DiffusionMethod | None" = None,
        sampler: Any = None,
        seed: int = 0,
        max_gen_toks: int = 256,
        batch_size: int = 1,
        device: torch.device | str | None = None,
        add_special_tokens: bool = False,
        likelihood_time_samples: int | None = None,
        likelihood_replicates: int = 1,
        ignored_generation_kwargs: Collection[str] = (),
    ) -> None:
        from dlmkit.methods._entry import bind_for

        super().__init__()
        bound = bind_for(model, method, entry="HarnessLM")
        self.model = model
        self.method = bound.method
        self._bound = bound
        self.tokenizer = tokenizer
        self.sampler = sampler
        self.seed = int(seed)
        self.max_gen_toks = positive_int("max_gen_toks", max_gen_toks)
        self.batch_size = positive_int("batch_size", batch_size)
        self._device = sampling_device(bound, device)
        self.add_special_tokens = bool(add_special_tokens)
        self.likelihood_time_samples = (
            None
            if likelihood_time_samples is None
            else positive_int("likelihood_time_samples", likelihood_time_samples)
        )
        self.likelihood_replicates = positive_int(
            "likelihood_replicates", likelihood_replicates
        )
        self.ignored_generation_kwargs = frozenset(ignored_generation_kwargs)
        pad = getattr(tokenizer, "pad_token_id", None)
        if pad is None:
            pad = getattr(tokenizer, "eos_token_id", None)
        if pad is None:
            raise ValueError(
                "the tokenizer has neither pad_token_id nor eos_token_id; set one "
                "for the padding of batches"
            )
        self.pad_token_id = int(pad)
        config = getattr(bound.network, "config", None)
        limit = getattr(config, "max_position_embeddings", None)
        self.max_length: int | None = None if limit is None else int(limit)
        if sampler is not None:
            sampler.check(bound)
        if self.likelihood_time_samples is not None:
            _check_masked_bound(bound)
        self._counts = {
            "generate_until": 0,
            "loglikelihood": 0,
            "loglikelihood_rolling": 0,
            "generation_nfe": 0,
            "likelihood_nfe": 0,
            "cut_contexts": 0,
        }
        self._ignored_seen: set[str] = set()

    def _generator(self) -> torch.Generator:
        return torch.Generator(self._device).manual_seed(self.seed)

    def _encode(self, text: str, special: bool) -> list[int]:
        if not text:
            return []
        encoded = self.tokenizer(text, add_special_tokens=special)["input_ids"]
        return [int(token) for token in encoded]

    def _fit(self, context: list[int], room: int, what: str) -> list[int]:
        """``context`` cut from the left so that ``room`` positions follow it
        within the length limit."""
        if self.max_length is None:
            return context
        if room > self.max_length:
            raise ValueError(
                f"the {what} needs {room} positions, more than the model's limit "
                f"of {self.max_length}"
            )
        keep = self.max_length - room
        if len(context) > keep:
            self._counts["cut_contexts"] += 1
            return context[len(context) - keep :]
        return context

    # --- generation ---

    def _generation_settings(self, gen_kwargs: dict[str, Any]) -> tuple[list[str], int]:
        options = dict(gen_kwargs)
        until = options.pop("until", None)
        length = options.pop("max_gen_toks", None)
        unknown = sorted(set(options) - self.ignored_generation_kwargs)
        if unknown:
            raise ValueError(
                f"the request's generation arguments {unknown} are not read: the "
                "sampler's own settings decide how DLMKit generates; name them in "
                "ignored_generation_kwargs to ignore them"
            )
        self._ignored_seen.update(options)
        stops = [until] if isinstance(until, str) else list(until or [])
        gen = (
            self.max_gen_toks
            if length is None
            else positive_int("max_gen_toks", length)
        )
        return [stop for stop in stops if stop], gen

    def _use_default_sampler(self) -> None:
        """Keep the default sampler of the model's class as the adapter's,
        once it is checked against the bound model."""
        from dlmkit.methods._entry import default_sampler_of

        sampler = default_sampler_of(self.model, entry="HarnessLM")
        sampler.check(self._bound)
        self.sampler = sampler

    def generate_until(self, requests: Sequence[Any]) -> list[str]:
        """The generated text of each request (see the class)."""
        if self.sampler is None:
            self._use_default_sampler()
        parsed = []
        for request in requests:
            context, gen_kwargs = request.args
            stops, gen = self._generation_settings(gen_kwargs)
            prompt = self._fit(
                self._encode(context, self.add_special_tokens), gen, "generation"
            )
            parsed.append((prompt, stops, gen))
        results: list[str] = [""] * len(parsed)
        generator = self._generator()
        lengths = list(dict.fromkeys(gen for _, _, gen in parsed))
        for length in lengths:
            indices = [i for i, item in enumerate(parsed) if item[2] == length]
            for start in range(0, len(indices), self.batch_size):
                chunk = indices[start : start + self.batch_size]
                texts = self._generate([parsed[i][0] for i in chunk], length, generator)
                for i, text in zip(chunk, texts, strict=True):
                    results[i] = _cut(text, parsed[i][1])
                    self.cache_hook.add_partial(
                        "generate_until", requests[i].args, results[i]
                    )
        self._counts["generate_until"] += len(parsed)
        return results

    def _generate(
        self, prompts: list[list[int]], length: int, generator: torch.Generator
    ) -> list[str]:
        width = max(len(prompt) for prompt in prompts)
        if width == 0:
            output = self.sampler.sample_bound(
                self._bound,
                batch_size=len(prompts),
                seq_len=length,
                generator=generator,
                device=self._device,
            )
        else:
            ids = torch.full((len(prompts), width), self.pad_token_id, dtype=torch.long)
            valid = torch.zeros(len(prompts), width, dtype=torch.bool)
            for row, prompt in enumerate(prompts):
                if prompt:
                    ids[row, width - len(prompt) :] = torch.tensor(prompt)
                    valid[row, width - len(prompt) :] = True
            output = self.sampler.sample_bound(
                self._bound,
                prompt_ids=ids.to(self._device),
                attention_mask=None if bool(valid.all()) else valid.to(self._device),
                seq_len=width + length,
                generator=generator,
                device=self._device,
            )
        self._counts["generation_nfe"] += int(output.nfe or 0)
        # A sampler with an end-of-sequence rule says where each row ends;
        # the positions after it are not part of the output.
        ends = getattr(output, "lengths", None)
        rows = output.tokens.tolist()
        stops = [len(row) for row in rows] if ends is None else ends.tolist()
        generated = [row[width:end] for row, end in zip(rows, stops, strict=True)]
        return [
            self.tokenizer.decode(tokens, skip_special_tokens=True)
            for tokens in generated
        ]

    # --- likelihood ---

    def _check_likelihood(self, kind: str) -> int:
        if self.likelihood_time_samples is None:
            raise ValueError(
                f"{kind} requests need an estimate of the masked-diffusion bound: "
                "pass likelihood_time_samples (and likelihood_replicates) to "
                "HarnessLM. A diffusion LM has no exact log-likelihood; the "
                "estimate is of a lower bound and is random"
            )
        return self.likelihood_time_samples

    def _bounds(
        self, pairs: list[tuple[list[int], list[int]]], generator: torch.Generator
    ) -> list[float]:
        """The estimated lower bound on ``log p(continuation | context)`` of
        each pair, in nats."""
        samples = self._check_likelihood("likelihood")
        values: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            chunk = pairs[start : start + self.batch_size]
            width = max(len(context) + len(target) for context, target in chunk)
            ids = torch.full((len(chunk), width), self.pad_token_id, dtype=torch.long)
            valid = torch.zeros(len(chunk), width, dtype=torch.bool)
            target_mask = torch.zeros(len(chunk), width, dtype=torch.bool)
            for row, (context, target) in enumerate(chunk):
                tokens = context + target
                ids[row, : len(tokens)] = torch.tensor(tokens)
                valid[row, : len(tokens)] = True
                target_mask[row, len(context) : len(tokens)] = True
            bound = _masked_diffusion_nelbo(
                self._bound,
                ids.to(self._device),
                valid.to(self._device),
                target_mask=target_mask.to(self._device),
                num_time_samples=samples,
                num_replicates=self.likelihood_replicates,
                generator=generator,
            )
            self._counts["likelihood_nfe"] += samples * self.likelihood_replicates
            values.extend(-float(v) for v in bound.sequence_nll.mean(dim=0))
        return values

    def _encode_pair(
        self, context: str, continuation: str
    ) -> tuple[list[int], list[int]]:
        """The context's tokens and the continuation's, the harness's way:
        the continuation's tokens are those of the joined text after as many
        tokens as the context alone has (with no context, the continuation
        alone, without special tokens)."""
        if not context:
            return [], self._encode(continuation, False)
        own = self._encode(context, self.add_special_tokens)
        whole = self._encode(context + continuation, self.add_special_tokens)
        return own, whole[len(own) :]

    def loglikelihood(self, requests: Sequence[Any]) -> list[tuple[float, bool]]:
        """The estimated lower bound on the continuation's log-likelihood
        given the context, and False (see the class)."""
        self._check_likelihood("loglikelihood")
        pairs = []
        for request in requests:
            context, continuation = request.args
            # Trailing spaces of the context belong to the continuation, so
            # that the continuation's first word is encoded with its space.
            spaces = len(context) - len(context.rstrip())
            if spaces:
                context, continuation = (
                    context[:-spaces],
                    context[-spaces:] + continuation,
                )
            prefix, target = self._encode_pair(context, continuation)
            if not target:
                raise ValueError(
                    f"the continuation {continuation!r} has no token of its own after "
                    f"{context!r}: the joined text encodes to no more tokens than "
                    "the context alone"
                )
            pairs.append((self._fit(prefix, len(target), "continuation"), target))
        values = self._bounds(pairs, self._generator())
        self._counts["loglikelihood"] += len(pairs)
        results = [(value, False) for value in values]
        for request, result in zip(requests, results, strict=True):
            self.cache_hook.add_partial("loglikelihood", request.args, result)
        return results

    def loglikelihood_rolling(self, requests: Sequence[Any]) -> list[float]:
        """The estimated lower bound on each text's log-likelihood, with no
        context (see the class)."""
        self._check_likelihood("loglikelihood_rolling")
        pairs = []
        for request in requests:
            (text,) = request.args
            tokens = self._encode(text, self.add_special_tokens)
            if not tokens:
                raise ValueError("a loglikelihood_rolling request has an empty text")
            if self.max_length is not None and len(tokens) > self.max_length:
                raise ValueError(
                    f"a text of {len(tokens)} tokens is longer than the model's limit "
                    f"of {self.max_length}; rolling windows are not supported"
                )
            pairs.append(([], tokens))
        values = self._bounds(pairs, self._generator())
        self._counts["loglikelihood_rolling"] += len(pairs)
        for request, value in zip(requests, values, strict=True):
            self.cache_hook.add_partial("loglikelihood_rolling", request.args, value)
        return values

    def set_cache_hook(self, cache_hook: Any) -> None:
        """Refuse the harness's response cache (``use_cache``): the responses
        depend on the seed, the order and batching of the requests and the
        sampler's settings, none of which is in the cache's key.

        Raises:
            ValueError: If the hook writes to a cache.
        """
        if getattr(cache_hook, "dbdict", None) is not None:
            raise ValueError(
                "HarnessLM cannot be used with the harness's response cache "
                "(use_cache): its responses depend on the seed, the order and "
                "batching of the requests and the sampler's settings, which the "
                "cache's key does not hold"
            )
        super().set_cache_hook(cache_hook)

    # --- record ---

    def get_model_info(self) -> dict[str, Any]:
        """The settings for the harness results (``results["config"]``)."""
        likelihood = None
        if self.likelihood_time_samples is not None:
            likelihood = {
                "estimate": "negative masked-diffusion NELBO (a lower bound on the "
                "log-likelihood, Monte Carlo)",
                "num_time_samples": self.likelihood_time_samples,
                "num_replicates": self.likelihood_replicates,
                "greedy_flag": "not computed; always False",
            }
        info = {
            "model": model_identity(self._bound),
            "sampler": None if self.sampler is None else _sampler_config(self.sampler),
            "seed": self.seed,
            "generator": "a new generator per request method call, seeded with seed",
            "device": str(self._device),
            "batch_size": self.batch_size,
            "max_gen_toks": self.max_gen_toks,
            "max_length": self.max_length,
            "add_special_tokens": self.add_special_tokens,
            "decoding": "tokenizer.decode(skip_special_tokens=True), cut at the "
            "first stop string",
            "likelihood": likelihood,
            "ignored_generation_kwargs": sorted(self._ignored_seen),
            "counts": dict(self._counts),
            "environment": {**environment(), "lm_eval": _version("lm_eval")},
        }
        return {"dlmkit": to_json_value(info)}


def _version(distribution: str) -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cut(text: str, stops: list[str]) -> str:
    """``text`` up to the first occurrence of any stop string."""
    end = len(text)
    for stop in stops:
        found = text.find(stop)
        if found != -1:
            end = min(end, found)
    return text[:end]
