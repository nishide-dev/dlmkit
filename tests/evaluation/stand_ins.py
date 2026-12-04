"""Stand-ins for the prompted tasks' tests: a character tokenizer with a chat
template, and a model that writes a fixed answer after each prompt."""

from collections.abc import Sequence

import torch

from dlmkit.parameterizations import SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction


class CharTokenizer:
    """A tokenizer whose ids are the characters' code points (below 128) and
    whose chat template wraps the user's message in two markers, enough to
    check what the task builds without a real tokenizer."""

    name_or_path = "char"
    chat_template = "<u>{content}</u><a>"

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, str]],
        *,
        add_generation_prompt: bool,
        tokenize: bool,
    ) -> str:
        assert add_generation_prompt and not tokenize
        (message,) = messages
        assert message["role"] == "user"
        return f"<u>{message['content']}</u><a>"

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool) -> str:
        assert not skip_special_tokens
        return "".join(chr(i) for i in ids)


class Answerer:
    """A stand-in model that predicts, at every masked position, the
    character of a fixed answer text at that position of the free span (the
    last ``gen_length`` positions), choosing the answer by the question the
    visible prompt holds, and the visible tokens elsewhere."""

    def __init__(self, answers: dict[str, str], gen_length: int) -> None:
        self.answers = answers
        self.gen_length = gen_length
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(), 0)
        self.parameterization = SUBSParameterization()
        self.representation = None

    def predict(self, state: DiffusionState) -> Prediction:
        rows = []
        for x in state.x:
            visible = "".join(chr(int(i)) for i in x[: -self.gen_length])
            (text,) = [a for q, a in self.answers.items() if q in visible]
            target = x.clone()
            target[-self.gen_length :] = torch.tensor(
                [ord(c) for c in text.ljust(self.gen_length)]
            )
            rows.append(torch.nn.functional.one_hot(target, 128).float())
        return Prediction(log_probs=torch.log_softmax(torch.stack(rows).log(), dim=-1))


class Oracle:
    """A stand-in model that knows a list of complete sequences and predicts,
    for each row, the one of the same length that agrees with the row's
    visible (unmasked) positions; token 0 is the mask, ids are below 128."""

    def __init__(self, sequences: Sequence[Sequence[int]]) -> None:
        self.sequences = [torch.tensor(list(s)) for s in sequences]
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(), 0)
        self.parameterization = SUBSParameterization()
        self.representation = None

    def predict(self, state: DiffusionState) -> Prediction:
        rows = []
        for x in state.x:
            visible = x != 0
            (match,) = [
                s
                for s in self.sequences
                if s.shape == x.shape and torch.equal(s[visible], x[visible])
            ]
            rows.append(torch.nn.functional.one_hot(match, 128).float())
        return Prediction(log_probs=torch.log_softmax(torch.stack(rows).log(), dim=-1))
