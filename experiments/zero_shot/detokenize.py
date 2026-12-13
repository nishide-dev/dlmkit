"""The detokenizers of the zero-shot suite, by the name each dataset gives in
config.json.

The registered rows follow the loader of the BD3-LMs zero-shot script
(``kuleshov-group/bd3lms``, commit 1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7,
``dataloader.py``), whose rules for PTB, WikiText, LM1B and LAMBADA are those
of SEDD's ``data.py`` (below) and which applies the WikiText rules and then
the LM1B rules to the scientific papers, and no rule to AG News. The WikiText
rules are those of ``experiments/sedd_zero_shot/detokenize.py``, loaded from
that file so that one copy exists.
"""

import importlib.util
import re
from collections.abc import Callable
from pathlib import Path

# Third-party material: the rules of _PTB_RULES, _LM1B_RULES and
# _LAMBADA_QUOTES, their order and the LAMBADA framing of lambada_detokenize
# are adapted from ptb_detokenizer, lm1b_detokenizer and lambada_detokenizer
# in the Score Entropy Discrete Diffusion repository
# (https://github.com/louaaron/Score-Entropy-Discrete-Diffusion, commit
# 0605786da5ccb5747545e26d66fdf477187598b6; data.py), written here as data.
# The repository is licensed under the MIT License, Copyright (c) 2024 Aaron
# Lou; the licence text is in THIRD_PARTY_NOTICES.md, which lists this
# material.
_PTB_RULES: tuple[tuple[str, str, str], ...] = (
    ("literal", " 's", "'s"),
    ("literal", "s ' ", "s' "),
    ("literal", " n't", "n't"),
    ("literal", " \n ", "\n"),
    ("literal", "\\/", "/"),
    # Applied ten times, so that runs of "N" separated by single spaces
    # are all replaced.
    *(("literal", " N ", " 1 "),) * 10,
    ("literal", "$ 1", "$1"),
    ("literal", "# 1", "#1"),
    ("literal", "<unk>", "?"),
)
_LM1B_RULES: tuple[tuple[str, str, str], ...] = (
    ("literal", "http : / / ", "http://"),
    ("literal", "https : / / ", "https://"),
    ("regex", r" \'(\w+)", r"'\1"),
    ("regex", r" (\w+) \. ", r" \1. "),
    ("regex", r" (\w+) \.$", r" \1."),
    ("literal", " ? ", "? "),
    ("regex", r" \?$", "?"),
    ("literal", " ! ", "! "),
    ("regex", r" \!$", "!"),
    ("literal", " , ", ", "),
    ("literal", " : ", ": "),
    ("literal", " ; ", "; "),
    ("literal", " / ", "/"),
    ("regex", r"\" ([^\"]+) \"", r'"\1"'),
    ("regex", r"\' ([^\']+) \'", r"'\1'"),
    ("regex", r"\( ([^\(\)]+) \)", r"(\1)"),
    ("regex", r"\[ ([^\[\]]+) \]", r"[\1]"),
    ("literal", "$ ", "$"),
    ("literal", "£ ", "£"),
)
_LAMBADA_QUOTES: tuple[tuple[str, str, str], ...] = (
    ("literal", "“", '"'),
    ("literal", "”", '"'),
)


def _apply(rules: tuple[tuple[str, str, str], ...], text: str) -> str:
    for kind, pattern, replacement in rules:
        if kind == "literal":
            text = text.replace(pattern, replacement)
        else:
            text = re.sub(pattern, replacement, text)
    return text


def _load_wikitext() -> Callable[[str], str]:
    path = Path(__file__).parents[1] / "sedd_zero_shot" / "detokenize.py"
    spec = importlib.util.spec_from_file_location("sedd_zero_shot_detokenize", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.wikitext_detokenize


wikitext_detokenize = _load_wikitext()


def ptb_detokenize(text: str) -> str:
    """One PTB sentence with the PTB rules applied in order."""
    return _apply(_PTB_RULES, text)


def lm1b_detokenize(text: str) -> str:
    """One LM1B sentence with the LM1B rules applied in order."""
    return _apply(_LM1B_RULES, text)


def lambada_detokenize(text: str) -> str:
    """One LAMBADA passage: curly double quotes made straight, then the text
    stripped and preceded by a newline."""
    return "\n" + _apply(_LAMBADA_QUOTES, text).strip()


def scientific_papers_detokenize(text: str) -> str:
    """One article: the WikiText rules, then the LM1B rules."""
    return lm1b_detokenize(wikitext_detokenize(text))


DETOKENIZERS: dict[str, Callable[[str], str]] = {
    "ptb": ptb_detokenize,
    "wikitext": wikitext_detokenize,
    "lm1b": lm1b_detokenize,
    "lambada": lambada_detokenize,
    "scientific_papers": scientific_papers_detokenize,
}


def _unchanged(text: str) -> str:
    return text


def detokenizer_for(name: str | None) -> Callable[[str], str]:
    """The detokenizer named in config.json; ``None`` leaves the text as it
    is (AG News in the registered rows).

    Raises:
        ValueError: If the name is not one of ``DETOKENIZERS``.
    """
    if name is None:
        return _unchanged
    if name not in DETOKENIZERS:
        raise ValueError(f"unknown detokenizer {name!r}")
    return DETOKENIZERS[name]
