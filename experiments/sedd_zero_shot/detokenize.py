"""The WikiText detokenization of SEDD's zero-shot evaluation."""

import re

# Third-party material: the rules of _RULES and their order are adapted from
# wt_detokenizer in the Score Entropy Discrete Diffusion repository
# (https://github.com/louaaron/Score-Entropy-Discrete-Diffusion, commit
# 0605786da5ccb5747545e26d66fdf477187598b6; data.py), written here as data:
# the pinned publisher preprocessing applies these rules, and the paper does
# not state any; that they were used for the reported zero-shot evaluation is
# not verified. The repository is licensed
# under the MIT License, Copyright (c) 2024 Aaron Lou; the licence text is in
# THIRD_PARTY_NOTICES.md, which lists this material.
_RULES: tuple[tuple[str, str, str], ...] = (
    # contractions
    ("literal", "s '", "s'"),
    ("regex", r"/' [0-9]/", r"/'[0-9]/"),
    # number separators
    ("literal", " @-@ ", "-"),
    ("literal", " @,@ ", ","),
    ("literal", " @.@ ", "."),
    # punctuation
    ("literal", " : ", ": "),
    ("literal", " ; ", "; "),
    ("literal", " . ", ". "),
    ("literal", " ! ", "! "),
    ("literal", " ? ", "? "),
    ("literal", " , ", ", "),
    # brackets and quotes
    ("regex", r"\(\s*([^\)]*?)\s*\)", r"(\1)"),
    ("regex", r"\[\s*([^\]]*?)\s*\]", r"[\1]"),
    ("regex", r"{\s*([^}]*?)\s*}", r"{\1}"),
    ("regex", r"\"\s*([^\"]*?)\s*\"", r'"\1"'),
    ("regex", r"'\s*([^']*?)\s*'", r"'\1'"),
    # miscellaneous
    ("literal", "= = = =", "===="),
    ("literal", "= = =", "==="),
    ("literal", "= =", "=="),
    ("literal", " " + chr(176) + " ", chr(176)),
    ("literal", " \n", "\n"),
    ("literal", "\n ", "\n"),
    ("literal", " N ", " 1 "),
    ("literal", " 's", "'s"),
)


def wikitext_detokenize(text: str) -> str:
    """One WikiText line with the rules applied in order."""
    for kind, pattern, replacement in _RULES:
        if kind == "literal":
            text = text.replace(pattern, replacement)
        else:
            text = re.sub(pattern, replacement, text)
    return text
