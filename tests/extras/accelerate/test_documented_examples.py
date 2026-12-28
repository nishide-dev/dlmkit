"""The examples of the documentation that need the extra ``accelerate``: all of
them, and those of the pages on models and methods on their own, so that a run
that selects the tests of the models and methods (the check at the lowest
declared dependencies) runs them too. Of these pages, each block of the extra,
counted in the page's source, must have run."""

import pytest

from tests.test_docs import (
    EXTRA_BLOCK,
    ROOT,
    run_extra_document,
    run_extra_examples,
)

PAGES = ["docs/concepts/methods.md", "docs/guides/train-and-sample.md"]


def test_documented_examples_run() -> None:
    assert run_extra_examples("accelerate") > 0


def expected_blocks(name: str) -> int:
    text = (ROOT / name).read_text(encoding="utf-8")
    return sum(extra == "accelerate" for extra, _ in EXTRA_BLOCK.findall(text))


def test_the_pages_have_blocks_of_the_extra() -> None:
    assert sum(expected_blocks(name) for name in PAGES) > 0


@pytest.mark.parametrize("name", PAGES)
def test_the_blocks_of_the_extra_run(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    assert run_extra_document(name, text, "accelerate") == expected_blocks(name)
