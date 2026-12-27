"""The examples of the pages on models and methods that need the extra
``accelerate``, run on their own so that a run that selects the tests of the models
and methods (the check at the lowest declared dependencies) runs them too.
Each block of the extra, counted in the page's source, must have run."""

import pytest

from tests.test_docs import EXTRA_BLOCK, ROOT, run_extra_document

PAGES = ["docs/concepts/methods.md", "docs/guides/train-and-sample.md"]


def expected_blocks(name: str) -> int:
    text = (ROOT / name).read_text(encoding="utf-8")
    return sum(extra == "accelerate" for extra, _ in EXTRA_BLOCK.findall(text))


def test_the_pages_have_blocks_of_the_extra() -> None:
    assert sum(expected_blocks(name) for name in PAGES) > 0


@pytest.mark.parametrize("name", PAGES)
def test_the_blocks_of_the_extra_run(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    assert run_extra_document(name, text, "accelerate") == expected_blocks(name)
