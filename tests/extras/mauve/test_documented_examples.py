"""The examples of the documentation that need the extra ``mauve``."""

from tests.test_docs import run_extra_examples


def test_documented_examples_run() -> None:
    assert run_extra_examples("mauve") > 0
