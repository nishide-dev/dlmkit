"""The examples of the documentation that need the extra ``lightning``."""

from tests.test_docs import run_extra_examples


def test_documented_examples_run() -> None:
    assert run_extra_examples("lightning") > 0
