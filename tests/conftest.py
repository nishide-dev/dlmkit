"""Fixtures shared by the tests: the golden outputs of the earlier
implementation (``tests/golden/README.md``).

``golden_case(name)`` reads a tiny case, which is always present.
``published_golden(name)`` reads the outputs of a published model; an unknown
name fails in both. The published files are not in the repository, so a test
that uses ``published_golden`` must carry the marker ``golden_published``.
Such a test is skipped, with the reason in the summary, unless
``DLMKIT_GOLDEN_PUBLISHED`` names the directory that holds the files.
Both fixtures set one intra-op thread for the test (the condition of the
bitwise comparison) and restore the earlier count.
"""

from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager

import pytest
import torch

from tests.golden.golden import (
    PUBLISHED_ENVIRONMENT_VARIABLE,
    PUBLISHED_MARKER,
    GoldenCase,
    PublishedGolden,
    load_tiny_case,
    published_directory,
    published_or_skip,
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if published_directory() is not None:
        return
    skip = pytest.mark.skip(
        reason=f"published-weight goldens: set {PUBLISHED_ENVIRONMENT_VARIABLE} "
        "to the directory that holds them (tests/golden/README.md)"
    )
    for item in items:
        if item.get_closest_marker(PUBLISHED_MARKER) is not None:
            item.add_marker(skip)


@contextmanager
def _one_thread() -> Generator[None]:
    """One intra-op thread, the condition of the bitwise comparison; the
    earlier count is restored afterwards."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def golden_case() -> Iterator[Callable[[str], GoldenCase]]:
    """Return a function that reads a tiny golden case by name (an unknown
    name raises ``KeyError``). The test runs with one intra-op thread."""
    with _one_thread():
        yield load_tiny_case


@pytest.fixture
def published_golden(
    request: pytest.FixtureRequest,
) -> Iterator[Callable[[str], PublishedGolden]]:
    """Return a function that reads a published golden by name. An unknown name
    raises ``KeyError``; a known model whose file is not available skips the
    test. Only for tests marked ``golden_published``. The test runs with one
    intra-op thread."""
    if request.node.get_closest_marker(PUBLISHED_MARKER) is None:
        raise pytest.UsageError(
            f"a test that uses published_golden must be marked {PUBLISHED_MARKER}"
        )
    with _one_thread():
        yield published_or_skip
