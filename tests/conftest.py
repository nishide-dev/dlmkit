"""Fixtures shared by the tests: the golden outputs of the earlier
implementation (``tests/golden/README.md``).

``golden_case(name)`` reads a tiny case, which is always present.
``published_golden(name)`` reads the outputs of a published model; those files
are not in the repository, so a test that uses it must carry the marker
``golden_published``. Such a test is skipped, with the reason in the summary,
unless ``DLMKIT_GOLDEN_PUBLISHED`` names the directory that holds the files.
"""

from collections.abc import Callable

import pytest

from tests.golden.golden import (
    PUBLISHED_ENVIRONMENT_VARIABLE,
    PUBLISHED_MARKER,
    GoldenCase,
    PublishedGolden,
    load_published,
    load_tiny_case,
    published_directory,
    published_unavailable,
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


@pytest.fixture
def golden_case() -> Callable[[str], GoldenCase]:
    """Return a function that reads a tiny golden case by name."""
    return load_tiny_case


@pytest.fixture
def published_golden(
    request: pytest.FixtureRequest,
) -> Callable[[str], PublishedGolden]:
    """Return a function that reads a published golden by name, skipping the
    test when its file is not available. Only for tests marked
    ``golden_published``."""
    if request.node.get_closest_marker(PUBLISHED_MARKER) is None:
        raise pytest.UsageError(
            f"a test that uses published_golden must be marked {PUBLISHED_MARKER}"
        )

    def load(name: str) -> PublishedGolden:
        reason = published_unavailable(name)
        if reason is not None:
            pytest.skip(reason)
        return load_published(name)

    return load
