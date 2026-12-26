"""Fixtures shared by the tests: the golden outputs of the earlier
implementation (``tests/golden/README.md``), and ``randomize_parameters``.

``golden_case(name)`` reads a tiny case, which is always present.
``published_golden(name)`` reads the outputs of a published model; an unknown
name fails in both. The published files are not in the repository, so a test
that uses ``published_golden`` must carry the marker ``golden_published``.
Such a test is skipped, with the reason in the summary, unless
``DLMKIT_GOLDEN_PUBLISHED`` names the directory that holds the files.
Both fixtures set one intra-op thread for the test (the condition of the
bitwise comparison) and restore the earlier count.

Tests marked ``scorer_weights`` compare the pinned GPT-2 Large scorer with
the earlier implementation's scores; they are skipped unless
``DLMKIT_SCORER_WEIGHTS`` names the directory that holds its files.

Tests marked ``published_files`` check the published UDLM and Duo files
(sizes, hashes, conversion, a forward call) and compare the plain models read
from them with the composed ones, not with recorded outputs; they are
skipped unless ``DLMKIT_PUBLISHED_FILES`` names the directory that holds the
files, so that a directory set for the published-weight goldens does not
select them.

Tests marked ``experiment_records`` read the detailed records of the
registered comparisons and the agreement checks, which are kept outside the
repository; they are skipped unless ``DLMKIT_EXPERIMENT_RECORDS`` names the
directory that holds them (``tests/experiment_records.py``).

Tests marked ``published_ports`` compare the ports of published networks
with the publishers' logits on the published weights; they are skipped unless
``DLMKIT_PORT_WEIGHTS`` names the directory that holds the weights.

``plain_auto`` gives a test a function that calls a registration function
(one that registers classes with transformers' ``AutoConfig`` and
``AutoModel``) for this test only: the registrations are undone after the
test (``tests/support/auto_registry.py``), since they are process-wide.

A test that leaves a torch function mode active (for instance a default
device set with ``torch.set_default_device``) errors at its teardown. Such a
mode changes how torch functions dispatch for every later test of the same
process: a test that replaces ``torch.nn.functional.cross_entropy`` to record
its calls sees each call twice while one is active.
"""

import os
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager

import pytest
import torch
from torch import nn
from torch.overrides import _get_current_function_mode_stack

from tests.experiment_records import MARKER as RECORDS_MARKER
from tests.experiment_records import VARIABLE as RECORDS_VARIABLE
from tests.golden.golden import (
    FILES_ENVIRONMENT_VARIABLE,
    FILES_MARKER,
    PUBLISHED_ENVIRONMENT_VARIABLE,
    PUBLISHED_MARKER,
    SCORER_WEIGHTS_MARKER,
    SCORER_WEIGHTS_VARIABLE,
    GoldenCase,
    PublishedGolden,
    load_tiny_case,
    published_directory,
    published_or_skip,
    scorer_weights_directory,
)
from tests.support.auto_registry import call_registration, restored_auto_registry

PORTS_MARKER = "published_ports"
PORTS_ENVIRONMENT_VARIABLE = "DLMKIT_PORT_WEIGHTS"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    skips = {}
    if published_directory() is None:
        skips[PUBLISHED_MARKER] = pytest.mark.skip(
            reason=f"published-weight goldens: set {PUBLISHED_ENVIRONMENT_VARIABLE} "
            "to the directory that holds them (tests/golden/README.md)"
        )
    if not os.environ.get(FILES_ENVIRONMENT_VARIABLE, ""):
        skips[FILES_MARKER] = pytest.mark.skip(
            reason=f"published UDLM and Duo files: set {FILES_ENVIRONMENT_VARIABLE} "
            "to the directory that holds them (tests/models/test_udlm_duo.py)"
        )
    if not os.environ.get(RECORDS_VARIABLE, ""):
        skips[RECORDS_MARKER] = pytest.mark.skip(
            reason=f"experiment records: set {RECORDS_VARIABLE} to the directory "
            "that holds them (tests/experiment_records.py)"
        )
    if not os.environ.get(PORTS_ENVIRONMENT_VARIABLE, ""):
        skips[PORTS_MARKER] = pytest.mark.skip(
            reason=f"published weights of the ports: set {PORTS_ENVIRONMENT_VARIABLE} "
            "to the directory that holds them (tests/models/ports/"
            "test_published_ports.py)"
        )
    if scorer_weights_directory() is None:
        skips[SCORER_WEIGHTS_MARKER] = pytest.mark.skip(
            reason=f"the pinned GPT-2 Large scorer: set {SCORER_WEIGHTS_VARIABLE} "
            "to the directory that holds its three files (tests/golden/README.md)"
        )
    for item in items:
        for marker, skip in skips.items():
            if item.get_closest_marker(marker) is not None:
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def _no_leaked_torch_function_mode() -> Iterator[None]:
    """Fail a test that leaves a torch function mode active for the next
    tests of its process."""
    before = _get_current_function_mode_stack()
    yield
    after = _get_current_function_mode_stack()
    if after != before:
        pytest.fail(
            f"the test left a torch function mode active (before: {before}, "
            f"after: {after}); set a default device with the torch.device "
            "context manager, or reset it with torch.set_default_device(None)",
            pytrace=False,
        )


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


@pytest.fixture
def randomize_parameters() -> Callable[[nn.Module], nn.Module]:
    """Return a function that overwrites every parameter with seeded noise.

    The stand-in networks start with a zero output layer, so a fresh one
    predicts uniformly. Tests that need an informative prediction randomize
    the parameters, so that they check how inputs are wired, independent of
    initialization.
    """

    def randomize(module: nn.Module) -> nn.Module:
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for param in module.parameters():
                param.copy_(0.2 * torch.randn(param.shape, generator=generator))
        return module

    return randomize


@pytest.fixture
def plain_auto() -> Iterator[Callable[[Callable[[], object]], None]]:
    """Return a function that calls a registration function; whatever it
    registers with ``AutoConfig`` and ``AutoModel`` is undone after the
    test, also when the test fails."""
    with restored_auto_registry():
        yield call_registration
