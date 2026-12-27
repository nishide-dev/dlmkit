"""The published weights read into the classes with the publishers' names and
bound to their methods (``golden_methods.published_method``) reproduce the
recorded predictions (tests/golden/published).

Marked ``golden_published``, with the two variables of
``tests/models/test_golden_published.py``: skipped without them; with both set,
a missing file fails.
"""

import pytest
import torch

from dlmkit.objectives import ELFState
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.support.golden_methods import WEIGHTS, published_method

pytestmark = pytest.mark.golden_published


@pytest.mark.parametrize("name", list(WEIGHTS))
def test_the_published_methods_give_the_recorded_values(
    published_golden, name: str
) -> None:
    tensors = published_golden(name).tensors
    bound = published_method(name)
    assert not bound.training
    for key in ("t0", "t1"):
        prefix = f"predict/{key}"
        fields = {
            field.removeprefix(f"{prefix}/state/"): value
            for field, value in tensors.items()
            if field.startswith(f"{prefix}/state/")
        }
        state = (ELFState if name == "elf-b" else DiffusionState)(**fields)
        with torch.no_grad():
            prediction = bound.predict(state)
        compared = 0
        for field in ("log_probs", "x0", "log_score"):
            expected = tensors.get(f"{prefix}/prediction/{field}")
            value = getattr(prediction, field)
            assert (value is None) == (expected is None), field
            if expected is not None:
                golden.assert_matches(value, expected, what=f"{key} {field}")
                compared += 1
        assert compared
