"""The tests of the extra ``accelerate`` (transformers' ``Trainer`` and
loading with ``device_map``), skipped when accelerate is missing (the root
conftest fails such a skip where the extra is meant to be installed)."""

import pytest

pytest.importorskip("accelerate")
