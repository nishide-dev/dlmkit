"""The tests of quantized loading with torchao (dependency group ``torchao``),
skipped when torchao is missing (the root conftest fails such a skip where
the group is meant to be installed)."""

import pytest

pytest.importorskip("torchao")
