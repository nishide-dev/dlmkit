"""The tests of the extra ``peft``, skipped when PEFT is missing (the root
conftest fails such a skip where the extra is meant to be installed)."""

import pytest

pytest.importorskip("peft")
