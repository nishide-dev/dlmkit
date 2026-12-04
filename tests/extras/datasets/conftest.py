"""The tests of the extra ``datasets``, skipped when ``datasets`` is missing
(the root conftest fails such a skip where the extra is meant to be
installed)."""

import pytest

pytest.importorskip("datasets")
