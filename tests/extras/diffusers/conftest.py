"""The tests of the extra ``diffusers``, skipped when Diffusers is missing
(the root conftest fails such a skip where the extra is meant to be
installed)."""

import pytest

pytest.importorskip("diffusers")
