"""The tests of the extra ``mauve``, skipped when mauve-text is missing (the
root conftest fails such a skip where the extra is meant to be installed)."""

import pytest

pytest.importorskip("mauve")
