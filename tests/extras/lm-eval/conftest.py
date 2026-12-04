"""The tests of the extra ``lm-eval`` (lm-evaluation-harness), skipped when
the harness is missing (the root conftest fails such a skip where the extra
is meant to be installed)."""

import pytest

pytest.importorskip("lm_eval")
