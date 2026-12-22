"""A check of the rule that a network declaring ``"target_time"`` promises.

The state's ``target_time`` has a meaning only at a position whose time is
positive. A network that declares the capability promises that nothing it
computes depends on ``target_time`` at a position whose time is 0: neither
the output at any position nor the keys and values it writes to a cache
depends on the value there (NaN and infinities included), and, for a state
without a position of positive time, neither depends on whether the field is
``None`` or a tensor. A single target time, or one per row, stands at every
position of the state, or of its row, and is the value at each of them: it
may change the results only through the positions of positive time where it
stands, and a row (or a state) without a position of positive time does not
depend on it at all. ``predict`` cannot check this
declaration; the tests of each declaring network call
:func:`check_target_time_rule` on it. The checks themselves are shared with
the other fields of this kind (``tests/support/state_fields.py``).
"""

from collections.abc import Collection

from dlmkit.models import DiffusionLanguageModel
from dlmkit.types import DiffusionState
from tests.support.state_fields import (
    FORMS,
    POSITIVE,
    check_field_rule,
    time_replacements,
)

TARGET_FORMS = FORMS


def check_target_time_rule(
    model: DiffusionLanguageModel,
    state: DiffusionState,
    *,
    prefix: int,
    seed: int = 0,
    target_forms: Collection[str] = TARGET_FORMS,
) -> None:
    """Assert that the network of ``model`` follows the rule of
    ``"target_time"`` on ``state``, bit for bit: checks 1 to 5 of
    :func:`tests.support.state_fields.check_field_rule`, with the field
    meaningful at the positions of positive time and replaced at the
    positions of time 0 by random values, NaN, ``+inf`` and ``-inf``.

    ``state`` holds a time per position (``[B, L]``) that is 0 at the
    positions before ``prefix`` and positive at some later position, and a
    ``target_time`` (a tensor). For a network that also declares
    ``"prefix_cache"``, the state has ``position_ids`` and a structure under
    which the positions before ``prefix`` do not see later ones.

    ``target_forms`` names the forms of ``target_time`` the network takes
    with a time per position when some time is positive (``"per position"``,
    ``"per row"``, ``"single"``; all by default). A network that refuses the
    others (as one that takes the two times only in the same form) leaves
    them out, and checks 4 and 5 then skip them. Check 1 needs ``"per
    position"``. Check 2, where no time is positive, always takes every
    form: there the field is not read, so no form may be refused.

    The draws come from a generator seeded with ``seed``.
    """
    unknown = set(target_forms) - set(TARGET_FORMS)
    if unknown or "per position" not in target_forms:
        raise ValueError(
            f"target_forms must include 'per position' and name only {TARGET_FORMS}"
        )
    check_field_rule(
        model,
        state,
        "target_time",
        prefix=prefix,
        meaningful=POSITIVE,
        replacements=time_replacements,
        taken_forms=target_forms,
        seed=seed,
    )
