"""Restoring transformers' Auto registrations after a test.

``AutoConfig.register`` and ``AutoModel.register`` write into process-wide
tables: the extra entries of ``CONFIG_MAPPING`` and of ``AutoModel``'s model
mapping. A test that registers classes would leave them to every later test
of its process (a pytest-xdist worker runs many). Tests register inside
:func:`restored_auto_registry` (or through the fixture ``plain_auto`` of
``tests/conftest.py``), which puts both tables back as they were.

Its scope is exactly these two tables, the ones that
``AutoConfig.register`` and ``AutoModel.register`` write. Registrations with
other Auto classes (``AutoModelForCausalLM`` and the other ``AutoModelFor*``,
``AutoTokenizer``, processors) write into their own tables, which it does
not restore; the registration of the publisher-named models registers only
with ``AutoConfig`` and ``AutoModel``. It restores per process, the unit
that pytest-xdist isolates; it does not isolate threads of one process.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager

from transformers import AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING


@contextmanager
def restored_auto_registry() -> Generator[None]:
    """Copy the extra entries of ``CONFIG_MAPPING`` and of ``AutoModel``'s
    model mapping on entry, and put them back on exit, also when the body
    raises. The tables are restored in place (the same dictionaries), so
    that a reference to them stays valid; entries added inside are removed,
    and entries removed or replaced inside come back."""
    tables = [CONFIG_MAPPING._extra_content, AutoModel._model_mapping._extra_content]
    copies = [dict(table) for table in tables]
    try:
        yield
    finally:
        for table, copy in zip(tables, copies, strict=True):
            table.clear()
            table.update(copy)


def call_registration(register: Callable[[], object]) -> None:
    """Call a function that registers classes with the Auto classes (what
    the fixture ``plain_auto`` gives a test, inside the restored tables)."""
    register()
