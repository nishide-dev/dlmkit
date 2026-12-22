"""Restoring DLMKit's task registry after a test or a baseline case.

``register_task`` writes into a process-wide registry (the private tables of
``dlmkit.evaluation._tasks``: the class of each name and the name of each
class). A test or baseline case that registers a user task would leave it to
every later test of its process. :func:`restored_task_registry` puts the
tables back as they were.

The built-in tasks register when their module is first imported, which may
happen inside the block; a built-in entry added there is kept (removing it
would leave its imported module unregistered for the rest of the process).

Only the two tables are restored. ``register_task`` also sets the ``name``
attribute of the class it registers; that attribute keeps the registered
name after the block (the class's earlier value is not known on entry, as
the class need not exist yet). A test that reuses such a class outside the
block must not rely on its ``name``. The tables are process-wide: the block
does not isolate threads that register at the same time.
"""

from collections.abc import Generator
from contextlib import contextmanager

from dlmkit.evaluation import _tasks


@contextmanager
def restored_task_registry() -> Generator[None]:
    """Copy the task registry's tables on entry and put them back on exit,
    also when the body raises, in place; built-in entries added inside are
    kept."""
    with _tasks._LOCK:
        tasks = dict(_tasks._TASKS)
        names = dict(_tasks._NAMES)
    try:
        yield
    finally:
        with _tasks._LOCK:
            for name, task in _tasks._TASKS.items():
                if name in _tasks.BUILTIN_TASKS and name not in tasks:
                    tasks[name] = task
                    names[task] = name
            _tasks._TASKS.clear()
            _tasks._TASKS.update(tasks)
            _tasks._NAMES.clear()
            _tasks._NAMES.update(names)
