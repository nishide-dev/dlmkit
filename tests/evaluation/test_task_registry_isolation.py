"""The baseline leaves nothing in DLMKit's task registry.

``register_task`` writes into a process-wide registry. The baseline's user
tasks are registered only inside the evaluation case, within
``restored_task_registry()`` (``tests/support/task_registry.py``), so that
importing the baseline (as collection does) and running its cases leave
``registered_tasks()`` as it was.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from dlmkit.evaluation import GenerationTask, register_task, registered_tasks
from tests.baseline import inputs, weighted
from tests.support.task_registry import restored_task_registry

ROOT = Path(__file__).resolve().parents[2]


def _task_class() -> type[GenerationTask]:
    class Probe(inputs.PromptedCopy):
        pass

    return Probe


def test_a_registration_inside_is_gone_after_the_exit() -> None:
    before = registered_tasks()
    probe = _task_class()
    with restored_task_registry():
        register_task("registry_isolation_probe")(probe)
        assert "registry_isolation_probe" in registered_tasks()
    assert registered_tasks() == before
    # The class can be registered again: its name was released too.
    with restored_task_registry():
        register_task("registry_isolation_probe")(probe)
    assert registered_tasks() == before


def test_a_registration_inside_is_gone_after_an_exception() -> None:
    before = registered_tasks()
    with pytest.raises(RuntimeError, match="inside"), restored_task_registry():
        register_task("registry_isolation_probe")(_task_class())
        raise RuntimeError("inside")
    assert registered_tasks() == before


def test_importing_the_baseline_registers_no_task() -> None:
    code = (
        "import json\n"
        "from dlmkit.evaluation import registered_tasks\n"
        "before = registered_tasks()\n"
        "import tests.baseline.weighted\n"
        "print(json.dumps([before, registered_tasks()]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    before, after = json.loads(result.stdout)
    assert after == before


def test_the_evaluation_case_leaves_the_registry_as_it_was(tmp_path: Path) -> None:
    before = registered_tasks()
    weighted.run("evaluation", tmp_path)
    assert registered_tasks() == before
    assert not set(inputs.USER_TASKS) & set(registered_tasks())
