"""Checks that the recording and the comparison of the Nemotron-Labs-Diffusion
generation routine make before they run a fixed set, shared by
``generate_nemotron_generation_references.py`` and
``compare_nemotron_generation.py``. Standard library only, so that it loads
in the publisher's throwaway environment too.

Each check raises ``Refused`` with the reason; the scripts stop on it.
"""

import ast
import dataclasses
import hashlib
import json
import platform
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import nemotron_generation_cases as cases

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# The files a fixed set's records depend on: the fixed cases and the tooling
# that records and compares them.
PROTECTED = tuple(
    str((HERE / name).relative_to(ROOT))
    for name in (
        "nemotron_generation_cases.py",
        "nemotron_generation_guard.py",
        "generate_nemotron_generation_references.py",
        "compare_nemotron_generation.py",
        "generate_references.py",
    )
)
CASES_FILE = str((HERE / "nemotron_generation_cases.py").relative_to(ROOT))
CRITERION = "GPU_CONFIRMATION_CRITERION"


class Refused(Exception):
    """A check failed; the run must not go on."""


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
    )


def _assigned_names(node: ast.AST) -> list[str]:
    """The names a statement or expression assigns to."""
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign | ast.AugAssign | ast.NamedExpr):
        targets = [node.target]
    else:
        return []
    return [
        name.id
        for target in targets
        for name in ast.walk(target)
        if isinstance(name, ast.Name)
    ]


def _without(source: str, names: Sequence[str]) -> str:
    """The module's syntax tree with the values assigned to ``names``
    blanked (comments and layout are not compared). Each of ``names`` must be
    assigned exactly once, at module level, to a plain literal: ``None`` or
    a string constant (implicitly concatenated strings, over several lines
    in parentheses, parse to one)."""
    tree = ast.parse(source)
    for name in names:
        assignments = [node for node in ast.walk(tree) if name in _assigned_names(node)]
        if len(assignments) != 1 or assignments[0] not in tree.body:
            raise Refused(f"{name} must be assigned exactly once, at module level")
        node = assignments[0]
        if not (
            isinstance(node, ast.Assign | ast.AnnAssign)
            and isinstance(node.value, ast.Constant)
            and (node.value.value is None or isinstance(node.value.value, str))
        ):
            raise Refused(f"{name} must be None or a string constant")
        node.value = ast.Constant(None)
    return ast.dump(tree)


def check_pinned(
    pinned: str | None,
    running: str,
    root: Path = ROOT,
    files: Sequence[str] = PROTECTED,
    cases_file: str = CASES_FILE,
) -> None:
    """For the fixed set ``running`` pinned at ``pinned``: the protected
    files are tracked, the index matches HEAD and the working tree matches
    the index, the tooling is unchanged since the pin, and so is the cases
    file but for the pins and, unless the running set is
    ``gpu-confirmation``, the GPU criterion."""
    if pinned is None:
        raise Refused(
            f"the pinned commit of {running} is not set: set it to the commit "
            "under comparison, in a commit of its own, before running the set"
        )
    for name in files:
        if _git(root, "ls-files", "--error-unmatch", name).returncode != 0:
            raise Refused(f"{name} is not committed")
    staged = _git(root, "diff", "--cached", "--quiet", "HEAD", "--", *files)
    unstaged = _git(root, "diff", "--quiet", "--", *files)
    if staged.returncode != 0 or unstaged.returncode != 0:
        raise Refused("the cases or the tooling have changes that are not committed")
    if _git(root, "merge-base", "--is-ancestor", pinned, "HEAD").returncode != 0:
        raise Refused(f"the pin {pinned} of {running} is not an ancestor of HEAD")
    others = [name for name in files if name != cases_file]
    if _git(root, "diff", "--quiet", pinned, "HEAD", "--", *others).returncode != 0:
        raise Refused(f"the tooling has changed since the pin {pinned} of {running}")
    then = _git(root, "show", f"{pinned}:{cases_file}")
    if then.returncode != 0:
        raise Refused(f"the cases are not in the pin {pinned} of {running}")
    now = _git(root, "show", f"HEAD:{cases_file}").stdout
    allowed = [*cases.PIN_NAMES]
    if running != "gpu-confirmation":
        allowed.append(CRITERION)
    if _without(then.stdout, allowed) != _without(now, allowed):
        raise Refused(f"the cases have changed since the pin {pinned} of {running}")


def set_digest(name: str) -> str:
    """The SHA-256 of a set's definition and of everything fixed with it
    (checkpoint, hashes, environments, EOS, the prompts and settings of its
    runs), in a canonical JSON form."""
    case_set = cases.SETS[name]
    runs = [
        {
            "name": run.name,
            "prompt": list(cases.prompt_of(run).input_ids),
            "setting": dataclasses.asdict(cases.setting_of(run)),
            "max_new_tokens": run.max_new_tokens,
        }
        for run in case_set.runs
    ]
    definition = {
        "set": name,
        "device": case_set.device,
        "dtype": case_set.dtype,
        "threads": case_set.threads,
        "runs": runs,
        "revision": cases.REVISION,
        "weights_sha256": cases.WEIGHTS_SHA256,
        "code_md5": cases.CODE_MD5,
        "publisher_environment": cases.PUBLISHER_ENVIRONMENT,
        "dlmkit_environment": cases.DLMKIT_ENVIRONMENT,
        "attention_implementation": cases.ATTENTION_IMPLEMENTATION,
        "eos_token_id": cases.EOS_TOKEN_ID,
        "mask_token_id": cases.MASK_TOKEN_ID,
    }
    text = json.dumps(definition, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def check_digest(record: Mapping[str, Any], name: str) -> None:
    """A stored record is of the set as it is defined now."""
    if record.get("set_digest") != set_digest(name):
        raise Refused(f"the stored record of {name} is of another definition of it")


def check_weights(
    directory: Path, pinned: Mapping[str, str] = cases.WEIGHTS_SHA256
) -> dict[str, str]:
    """Every safetensors file of ``directory`` and no other, each with its
    pinned SHA-256."""
    present = sorted(path.name for path in directory.glob("*.safetensors"))
    if present != sorted(pinned):
        raise Refused(f"safetensors files {present}, pinned {sorted(pinned)}")
    for name, expected in pinned.items():
        digest = hashlib.sha256()
        with (directory / name).open("rb") as handle:
            while chunk := handle.read(1 << 24):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise Refused(f"{name}: SHA-256 {digest.hexdigest()}, pinned {expected}")
    return dict(pinned)


def check_versions(found: Mapping[str, str], pinned: Mapping[str, str]) -> None:
    """Python (major.minor), torch and transformers as pinned (a local
    version label such as ``+cu132`` is ignored)."""
    problems = []
    for package, expected in pinned.items():
        version = found[package].split("+")[0]
        if package == "python":
            version = ".".join(version.split(".")[:2])
        if version != expected:
            problems.append(f"{package} {found[package]} instead of {expected}")
    if problems:
        raise Refused("; ".join(problems))


def python_version() -> str:
    return platform.python_version()


def check_tensor_path(path: Path, root: Path = ROOT) -> Path:
    """The directory of the logits tensors, resolved: outside the repository,
    or inside it only where git ignores it."""
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        return resolved
    if _git(root, "check-ignore", "-q", str(resolved)).returncode != 0:
        raise Refused(
            f"{path} is inside the repository and not ignored by git; the "
            "tensors must stay out of it"
        )
    return resolved


def check_confirmation_order(
    name: str, criterion: str | None, exploratory: Sequence[Path]
) -> None:
    """The confirmation set runs only after the exploratory set's records
    exist and the GPU criterion is set (and, as part of the cases file, is
    covered by ``check_pinned``)."""
    if name != "gpu-confirmation":
        return
    if not criterion:
        raise Refused("GPU_CONFIRMATION_CRITERION is not set")
    missing = [str(path) for path in exploratory if not path.is_file()]
    if missing:
        raise Refused(f"the exploratory set has no records yet: {missing}")


def record_paths(directory: Path, name: str) -> tuple[Path, Path]:
    """The routine's record and the comparison's record of a set."""
    return (
        directory / f"{cases.NAME}.generation.{name}.json",
        directory / f"{cases.NAME}.generation-comparison.{name}.json",
    )


# --- runs split over processes ---------------------------------------------------
#
# A set's runs may be recorded or compared by several processes side by side,
# each given some of the run names. Each process writes one part per finished
# run (a JSON file: the header that the whole record will carry, and the run)
# into a parts directory outside the repository or ignored by git; a process
# started again skips the runs whose parts exist. Once every run has its
# part, ``assemble`` builds the one record of the set, refusing a missing
# part or parts whose headers differ.


def select_runs(name: str, requested: str | None) -> list[str]:
    """The set's run names that ``requested`` (comma-separated; ``None`` for
    all) names, in the set's order."""
    names = [run.name for run in cases.case_set(name).runs]
    if requested is None:
        return names
    wanted = [item for item in requested.split(",") if item]
    unknown = sorted(set(wanted) - set(names))
    if unknown or not wanted:
        raise Refused(f"runs {unknown or wanted} are not runs of {name}")
    return [run for run in names if run in wanted]


def part_path(parts: Path, kind: str, name: str, run: str) -> Path:
    """The part of one run: ``kind`` is ``"record"`` (the routine's side) or
    ``"comparison"``."""
    return parts / kind / name / f"{run}.json"


def pending_runs(parts: Path, kind: str, name: str, runs: Sequence[str]) -> list[str]:
    """The runs that have no part yet."""
    return [run for run in runs if not part_path(parts, kind, name, run).is_file()]


def write_part(
    parts: Path, kind: str, name: str, header: Mapping[str, Any], run: Mapping[str, Any]
) -> Path:
    """Write one run's part whole or not at all (a temporary file, then a
    rename)."""
    path = part_path(parts, kind, name, run["name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"header": header, "run": run}))
    temporary.replace(path)
    return path


def assemble(parts: Path, kind: str, name: str) -> dict[str, Any]:
    """The set's record from the parts of all its runs, in the set's order,
    with the header they share."""
    runs = [run.name for run in cases.case_set(name).runs]
    missing = pending_runs(parts, kind, name, runs)
    if missing:
        raise Refused(f"runs without a part yet: {missing}")
    loaded = [json.loads(part_path(parts, kind, name, run).read_text()) for run in runs]
    header = loaded[0]["header"]
    for run, part in zip(runs, loaded, strict=True):
        if part["header"] != header:
            raise Refused(f"the part of {run} was made under another header")
        if part["run"]["name"] != run:
            raise Refused(f"the part of {run} holds {part['run']['name']}")
    return {**header, "runs": [part["run"] for part in loaded]}
