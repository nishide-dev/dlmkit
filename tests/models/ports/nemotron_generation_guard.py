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
import os
import platform
import re
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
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
    blanked (comments and layout are not compared). Each of ``names`` that
    the module assigns must be assigned exactly once, at module level, to a
    plain literal: ``None`` or a string constant (implicitly concatenated
    strings, over several lines in parentheses, parse to one). A name the
    module does not assign (a pin added after this version of the module)
    is left alone: the two trees then differ in that assignment."""
    tree = ast.parse(source)
    for name in names:
        assignments = [node for node in ast.walk(tree) if name in _assigned_names(node)]
        if not assignments:
            continue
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
    if case_set.cached_bitwise:
        # The second confirmation set's criterion and everything it fixes;
        # the earlier sets' definitions are unchanged.
        definition["cached_bitwise"] = {
            "criterion": cases.GPU_CONFIRMATION_2_CRITERION,
            "reporting": cases.GPU_CONFIRMATION_2_REPORTING,
            "routes": cases.GPU_CONFIRMATION_2_ROUTES,
            "endings": cases.GPU_CONFIRMATION_2_ENDINGS,
            "probe": case_set.probe,
            "diagnostics": case_set.diagnostics,
            "after": cases.GPU_CONFIRMATION_2_AFTER,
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


def check_second_confirmation(
    name: str, pinned: str | None, criterion: str | None, root: Path = ROOT
) -> None:
    """A set judged by the second GPU confirmation criterion runs only with
    that criterion set (as part of the cases file, ``check_pinned`` keeps it
    as it was at the pin, so it was committed before the run) and at a pin
    that has the port's change (``GPU_CONFIRMATION_2_AFTER``) among its
    ancestors."""
    if not cases.case_set(name).cached_bitwise or not cases.is_fixed(name):
        return
    if not criterion:
        raise Refused("GPU_CONFIRMATION_2_CRITERION is not set")
    if pinned is None:
        raise Refused(f"the pinned commit of {name} is not set")
    after = cases.GPU_CONFIRMATION_2_AFTER
    if _git(root, "merge-base", "--is-ancestor", after, pinned).returncode != 0:
        raise Refused(
            f"the pin {pinned} of {name} does not have the port's change {after} "
            "among its ancestors"
        )


def record_paths(directory: Path, name: str) -> tuple[Path, Path]:
    """The routine's record and the comparison's record of a set."""
    return (
        directory / f"{cases.NAME}.generation.{name}.json",
        directory / f"{cases.NAME}.generation-comparison.{name}.json",
    )


# --- runs split over processes ---------------------------------------------------
#
# A set's runs may be recorded or compared by several processes side by side,
# each given some of the run names. Each process publishes one part per
# finished run (a JSON file: the header that the whole record will carry,
# and the run) into a parts directory outside the repository or ignored by
# git. A part is published only if none exists for that run (never
# replaced), and every part is checked against the current fixed set before
# a process skips its run and when the set's record is assembled from the
# parts. This guards against mistakes (stale parts, overlapping processes,
# a wrong environment); re-recording a run after deleting its part is not
# prevented here and is ruled out by procedure: each fixed run is recorded
# once, and a part is never deleted.

INCOMPLETE = ".incomplete"
# The forms a fixed set's comparison covers, both of them.
FORMS = ["cached", "uncached"]
KINDS = ("record", "comparison")


def digest_of(value: Any) -> str:
    """The SHA-256 of a JSON value in a canonical form."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _arrays_of_scalars_on_one_line(text: str) -> str:
    """Indented JSON ``text`` with each array that holds no string, array or
    object (numbers, booleans and nulls only, or nothing) on one line. The
    contents of strings are copied unchanged."""
    out = []
    i, inside_string = 0, False
    while i < len(text):
        char = text[i]
        if inside_string:
            if char == "\\":
                out.append(text[i : i + 2])
                i += 2
                continue
            inside_string = char != '"'
        elif char == '"':
            inside_string = True
        elif char == "[":
            end = i + 1
            while end < len(text) and text[end] not in '[]{}"':
                end += 1
            if end < len(text) and text[end] == "]":
                out.append(re.sub(r"\s+", "", text[i : end + 1]))
                i = end + 1
                continue
        out.append(char)
        i += 1
    return "".join(out)


def write_json(path: Path, record: Mapping[str, Any]) -> None:
    """A record as the repository keeps it: indented JSON with the innermost
    arrays of numbers on one line each, to keep the file short."""
    text = _arrays_of_scalars_on_one_line(json.dumps(record, indent=1))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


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


def publish_new(path: Path, write: Callable[[Path], object]) -> Path:
    """Write a file under a temporary name of its own, then publish it at
    ``path`` only if nothing is there (a hard link, which never replaces);
    the temporary name is removed in any case. A writer that stops before
    the link leaves no file at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=INCOMPLETE
    )
    os.close(handle)
    temporary = Path(name)
    try:
        write(temporary)
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise Refused(f"{path} exists already; it is never replaced") from None
    finally:
        temporary.unlink(missing_ok=True)
    return path


def write_part(
    parts: Path,
    kind: str,
    name: str,
    header: Mapping[str, Any],
    run: Mapping[str, Any],
) -> Path:
    """Publish one run's part; refused if the run has a part already."""
    path = part_path(parts, kind, name, run["name"])
    part = {"kind": kind, "header": header, "run": run}
    return publish_new(path, lambda temporary: temporary.write_text(json.dumps(part)))


def check_run_inputs(name: str, recorded: Mapping[str, Any]) -> None:
    """A recorded run of the routine is the set's run of that name with its
    fixed inputs and settings (prompt ids, new tokens, block length,
    threshold, temperature, seed)."""
    runs = {run.name: run for run in cases.case_set(name).runs}
    run = runs.get(recorded.get("name", ""))
    if run is None:
        raise Refused(f"{recorded.get('name')} is not a run of {name}")
    expected = {
        "prompt": run.prompt,
        "setting": run.setting,
        "setting_values": dataclasses.asdict(cases.setting_of(run)),
        "max_new_tokens": run.max_new_tokens,
        "input_ids": list(cases.prompt_of(run).input_ids),
    }
    if {key: recorded.get(key) for key in expected} != expected:
        raise Refused(f"{run.name}: the inputs are not the cases'")


def check_part(
    part: Mapping[str, Any],
    kind: str,
    name: str,
    run: str,
    publisher: Mapping[str, Any] | None = None,
) -> None:
    """A part is of the current set as defined and pinned now, made in the
    pinned environment with the set's threads and the pinned weights, for
    the run it is named after; a comparison's part was computed against
    ``publisher``, the routine's record as it is now."""
    case_set = cases.case_set(name)
    fixed = cases.is_fixed(name)
    pin = cases.pinned_commit(name) if fixed else None
    header, found = part.get("header", {}), part.get("run", {})
    problems = []

    def expect(label: str, value: Any, wanted: Any) -> None:
        if value != wanted:
            problems.append(f"{label} {value!r}, expected {wanted!r}")

    expect("kind", part.get("kind"), kind)
    expect("run", found.get("name"), run)
    expect("set", header.get("set"), name)
    expect("revision", header.get("revision"), cases.REVISION)
    expect("set digest", header.get("set_digest"), set_digest(name) if fixed else None)
    expect("device", header.get("device"), case_set.device)
    expect("dtype", header.get("dtype"), case_set.dtype)
    expect("weights", header.get("weights_sha256"), cases.WEIGHTS_SHA256)
    expect(
        "attention",
        header.get("attention_implementation"),
        cases.ATTENTION_IMPLEMENTATION,
    )
    environment = header.get("environment", {})
    if case_set.threads is not None:
        expect("threads", environment.get("threads"), case_set.threads)
    pinned_versions = (
        cases.PUBLISHER_ENVIRONMENT if kind == "record" else cases.DLMKIT_ENVIRONMENT
    )
    try:
        check_versions(
            {package: str(environment.get(package)) for package in pinned_versions},
            pinned_versions,
        )
    except Refused as refused:
        problems.append(str(refused))
    if kind == "record":
        expect("pin", header.get("dlmkit_commit"), pin)
        expect("code", header.get("code_md5"), cases.CODE_MD5)
        expect("EOS", header.get("eos_token_id"), cases.EOS_TOKEN_ID)
        try:
            check_run_inputs(name, found)
        except Refused as refused:
            problems.append(str(refused))
    else:
        expect("pin", header.get("pinned_commit"), pin)
        if fixed:
            expect("forms", header.get("forms"), FORMS)
        if publisher is None:
            problems.append("no routine's record to check the part against")
        else:
            expect(
                "routine's record",
                header.get("publisher_record_sha256"),
                digest_of(publisher),
            )
            entries = {entry["name"]: entry for entry in publisher.get("runs", [])}
            expect(
                "routine's run",
                found.get("publisher_run_sha256"),
                digest_of(entries[run]) if run in entries else None,
            )
    if problems:
        raise Refused(f"the {kind} part of {run} does not fit: " + "; ".join(problems))


def _check_directory(parts: Path, kind: str, name: str) -> None:
    """Nothing in the set's parts directory but parts of its runs (and the
    temporary files of writers that stopped)."""
    directory = parts / kind / name
    if not directory.is_dir():
        return
    expected = {f"{run.name}.json" for run in cases.case_set(name).runs}
    unexpected = sorted(
        path.name
        for path in directory.iterdir()
        if path.name not in expected and not path.name.endswith(INCOMPLETE)
    )
    if unexpected:
        raise Refused(f"unexpected files among the parts of {name}: {unexpected}")


def pending_runs(
    parts: Path,
    kind: str,
    name: str,
    runs: Sequence[str],
    publisher: Mapping[str, Any] | None = None,
) -> list[str]:
    """The runs that have no part yet; every existing part of them is
    checked first (``check_part``)."""
    _check_directory(parts, kind, name)
    pending = []
    for run in runs:
        path = part_path(parts, kind, name, run)
        if path.is_file():
            check_part(json.loads(path.read_text()), kind, name, run, publisher)
        else:
            pending.append(run)
    return pending


def assemble(
    parts: Path, kind: str, name: str, publisher: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The set's record from the parts of all its runs, each checked
    (``check_part``), in the set's order, with the header they share."""
    runs = [run.name for run in cases.case_set(name).runs]
    missing = pending_runs(parts, kind, name, runs, publisher)
    if missing:
        raise Refused(f"runs without a part yet: {missing}")
    loaded = [json.loads(part_path(parts, kind, name, run).read_text()) for run in runs]
    header = loaded[0]["header"]
    for run, part in zip(runs, loaded, strict=True):
        if part["header"] != header:
            raise Refused(f"the part of {run} was made under another header")
    return {**header, "runs": [part["run"] for part in loaded]}
