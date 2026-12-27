"""Compare the publisher-named FLUNG 8B and Nemotron-Labs-Sigma models, each
bound to its method, with the publishers' code on the published weights: the
registered comparisons (``compare_flung_8b.py``, ``compare_sigma_8b.py``) and
items about how the models were loaded.

Not run by the test suite (``test_8b_validation.py`` runs it in the tiny
mode). It runs like the registered tools: in this repository's environment,
from the repository root, on one GPU, after the publisher's side has written
its record (``generate_flung_8b_references.py``,
``generate_sigma_8b_references.py``; the two sides never hold the device at
once)::

    CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_8b.py flung \\
        --reference outputs/flung-8b/reference --output outputs/flung-8b/publisher-named
    CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_8b.py sigma \\
        --reference outputs/nemotron-labs-sigma-8b/reference \\
        --output outputs/nemotron-labs-sigma-8b/publisher-named

The items, the rules and the refusals are the registered ones because the
code is: this file calls the ``compare`` function of the registered tool, with
only the function that reads the network from its files replaced while it runs
(``REPLACED``), by one that reads it the same way and keeps what the loading
gave. The registered
files are not changed. One refusal is stricter: both families need the whole
working tree clean and at the reference's commit (the registered FLUNG tool
looks at its own code paths, which do not include this file, and has an option
to run on a changed tree, which this one does not have).

The registered items do not look at how the model was loaded. Three more
items per checkpoint do (``ENTRANCE_ITEMS``):

- ``loading``: ``AutoModel`` gives the publisher-named class, and
  transformers' loading information is present and empty in every list;
- ``names``: the names in the headers of the safetensors files are exactly
  those of the loaded model's state and the ignored tensors. The loading
  information cannot show this: transformers leaves out the ignored names, and
  also ``rotary_emb.inv_freq`` for a model that computes it, as the Sigma
  model does;
- ``ignored_tensors``: the values of the tensors the model does not hold are,
  in bfloat16, those of the publisher's loaded model in the reference, and on
  the published weights also the registered ones (``IGNORED``), with the
  registered dtype and shape in the file. A value stored in float32 is so
  compared after rounding; its unrounded bytes are covered by the pinned
  SHA-256 of the whole file only.

It writes three records. ``publisher_named.json`` is the result: it holds the three
items per checkpoint and the SHA-256 of the other records, and its ``verdict``
is that of the whole, ``pass`` only if the registered comparison passes and
every item here does. The command succeeds only then.

The registered tool writes the other two, ``port.json`` and
``comparison.json``, before the three items are known, so both are marked as
they are written (``marked``) and never exist without the marks: a kind of
their own, which the registered reading functions refuse, and an entry
``publisher_named`` with the classes of the models. ``comparison.json`` has its summary
under ``registered_summary``, and ``publisher_named`` says that it is a part of the
result only. The registered tool judges what it holds in memory, not these
files, so the marks change no item. To judge a ``port.json`` again, drop the
marks first. The line with the registered total that the registered tool
prints is not the verdict; the last line is. No model is saved.
"""

import argparse
import contextlib
import dataclasses
import json
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dlmkit.models.flung.modeling_flung import (  # noqa: E402
    FLUNG_IGNORED_KEYS,
    FlungModel,
)
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import (  # noqa: E402
    NEMOTRON_SIGMA_IGNORED_KEYS,
)
from tests.models.ports import compare_flung_8b as flung  # noqa: E402
from tests.models.ports import compare_sigma_8b as sigma  # noqa: E402
from tests.models.ports import published_gate  # noqa: E402

SCHEMA = 1
ENTRANCE_ITEMS = ("loading", "names", "ignored_tensors")
FLUNG_KEY = "flung-8b"


@dataclasses.dataclass(frozen=True)
class Ignored:
    """A published tensor the model does not hold: its dtype and shape in the
    file, and the SHA-256 of its values in bfloat16."""

    dtype: str
    shape: tuple[int, ...]
    sha256: str


# The digests are those of the publishers' loaded models (bfloat16) in the
# reference records of the registered comparisons;
# ``references/8b.ignored-tensors.json`` holds them with their source.
_INCREMENTS = Ignored(
    "float32",
    (32,),
    "f0758e052579ad08a463f76d1cb5e3560a435eaa22a7fccc2d3352ad307361d2",
)
IGNORED: dict[str, dict[str, Ignored]] = {
    FLUNG_KEY: {
        "flow_velocity_head.weight": Ignored(
            "bfloat16",
            (3584, 3584),
            "cff6ad37bba6e75c5dee9e55c1ff63d17717ec0dba9b5997e8ed1ddac7fe5a16",
        ),
        "flow_velocity_head.bias": Ignored(
            "bfloat16",
            (3584,),
            "1aae2dda4016febd2765e64d20dd992319d388cc8a8690f1ae5f7984a4734dd3",
        ),
    },
    sigma.v.INSTRUCT.key: {"noise_schedule.increment_values": _INCREMENTS},
    sigma.v.DISTILLED.key: {
        "noise_schedule.increment_values": _INCREMENTS,
        "ar_head.weight": Ignored(
            "bfloat16",
            (131072, 4096),
            "787df1cf6e8bcc3a55a541046a2278cb128df241b16c41871d7c7242740224cd",
        ),
    },
}


@dataclasses.dataclass
class Loaded:
    """What loading one checkpoint gave: the class, transformers' loading
    information, the names in the files (a name for every time it occurs) and
    in the model's state, and each file tensor outside that state."""

    model_class: str
    is_expected_class: bool
    info: dict[str, Any]
    file_names: list[str]
    model_names: list[str]
    not_held: dict[str, dict[str, Any]]


# --- loading ----------------------------------------------------------------------


def load_publisher_named(
    files: Sequence[Path], expected: type[nn.Module], **options: Any
) -> tuple[Any, Loaded]:
    """The publisher-named model of the directory of ``files`` (its
    safetensors files), read with ``AutoModel`` without remote code, and what
    the loading gave."""
    (directory,) = {file.parent for file in files}
    model, info = AutoModel.from_pretrained(
        directory,
        **published_gate.from_pretrained_options(
            output_loading_info=True, use_safetensors=True, **options
        ),
    )
    held = set(model.state_dict())
    names: list[str] = []
    not_held = {}
    for file in files:
        with safe_open(str(file), framework="pt") as handle:
            for name in handle.keys():  # noqa: SIM118 - not a mapping
                names.append(name)
                if name not in held:
                    tensor = handle.get_tensor(name)
                    rounded = tensor.to(torch.bfloat16)
                    not_held[name] = {
                        "dtype": flung.v.dtype_name(tensor.dtype),
                        "shape": list(tensor.shape),
                        "bfloat16_sha256": flung.v.sha256(rounded),
                    }
    return model, Loaded(
        model_class=f"{type(model).__module__}.{type(model).__qualname__}",
        is_expected_class=type(model) is expected,
        info={
            # The names only: a mismatched key comes with two shapes, and an
            # error message can hold a path.
            kind: len(found)
            if kind == "error_msgs"
            else sorted(str(k[0] if isinstance(k, tuple) else k) for k in found)
            for kind, found in info.items()
        },
        file_names=sorted(names),
        model_names=sorted(held),
        not_held=not_held,
    )


def entrance_items(
    key: str,
    loaded: Loaded | None,
    ignored: Sequence[str],
    reference_tensors: object,
    tiny: bool,
) -> list[dict[str, Any]]:
    """The items of :data:`ENTRANCE_ITEMS` of the checkpoint ``key``: how it
    was loaded, against the tensors of the publisher's loaded model
    (``reference_tensors``, the SHA-256 by name). ``inconclusive`` when no
    model was loaded."""
    item = sigma.v.item
    names = [f"entrance/{kind}/{key}" for kind in ENTRANCE_ITEMS]
    if loaded is None:
        return [item(name, {}, "no model was loaded") for name in names]
    reference = reference_tensors if isinstance(reference_tensors, Mapping) else {}
    kinds = published_gate.LOADING_INFO
    loading = {
        "class": loaded.is_expected_class,
        "every_list_present": set(loaded.info) == set(kinds),
        **{f"no_{kind}": loaded.info.get(kind) in ([], 0) for kind in kinds},
    }
    expected = set(IGNORED[key]) if not tiny else set(loaded.not_held) & set(ignored)
    outside = set(loaded.file_names) - set(loaded.model_names)
    values = {"exactly_the_ignored": outside == expected and bool(expected)}
    for name in sorted(expected):
        found = loaded.not_held.get(name, {})
        digest = found.get("bfloat16_sha256")
        values[f"{name}_is_the_publishers"] = (
            digest is not None and digest == reference.get(name)
        )
        if not tiny:
            pin = IGNORED[key][name]
            values[f"{name}_is_the_registered"] = found == {
                "dtype": pin.dtype,
                "shape": list(pin.shape),
                "bfloat16_sha256": pin.sha256,
            }
    # The publisher's model holds every tensor of its files.
    values["publisher_names_are_the_files"] = set(reference) == set(loaded.file_names)
    return [
        item(names[0], loading, model_class=loaded.model_class, info=loaded.info),
        item(
            names[1],
            {
                "no_name_twice": len(set(loaded.file_names)) == len(loaded.file_names),
                "every_held_name_is_in_the_files": set(loaded.model_names)
                <= set(loaded.file_names),
                "the_others_are_the_ignored": outside == expected,
            },
            only_in_the_model=sorted(set(loaded.model_names) - set(loaded.file_names)),
            only_in_the_files=sorted(outside),
        ),
        item(names[2], values, found=loaded.not_held),
    ]


def reading(evidence: dict[str, Loaded]) -> Callable[..., nn.Module]:
    """In the place of ``read_network``: the same reading, with what the
    loading gave kept in ``evidence`` under the checkpoint's key (that of the
    files, in the order the tool reads them)."""

    def read(
        files: Sequence[Path], expected: type[nn.Module], **options: Any
    ) -> nn.Module:
        model, loaded = load_publisher_named(files, expected, **options)
        if expected is FlungModel:
            key = FLUNG_KEY
        else:
            instruct = model.config.native_nfe is None
            key = (sigma.v.INSTRUCT if instruct else sigma.v.DISTILLED).key
        evidence[key] = loaded
        return model

    return read


REPLACED = "read_network"
"""The name of both registered tools replaced while their ``compare`` runs."""


# --- the command --------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Family:
    """A registered comparison and what it does not hold."""

    tool: Any
    ignored: tuple[str, ...]
    checkpoints: tuple[str, ...]

    def reference_tensors(self, reference: Mapping[str, Any], key: str) -> object:
        """The tensors of the publisher's loaded model of a checkpoint."""
        if self.tool is flung:
            return reference.get("tensors")
        section = sigma.v.section
        return section(section(reference, "checkpoints"), key).get("tensors")


FAMILIES = {
    "flung": Family(
        flung,
        FLUNG_IGNORED_KEYS,
        (FLUNG_KEY,),
    ),
    "sigma": Family(
        sigma,
        NEMOTRON_SIGMA_IGNORED_KEYS,
        tuple(checkpoint.key for checkpoint in sigma.v.CHECKPOINTS),
    ),
}


@contextlib.contextmanager
def replaced(family: Family, evidence: dict[str, Loaded]) -> Generator[None]:
    """The registered tool with :func:`reading` in the place of
    :data:`REPLACED`, and nothing else changed."""
    with mock.patch.object(family.tool, REPLACED, reading(evidence)):
        yield


KINDS = {
    "port": "publisher-named-port",
    "comparison": "publisher-named-registered-items",
}
"""The kind of a record the registered tool writes, and the kind it has here."""


def marked(record: Mapping[str, Any], evidence: Mapping[str, Loaded]) -> dict[str, Any]:
    """A record of the registered tool, made not to read as one that
    the tool wrote alone, nor as the verdict of the whole."""
    kind = record["kind"]
    publisher_named: dict[str, Any] = {
        "models": {key: loaded.model_class for key, loaded in evidence.items()}
    }
    changed = {**record, "kind": KINDS[kind], "publisher_named": publisher_named}
    if kind == "comparison":
        changed["registered_summary"] = changed.pop("summary")
        publisher_named["partial"] = (
            "the registered items only; the verdict, which needs the items about "
            "the loading too, is in publisher_named.json, and without that file there "
            "is none"
        )
    return changed


@contextlib.contextmanager
def marking(family: Family, evidence: Mapping[str, Loaded]) -> Generator[None]:
    """The registered tool writes its records ``marked``."""
    v = family.tool.v
    write = v.write_json

    def write_marked(path: Path, value: Any) -> None:
        write(path, marked(value, evidence))

    with mock.patch.object(v, "write_json", write_marked):
        yield


def overall_verdict(registered: Mapping[str, Any], items: Sequence[Any]) -> str:
    """``fail`` if either part fails, ``pass`` if both pass and every item
    of the registered total was judged, else ``inconclusive``."""
    entrance = sigma.v.summary_of(items)["verdict"]
    verdicts = {registered["verdict"], entrance}
    if "fail" in verdicts or registered["judged"] != registered["registered"]:
        return "fail"
    return "pass" if verdicts == {"pass"} else "inconclusive"


def compare(name: str, reference_path: Path, output: Path, tiny: bool) -> str:
    """Make the comparison of the family ``name`` and write the records;
    returns the verdict."""
    family = FAMILIES[name]
    tool = family.tool
    if not reference_path.is_file():
        reference_path = reference_path / "reference.json"
    reference = tool.v.load_record(reference_path, "reference")
    # The whole tree, so that this file is covered too.
    code = sigma.v.check_clean(tiny)
    if not tiny:
        sigma.v.check_same_code(reference["code"]["commit"])
    evidence: dict[str, Loaded] = {}
    args = argparse.Namespace(
        reference=reference_path, output=output, tiny=tiny, allow_dirty=False
    )
    with replaced(family, evidence), marking(family, evidence):
        path = tool.compare(args)
    comparison = json.loads(path.read_text())
    items = [
        item
        for key in family.checkpoints
        for item in entrance_items(
            key,
            evidence.get(key),
            family.ignored,
            family.reference_tensors(reference, key),
            tiny,
        )
    ]
    registered = comparison["registered_summary"]["overall"]
    verdict = overall_verdict(registered, items)
    file_sha256 = flung.v.file_sha256
    result = {
        "schema": SCHEMA,
        "kind": "publisher-named",
        "name": comparison["name"],
        "mode": comparison["mode"],
        "models": {key: loaded.model_class for key, loaded in evidence.items()},
        "code": code,
        "environment": comparison["environment"],
        "records": {
            "reference": file_sha256(reference_path),
            "port": file_sha256(path.with_name("port.json")),
            "comparison": file_sha256(path),
        },
        "registered_summary": registered,
        "entrance": items,
        "entrance_summary": sigma.v.summary_of(items),
        "verdict": verdict,
    }
    flung.v.write_json(path.with_name("publisher_named.json"), result)
    for item in items:
        if item["verdict"] != "pass":
            flung.v.print_progress(
                item["verdict"], item["item"], "; ".join(item["reasons"])
            )
    if tiny:
        flung.v.print_progress("tiny mode: not a comparison on the published weights")
    flung.v.print_progress(
        f"verdict: {verdict} (registered items {registered['passed']} of "
        f"{registered['registered']}, entrance items "
        f"{result['entrance_summary']['passed']} of {len(items)})"
    )
    return verdict


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="The publisher-named 8B models' comparisons."
    )
    parser.add_argument("family", choices=sorted(FAMILIES))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args(argv)
    verdict = compare(args.family, args.reference, args.output, args.tiny)
    return 0 if verdict == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
