"""derive_seed: a seed per tuple of parts; different tuples never serialise
alike; the seeds the training entry points use are fixed values."""

import hashlib

import pytest

from dlmkit.training import derive_seed


def _blake(text: str) -> int:
    digest = hashlib.blake2b(text.encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def test_the_seeds_of_the_training_entry_points_are_fixed() -> None:
    # Integers and identifier-like names join with "/" and are hashed.
    assert derive_seed("train", 0, 1, 2, 3, "generator") == _blake(
        "train/0/1/2/3/generator"
    )
    assert derive_seed("val", 5, 0, 0, 7, "default") == _blake("val/5/0/0/7/default")
    assert 0 <= derive_seed("train") < 2**64


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (("a/b",), ("a", "b")),
        (("1",), (1,)),
        (("",), ()),
        (("-1",), (-1,)),
        (('"a"',), ("a",)),
        (("x y",), ("x", "y")),
        (("é",), ("e",)),
    ],
)
def test_different_parts_give_different_seeds(a: tuple, b: tuple) -> None:
    assert derive_seed(*a) != derive_seed(*b)


@pytest.mark.parametrize("part", [True, 1.0, None, b"x"])
def test_parts_are_integers_or_strings(part: object) -> None:
    with pytest.raises(TypeError, match="int or str"):
        derive_seed("train", part)  # ty: ignore[invalid-argument-type]
