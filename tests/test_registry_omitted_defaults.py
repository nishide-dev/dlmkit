"""Arguments a class leaves out of its configuration while they have their
default (``_config_omitted_defaults``).

An argument added to a component after configurations were saved, whose
default keeps the earlier behaviour, can be listed there: it is not written
while it has that default, so the configurations written before and after
are the same; a configuration without it reads as the default.
"""

from collections.abc import Iterator

import pytest

from dlmkit import registry
from dlmkit.registry import Component, from_config, register, to_config


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Registrations made by a test are undone after it."""
    monkeypatch.setattr(
        registry,
        "_BY_KIND",
        {kind: dict(names) for kind, names in registry._BY_KIND.items()},
    )
    monkeypatch.setattr(registry, "_BY_CLASS", dict(registry._BY_CLASS))
    yield


class Widget(Component):
    _config_omitted_defaults = ("mode",)

    def __init__(self, size: int = 1, mode: str = "old") -> None:
        self.size = size
        self.mode = mode


def test_the_default_is_left_out_and_another_value_is_written() -> None:
    register("widget_a")(Widget)
    assert to_config(Widget(size=2)) == {"type": "widget_a", "size": 2}
    assert to_config(Widget(mode="new")) == {
        "type": "widget_a",
        "size": 1,
        "mode": "new",
    }


def test_a_configuration_without_it_reads_as_the_default() -> None:
    register("widget_b")(Widget)
    built = from_config({"type": "widget_b", "size": 3})
    assert isinstance(built, Widget) and built.mode == "old"
    again = from_config({"type": "widget_b", "size": 3, "mode": "old"})
    assert isinstance(again, Widget)
    assert to_config(again) == {"type": "widget_b", "size": 3}


def test_an_equal_value_of_another_type_is_written() -> None:
    class Flagged(Component):
        _config_omitted_defaults = ("flag",)

        def __init__(self, flag: int = 0) -> None:
            self.flag = flag

    register("flagged")(Flagged)
    assert to_config(Flagged(False)) == {"type": "flagged", "flag": False}
    assert to_config(Flagged(0)) == {"type": "flagged"}


def test_a_subclass_writes_every_argument_unless_it_lists_its_own() -> None:
    class Sub(Widget):
        pass

    register("widget_sub")(Sub)
    assert to_config(Sub()) == {"type": "widget_sub", "size": 1, "mode": "old"}


@pytest.mark.parametrize(
    ("listed", "message"),
    [
        (("missing",), "not a parameter"),
        (("size",), "no default"),
        (("ratio",), "default"),
    ],
)
def test_registration_checks_the_listed_names(
    listed: tuple[str, ...], message: str
) -> None:
    class Bad(Component):
        _config_omitted_defaults = listed

        def __init__(self, size: int, ratio: float = 0.5) -> None:
            self.size = size
            self.ratio = ratio

    with pytest.raises(TypeError, match=message):
        register("bad")(Bad)


def test_the_list_must_be_a_tuple_of_names() -> None:
    class Bad(Component):
        _config_omitted_defaults = "mode"

        def __init__(self, mode: str = "old") -> None:
            self.mode = mode

    with pytest.raises(TypeError, match="tuple"):
        register("bad_list")(Bad)
