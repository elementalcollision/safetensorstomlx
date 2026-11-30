import pytest

from safetensorstomlx.errors import PresetError
from safetensorstomlx.presets import (
    DEFAULT_COMPARE_PRESETS,
    DEFAULT_PRESET,
    PRESETS,
    get_preset,
)


def test_defaults_exist():
    assert DEFAULT_PRESET in PRESETS
    assert all(name in PRESETS for name in DEFAULT_COMPARE_PRESETS)


def test_lookups():
    none = get_preset("none")
    assert not none.quantize and none.bits is None
    q4 = get_preset("q4")
    assert (q4.quantize, q4.mode, q4.bits, q4.group_size) == (True, "affine", 4, 64)
    assert get_preset("mxfp4").group_size == 32
    assert get_preset("nvfp4").group_size == 16
    assert get_preset("mxfp8").bits == 8
    assert get_preset("mixed_3_6").recipe_bits == (3, 6)
    assert q4.recipe_bits is None


def test_unknown_preset():
    with pytest.raises(PresetError, match="Unknown preset"):
        get_preset("q7")


def test_override_bits_and_group_renames():
    p = get_preset("q4", bits=3)
    assert (p.name, p.bits, p.group_size) == ("q3-g64", 3, 64)
    p = get_preset("q4", group_size=32)
    assert (p.name, p.bits, p.group_size) == ("q4-g32", 4, 32)
    p = get_preset("q8", bits=2, group_size=32)
    assert p.name == "q2-g32"
    assert "2-bit" in p.description and "32" in p.description
    assert p.quantize and p.mode == "affine"


def test_mixed_group_size_override():
    p = get_preset("mixed_3_6", group_size=32)
    assert p.name == "mixed_3_6-g32"
    assert p.recipe == "mixed_3_6"
    assert p.group_size == 32
    assert "group size 32" in p.description


def test_mixed_bits_refused():
    with pytest.raises(PresetError, match="own bit widths"):
        get_preset("mixed_3_6", bits=4)


@pytest.mark.parametrize("name", ["mxfp4", "mxfp8", "nvfp4"])
@pytest.mark.parametrize("kwargs", [{"bits": 4}, {"group_size": 64}])
def test_fixed_formats_refused(name, kwargs):
    with pytest.raises(PresetError, match="fixed format"):
        get_preset(name, **kwargs)


def test_none_refuses_overrides():
    with pytest.raises(PresetError, match="only apply to quantising"):
        get_preset("none", bits=4)


@pytest.mark.parametrize("bits", [1, 7, 9])
def test_invalid_bits(bits):
    with pytest.raises(PresetError, match="--q-bits"):
        get_preset("q4", bits=bits)


@pytest.mark.parametrize("group", [16, 48, 256])
def test_invalid_group_size(group):
    with pytest.raises(PresetError, match="--q-group-size"):
        get_preset("q4", group_size=group)


def test_every_allowed_bits_and_group_accepted():
    for bits in (2, 3, 4, 5, 6, 8):
        for group in (32, 64, 128):
            assert get_preset("q4", bits=bits, group_size=group).name == f"q{bits}-g{group}"
