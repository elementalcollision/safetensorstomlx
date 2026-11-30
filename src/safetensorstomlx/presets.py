"""Named quantisation presets that map onto mlx-lm's convert options."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .errors import PresetError

AFFINE_BITS = (2, 3, 4, 5, 6, 8)
AFFINE_GROUP_SIZES = (32, 64, 128)


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    quantize: bool = False
    mode: str = "affine"
    bits: int | None = None
    group_size: int | None = None
    recipe: str | None = None  # an mlx-lm mixed-precision recipe, such as "mixed_3_6"

    @property
    def recipe_bits(self) -> tuple[int, int] | None:
        """The (low, high) bit widths of a mixed recipe."""
        if self.recipe is None:
            return None
        _, low, high = self.recipe.split("_")
        return int(low), int(high)


def _affine(bits: int) -> Preset:
    return Preset(f"q{bits}", f"{bits}-bit affine, group size 64", True, "affine", bits, 64)


def _mixed(low: int, high: int) -> Preset:
    return Preset(
        f"mixed_{low}_{high}",
        f"{low}-bit, {high}-bit for sensitive layers (Q4_K_M-style), group size 64",
        True,
        "affine",
        low,
        64,
        recipe=f"mixed_{low}_{high}",
    )


PRESETS: dict[str, Preset] = {
    p.name: p
    for p in (
        Preset("none", "No quantisation: keep the source dtype, or the --dtype given"),
        _affine(8),
        _affine(6),
        _affine(5),
        _affine(4),
        _affine(3),
        Preset("mxfp8", "8-bit microscaling float (MXFP8), group size 32", True, "mxfp8", 8, 32),
        Preset("mxfp4", "4-bit microscaling float (MXFP4), group size 32", True, "mxfp4", 4, 32),
        Preset("nvfp4", "4-bit NVIDIA float (NVFP4), group size 16", True, "nvfp4", 4, 16),
        _mixed(2, 6),
        _mixed(3, 4),
        _mixed(3, 6),
        _mixed(4, 6),
    )
}

DEFAULT_PRESET = "q4"
DEFAULT_COMPARE_PRESETS = ("none", "q8", "q6", "q4", "mixed_3_6")


def get_preset(name: str, *, bits: int | None = None, group_size: int | None = None) -> Preset:
    """Look up a preset, optionally changing its bit width or group size.

    Only affine presets can be changed: the microscaling formats fix both values, and a
    mixed recipe fixes its own bit widths (its group size can still change).
    """
    try:
        preset = PRESETS[name]
    except KeyError:
        raise PresetError(f"Unknown preset {name!r}. Choose from: {', '.join(PRESETS)}.") from None
    if bits is None and group_size is None:
        return preset
    if not preset.quantize:
        raise PresetError("--q-bits and --q-group-size only apply to quantising presets.")
    if preset.mode != "affine":
        raise PresetError(
            f"{preset.name} is a fixed format; its bit width and group size cannot change."
        )
    if bits is not None and preset.recipe:
        raise PresetError(
            f"{preset.name} sets its own bit widths; only --q-group-size can be changed."
        )
    if bits is not None and bits not in AFFINE_BITS:
        raise PresetError(f"--q-bits must be one of {', '.join(map(str, AFFINE_BITS))}.")
    if group_size is not None and group_size not in AFFINE_GROUP_SIZES:
        raise PresetError(
            f"--q-group-size must be one of {', '.join(map(str, AFFINE_GROUP_SIZES))}."
        )

    new_bits = bits if bits is not None else preset.bits
    new_group = group_size if group_size is not None else preset.group_size
    if preset.recipe:
        new_name = f"{preset.recipe}-g{new_group}"
        description = preset.description.replace("group size 64", f"group size {new_group}")
    else:
        new_name = f"q{new_bits}-g{new_group}"
        description = f"{new_bits}-bit affine, group size {new_group}"
    return replace(
        preset, name=new_name, description=description, bits=new_bits, group_size=new_group
    )
