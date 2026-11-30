"""Decide whether mlx-lm or mlx-vlm should convert a model, from its config alone."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from enum import StrEnum

from .errors import RemoteCodeError, UnsupportedModelError


class Backend(StrEnum):
    LM = "mlx-lm"
    VLM = "mlx-vlm"


# Keys whose presence in config.json marks a model with inputs other than text.
MULTIMODAL_KEYS = ("vision_config", "audio_config", "speech_config", "thinker_config")

# Model types with no MLX implementation, and what to use instead.
KNOWN_ALTERNATIVES = {
    "qwen2_5_omni": (
        "Qwen2.5-Omni has no MLX implementation. Qwen3-Omni (model type qwen3_omni_moe) "
        "is supported by mlx-vlm."
    ),
}

VLM_INSTALL_HINT = "pip install 'safetensorstomlx[vlm]'"


@dataclass(frozen=True)
class Route:
    backend: Backend
    model_type: str
    multimodal: bool
    text_only: bool  # a multimodal model going to mlx-lm keeps only its text weights
    note: str | None = None


def is_multimodal(config: dict) -> bool:
    return any(key in config for key in MULTIMODAL_KEYS)


def mlx_lm_supports(config: dict) -> bool:
    # mlx-lm's own lookup is the source of truth: it applies its remapping table
    # (for example mistral to llama) before importing the model module.
    from mlx_lm.utils import _get_classes

    if any(c in str(config.get("model_type", "")) for c in "./\\"):
        return False  # not a module name, so not something to look up and import
    try:
        _get_classes(config)
    except (ValueError, KeyError):
        return False
    return True


def mlx_vlm_installed() -> bool:
    return importlib.util.find_spec("mlx_vlm") is not None


def mlx_vlm_supports(config: dict) -> bool:
    if not mlx_vlm_installed():
        return False
    from mlx_vlm.utils import get_model_type

    model_type = get_model_type(config)
    if model_type is None or not model_type.isidentifier():
        return False  # not a module name, so not something to look up and import
    return importlib.util.find_spec(f"mlx_vlm.models.{model_type}") is not None


def check_remote_code(config: dict, trust_remote_code: bool) -> None:
    """Refuse checkpoints that ask to run their own Python file, unless trusted.

    mlx-lm already refuses these by default; mlx-vlm runs them whenever config.json
    names a ``model_file``, so the check is made here for both backends.
    """
    model_file = config.get("model_file")
    if model_file and not trust_remote_code:
        raise RemoteCodeError(
            f"This checkpoint's config.json asks to run its own Python file ({model_file!r}) "
            "to build the model. That is refused by default. Re-run with "
            "--trust-remote-code only if you trust the source."
        )


def choose_route(
    config: dict, requested: str = "auto", *, trust_remote_code: bool = False
) -> Route:
    """Pick the backend for a model. ``requested`` is "auto", "lm" or "vlm"."""
    check_remote_code(config, trust_remote_code)
    model_type = str(config.get("model_type", "")).lower()
    if not model_type:
        raise UnsupportedModelError("config.json has no model_type, so the model can't be routed.")
    multimodal = is_multimodal(config)

    if requested == "lm":
        if not mlx_lm_supports(config):
            raise UnsupportedModelError(_unsupported(model_type, checked="mlx-lm"))
        note = "Only the text part of this multimodal model is converted." if multimodal else None
        return Route(Backend.LM, model_type, multimodal, text_only=multimodal, note=note)

    if requested == "vlm":
        if not mlx_vlm_installed():
            raise UnsupportedModelError(
                f"mlx-vlm is not installed. Install it with: {VLM_INSTALL_HINT}"
            )
        if not mlx_vlm_supports(config):
            raise UnsupportedModelError(_unsupported(model_type, checked="mlx-vlm"))
        return Route(Backend.VLM, model_type, multimodal, text_only=False)

    if requested != "auto":
        raise ValueError(f"requested must be 'auto', 'lm' or 'vlm', not {requested!r}")

    vlm_ok = mlx_vlm_supports(config)
    if multimodal and vlm_ok:
        return Route(Backend.VLM, model_type, multimodal, text_only=False)
    if mlx_lm_supports(config):
        note = None
        if multimodal:
            if mlx_vlm_installed():
                note = (
                    "mlx-vlm does not support this model type, so only its text part is "
                    "converted (with mlx-lm)."
                )
            else:
                note = (
                    "This is a multimodal model and mlx-vlm is not installed, so only its "
                    f"text part is converted. To keep the rest: {VLM_INSTALL_HINT}"
                )
        return Route(Backend.LM, model_type, multimodal, text_only=multimodal, note=note)
    if vlm_ok:
        return Route(Backend.VLM, model_type, multimodal, text_only=False)
    checked = "mlx-lm or mlx-vlm" if mlx_vlm_installed() else "mlx-lm (mlx-vlm is not installed)"
    raise UnsupportedModelError(_unsupported(model_type, checked=checked))


def _unsupported(model_type: str, *, checked: str) -> str:
    message = f"Model type {model_type!r} is not supported by {checked}."
    alternative = KNOWN_ALTERNATIVES.get(model_type)
    if alternative:
        message += f" {alternative}"
    return message
