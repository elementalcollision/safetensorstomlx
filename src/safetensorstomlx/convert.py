"""Convert a checkpoint with mlx-lm or mlx-vlm, safely and with a record of how."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import __version__
from .checkpoint import Checkpoint, read_checkpoint
from .errors import ConversionError, InsufficientDiskError, OutputExistsError, St2MlxError
from .estimate import check_fit, estimate_from_headers, free_disk_bytes, resolve_dtype
from .presets import Preset
from .report import fmt_bytes
from .routing import Backend, Route, choose_route

log = logging.getLogger(__name__)

PROVENANCE_FILE = "st2mlx.json"

# Extra free space required beyond the estimated weights: config, tokenizer and slack.
DISK_MARGIN = 1.05
DISK_FIXED_MARGIN = 256 * 1024 * 1024


@dataclass(frozen=True)
class ConversionResult:
    output: Path
    preset: str
    backend: str
    dtype: str | None
    nbytes: int  # size of the weight files on disk
    seconds: float


def convert(
    source: str | Path,
    output: str | Path,
    preset: Preset,
    *,
    dtype: str | None = None,
    backend: str = "auto",
    force: bool = False,
    upload_repo: str | None = None,
    trust_remote_code: bool = False,
    revision: str | None = None,
    checkpoint: Checkpoint | None = None,
) -> ConversionResult:
    """Convert ``source`` to an MLX model directory at ``output``.

    The conversion writes to a hidden staging directory beside ``output`` and is renamed
    into place only when it is complete, so a failed conversion leaves nothing behind.
    An existing output (with ``force``) is moved aside first and restored if the new one
    cannot be put in its place.
    """
    ckpt = checkpoint or read_checkpoint(source, revision)
    route = choose_route(ckpt.config, backend, trust_remote_code=trust_remote_code)
    if route.note:
        log.warning(route.note)
    if upload_repo and route.backend is not Backend.LM:
        raise St2MlxError(
            "--upload-repo is only supported for mlx-lm models. Upload the output folder "
            "with `hf upload` instead."
        )
    if route.backend is Backend.VLM and preset.recipe and preset.group_size != 64:
        raise St2MlxError(
            "mlx-vlm's mixed recipes always use group size 64, so --q-group-size cannot be "
            "changed for this model."
        )
    dtype = resolve_dtype(dtype, ckpt)
    output = Path(output).expanduser().resolve()
    check_output(output, ckpt, force)

    estimate = estimate_from_headers(
        ckpt,
        preset,
        dtype,
        text_only=route.text_only,
        high_bit_embeddings=route.backend is Backend.VLM,
    )
    needed = int(estimate.nbytes * DISK_MARGIN) + DISK_FIXED_MARGIN
    free = free_disk_bytes(output.parent)
    if free < needed:
        raise InsufficientDiskError(
            f"The converted model needs about {fmt_bytes(needed)} but only "
            f"{fmt_bytes(free)} is free on the volume holding {output.parent}."
        )
    fit = check_fit(estimate.nbytes)
    if fit.verdict != "fits":
        log.warning(
            "The converted weights (about %s) are %s for this Mac's %s working set; "
            "the model may not run here.",
            fmt_bytes(estimate.nbytes),
            "close to the limit" if fit.verdict == "tight" else "too big",
            fmt_bytes(fit.budget),
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    # A fresh, uniquely named staging directory on the same volume as the output, so the
    # final rename is atomic. The backends refuse to write into an existing directory,
    # so they write to a "model" subdirectory inside it.
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.", suffix=".partial", dir=output.parent)
    )
    built = staging / "model"

    hf_path = str(ckpt.local_path) if ckpt.local_path else str(source)
    start = time.perf_counter()
    try:
        _run_backend(route, hf_path, built, preset, dtype, revision, trust_remote_code)
        _write_provenance(built, ckpt, preset, dtype, route, revision)
        _replace(built, output, staging)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    seconds = time.perf_counter() - start

    if upload_repo:
        from mlx_lm.utils import upload_to_hub

        upload_to_hub(str(output), upload_repo)

    nbytes = sum(f.stat().st_size for f in output.glob("*.safetensors"))
    return ConversionResult(output, preset.name, route.backend.value, dtype, nbytes, seconds)


def _replace(built: Path, output: Path, staging: Path) -> None:
    """Put ``built`` at ``output``. An existing output is moved into ``staging`` first and
    moved back if the new one cannot take its place."""
    if not output.exists():
        built.rename(output)
        return
    previous = staging / "previous"
    output.rename(previous)
    try:
        built.rename(output)
    except BaseException:
        previous.rename(output)
        raise


def check_output(output: Path, ckpt: Checkpoint, force: bool) -> None:
    """Refuse an output that is the source, contains it, or may not be replaced."""
    if ckpt.local_path is not None:
        source = ckpt.local_path.resolve()
        if output == source or output in source.parents:
            raise OutputExistsError(
                f"The output {output} would replace the source model. Choose another path."
            )
    if not output.exists():
        return
    if not force:
        raise OutputExistsError(f"{output} already exists. Use --force to replace it.")
    if not output.is_dir():
        raise OutputExistsError(f"{output} exists and is not a directory.")
    if any(output.iterdir()) and not (output / "config.json").exists():
        raise OutputExistsError(
            f"{output} is not empty and does not look like a model directory, "
            "so it will not be replaced."
        )


def _run_backend(
    route: Route,
    hf_path: str,
    destination: Path,
    preset: Preset,
    dtype: str | None,
    revision: str | None,
    trust_remote_code: bool,
) -> None:
    # The backends report problems with the model or the options (an unsupported model
    # type, a recipe that does not apply) as ValueError; show those as plain errors.
    try:
        _call_backend(route, hf_path, destination, preset, dtype, revision, trust_remote_code)
    except ValueError as e:
        raise ConversionError(f"{route.backend.value} could not convert the model: {e}") from e


def _call_backend(
    route: Route,
    hf_path: str,
    destination: Path,
    preset: Preset,
    dtype: str | None,
    revision: str | None,
    trust_remote_code: bool,
) -> None:
    if route.backend is Backend.LM:
        from mlx_lm.convert import convert as lm_convert

        lm_convert(
            hf_path=hf_path,
            mlx_path=str(destination),
            quantize=preset.quantize,
            q_group_size=preset.group_size,
            q_bits=preset.bits,
            q_mode=preset.mode,
            dtype=dtype,
            revision=revision,
            quant_predicate=preset.recipe,
            trust_remote_code=trust_remote_code,
        )
        return

    from mlx_vlm.convert import convert as vlm_convert

    kwargs = {
        "hf_path": hf_path,
        "mlx_path": str(destination),
        "quantize": preset.quantize,
        "q_mode": preset.mode,
        "dtype": dtype,
        "revision": revision,
        # mlx-vlm trusts remote code by default; pass the user's choice explicitly.
        "trust_remote_code": trust_remote_code,
        "quant_predicate": preset.recipe,
    }
    if preset.quantize:
        kwargs.update(q_group_size=preset.group_size, q_bits=preset.bits)
    vlm_convert(**kwargs)


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _write_provenance(
    directory: Path,
    ckpt: Checkpoint,
    preset: Preset,
    dtype: str | None,
    route: Route,
    revision: str | None,
) -> None:
    record = {
        "tool": "safetensorstomlx",
        "tool_version": __version__,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": ckpt.source,
        "revision": revision,
        "model_type": ckpt.model_type,
        "backend": route.backend.value,
        "text_only": route.text_only,
        "dtype": dtype,
        "preset": asdict(preset),
        "versions": {name: _package_version(name) for name in ("mlx", "mlx-lm", "mlx-vlm")},
    }
    (directory / PROVENANCE_FILE).write_text(json.dumps(record, indent=2) + "\n")
