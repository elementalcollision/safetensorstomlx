"""The ``inspect`` command: sizes per preset and whether each fits, without converting."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .checkpoint import Checkpoint, read_checkpoint
from .errors import RemoteCodeError, UnsupportedModelError
from .estimate import (
    FIT_HEADROOM,
    FitCheck,
    SizeEstimate,
    check_fit,
    estimate_exact,
    estimate_from_headers,
    memory_budget,
    resolve_dtype,
)
from .presets import Preset, get_preset
from .report import fmt_bytes, fmt_params, text_table
from .routing import Backend, Route, choose_route

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlanRow:
    preset: Preset
    estimate: SizeEstimate | None
    fit: FitCheck | None
    error: str | None = None


@dataclass(frozen=True)
class ModelPlan:
    checkpoint: Checkpoint
    route: Route | None
    route_error: str | None
    dtype: str | None
    exact: bool
    rows: tuple[PlanRow, ...]
    budget: int
    total_memory: int


def plan_model(
    source: str,
    preset_names: list[str],
    *,
    dtype: str | None = None,
    backend: str = "auto",
    headers_only: bool = False,
    trust_remote_code: bool = False,
    revision: str | None = None,
) -> ModelPlan:
    ckpt = read_checkpoint(source, revision)
    route: Route | None = None
    route_error = None
    try:
        route = choose_route(ckpt.config, backend, trust_remote_code=trust_remote_code)
    except (UnsupportedModelError, RemoteCodeError) as e:
        route_error = str(e)
    dtype = resolve_dtype(dtype, ckpt)
    exact = (
        not headers_only
        and ckpt.local_path is not None
        and route is not None
        and route.backend is Backend.LM
    )
    text_only = route.text_only if route else False
    vlm = route is not None and route.backend is Backend.VLM
    budget, total = memory_budget()

    rows = []
    for name in preset_names:
        preset = get_preset(name)
        try:
            if exact:
                estimate = estimate_exact(
                    ckpt.local_path, preset, dtype, trust_remote_code=trust_remote_code
                )
            else:
                estimate = estimate_from_headers(
                    ckpt, preset, dtype, text_only=text_only, high_bit_embeddings=vlm
                )
        except Exception as e:  # one preset that can't be built shouldn't hide the others
            log.debug("estimate for %s failed", preset.name, exc_info=True)
            rows.append(PlanRow(preset, None, None, error=f"{type(e).__name__}: {e}"))
            continue
        rows.append(PlanRow(preset, estimate, check_fit(estimate.nbytes, budget)))
    return ModelPlan(ckpt, route, route_error, dtype, exact, tuple(rows), budget, total)


def render_plan(plan: ModelPlan) -> str:
    ckpt = plan.checkpoint
    lines = [
        f"Model      {ckpt.source}",
        f"Type       {ckpt.model_type or 'unknown'}, {fmt_params(ckpt.parameter_count)} "
        f"parameters, {ckpt.source_dtype or 'no float'} weights, {fmt_bytes(ckpt.nbytes)}",
    ]
    if plan.route:
        lines.append(f"Backend    {plan.route.backend.value}")
        if plan.route.note:
            lines.append(f"Note       {plan.route.note}")
    else:
        lines.append(f"Backend    none: {plan.route_error}")
    if ckpt.is_quantized and not plan.exact:
        lines.append(
            "Note       The source is already quantised; these estimates assume it is not."
        )
    lines.append(
        f"Memory     {fmt_bytes(plan.budget)} recommended working set "
        f"of {fmt_bytes(plan.total_memory)}"
    )
    lines.append(
        "Estimates  exact (mlx-lm quantised the model lazily; no weights were loaded)"
        if plan.exact
        else "Estimates  approximate (from safetensors headers)"
    )
    lines.append("")

    rows = []
    for row in plan.rows:
        if row.estimate is None:
            rows.append([row.preset.name, "n/a", "", "", row.error or ""])
            continue
        size = fmt_bytes(row.estimate.nbytes)
        rows.append(
            [
                row.preset.name,
                size if plan.exact else f"~{size}",
                f"{row.estimate.bits_per_weight:.2f}",
                row.fit.verdict,
                row.preset.description,
            ]
        )
    lines.append(
        text_table(["Preset", "Size", "Bits/weight", "Fits", "Description"], rows, right={1, 2})
    )
    lines.append("")
    lines.append(
        f"fits: the weights take at most {FIT_HEADROOM:.0%} of the working set. tight: "
        f"{FIT_HEADROOM:.0%}-100%, may run with short contexts. too big: over the working set."
    )
    return "\n".join(lines)


def plan_json(plan: ModelPlan) -> dict:
    ckpt = plan.checkpoint
    return {
        "source": ckpt.source,
        "model_type": ckpt.model_type,
        "parameters": ckpt.parameter_count,
        "source_dtype": ckpt.source_dtype,
        "source_bytes": ckpt.nbytes,
        "backend": plan.route.backend.value if plan.route else None,
        "route_error": plan.route_error,
        "note": plan.route.note if plan.route else None,
        "dtype": plan.dtype,
        "exact": plan.exact,
        "memory_budget_bytes": plan.budget,
        "memory_total_bytes": plan.total_memory,
        "presets": [
            {
                "name": row.preset.name,
                "description": row.preset.description,
                "bytes": row.estimate.nbytes if row.estimate else None,
                "bits_per_weight": row.estimate.bits_per_weight if row.estimate else None,
                "fit": row.fit.verdict if row.fit else None,
                "error": row.error,
            }
            for row in plan.rows
        ],
    }
