"""The ``compare`` command: convert several presets and measure each one."""

from __future__ import annotations

import json
import logging
import platform
import shutil
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import __version__
from .checkpoint import Checkpoint, read_checkpoint
from .convert import check_output, convert
from .errors import CheckpointError, OutputExistsError
from .estimate import (
    FitCheck,
    SizeEstimate,
    check_fit,
    estimate_exact,
    memory_budget,
    resolve_dtype,
)
from .evaluate import Measurement, load_eval_text, measure
from .presets import Preset, get_preset
from .report import fmt_bytes, fmt_params, markdown_table
from .routing import choose_route

log = logging.getLogger(__name__)

BASELINE = "none"
REPORT_FILES = ("report.md", "report.json")


@dataclass
class Outcome:
    preset: Preset
    estimate: SizeEstimate | None
    fit: FitCheck | None
    status: str = "measured"  # "measured", "skipped" or "failed"
    reason: str | None = None
    measurement: Measurement | None = None
    output: Path | None = None


@dataclass
class Comparison:
    source: str
    model_type: str
    parameters: int
    dtype: str | None
    eval_text: str
    settings: dict
    environment: dict
    outcomes: list[Outcome] = field(default_factory=list)

    @property
    def baseline(self) -> Measurement | None:
        for outcome in self.outcomes:
            if outcome.preset.name == BASELINE and outcome.measurement:
                return outcome.measurement
        return None

    @property
    def measured(self) -> list[Outcome]:
        return [o for o in self.outcomes if o.measurement is not None]


def compare(
    source: str,
    outdir: str | Path,
    preset_names: list[str],
    *,
    dtype: str | None = None,
    eval_text: str | Path | None = None,
    seq_len: int = 256,
    prompt_tokens: int = 512,
    generation_tokens: int = 128,
    keep: bool = True,
    force: bool = False,
    check_memory: bool = True,
    trust_remote_code: bool = False,
    revision: str | None = None,
) -> Comparison:
    ckpt = read_checkpoint(source, revision)
    route = choose_route(ckpt.config, "lm", trust_remote_code=trust_remote_code)
    if route.note:
        log.warning(route.note)
    if ckpt.local_path is None:
        ckpt = _download(ckpt.source, revision)
    dtype = resolve_dtype(dtype, ckpt)

    presets: list[Preset] = []
    for name in preset_names:
        preset = get_preset(name)
        if preset not in presets:
            presets.append(preset)

    outdir = Path(outdir).expanduser().resolve()
    _check_outdir(outdir, presets, ckpt, force)
    text_name, text = load_eval_text(eval_text)
    outdir.mkdir(parents=True, exist_ok=True)
    budget, total = memory_budget()

    comparison = Comparison(
        source=str(source),
        model_type=ckpt.model_type,
        parameters=ckpt.parameter_count,
        dtype=dtype,
        eval_text=text_name,
        settings={
            "seq_len": seq_len,
            "prompt_tokens": prompt_tokens,
            "generation_tokens": generation_tokens,
        },
        environment=_environment(budget, total),
    )

    for preset in presets:
        comparison.outcomes.append(
            _run_preset(
                ckpt,
                preset,
                outdir / preset.name,
                dtype=dtype,
                text=text,
                budget=budget,
                seq_len=seq_len,
                prompt_tokens=prompt_tokens,
                generation_tokens=generation_tokens,
                keep=keep,
                check_memory=check_memory,
                trust_remote_code=trust_remote_code,
                revision=revision,
            )
        )

    (outdir / "report.md").write_text(render_comparison(comparison))
    (outdir / "report.json").write_text(json.dumps(comparison_json(comparison), indent=2) + "\n")
    return comparison


def _check_outdir(outdir: Path, presets: list[Preset], ckpt: Checkpoint, force: bool) -> None:
    """Refuse up front, before any work, anything a run would wrongly replace."""
    taken = [p.name for p in presets if (outdir / p.name).exists()]
    taken += [name for name in REPORT_FILES if (outdir / name).exists()]
    if taken and not force:
        raise OutputExistsError(
            f"{outdir} already holds {', '.join(taken)}. "
            "Use --force to replace them, or choose another directory."
        )
    # The same checks convert makes, so that nothing is refused halfway through a run:
    # a preset directory may not be the source model, contain it, or be a non-model
    # directory.
    for preset in presets:
        check_output(outdir / preset.name, ckpt, force)


def _run_preset(
    ckpt: Checkpoint,
    preset: Preset,
    destination: Path,
    *,
    dtype: str | None,
    text: str,
    budget: int,
    seq_len: int,
    prompt_tokens: int,
    generation_tokens: int,
    keep: bool,
    check_memory: bool,
    trust_remote_code: bool,
    revision: str | None,
) -> Outcome:
    log.info("[%s] estimating size", preset.name)
    try:
        estimate = estimate_exact(
            ckpt.local_path, preset, dtype, trust_remote_code=trust_remote_code
        )
    except Exception as e:  # for example, a mixed recipe on a model it can't apply to
        log.debug("[%s] estimate failed", preset.name, exc_info=True)
        return Outcome(preset, None, None, status="skipped", reason=f"{type(e).__name__}: {e}")
    fit = check_fit(estimate.nbytes, budget)
    if check_memory and fit.verdict == "too big":
        return Outcome(
            preset,
            estimate,
            fit,
            status="skipped",
            reason=f"needs about {fmt_bytes(estimate.nbytes)}, more than the "
            f"{fmt_bytes(budget)} working set",
        )

    converted = False  # only a model this run wrote may be deleted
    try:
        log.info("[%s] converting", preset.name)
        convert(
            ckpt.local_path,
            destination,
            preset,
            dtype=dtype,
            backend="lm",
            force=True,  # the output directory was checked up front
            trust_remote_code=trust_remote_code,
            revision=revision,
            checkpoint=ckpt,
        )
        converted = True
        log.info("[%s] measuring", preset.name)
        measurement = measure(
            destination,
            preset.name,
            text,
            seq_len=seq_len,
            prompt_tokens=prompt_tokens,
            generation_tokens=generation_tokens,
            trust_remote_code=trust_remote_code,
        )
    except OutputExistsError:
        raise  # never expected after the up-front check; stop rather than guess
    except Exception as e:  # one preset failing should not lose the others' results
        log.error("[%s] failed: %s", preset.name, e)
        log.debug("[%s] traceback", preset.name, exc_info=True)
        if converted and not keep:
            shutil.rmtree(destination)
        return Outcome(preset, estimate, fit, status="failed", reason=f"{type(e).__name__}: {e}")

    if not keep:
        shutil.rmtree(destination)
    return Outcome(
        preset, estimate, fit, measurement=measurement, output=destination if keep else None
    )


def _download(repo_id: str, revision: str | None) -> Checkpoint:
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import DEFAULT_ALLOW_PATTERNS

    log.info("Downloading %s from the Hugging Face Hub", repo_id)
    try:
        path = snapshot_download(repo_id, revision=revision, allow_patterns=DEFAULT_ALLOW_PATTERNS)
    except Exception as e:  # network, auth and not-found errors all arrive here
        raise CheckpointError(f"Could not download {repo_id}: {e}") from e
    # Keep the repo id as the source, so reports and st2mlx.json name the model rather
    # than a cache path.
    return replace(read_checkpoint(path), source=repo_id)


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _environment(budget: int, total: int) -> dict:
    import mlx.core as mx

    return {
        "device": mx.device_info().get("device_name", platform.machine()),
        "memory_bytes": total,
        "working_set_bytes": budget,
        "python": platform.python_version(),
        "mlx": _package_version("mlx"),
        "mlx_lm": _package_version("mlx-lm"),
        "safetensorstomlx": __version__,
        "date": datetime.now(UTC).date().isoformat(),
    }


def _relative(value: float, base: float | None) -> str:
    if base is None or base == 0:
        return "n/a"
    return f"{(value / base - 1) * 100:+.1f}%"


def render_comparison(c: Comparison) -> str:
    env = c.environment
    base = c.baseline
    lines = [
        f"# Quantisation comparison: {c.source}",
        "",
        f"- Model: {c.model_type}, {fmt_params(c.parameters)} parameters, "
        f"converted from {c.dtype or 'its stored dtype'}",
        f"- Machine: {env['device']}, {fmt_bytes(env['memory_bytes'])} memory "
        f"({fmt_bytes(env['working_set_bytes'])} recommended working set)",
        f"- Software: mlx {env['mlx']}, mlx-lm {env['mlx_lm']}, "
        f"safetensorstomlx {env['safetensorstomlx']}, Python {env['python']}",
        f"- Date: {env['date']}",
        f"- Perplexity: {c.eval_text}, scored in windows of {c.settings['seq_len']} tokens",
        f"- Speed: a prompt of up to {c.settings['prompt_tokens']} tokens, then "
        f"{c.settings['generation_tokens']} generated tokens, greedy",
        "",
    ]
    rows = []
    for o in c.measured:
        m = o.measurement
        rows.append(
            [
                o.preset.name,
                fmt_bytes(m.nbytes),
                f"{m.bits_per_weight:.2f}",
                f"{m.perplexity:.3f} ± {m.perplexity_stderr:.3f}",
                "baseline"
                if m is base
                else _relative(m.perplexity, base.perplexity if base else None),
                f"{m.prompt_tps:.1f}",
                f"{m.generation_tps:.1f}",
                fmt_bytes(m.peak_memory),
            ]
        )
    if rows:
        lines.append(
            markdown_table(
                [
                    "Preset",
                    "Size",
                    "Bits/weight",
                    "Perplexity",
                    f"vs {BASELINE}",
                    "Prompt tok/s",
                    "Generation tok/s",
                    "Peak memory",
                ],
                rows,
                right={1, 2, 3, 4, 5, 6, 7},
            )
        )
    else:
        lines.append("No preset was measured.")
    others = [o for o in c.outcomes if o.measurement is None]
    if others:
        lines += ["", "Not measured:", ""]
        lines += [f"- {o.preset.name}: {o.status}, {o.reason}" for o in others]
    lines += [
        "",
        "Perplexity on a short sample is a relative signal: compare presets with each other, "
        "not with published figures. A difference smaller than the ± standard error is not "
        "meaningful. Speeds vary from run to run; repeat the comparison before relying on "
        "small differences.",
        "",
    ]
    return "\n".join(lines)


def comparison_json(c: Comparison) -> dict:
    def outcome(o: Outcome) -> dict:
        m = o.measurement
        return {
            "preset": o.preset.name,
            "description": o.preset.description,
            "status": o.status,
            "reason": o.reason,
            "estimated_bytes": o.estimate.nbytes if o.estimate else None,
            "fit": o.fit.verdict if o.fit else None,
            "output": str(o.output) if o.output else None,
            "measurement": None
            if m is None
            else {
                "bytes": m.nbytes,
                "bits_per_weight": m.bits_per_weight,
                "perplexity": m.perplexity,
                "perplexity_stderr": m.perplexity_stderr,
                "eval_tokens": m.eval_tokens,
                "prompt_tokens": m.prompt_tokens,
                "prompt_tps": m.prompt_tps,
                "generation_tokens": m.generation_tokens,
                "generation_tps": m.generation_tps,
                "peak_memory_bytes": m.peak_memory,
                "load_seconds": m.load_seconds,
            },
        }

    return {
        "source": c.source,
        "model_type": c.model_type,
        "parameters": c.parameters,
        "dtype": c.dtype,
        "eval_text": c.eval_text,
        "settings": c.settings,
        "environment": c.environment,
        "outcomes": [outcome(o) for o in c.outcomes],
    }
