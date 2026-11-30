"""The ``st2mlx`` command line."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from . import __version__
from .errors import St2MlxError
from .estimate import CONVERSION_DTYPES
from .presets import DEFAULT_COMPARE_PRESETS, DEFAULT_PRESET, PRESETS, get_preset
from .report import fmt_bytes, text_table

log = logging.getLogger("safetensorstomlx")


def _preset_list(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(PRESETS)
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [n for n in names if n not in PRESETS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown preset(s) {', '.join(unknown)}; run `st2mlx presets` to list them"
        )
    if not names:
        raise argparse.ArgumentTypeError("give at least one preset")
    return names


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _add_source(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("model", help="a local model directory, or a Hugging Face repo id")
    parser.add_argument("--revision", help="branch, tag or commit of a Hub repo")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="allow the checkpoint to run its own Python code (off by default)",
    )
    parser.add_argument(
        "--dtype",
        choices=CONVERSION_DTYPES,
        help="dtype for weights that are not quantised (default: the source's dtype)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="st2mlx",
        description="Plan, convert and compare quantised MLX models from Hugging Face "
        "safetensors checkpoints.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logging")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    inspect = commands.add_parser(
        "inspect",
        help="estimate each preset's size and whether it fits in memory, without converting",
    )
    _add_source(inspect)
    inspect.add_argument(
        "--presets",
        type=_preset_list,
        default=list(PRESETS),
        help="comma-separated presets, or 'all' (default: all)",
    )
    inspect.add_argument("--backend", choices=("auto", "lm", "vlm"), default="auto")
    inspect.add_argument(
        "--headers-only",
        action="store_true",
        help="estimate from safetensors headers only, without building the model",
    )
    inspect.add_argument("--json", action="store_true", help="print JSON instead of a table")
    inspect.set_defaults(func=cmd_inspect)

    conv = commands.add_parser("convert", help="convert a model with one preset")
    _add_source(conv)
    conv.add_argument("-o", "--output", required=True, help="output model directory")
    conv.add_argument(
        "-p",
        "--preset",
        default=DEFAULT_PRESET,
        help=f"quantisation preset (default: {DEFAULT_PRESET}); see `st2mlx presets`",
    )
    conv.add_argument("--q-bits", type=int, help="change the bit width of an affine preset")
    conv.add_argument("--q-group-size", type=int, help="change the group size of an affine preset")
    conv.add_argument("--backend", choices=("auto", "lm", "vlm"), default="auto")
    conv.add_argument("--force", action="store_true", help="replace an existing output directory")
    conv.add_argument("--upload-repo", help="upload the result to this Hugging Face repo")
    conv.set_defaults(func=cmd_convert)

    comp = commands.add_parser(
        "compare", help="convert several presets and compare their quality, speed and memory"
    )
    _add_source(comp)
    comp.add_argument("-o", "--output", required=True, help="directory for models and the report")
    comp.add_argument(
        "--presets",
        type=_preset_list,
        default=list(DEFAULT_COMPARE_PRESETS),
        help=f"comma-separated presets (default: {','.join(DEFAULT_COMPARE_PRESETS)})",
    )
    comp.add_argument("--eval-text", help="text file for perplexity (default: a built-in sample)")
    comp.add_argument("--seq-len", type=_positive_int, default=256, help="perplexity window")
    comp.add_argument("--prompt-tokens", type=_positive_int, default=512)
    comp.add_argument("--gen-tokens", type=_positive_int, default=128)
    comp.add_argument(
        "--discard", action="store_true", help="delete each converted model after measuring it"
    )
    comp.add_argument("--force", action="store_true", help="replace earlier results in --output")
    comp.add_argument(
        "--no-memory-check",
        action="store_true",
        help="also try presets estimated to be too big for this Mac's memory",
    )
    comp.set_defaults(func=cmd_compare)

    presets = commands.add_parser("presets", help="list the quantisation presets")
    presets.set_defaults(func=cmd_presets)
    return parser


def cmd_inspect(args: argparse.Namespace) -> int:
    from .plan import plan_json, plan_model, render_plan

    plan = plan_model(
        args.model,
        args.presets,
        dtype=args.dtype,
        backend=args.backend,
        headers_only=args.headers_only,
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
    )
    print(json.dumps(plan_json(plan), indent=2) if args.json else render_plan(plan))
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    from .convert import convert

    preset = get_preset(args.preset, bits=args.q_bits, group_size=args.q_group_size)
    result = convert(
        args.model,
        args.output,
        preset,
        dtype=args.dtype,
        backend=args.backend,
        force=args.force,
        upload_repo=args.upload_repo,
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
    )
    print(
        f"Wrote {result.output} with {result.backend} in {result.seconds:.1f} s: "
        f"preset {result.preset}, {fmt_bytes(result.nbytes)} of weights."
    )
    runner = "mlx_lm.generate" if result.backend == "mlx-lm" else "mlx_vlm.generate"
    print(f"Try it: {runner} --model {result.output} --prompt 'Hello'")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from .compare import compare, render_comparison

    comparison = compare(
        args.model,
        args.output,
        args.presets,
        dtype=args.dtype,
        eval_text=args.eval_text,
        seq_len=args.seq_len,
        prompt_tokens=args.prompt_tokens,
        generation_tokens=args.gen_tokens,
        keep=not args.discard,
        force=args.force,
        check_memory=not args.no_memory_check,
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
    )
    print(render_comparison(comparison))
    print(f"Report written to {args.output}/report.md and report.json.")
    return 0 if comparison.measured else 1


def cmd_presets(args: argparse.Namespace) -> int:
    rows = [
        [
            p.name,
            p.mode if p.quantize else "-",
            str(p.bits or "-"),
            str(p.group_size or "-"),
            p.description,
        ]
        for p in PRESETS.values()
    ]
    print(text_table(["Preset", "Mode", "Bits", "Group", "Description"], rows, right={2, 3}))
    return 0


class _StderrHandler(logging.StreamHandler):
    """Writes to whatever ``sys.stderr`` is at the time, so redirection keeps working."""

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, _value) -> None:
        pass


def _configure_logging(verbose: bool) -> None:
    # Only this tool's own logger is turned up. Other libraries keep the default
    # (warnings and above): at INFO the Hub client logs every request, including
    # signed download URLs.
    log.setLevel(logging.DEBUG if verbose else logging.INFO)
    if not any(isinstance(h, _StderrHandler) for h in log.handlers):
        handler = _StderrHandler()
        handler.setFormatter(logging.Formatter("st2mlx: %(message)s"))
        log.addHandler(handler)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    try:
        return args.func(args)
    except (St2MlxError, OSError) as e:  # expected failures, and file-system errors
        print(f"st2mlx: error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("st2mlx: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
