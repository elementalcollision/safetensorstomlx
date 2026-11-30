"""Measure a converted model: perplexity on a text sample, speed and peak memory."""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from .errors import EvaluationError

DEFAULT_EVAL_TEXT = "data/eval_text.txt"


@dataclass(frozen=True)
class Measurement:
    preset: str
    nbytes: int  # weight files on disk
    bits_per_weight: float
    perplexity: float
    perplexity_stderr: float
    eval_tokens: int
    prompt_tokens: int
    prompt_tps: float
    generation_tokens: int
    generation_tps: float
    peak_memory: int  # bytes
    load_seconds: float


def load_eval_text(path: str | Path | None = None) -> tuple[str, str]:
    """Return (name, text): the given file, or the sample text shipped with the package."""
    if path is not None:
        path = Path(path)
        try:
            return path.name, path.read_text(encoding="utf-8")
        except OSError as e:
            raise EvaluationError(f"Could not read the evaluation text {path}: {e}") from e
    text = resources.files("safetensorstomlx").joinpath(DEFAULT_EVAL_TEXT).read_text("utf-8")
    return "built-in sample", text


def perplexity(model, tokens: list[int], seq_len: int, batch_size: int = 4):
    """Perplexity over non-overlapping windows of ``seq_len`` predicted tokens.

    Returns (perplexity, standard error of the perplexity, tokens scored).
    """
    import mlx.core as mx
    import mlx.nn as nn

    if len(tokens) < 2:
        raise EvaluationError("The evaluation text is too short: it has fewer than 2 tokens.")
    seq_len = max(1, min(seq_len, len(tokens) - 1))
    windows = (len(tokens) - 1) // seq_len
    data = mx.array([tokens[i * seq_len : i * seq_len + seq_len + 1] for i in range(windows)])

    losses = []
    for start in range(0, windows, batch_size):
        batch = data[start : start + batch_size]
        logits = model(batch[:, :-1]).astype(mx.float32)
        loss = nn.losses.cross_entropy(logits, batch[:, 1:], reduction="none")
        mx.eval(loss)
        losses.append(loss.flatten())
    all_losses = mx.concatenate(losses)
    count = all_losses.size
    mean = all_losses.mean().item()
    if not math.isfinite(mean):
        raise EvaluationError("The model produced non-finite losses on the evaluation text.")
    ppl = math.exp(mean)
    std = mx.sqrt(mx.var(all_losses, ddof=1)).item() if count > 1 else 0.0
    return ppl, ppl * std / math.sqrt(count), count


def generation_speed(model, tokenizer, prompt: list[int], max_tokens: int):
    """Greedy generation from ``prompt``. Returns (prompt tok/s, generation tok/s, tokens)."""
    from mlx_lm.generate import stream_generate

    if not prompt:
        raise EvaluationError("The speed test needs at least one prompt token.")
    # Warm up with the same prompt first, so that compiling the kernels for this prompt
    # length is not counted in the timings.
    for _ in stream_generate(model, tokenizer, prompt, max_tokens=4):
        pass
    last = None
    for response in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens):
        last = response
    if last is None:
        raise EvaluationError("Generation produced no output.")
    return last.prompt_tps, last.generation_tps, last.generation_tokens


def measure(
    model_dir: str | Path,
    preset: str,
    text: str,
    *,
    seq_len: int = 256,
    max_eval_tokens: int = 16384,
    prompt_tokens: int = 512,
    generation_tokens: int = 128,
    trust_remote_code: bool = False,
) -> Measurement:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.utils import compute_bits_per_weight

    model_dir = Path(model_dir)
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()

    start = time.perf_counter()
    model, tokenizer = load(
        str(model_dir),
        tokenizer_config={"trust_remote_code": trust_remote_code},
        trust_remote_code=trust_remote_code,
    )
    load_seconds = time.perf_counter() - start
    try:
        tokens = tokenizer.encode(text)[: max_eval_tokens + 1]
        ppl, stderr, scored = perplexity(model, tokens, seq_len)
        prompt = tokens[:prompt_tokens]
        prompt_tps, generation_tps, generated = generation_speed(
            model, tokenizer, prompt, generation_tokens
        )
        bits_per_weight = compute_bits_per_weight(model)
        peak = mx.get_peak_memory()
    finally:
        del model
        gc.collect()
        mx.clear_cache()

    nbytes = sum(f.stat().st_size for f in model_dir.glob("*.safetensors"))
    return Measurement(
        preset=preset,
        nbytes=nbytes,
        bits_per_weight=bits_per_weight,
        perplexity=ppl,
        perplexity_stderr=stderr,
        eval_tokens=scored,
        prompt_tokens=len(prompt),
        prompt_tps=prompt_tps,
        generation_tokens=generated,
        generation_tps=generation_tps,
        peak_memory=peak,
        load_seconds=load_seconds,
    )
