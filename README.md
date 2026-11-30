# safetensorstomlx

Plan, convert and compare quantised [MLX](https://github.com/ml-explore/mlx) models from Hugging Face safetensors checkpoints on Apple Silicon.

`st2mlx` is a thin layer over [mlx-lm](https://github.com/ml-explore/mlx-lm) and [mlx-vlm](https://github.com/Blaizzy/mlx-vlm). Those libraries do the conversion itself. This tool answers the questions around it:

- **Will this model fit on my Mac, and at which quantisation?** `st2mlx inspect` reports the size of every preset and whether it fits in this Mac's GPU memory budget. It does this before you convert anything, and for a Hub repo before you download the weights.
- **Which library should convert it?** `st2mlx convert` sends text models to mlx-lm and vision or audio models to mlx-vlm, based on the model's `config.json`.
- **Which quantisation should I use?** `st2mlx compare` converts several presets. For each one it measures perplexity, prompt and generation speed, and peak memory, then writes a Markdown and JSON report.

> Version 0.1 (April 2025) was a set of scripts that wrote a custom `.mlx` file format. Nothing else could load that format, and it no longer works with current MLX. Version 0.2 replaces it completely. The old scripts remain in the git history.

## Requirements

- A Mac with Apple Silicon, running macOS 14 or later
- Python 3.11 or later

## Install

The package is not on PyPI. Install it from GitHub:

```bash
uv tool install "git+https://github.com/elementalcollision/safetensorstomlx"
```

or with pip:

```bash
pip install "git+https://github.com/elementalcollision/safetensorstomlx"
```

To convert vision and audio models as well, install the `vlm` extra. It adds mlx-vlm:

```bash
pip install "safetensorstomlx[vlm] @ git+https://github.com/elementalcollision/safetensorstomlx"
```

## Usage

`MODEL` is either a local model directory or a Hugging Face repo id such as `Qwen/Qwen2.5-7B-Instruct`.

### Inspect: sizes and fit, without converting

```bash
st2mlx inspect MODEL
st2mlx inspect MODEL --presets q8,q4,mixed_3_6 --json
```

For each preset, inspect shows:

- the converted size;
- the bits per weight;
- whether the weights fit in the Mac's recommended GPU working set.

The fit check has three outcomes:

| Verdict | Meaning |
|---|---|
| fits | The weights take at most 80% of the working set. |
| tight | The weights take 80% to 100%. The model may run, but only with short contexts. |
| too big | The weights need more than the working set. |

The estimates come in two kinds:

- **Exact.** This applies to local models of a type mlx-lm supports. mlx-lm builds the model lazily and applies the same dtype cast and quantisation that a real conversion would. MLX arrays know their size before they are computed, so no weights are read and memory use stays near zero. The result matches the converted weights byte for byte.
- **Approximate.** This covers Hub repos, multimodal models and unsupported model types. The estimate comes from the safetensors file headers alone. For a Hub repo, only `config.json` and the headers are downloaded.

### Convert

```bash
st2mlx convert MODEL -o ./my-model-q4               # 4-bit, the default
st2mlx convert MODEL -o ./my-model -p none          # no quantisation; bf16 stays bf16
st2mlx convert MODEL -o ./my-model -p mixed_3_6     # 3-bit, 6-bit for sensitive layers
st2mlx convert MODEL -o ./my-model -p q4 --q-group-size 32
```

The output is a standard MLX model directory: safetensors shards, `config.json` with a `quantization` block, and the tokenizer files. Load it with mlx-lm, LM Studio or anything else that reads MLX models:

```bash
mlx_lm.generate --model ./my-model-q4 --prompt "Hello"
```

Convert behaves as follows:

- **The source dtype is kept.** Weights that are not quantised keep the source's dtype, so bf16 stays bf16. Use `--dtype` to change it.
- **The write is atomic.** The model is written to a hidden staging directory beside the output and renamed into place only when complete. A failed conversion leaves nothing behind, and an output being replaced is restored if the new one can't take its place. The optional upload happens after this step.
- **Overwriting is guarded.** An existing output is replaced only with `--force`, and only if it looks like a model directory. The source directory can never be replaced.
- **Disk space is checked before starting.** A warning is printed if the result won't fit in this Mac's memory. The model can still be converted for use on a bigger machine.
- **Remote code is off by default.** If a checkpoint's `config.json` asks to run the checkpoint's own Python code, convert refuses unless you pass `--trust-remote-code`. mlx-vlm on its own would run that code without asking.
- **How the model was made is recorded.** `st2mlx.json` in the output lists the source, the preset, the dtype and the library versions used.
- **Optional upload.** `--upload-repo owner/name` uploads the result to the Hugging Face Hub. This works for mlx-lm models only.

Multimodal models go to mlx-vlm when it is installed and supports the model type. Otherwise mlx-lm converts the text part only, and convert says so. Use `--backend lm` or `--backend vlm` to choose.

### Compare presets

```bash
st2mlx compare MODEL -o ./compare                       # none, q8, q6, q4, mixed_3_6
st2mlx compare MODEL -o ./compare --presets q8,q4,mxfp4,nvfp4 --eval-text my_text.txt
```

Compare runs these steps for each preset:

1. It estimates the size exactly.
2. It skips the preset if it would not fit in memory. Pass `--no-memory-check` to try it anyway.
3. It converts the model.
4. It measures the converted model:
   - perplexity on a text sample;
   - prompt and generation speed, using greedy decoding;
   - peak memory.

The results go to `report.md` and `report.json`. The perplexity change is shown relative to the unquantised `none` preset.

For example, here are the size and perplexity columns from a comparison of Qwen2.5-0.5B-Instruct, using mlx-lm 0.32.2 and the built-in sample. The speed and memory columns are left out because they depend on the machine.

| Preset | Size | Bits/weight | Perplexity | vs none |
|---|---:|---:|---:|---:|
| none | 942 MiB | 16.00 | 29.48 ± 2.34 | baseline |
| q8 | 501 MiB | 8.50 | 29.46 ± 2.34 | -0.1% |
| q6 | 383 MiB | 6.50 | 29.87 ± 2.38 | +1.3% |
| q4 | 265 MiB | 4.50 | 35.80 ± 2.98 | +21.4% |
| nvfp4 | 265 MiB | 4.50 | 39.69 ± 3.26 | +34.6% |
| mxfp4 | 250 MiB | 4.25 | 48.25 ± 4.08 | +63.7% |
| mixed_3_6 | 225 MiB | 3.83 | 78.13 ± 6.50 | +165.0% |

A model this small loses a lot at 4 bits and below, so q8 or q6 is the sensible choice for it. Larger models usually tolerate 4-bit much better, and the comparison is how to check that for a given model.

By default, perplexity is measured on a short sample of plain prose that ships with the package. It is a relative signal: use it to compare presets with each other, not with published figures. For a decision that matters, pass your own text with `--eval-text`. Use `--discard` to delete each converted model once it has been measured.

### Presets

```bash
st2mlx presets
```

| Preset | Format |
|---|---|
| `none` | No quantisation |
| `q8`, `q6`, `q5`, `q4`, `q3` | Affine integer quantisation, group size 64. `--q-bits` and `--q-group-size` adjust these. |
| `mxfp8`, `mxfp4` | OCP microscaling floats, group size 32 |
| `nvfp4` | NVIDIA FP4, group size 16 |
| `mixed_2_6`, `mixed_3_4`, `mixed_3_6`, `mixed_4_6` | mlx-lm's mixed-precision recipes. Most layers use the lower bit width. The attention value and MLP down projections in about a third of the layers, and the output head, use the higher one. This follows the rule behind llama.cpp's Q4_K_M. |

## Supported models

Any model type that the installed mlx-lm or mlx-vlm supports. That covers most current open models, including:

- Llama 3 and 4
- Qwen 2.5, 3 and 3.5, including their mixture-of-experts variants
- Gemma 3 and 4
- gpt-oss
- Mistral and DeepSeek

For a model type that neither library supports, `st2mlx` says so, and suggests an alternative where one is known. For example, Qwen2.5-Omni has no MLX implementation, but Qwen3-Omni is supported by mlx-vlm.

## Development

```bash
uv sync --extra vlm
uv run pytest
uv run ruff check && uv run ruff format --check
```

The tests build a tiny Llama model locally, so they need no network. Set `ST2MLX_TEST_DEVICE=cpu` to run them on the CPU.

## Licence

MIT
