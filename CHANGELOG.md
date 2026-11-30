# Changelog

## 0.2.0 (2026-11-30)

This is a complete rewrite. Version 0.1 wrote a custom `.mlx` format that no MLX tool could load. Its "optimisation" only cast tensors between dtypes. It did not work with current MLX:

- bf16 checkpoints crashed it.
- The optimiser wrote empty files.
- `convert_and_optimize.py` deleted its own output.

### Added

- `st2mlx inspect`: exact size estimates for each preset, obtained by quantising a lazily loaded model with mlx-lm, so no weights are loaded; header-only estimates for Hub repos and other models; and a check against this Mac's GPU working set.
- `st2mlx convert`:
  - converts with mlx-lm or mlx-vlm, chosen from `config.json`;
  - keeps the source dtype;
  - writes atomically;
  - replaces an existing output only with `--force`;
  - checks free disk space first;
  - refuses checkpoint code unless `--trust-remote-code` is given;
  - records how the model was made in `st2mlx.json`.
- `st2mlx compare`: converts several presets and measures perplexity, speed and peak memory, then writes a Markdown and JSON report.
- Thirteen presets:
  - affine 3 to 8 bit;
  - MXFP8, MXFP4 and NVFP4;
  - mlx-lm's four mixed-precision recipes.
- A pytest suite that builds a tiny Llama model locally, and a GitHub Actions workflow.
- Packaging with `pyproject.toml` and uv, a `st2mlx` console command, and ruff.

### Removed

- `safetensors_to_mlx.py`, `optimize_mlx.py`, `convert_and_optimize.py` and the script-style tests.
- The h5py "custom MLX format".
- The dependencies on torch, h5py, sentencepiece and tqdm.
