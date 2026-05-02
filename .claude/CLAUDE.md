# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Research scratchpad for the Qwen2-VL vision-language model. Currently contains a single inference script that loads a local model checkpoint and runs a multimodal (image + text) prompt.

## Environment

- Target hardware: Apple Silicon (the inference script auto-selects `mps` and uses `torch.float16`, which is the recommended dtype for MPS).
- Model weights are expected at `./models/qwen2-vl-2b` (gitignored — must be downloaded locally, e.g. via `huggingface-cli download Qwen/Qwen2-VL-2B-Instruct --local-dir models/qwen2-vl-2b`).
- `requirements.txt` is currently empty. The inference script depends on `torch`, `transformers`, and `qwen-vl-utils`.

## Common commands

```bash
# Run inference on the sample image
python src/scripts/inference.py
```

There is no test suite, linter, or build step configured yet.

## Layout

- `src/scripts/` — runnable entry points (model loading + generation lives here, not in a library).
- `resources/images/` — sample inputs referenced by scripts via relative paths; scripts assume the repo root is the cwd.
- `models/` — local model checkpoints (gitignored).
