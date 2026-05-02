# qwen2-vl-research

Research scratchpad for running and experimenting with the [Qwen2-VL](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) vision-language model locally on Apple Silicon (MPS), with CUDA / CPU fallback.

## Layout

```
.
├── models/                     # Local model checkpoints (gitignored)
│   └── qwen2-vl-2b/
├── resources/
│   └── images/sample.jpg       # Sample input
└── src/
    ├── scripts/inference.py    # Minimal CLI inference entry point
    └── notebooks/inference.ipynb  # Interactive notebook version
```

## Setup

Requires Python 3.10+.

```bash
# 1. Install dependencies
pip install -r requirements.txt
# (torch, transformers, qwen-vl-utils, Pillow)

# 2. Download model weights into ./models/qwen2-vl-2b
huggingface-cli download Qwen/Qwen2-VL-2B-Instruct --local-dir models/qwen2-vl-2b
```

On Apple Silicon, the scripts auto-select the `mps` backend with `float16`. On other machines they fall back to CUDA, then CPU.

## Usage

### Script

Run from the repo root so the relative `./models` and `./resources` paths resolve:

```bash
python src/scripts/inference.py
```

This loads the local checkpoint and asks the model to describe `resources/images/sample.jpg`.

### Notebook

```bash
jupyter lab src/notebooks/inference.ipynb
```

The notebook includes a device-aware load, an inline image preview, and an `ask(prompt, image_path)` helper so you can iterate on prompts without reloading the model.

## Notes

- `models/` is gitignored — checkpoints must be downloaded locally.
- MPS works best with `torch.float16`; the scripts pin that dtype on Apple Silicon.
