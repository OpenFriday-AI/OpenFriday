# Model Weights Directory

Model weights are excluded from Git tracking via `.gitignore`.

## Required GGUF Pair (`models/LFM3-Omni-2B-GGUF/`)

| File | Approx. Size | Purpose |
| :--- | :--- | :--- |
| `LFM3-Omni-2B-Q4_K_M.gguf` | ~1.02 GB | Primary 4-bit quantized language and audio backbone |
| `mmproj-LFM3-Omni-2B-Q4_K_M.gguf` | ~0.27 GB | Multimodal vision/audio projector |

Download and verify SHA-256 checksums automatically from the repository root:

```bash
python3 scripts/download_models.py
```

Inspect local model status without downloading:

```bash
python3 scripts/download_models.py --dry-run
```
