# LiquidAI LFM3-Omni-2B Cross-Platform Inference Suite (`llama.cpp` / GGML)

This suite provides the cross-platform production architecture for running **LiquidAI's LFM3-Omni-2B** using **`llama.cpp`** and **GGUF quantization**.

---

## What is LFM3-Omni-2B?

**LiquidAI LFM3-Omni-2B** is an end-to-end multimodal foundation model (~2.17B parameters) built upon the LFM3 tri-hybrid backbone:
* **Inputs**: Text, images, synchronized video (up to 32k context), and 16 kHz audio.
* **Outputs**: Text, 24 kHz synthesized speech, or interleaved text and speech.
* **Architecture**: 13 Gated Short Convolutions + 5 Sliding-Window Attention + 6 Global Attention layers + neural audio/vision projectors.

---

## GGUF Multimodal Architecture

In `llama.cpp`, LFM3-Omni is deployed as a dual GGUF pair:
1. **Language/Audio Backbone**: `LFM3-Omni-2B-Q4_K_M.gguf` (~1.02 GB)
2. **Multimodal Projector (`mmproj`)**: `mmproj-LFM3-Omni-2B-Q4_K_M.gguf` (~0.27 GB)
* **Combined Footprint**: Only **~1.29 GB total**.

Download both weights into `models/LFM3-Omni-2B-GGUF/` with:

```bash
python3 scripts/download_models.py
```

---

## Directory Structure

```text
lfm3_inference_engines/
├── __init__.py
├── engines/
│   ├── __init__.py
│   └── llamacpp_engine.py      # llama.cpp cross-platform engine (server, CLI, llama-cpp-python)
├── bin/                        # Optional local llama.cpp binaries (excluded via .gitignore)
├── benchmark_runner.py         # Comparative GPU/CPU benchmark harness
└── README.md
```

---

## Installing `llama.cpp` Runtime

`LlamaCppInferenceEngine` automatically probes for `llama-server` / `llama-cli` / `llama-completion` on your system `PATH` (or inside `lfm3_inference_engines/bin/`) as well as Python `llama-cpp-python`:

- **Linux**: Install `llama.cpp` via your package manager or place official binaries under `lfm3_inference_engines/bin/`, or install `CMAKE_ARGS="-DGGML_VULKAN=on" pip install llama-cpp-python`.
- **macOS (Apple Silicon / Intel)**: `brew install llama.cpp` (or `CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python`).
- **Windows**: Place `llama-server.exe` / `llama-cli.exe` on `PATH` (or in `lfm3_inference_engines/bin/`) or install `llama-cpp-python`.

---

## Quick Start & Usage

Run commands from the `lfm3_inference_engines/` directory (or repository root):

### 1. Hardware Environment Probing
```bash
python3 lfm3_inference_engines/engines/llamacpp_engine.py --check-env
```

### 2. Run Text & Multimodal Inference with `llama.cpp`

#### GPU Offloading (`n_gpu_layers=99`, Vulkan / Metal):
```bash
# Pure text generation:
python3 lfm3_inference_engines/engines/llamacpp_engine.py \
  --model-path models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf \
  --n-gpu-layers 99

# Multimodal with vision/audio projector:
python3 lfm3_inference_engines/engines/llamacpp_engine.py \
  --model-path models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf \
  --mmproj models/LFM3-Omni-2B-GGUF/mmproj-LFM3-Omni-2B-Q4_K_M.gguf \
  --n-gpu-layers 99 \
  --prompt "Describe this image in detail"
```

#### CPU Multi-Threaded Execution:
```bash
python3 lfm3_inference_engines/engines/llamacpp_engine.py \
  --model-path models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf \
  --n-gpu-layers 0 \
  --n-threads 8
```

### 3. Run Benchmark Harness
```bash
python3 lfm3_inference_engines/benchmark_runner.py --runs 3 --max-tokens 64 --dry-run
```
