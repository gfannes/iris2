# Iris2 Local Assistant (PySide6 + llama.cpp + Piper)

A cross-platform desktop chat UI that runs a local GGUF model via `llama-cpp-python` and speaks responses via Piper.

## Requirements
- Python 3.10+ (3.11 recommended)
- A GGUF model file (7B/8B recommended for RTX 2060 6 GB)
- Piper executable + a voice model (`.onnx`)

## Setup (Linux/Windows)
1. Create a virtual environment and install deps:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Run the app:
   ```bash
   python run.py
   ```

## Using the App
- In **Settings**, set:
  - `Model`: path to your `.gguf` model.
  - `Piper`: path to the `piper` executable.
  - `Voice`: path to a Piper `.onnx` voice model.
- Click **Save Settings** to reload the model.
- Type in the chat box and click **Send** (or `Ctrl+Enter`).

## Notes
- For RTX 2060 (6 GB), 7B/8B GGUF models at 4-bit quantization are the sweet spot.
- If the UI freezes, reduce `n_ctx` or `max_tokens`.
- `n_gpu_layers = -1` attempts to offload all layers to the GPU. Lower it if you hit VRAM limits.
- For GPU acceleration, `llama-cpp-python` must be installed with CUDA support. If you see CPU-only behavior, reinstall it with the proper CUDA-enabled wheel or build flags for your platform.
