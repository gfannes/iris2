# Handoff

## Goal
Build a cross-platform (Linux/Windows) GUI app that chats with a local LLM and reads responses aloud (local TTS).

## Decisions
- Stack: Python + PySide6 GUI.
- Local LLM runtime: `llama-cpp-python` (GGUF models).
- Local TTS: Piper.
- Target GPU for now: RTX 2060 (6 GB). RTX 2080 Ti can be used later.

## Hardware
- RTX 2060 reported via `nvidia-smi`: 6 GB VRAM.
- Other GPUs available: RTX 2080 Ti, dual GTX 1650 (not currently targeted).

## Current State
Project scaffold implemented under `/home/geertf/siem/iris2`.

### Files created/updated
- `src/iris2/app.py` (PySide6 UI, LLM + TTS workers, audio playback)
- `src/iris2/llm.py` (llama-cpp-python wrapper)
- `src/iris2/tts.py` (Piper invocation)
- `src/iris2/config.py` (config load/save)
- `src/iris2/main.py`
- `src/iris2/__init__.py`
- `run.py`
- `requirements.txt` (PySide6==6.7.2, llama-cpp-python==0.2.83)
- `README.md`

### App behavior
- Chat UI + Settings panel.
- Settings include model path, Piper path, voice path, system prompt, context, threads, GPU layers, temperature, top_p, max_tokens, auto TTS.
- Saves config to `~/.config/iris2/config.json` (Linux) or `%APPDATA%\iris2\config.json` (Windows).
- Uses background QThreads for LLM inference and Piper synthesis.
- Plays the generated `.wav` and deletes it after playback.
- Send with button or `Ctrl+Enter`.

## Environment Notes
- Python 3.13 caused pip install failures for PySide6 6.7.2 and llama-cpp-python.
- User switched to Python 3.12 and the app starts.

## Next Steps
1. Provide model + Piper download guidance:
   - For RTX 2060: 7B/8B GGUF at Q4_K_M or Q4_K_S.
   - Piper: download binary + voice `.onnx` (+ `.json` if provided).
2. User must fill Settings with model path, Piper executable path, and voice path.
3. Optional enhancements:
   - Streaming responses (speak while generating).
   - TTS controls (pause/stop/volume).
   - Model/voice picker UI.

## Known Issues / Clarifications
- The user mentioned a repo name `gaebalai/DeepSeek-R1-0528-Qwen3-8B-Q8-GUFF` which likely has a typo (GGUF, not GUFF) and Q8 is too large for 6 GB VRAM.
- For GPU acceleration, `llama-cpp-python` may need CUDA-enabled wheels or build flags (not yet configured).
