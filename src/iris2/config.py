from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_path": "",
    "n_ctx": 4096,
    "n_threads": max(os.cpu_count() or 4, 4),
    "n_gpu_layers": -1,
    "temperature": 0.7,
    "top_p": 0.95,
    "max_tokens": 512,
    "system_prompt": "You are a helpful assistant.",
    "piper_path": "",
    "piper_voice_path": "",
    "piper_speaker": "",
    "piper_length_scale": 1.0,
    "piper_noise_scale": 0.667,
    "piper_noise_w": 0.8,
    "auto_tts": True,
}


def get_config_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("APPDATA")
        if not base:
            base = str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "iris2"

    base = os.environ.get("XDG_CONFIG_HOME")
    if not base:
        base = str(Path.home() / ".config")
    return Path(base) / "iris2"


def get_config_path() -> Path:
    return get_config_dir() / "config.json"


def load_config() -> Dict[str, Any]:
    path = get_config_path()
    config = dict(DEFAULT_CONFIG)
    if not path.exists():
        return config

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return config

    if isinstance(raw, dict):
        config.update(raw)
    return config


def save_config(config: Dict[str, Any]) -> None:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
