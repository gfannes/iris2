from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, Optional


class TTSConfigError(RuntimeError):
    pass


def _build_piper_command(config: Dict[str, Any], output_path: Path) -> list[str]:
    piper_path = str(config.get("piper_path", "")).strip()
    voice_path = str(config.get("piper_voice_path", "")).strip()

    if not piper_path:
        raise TTSConfigError("Piper path is required.")
    if not voice_path:
        raise TTSConfigError("Piper voice model path is required.")

    cmd = [
        piper_path,
        "--model",
        voice_path,
        "--output_file",
        str(output_path),
        "--length_scale",
        str(config.get("piper_length_scale", 1.0)),
        "--noise_scale",
        str(config.get("piper_noise_scale", 0.667)),
        "--noise_w",
        str(config.get("piper_noise_w", 0.8)),
    ]

    speaker = str(config.get("piper_speaker", "")).strip()
    if speaker:
        cmd += ["--speaker", speaker]

    return cmd


def synthesize_to_wav(text: str, config: Dict[str, Any], output_path: Path) -> None:
    cmd = _build_piper_command(config, output_path)
    try:
        subprocess.run(
            cmd,
            input=text.encode("utf-8"),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Piper failed: {stderr}") from exc
