from __future__ import annotations

from typing import Any, Dict, List, Optional

from llama_cpp import Llama


class LLMEngine:
    def __init__(self, config: Dict[str, Any]) -> None:
        self._config = config
        self._llm: Optional[Llama] = None

    def reset(self, config: Dict[str, Any]) -> None:
        self._config = config
        self._llm = None

    def _load(self) -> None:
        if self._llm is not None:
            return

        model_path = str(self._config.get("model_path", "")).strip()
        if not model_path:
            raise ValueError("Model path is required.")

        self._llm = Llama(
            model_path=model_path,
            n_ctx=int(self._config.get("n_ctx", 4096)),
            n_threads=int(self._config.get("n_threads", 4)),
            n_gpu_layers=int(self._config.get("n_gpu_layers", -1)),
            verbose=False,
        )

    def chat(self, messages: List[Dict[str, str]]) -> str:
        self._load()
        if self._llm is None:
            raise RuntimeError("LLM was not initialized.")

        response = self._llm.create_chat_completion(
            messages=messages,
            temperature=float(self._config.get("temperature", 0.7)),
            top_p=float(self._config.get("top_p", 0.95)),
            max_tokens=int(self._config.get("max_tokens", 512)),
        )

        choices = response.get("choices") or []
        if not choices:
            raise RuntimeError("No response from model.")

        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Invalid response from model.")

        return content.strip()
