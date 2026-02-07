from __future__ import annotations

import html
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QThread, QUrl, Signal, Slot
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QPlainTextEdit,
    QSpinBox,
    QDoubleSpinBox,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .config import load_config, save_config
from .llm import LLMEngine
from .tts import TTSConfigError, synthesize_to_wav


class LLMWorker(QThread):
    response_ready = Signal(str)
    error = Signal(str)

    def __init__(self, engine: LLMEngine, messages: List[Dict[str, str]]) -> None:
        super().__init__()
        self._engine = engine
        self._messages = messages

    def run(self) -> None:
        try:
            response = self._engine.chat(self._messages)
        except Exception as exc:
            self.error.emit(str(exc))
            return
        self.response_ready.emit(response)


class TTSWorker(QThread):
    ready = Signal(str)
    error = Signal(str)

    def __init__(self, text: str, config: Dict[str, Any]) -> None:
        super().__init__()
        self._text = text
        self._config = config

    def run(self) -> None:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                wav_path = Path(tmp.name)
            synthesize_to_wav(self._text, self._config, wav_path)
        except TTSConfigError as exc:
            self.error.emit(str(exc))
            return
        except Exception as exc:
            self.error.emit(str(exc))
            return
        self.ready.emit(str(wav_path))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Iris2 Local Assistant")
        self.resize(1100, 700)

        self._config = load_config()
        self._engine = LLMEngine(self._config)
        self._messages: List[Dict[str, str]] = []
        self._llm_worker: Optional[LLMWorker] = None
        self._tts_worker: Optional[TTSWorker] = None
        self._last_wav: Optional[Path] = None

        self._player = QMediaPlayer(self)
        self._audio = QAudioOutput(self)
        self._player.setAudioOutput(self._audio)
        self._player.playbackStateChanged.connect(self._on_playback_state)

        self._build_ui()
        self._load_system_prompt()

    def _build_ui(self) -> None:
        splitter = QSplitter(self)
        splitter.setHandleWidth(6)

        chat_panel = QWidget(splitter)
        chat_layout = QVBoxLayout(chat_panel)

        self._transcript = QTextBrowser(chat_panel)
        self._transcript.setOpenExternalLinks(False)
        self._transcript.setStyleSheet("background: #0f1216; color: #f1f2f4; padding: 12px;")
        font = QFont("DejaVu Sans", 10)
        self._transcript.setFont(font)

        self._input = QPlainTextEdit(chat_panel)
        self._input.setPlaceholderText("Ask something...")
        self._input.setFixedHeight(120)
        self._input.setStyleSheet("background: #151a20; color: #f1f2f4; padding: 8px;")

        send_layout = QHBoxLayout()
        self._send_btn = QPushButton("Send", chat_panel)
        self._send_btn.clicked.connect(self._handle_send)
        send_layout.addStretch(1)
        send_layout.addWidget(self._send_btn)

        chat_layout.addWidget(self._transcript)
        chat_layout.addWidget(self._input)
        chat_layout.addLayout(send_layout)

        settings_panel = QWidget(splitter)
        settings_layout = QVBoxLayout(settings_panel)
        settings_layout.setContentsMargins(16, 16, 16, 16)

        settings_layout.addWidget(QLabel("Settings"))

        form = QFormLayout()

        self._model_path = QLineEdit(str(self._config.get("model_path", "")))
        self._model_path.setPlaceholderText("/path/to/model.gguf")
        model_browse = QPushButton("Browse")
        model_browse.clicked.connect(lambda: self._browse_file(self._model_path))
        form.addRow("Model", self._make_row(self._model_path, model_browse))

        self._piper_path = QLineEdit(str(self._config.get("piper_path", "")))
        self._piper_path.setPlaceholderText("/path/to/piper")
        piper_browse = QPushButton("Browse")
        piper_browse.clicked.connect(lambda: self._browse_file(self._piper_path))
        form.addRow("Piper", self._make_row(self._piper_path, piper_browse))

        self._piper_voice = QLineEdit(str(self._config.get("piper_voice_path", "")))
        self._piper_voice.setPlaceholderText("/path/to/voice.onnx")
        voice_browse = QPushButton("Browse")
        voice_browse.clicked.connect(lambda: self._browse_file(self._piper_voice))
        form.addRow("Voice", self._make_row(self._piper_voice, voice_browse))

        self._system_prompt = QLineEdit(str(self._config.get("system_prompt", "")))
        form.addRow("System", self._system_prompt)

        self._n_ctx = QSpinBox()
        self._n_ctx.setRange(512, 32768)
        self._n_ctx.setValue(int(self._config.get("n_ctx", 4096)))
        form.addRow("Context", self._n_ctx)

        self._n_threads = QSpinBox()
        self._n_threads.setRange(1, 128)
        self._n_threads.setValue(int(self._config.get("n_threads", 4)))
        form.addRow("Threads", self._n_threads)

        self._n_gpu_layers = QSpinBox()
        self._n_gpu_layers.setRange(-1, 200)
        self._n_gpu_layers.setValue(int(self._config.get("n_gpu_layers", -1)))
        form.addRow("GPU Layers", self._n_gpu_layers)

        self._temperature = QDoubleSpinBox()
        self._temperature.setRange(0.0, 2.0)
        self._temperature.setSingleStep(0.05)
        self._temperature.setValue(float(self._config.get("temperature", 0.7)))
        form.addRow("Temp", self._temperature)

        self._top_p = QDoubleSpinBox()
        self._top_p.setRange(0.1, 1.0)
        self._top_p.setSingleStep(0.05)
        self._top_p.setValue(float(self._config.get("top_p", 0.95)))
        form.addRow("Top P", self._top_p)

        self._max_tokens = QSpinBox()
        self._max_tokens.setRange(32, 8192)
        self._max_tokens.setValue(int(self._config.get("max_tokens", 512)))
        form.addRow("Max Tokens", self._max_tokens)

        self._auto_tts = QCheckBox("Auto TTS")
        self._auto_tts.setChecked(bool(self._config.get("auto_tts", True)))
        form.addRow("", self._auto_tts)

        settings_layout.addLayout(form)

        self._save_btn = QPushButton("Save Settings")
        self._save_btn.clicked.connect(self._save_settings)
        settings_layout.addWidget(self._save_btn)
        settings_layout.addStretch(1)

        splitter.addWidget(chat_panel)
        splitter.addWidget(settings_panel)
        splitter.setSizes([750, 350])

        container = QWidget(self)
        layout = QVBoxLayout(container)
        layout.addWidget(splitter)
        self.setCentralWidget(container)

        shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)
        shortcut.activated.connect(self._handle_send)

    def _append_message(self, role: str, text: str) -> None:
        safe_text = html.escape(text)
        color = "#7bc3ff" if role == "user" else "#c9f29b"
        label = "You" if role == "user" else "Assistant"
        html_block = f"<p><b style='color:{color}'>{label}:</b><br>{safe_text}</p>"
        self._transcript.append(html_block)

    def _set_busy(self, busy: bool) -> None:
        self._send_btn.setDisabled(busy)
        self._input.setDisabled(busy)

    def _load_system_prompt(self) -> None:
        prompt = str(self._config.get("system_prompt", "")).strip()
        if prompt:
            self._messages.append({"role": "system", "content": prompt})

    def _browse_file(self, line_edit: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select File")
        if path:
            line_edit.setText(path)

    def _make_row(self, field: QWidget, browse_button: QPushButton) -> QWidget:
        container = QWidget(self)
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(field)
        layout.addWidget(browse_button)
        return container

    def _save_settings(self) -> None:
        self._config.update(
            {
                "model_path": self._model_path.text().strip(),
                "piper_path": self._piper_path.text().strip(),
                "piper_voice_path": self._piper_voice.text().strip(),
                "system_prompt": self._system_prompt.text().strip(),
                "n_ctx": self._n_ctx.value(),
                "n_threads": self._n_threads.value(),
                "n_gpu_layers": self._n_gpu_layers.value(),
                "temperature": self._temperature.value(),
                "top_p": self._top_p.value(),
                "max_tokens": self._max_tokens.value(),
                "auto_tts": self._auto_tts.isChecked(),
            }
        )
        save_config(self._config)
        self._engine.reset(self._config)
        self._messages = []
        self._load_system_prompt()
        self._transcript.append("<p><i>Settings saved and model reloaded.</i></p>")

    @Slot()
    def _handle_send(self) -> None:
        text = self._input.toPlainText().strip()
        if not text or self._llm_worker is not None:
            return

        self._input.clear()
        self._append_message("user", text)
        self._messages.append({"role": "user", "content": text})

        self._set_busy(True)
        self._llm_worker = LLMWorker(self._engine, list(self._messages))
        self._llm_worker.response_ready.connect(self._on_llm_response)
        self._llm_worker.error.connect(self._on_llm_error)
        self._llm_worker.finished.connect(self._on_llm_done)
        self._llm_worker.start()

    @Slot(str)
    def _on_llm_response(self, response: str) -> None:
        self._append_message("assistant", response)
        self._messages.append({"role": "assistant", "content": response})

        if self._auto_tts.isChecked():
            self._start_tts(response)

    @Slot(str)
    def _on_llm_error(self, message: str) -> None:
        self._transcript.append(f"<p style='color:#ff9a9a'><b>Error:</b> {html.escape(message)}</p>")

    @Slot()
    def _on_llm_done(self) -> None:
        self._set_busy(False)
        self._llm_worker = None

    def _start_tts(self, text: str) -> None:
        if self._tts_worker is not None:
            return

        self._tts_worker = TTSWorker(text, dict(self._config))
        self._tts_worker.ready.connect(self._on_tts_ready)
        self._tts_worker.error.connect(self._on_tts_error)
        self._tts_worker.finished.connect(self._on_tts_done)
        self._tts_worker.start()

    @Slot(str)
    def _on_tts_ready(self, wav_path: str) -> None:
        self._last_wav = Path(wav_path)
        self._player.setSource(QUrl.fromLocalFile(wav_path))
        self._player.play()

    @Slot(str)
    def _on_tts_error(self, message: str) -> None:
        self._transcript.append(f"<p style='color:#ffb86b'><b>TTS:</b> {html.escape(message)}</p>")

    @Slot()
    def _on_tts_done(self) -> None:
        self._tts_worker = None

    def _on_playback_state(self, state) -> None:
        if state == QMediaPlayer.StoppedState and self._last_wav:
            try:
                self._last_wav.unlink(missing_ok=True)
            except OSError:
                pass
            self._last_wav = None


def run_app() -> None:
    app = QApplication([])
    window = MainWindow()
    window.show()
    app.exec()


__all__ = ["run_app"]
