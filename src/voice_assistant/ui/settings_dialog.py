"""Settings dialog: microphone, speech recognition, turn-taking, voice, assistant, worker."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGroupBox,
    QLabel, QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

from ..config import DEFAULT_PERSONA, Settings, data_dir
from ..llm.ollama_client import OllamaClient

MODELS = ["tiny.en", "base.en", "small.en", "distil-small.en", "medium.en", "large-v3-turbo"]


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, devices: list[str], parent=None, model_lister=None,
                 output_devices: list[str] | None = None, hermes_model_lister=None, open_models=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(520)
        self.resize(560, 760)
        self._s = settings.copy()
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        root = QVBoxLayout(inner)
        scroll.setWidget(inner)
        outer.addWidget(scroll)

        # --- audio
        g = QGroupBox("Microphone")
        f = QFormLayout(g)
        self.device = QComboBox()
        self.device.addItem("System default", None)
        for label in devices:
            self.device.addItem(label, label)
        idx = self.device.findData(self._s.audio.input_device)
        self.device.setCurrentIndex(max(0, idx))
        f.addRow("Input device", self.device)
        self.speech_diagnostics = QCheckBox("Save recent speech audio for troubleshooting (up to 20 turns)")
        self.speech_diagnostics.setChecked(self._s.audio.speech_diagnostics)
        self.speech_diagnostics.setToolTip("Stores microphone audio and transcripts locally in data/speech-diagnostics. Disable to stop recording.")
        f.addRow(self.speech_diagnostics)
        root.addWidget(g)

        # --- stt
        g = QGroupBox("Speech recognition (local, faster-whisper)")
        f = QFormLayout(g)
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.addItems(MODELS)
        self.model.setCurrentText(self._s.stt.model)
        self.device_kind = QComboBox()
        self.device_kind.addItems(["cpu", "cuda", "auto", "npu"])   # npu = Intel NPU (OpenVINO)
        self.device_kind.setCurrentText(self._s.stt.device)
        self.compute = QComboBox()
        self.compute.addItems(["int8", "int8_float32", "float32", "float16", "int8_float16"])
        self.compute.setCurrentText(self._s.stt.compute_type)
        self.threads = QSpinBox()
        self.threads.setRange(1, 32)
        self.threads.setValue(self._s.stt.cpu_threads)
        self.partial = QSpinBox()
        self.partial.setRange(200, 3000)
        self.partial.setSingleStep(100)
        self.partial.setSuffix(" ms")
        self.partial.setValue(self._s.stt.partial_interval_ms)
        self.beam = QSpinBox()
        self.beam.setRange(1, 5)
        self.beam.setValue(self._s.stt.final_beam_size)
        f.addRow("Model", self.model)
        f.addRow("Device", self.device_kind)
        f.addRow("Compute type", self.compute)
        f.addRow("CPU threads", self.threads)
        f.addRow("Live text refresh", self.partial)
        f.addRow("Final beam size", self.beam)
        note = QLabel("Changing the model reloads it next time you start listening. "
                      "New models download once from Hugging Face (internet needed).")
        note.setWordWrap(True)
        note.setObjectName("Dim")
        f.addRow(note)
        root.addWidget(g)

        # --- vad
        g = QGroupBox("Turn-taking")
        f = QFormLayout(g)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.1, 0.95)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(self._s.vad.speech_threshold)
        self.end_silence = QSpinBox()
        self.end_silence.setRange(200, 3000)
        self.end_silence.setSingleStep(50)
        self.end_silence.setSuffix(" ms")
        self.end_silence.setValue(self._s.vad.end_silence_ms)
        self.min_speech = QSpinBox()
        self.min_speech.setRange(64, 1000)
        self.min_speech.setSingleStep(32)
        self.min_speech.setSuffix(" ms")
        self.min_speech.setValue(self._s.vad.min_speech_ms)
        f.addRow("Speech sensitivity (VAD threshold)", self.threshold)
        f.addRow("Silence that ends your turn", self.end_silence)
        f.addRow("Minimum speech to start a turn", self.min_speech)
        root.addWidget(g)

        # --- voice output
        from ..tts.engine import ENGLISH_VOICES

        g = QGroupBox("Voice (local, Kokoro)")
        f = QFormLayout(g)
        v = self._s.voice
        self.voice_on = QCheckBox("Speak replies aloud")
        self.voice_on.setChecked(v.enabled)
        self.voice_name = QComboBox()
        self.voice_name.setEditable(True)
        self.voice_name.addItems(ENGLISH_VOICES)
        self.voice_name.setCurrentText(v.voice)
        self.voice_speed = QDoubleSpinBox()
        self.voice_speed.setRange(0.6, 1.6)
        self.voice_speed.setSingleStep(0.05)
        self.voice_speed.setValue(v.speed)
        self.barge = QComboBox()
        self.barge.addItem("Careful: stop once your words are recognised (no headset needed)", "careful")
        self.barge.addItem("Fast: stop as soon as you talk (needs echo cancellation/headset)", "fast")
        self.barge.addItem("Off: finish your sentence first, or say \"stop\"", "off")
        self.barge.setCurrentIndex(max(0, self.barge.findData(v.barge_in)))
        self.output = QComboBox()
        self.output.addItem("System default", None)
        for label in (output_devices or []):
            self.output.addItem(label, label)
        self.output.setCurrentIndex(max(0, self.output.findData(v.output_device)))
        f.addRow("", self.voice_on)
        f.addRow("Voice", self.voice_name)
        f.addRow("Speed", self.voice_speed)
        f.addRow("Interrupting", self.barge)
        f.addRow("Speaker", self.output)
        note = QLabel("Say \"stop\" or press Esc to silence it. Speaker changes apply after a restart.")
        note.setWordWrap(True)
        note.setObjectName("Dim")
        f.addRow(note)
        root.addWidget(g)

        # --- assistant
        g = QGroupBox("Assistant (small Qwen via Ollama)")
        f = QFormLayout(g)
        a = self._s.assistant
        self.ollama_url = QLineEdit(a.ollama_url)
        self.llm_model = QComboBox()
        self.llm_model.setEditable(True)
        models = []
        try:
            models = (model_lister or (lambda: OllamaClient(a.ollama_url).list_models()))()
        except Exception as e:
            self.llm_model.setToolTip(f"Could not list models: {e}")
        self.llm_model.addItems(models)
        self.llm_model.setCurrentText(a.model)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 1.5)
        self.temperature.setSingleStep(0.1)
        self.temperature.setValue(a.temperature)
        self.cpu_only = QCheckBox("Run on CPU only (num_gpu = 0)")
        self.cpu_only.setChecked(a.num_gpu == 0)
        self.persona = QPlainTextEdit(a.persona)
        self.persona.setMinimumHeight(110)
        f.addRow("Ollama URL", self.ollama_url)
        f.addRow("Model", self.llm_model)
        f.addRow("Temperature", self.temperature)
        f.addRow("", self.cpu_only)
        f.addRow("Personality", self.persona)
        reset = QPushButton("Reset personality to default")
        reset.clicked.connect(lambda: self.persona.setPlainText(DEFAULT_PERSONA))
        f.addRow("", reset)
        root.addWidget(g)

        # --- background worker
        g = QGroupBox("Background worker (Hermes Agent)")
        f = QFormLayout(g)
        w = self._s.worker
        self.worker_on = QCheckBox("Hand real work to Hermes")
        self.worker_on.setChecked(w.enabled)
        self.worker_url = QLineEdit(w.url)
        self.worker_url.setToolTip("This laptop: http://127.0.0.1:8642. The other laptop: its Tailscale "
                                   "address, e.g. http://100.x.y.z:8642 (see docs/NETWORK.md).")
        key = data_dir() / w.key_file
        self.worker_key = QLabel(f"Key file found ({key})" if key.exists() else f"No key file at {key}")
        self.worker_key.setWordWrap(True)
        self.worker_test = QPushButton("Test connection")
        self.worker_result = QLabel("")
        self.worker_result.setWordWrap(True)
        self.worker_test.clicked.connect(self._test_worker)
        self.milestones = QCheckBox("Speak Hermes's progress notes (not just results)")
        self.milestones.setChecked(w.announce_milestones)
        f.addRow("", self.worker_on)
        f.addRow("Address", self.worker_url)
        f.addRow("Key", self.worker_key)
        f.addRow(self.worker_test, self.worker_result)
        f.addRow("", self.milestones)
        self.advisor = QCheckBox("Share approved major objectives with the 3520’s cloud advisor")
        self.advisor.setChecked(w.advisor_enabled)
        self.advisor.setToolTip("Requires data/advisor.json on the 3520. Objectives may contain private details.")
        f.addRow("", self.advisor)
        self.local_advisor = QCheckBox("Use Codex for 3591 tasks via the 3520")
        self.local_advisor.setChecked(self._s.worker_local.advisor_enabled)
        f.addRow("", self.local_advisor)
        self.hermes_model = QComboBox()
        self.hermes_model.setEditable(True)
        self.hermes_model.addItem("")
        hm = []
        try:
            hm = (hermes_model_lister or (lambda: []))()
        except Exception as e:  # noqa: BLE001
            self.hermes_model.setToolTip(f"Could not list the worker's models: {e}")
        self.hermes_model.addItems(hm)
        self.hermes_model.setCurrentText(w.hermes_model)
        self.hermes_model.lineEdit().setPlaceholderText("Hermes's default")
        self.hermes_effort = QComboBox()
        for label, val in (("Hermes's default", ""), ("None (no thinking, fastest)", "none"),
                           ("Minimal", "minimal"), ("Low", "low"), ("Medium", "medium"), ("High", "high"),
                           ("Extra high (slowest)", "xhigh")):
            self.hermes_effort.addItem(label, val)
        self.hermes_effort.setCurrentIndex(max(0, self.hermes_effort.findData(w.hermes_effort)))
        self.hermes_effort.setToolTip('For one task, say it: "do this on high effort".')
        f.addRow("Hermes model", self.hermes_model)
        f.addRow("Hermes effort", self.hermes_effort)
        if open_models is not None:
            models_btn = QPushButton("Manage models on both laptops…")
            models_btn.clicked.connect(open_models)
            f.addRow("", models_btn)
        note = QLabel("Model and effort apply to new tasks. Other worker changes take effect after "
                      "restarting the app.", objectName="Dim")
        f.addRow(note)
        root.addWidget(g)

        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        outer.addWidget(bb)

    def _test_worker(self) -> None:
        from ..tasks.worker import HermesWorker
        key = data_dir() / self._s.worker.key_file
        if not key.exists():
            self.worker_result.setText("No key file, so Hermes would refuse the app.")
            return
        w = HermesWorker(self.worker_url.text().strip(), key.read_text(encoding="utf-8").strip())
        ok, msg = w.health()
        self.worker_result.setText(("✓ " if ok else "✗ ") + msg)
        w.close()

    def result_settings(self) -> Settings:
        s = self._s
        s.audio.input_device = self.device.currentData()
        s.audio.speech_diagnostics = self.speech_diagnostics.isChecked()
        s.stt.model = self.model.currentText().strip() or "base.en"
        s.stt.device = self.device_kind.currentText()
        s.stt.compute_type = self.compute.currentText()
        s.stt.cpu_threads = self.threads.value()
        s.stt.partial_interval_ms = self.partial.value()
        s.stt.final_beam_size = self.beam.value()
        s.vad.speech_threshold = round(self.threshold.value(), 2)
        s.vad.end_silence_ms = self.end_silence.value()
        s.vad.min_speech_ms = self.min_speech.value()
        a = s.assistant
        a.ollama_url = self.ollama_url.text().strip() or a.ollama_url
        a.model = self.llm_model.currentText().strip() or a.model
        a.temperature = round(self.temperature.value(), 2)
        a.num_gpu = 0 if self.cpu_only.isChecked() else -1
        a.persona = self.persona.toPlainText().strip() or DEFAULT_PERSONA
        v = s.voice
        v.enabled = self.voice_on.isChecked()
        v.voice = self.voice_name.currentText().strip() or v.voice
        v.speed = round(self.voice_speed.value(), 2)
        v.barge_in = self.barge.currentData()
        v.output_device = self.output.currentData()
        wk = s.worker
        wk.enabled = self.worker_on.isChecked()
        wk.url = self.worker_url.text().strip() or wk.url
        wk.advisor_enabled = self.advisor.isChecked()
        s.worker_local.advisor_enabled = self.local_advisor.isChecked()
        wk.announce_milestones = self.milestones.isChecked()
        wk.hermes_model = self.hermes_model.currentText().strip()
        wk.hermes_effort = self.hermes_effort.currentData() or ""
        return s
