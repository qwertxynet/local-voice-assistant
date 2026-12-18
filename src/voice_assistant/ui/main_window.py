"""Main window: header with status, conversation, footer with mic + text input."""
from __future__ import annotations

import logging
import os
import threading
import time

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton,
    QVBoxLayout, QWidget,
)

from ..config import Settings, SettingsStore, data_dir
from ..llm.conversation import AgentCallbacks, ConversationAgent, ReplyMetrics
from ..speech.speaker import SpeakerCallbacks
from ..turns import TurnCallbacks, TurnManager
from ..llm.ollama_client import OllamaClient, OllamaError
from ..memory.store import MemoryStore
from ..memory.summarizer import Summarizer
from ..pipeline import ListeningPipeline, PipelineCallbacks, _default_source_factory
from ..stt.streaming import TranscriptUpdate
from ..tasks.brief import BriefWriter
from ..tasks.coordinator import TaskCoordinator
from ..tasks.desk import ToolDesk, live_status
from ..tasks.tools import TOOL_RULES, TOOLS
from ..tasks.worker import HermesWorker
from .memory_dialog import MemoryDialog
from .tasks_dialog import TasksDialog
from .phone_dialog import PhoneDialog
from .settings_dialog import SettingsDialog
from .widgets import StatusPill, TranscriptView, VoiceActivityMeter

log = logging.getLogger(__name__)


class PipelineBridge(QObject):
    """Re-emits pipeline callbacks (worker threads) as Qt signals (GUI thread)."""

    state = Signal(str)
    level = Signal(float, float, bool)
    speech_start = Signal(int)
    speech_end = Signal(int)
    transcript = Signal(object)
    error = Signal(str)
    info = Signal(str)

    def callbacks(self) -> PipelineCallbacks:
        return PipelineCallbacks(
            on_state=self.state.emit, on_level=self.level.emit,
            on_speech_start=self.speech_start.emit, on_speech_end=self.speech_end.emit,
            on_transcript=self.transcript.emit, on_error=self.error.emit, on_info=self.info.emit,
        )


class AgentBridge(QObject):
    state = Signal(str)
    reply_start = Signal(int)
    token = Signal(int, str)
    reply_done = Signal(int, str, object)
    error = Signal(str)
    health = Signal(bool, str)
    recall = Signal(int, object)
    memory_changed = Signal()
    tool = Signal(int, str, object, str)
    task_update = Signal(object)
    announce = Signal(object, str, str)
    worker_health = Signal(bool, str)

    def callbacks(self) -> AgentCallbacks:
        return AgentCallbacks(
            on_state=self.state.emit, on_reply_start=self.reply_start.emit,
            on_token=self.token.emit, on_reply_done=self.reply_done.emit, on_error=self.error.emit,
            on_recall=self.recall.emit, on_tool=self.tool.emit,
        )


class VoiceBridge(QObject):
    """Speaker + turn-manager events -> Qt signals."""

    speaking = Signal(bool)
    info = Signal(str)
    error = Signal(str)
    barge_in = Signal(int, str)
    stopped = Signal(str)
    echo = Signal(str)
    latency = Signal(int, float, bool)

    def speaker_callbacks(self) -> SpeakerCallbacks:
        return SpeakerCallbacks(on_speaking=self.speaking.emit, on_info=self.info.emit,
                                on_error=self.error.emit)

    def turn_callbacks(self) -> TurnCallbacks:
        return TurnCallbacks(on_barge_in=self.barge_in.emit, on_stopped=self.stopped.emit,
                             on_echo_ignored=self.echo.emit, on_voice_latency=self.latency.emit)


def _default_speaker(settings: Settings, callbacks: SpeakerCallbacks):
    from ..audio.output import SpeakerSink, resolve_output
    from ..speech.speaker import Speaker
    from ..tts.engine import KokoroEngine

    sink = SpeakerSink(resolve_output(settings.voice.output_device))
    model_dir = data_dir() / "models" / "kokoro"
    return Speaker(settings.voice, sink, lambda vs, progress: KokoroEngine(vs, model_dir, progress), callbacks)


class MainWindow(QMainWindow):
    def __init__(self, store: SettingsStore, pipeline_factory=None, device_lister=None,
                 agent_factory=None, model_lister=None, check_ollama: bool = True,
                 speaker_factory=None, output_lister=None, memory_factory=None, summarizer: bool = True,
                 worker_factory=None, phone_factory=None):
        super().__init__()
        self.store = store
        self.settings: Settings = store.load()
        self.bridge = PipelineBridge(self)
        self.abridge = AgentBridge(self)
        self.vbridge = VoiceBridge(self)
        self.phone = None
        factory = pipeline_factory or (lambda s, cb: ListeningPipeline(s, cb, source_factory=self._make_source))
        self.pipeline = factory(self.settings, self.bridge.callbacks())
        # speaking + turn-taking: the turn manager sits between pipeline, agent and speaker
        self.turns = TurnManager(self.settings.voice, self.vbridge.turn_callbacks())
        self.speaker = None
        self._voice_error = None
        try:
            self.speaker = (speaker_factory or _default_speaker)(
                self.settings, self.turns.wrap_speaker_callbacks(self.vbridge.speaker_callbacks()))
            if self.speaker is not None:
                self.speaker.start()
        except Exception as e:  # no output device, missing package...
            log.exception("Voice output unavailable")
            self.speaker, self._voice_error = None, f"Voice output unavailable: {e}"
        self.turns.speaker = self.speaker
        # long-session memory (SQLite): transcript, summaries, facts, topics, task memory
        self.memory = None
        self._memory_error = None
        if self.settings.memory.enabled:
            try:
                self.memory = (memory_factory or (lambda: MemoryStore(data_dir() / "memory.db")))()
                self.memory.start_session()
            except Exception as e:
                log.exception("Memory unavailable")
                self.memory, self._memory_error = None, f"Memory unavailable: {e}"
        # background work: Hermes through the task coordinator (Phase 5)
        self.coordinator = None
        self._worker_note = None
        worker = self._make_worker(worker_factory)
        if worker is not None:
            self.coordinator = TaskCoordinator(
                worker, BriefWriter(self.settings.assistant), store=self.memory,
                on_update=self.abridge.task_update.emit,
                announce=lambda t, text, imp: self.abridge.announce.emit(t, text, imp))
        self._resume_tasks()
        self._announce_queue: list[tuple[float, str, str]] = []   # (time, text, importance)
        self._last_milestone = 0.0
        desk = ToolDesk(self.coordinator, self._recent_context) if self.coordinator else None
        afactory = agent_factory or (lambda s, cb: ConversationAgent(
            s.assistant, cb, memory=self.memory, memory_settings=s.memory,
            tools=TOOLS if desk else None, tool_handler=desk, tool_rules=TOOL_RULES,
            live_note=(lambda text: live_status(self.coordinator, text)) if desk else None,
            promise_hook=desk.kept_promise if desk else None))
        self.agent = afactory(self.settings, self.turns.wrap_agent_callbacks(self.abridge.callbacks()))
        self.turns.agent = self.agent
        self._agent_state = "idle"
        self._speaking = False
        self._hearing = False
        self.summarizer = None
        if self.memory is not None and summarizer:
            self.summarizer = Summarizer(self.memory, self.settings.assistant, self.settings.memory,
                                         is_busy=self._is_busy, on_update=self.abridge.memory_changed.emit)
            self.summarizer.start()
        self._output_lister = output_lister or _list_output_labels
        self._device_lister = device_lister or _list_device_labels
        self._model_lister = model_lister
        self.setWindowTitle("Local Voice Assistant")
        self.resize(1000, 760)
        self._build()
        self._wire()
        self._refresh_devices()
        self._restore_transcript()
        self._refresh_memory_label()
        if self._voice_error:
            self.transcript.add_system(f"⚠ {self._voice_error}. Replies are shown as text only.")
        if self._memory_error:
            self.transcript.add_system(f"⚠ {self._memory_error}. This conversation won't be remembered.")
        if self._worker_note:
            self.transcript.add_system(self._worker_note)
        self._start_phone(phone_factory)
        self._announce_timer = QTimer(self)
        self._announce_timer.timeout.connect(self._deliver_announcements)
        self._announce_timer.start(1000)
        if self.coordinator is not None:
            self._worker_timer = QTimer(self)
            self._worker_timer.timeout.connect(self._check_worker)
            self._worker_timer.start(20000)
            QTimer.singleShot(500, self._check_worker)
        if check_ollama:
            self._check_ollama()

    # -- layout --------------------------------------------------------------
    def _build(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QFrame(objectName="Header")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(18, 10, 18, 10)
        title = QLabel("Local Voice Assistant", objectName="Title")
        self.pill = StatusPill()
        self.assist_pill = StatusPill()
        self.assist_pill.set_state("ready")
        self.engine_label = QLabel("Speech model not loaded", objectName="Dim")
        self.llm_label = QLabel(self.settings.assistant.model, objectName="Dim")
        self.voice_label = QLabel("Voice off" if self.speaker is None else "Voice loading…", objectName="Dim")
        hl.addWidget(title)
        hl.addSpacing(12)
        hl.addWidget(self.pill)
        hl.addWidget(self.assist_pill)
        hl.addStretch(1)
        info = QVBoxLayout()
        info.setSpacing(0)
        for lbl in (self.llm_label, self.engine_label, self.voice_label):
            lbl.setAlignment(Qt.AlignRight)
            info.addWidget(lbl)
        hl.addLayout(info)
        root.addWidget(header)

        self.transcript = TranscriptView()
        root.addWidget(self.transcript, 1)

        footer = QFrame(objectName="Footer")
        fl = QVBoxLayout(footer)
        fl.setContentsMargins(18, 12, 18, 12)
        row = QHBoxLayout()
        self.mic_btn = QPushButton("🎙", objectName="MicButton")
        self.mic_btn.setToolTip("Start / stop listening (Ctrl+Space)")
        self.mic_btn.setCursor(Qt.PointingHandCursor)
        self.meter = VoiceActivityMeter()
        row.addWidget(self.mic_btn)
        row.addSpacing(10)
        row.addWidget(self.meter, 1)
        fl.addLayout(row)

        row_t = QHBoxLayout()
        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Type a message and press Enter")
        self.send_btn = QPushButton("Send")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setToolTip("Stop talking / stop the reply (Esc, or say \"stop\")")
        self.stop_btn.setEnabled(False)
        self.voice_btn = QPushButton()
        self.voice_btn.setCheckable(True)
        self.voice_btn.setToolTip("Speak replies aloud")
        self.voice_btn.setEnabled(self.speaker is not None)
        self._sync_voice_btn()
        row_t.addWidget(self.text_input, 1)
        row_t.addWidget(self.send_btn)
        row_t.addWidget(self.stop_btn)
        row_t.addWidget(self.voice_btn)
        fl.addLayout(row_t)

        row2 = QHBoxLayout()
        self.device_combo = QComboBox()
        self.device_combo.setMinimumWidth(300)
        self.device_combo.setToolTip("Microphone")
        self.settings_btn = QPushButton("Settings")
        self.memory_btn = QPushButton("Memory")
        self.memory_btn.setToolTip("See, search, correct or delete what the assistant remembers")
        self.memory_btn.setEnabled(self.memory is not None)
        self.memory_label = QLabel("", objectName="Dim")
        self.tasks_btn = QPushButton("Tasks")
        self.tasks_btn.setToolTip("What Hermes is doing: real progress, approvals, stop, change")
        self.tasks_btn.setEnabled(self.coordinator is not None)
        self.worker_label = QLabel("Hermes: off" if self.coordinator is None else "Hermes: checking…",
                                   objectName="Dim")
        self.metric_label = QLabel("STT: —", objectName="Metric")
        self.llm_metric_label = QLabel("Reply: —", objectName="Metric")
        self.voice_metric_label = QLabel("Voice: —", objectName="Metric")
        row2.addWidget(QLabel("Mic", objectName="Dim"))
        row2.addWidget(self.device_combo)
        row2.addSpacing(12)
        row2.addWidget(self.memory_label)
        row2.addStretch(1)
        metrics = QVBoxLayout()
        metrics.setSpacing(0)
        metrics.addWidget(self.metric_label, alignment=Qt.AlignRight)
        metrics.addWidget(self.llm_metric_label, alignment=Qt.AlignRight)
        metrics.addWidget(self.voice_metric_label, alignment=Qt.AlignRight)
        row2.addLayout(metrics)
        row2.addSpacing(12)
        row2.addWidget(self.worker_label)
        row2.addWidget(self.tasks_btn)
        self.phone_btn = QPushButton("Phone")
        self.phone_btn.setToolTip("Use the assistant from your phone: pair, see and remove phones")
        self.phone_label = QLabel("", objectName="Dim")
        row2.addWidget(self.phone_label)
        row2.addWidget(self.phone_btn)
        row2.addWidget(self.memory_btn)
        row2.addWidget(self.settings_btn)
        fl.addLayout(row2)
        root.addWidget(footer)
        self.setCentralWidget(central)

    def _wire(self) -> None:
        b = self.bridge
        b.state.connect(self._on_state)
        b.level.connect(self.meter.push)
        b.speech_start.connect(self.transcript.begin_utterance)
        b.speech_start.connect(self.turns.speech_started)
        b.speech_end.connect(self.turns.speech_ended)
        b.transcript.connect(self._on_transcript)
        b.error.connect(self._on_error)
        b.info.connect(self._on_info)
        a = self.abridge
        a.state.connect(self._on_agent_state)
        a.reply_start.connect(lambda rid: self.transcript.begin_reply(rid))
        a.token.connect(self.transcript.append_reply)
        a.reply_start.connect(lambda rid: self._to_phone({"type": "reply_start", "id": rid}))
        a.token.connect(lambda rid, text: self._to_phone({"type": "token", "id": rid, "text": text}))
        self.phone_btn.clicked.connect(self.open_phone)
        a.reply_done.connect(self._on_reply_done)
        a.error.connect(self._on_error)
        a.health.connect(self._on_health)
        a.recall.connect(self.transcript.add_recall)
        a.tool.connect(self._on_tool)
        a.task_update.connect(self._on_task_update)
        a.announce.connect(self._queue_announcement)
        a.worker_health.connect(self._on_worker_health)
        self.tasks_btn.clicked.connect(self.open_tasks)
        a.memory_changed.connect(self._refresh_memory_label)
        self.transcript.recall_clicked.connect(self.open_memory)
        self.memory_btn.clicked.connect(lambda: self.open_memory())
        b.speech_start.connect(lambda _u: self.summarizer and self.summarizer.activity())
        self.mic_btn.clicked.connect(self.toggle_listening)
        self.settings_btn.clicked.connect(self.open_settings)
        self.device_combo.activated.connect(self._device_chosen)
        self.text_input.returnPressed.connect(self.send_text)
        self.send_btn.clicked.connect(self.send_text)
        self.stop_btn.clicked.connect(self.turns.stop_all)
        self.voice_btn.toggled.connect(self._voice_toggled)
        QShortcut(QKeySequence("Ctrl+Space"), self, activated=self.toggle_listening)
        QShortcut(QKeySequence("Esc"), self, activated=self.turns.stop_all)
        v = self.vbridge
        v.speaking.connect(self._on_speaking)
        v.info.connect(self._on_voice_info)
        v.error.connect(self._on_voice_error)
        v.barge_in.connect(self.transcript.mark_cut_off)
        v.barge_in.connect(lambda rid, _t: self._to_phone({"type": "cut", "id": rid}))
        v.echo.connect(lambda t: log.info("Ignored own voice: %r", t))
        v.latency.connect(self._on_voice_latency)

    # -- Ollama health ---------------------------------------------------------
    def _check_ollama(self) -> None:
        a = self.settings.assistant

        def work():
            try:
                client = OllamaClient(a.ollama_url)
                models = client.list_models()
                if a.model not in models:
                    self.abridge.health.emit(False, f"Model {a.model} is not installed in Ollama "
                                                    f"(run: ollama pull {a.model})")
                    return
                self.abridge.health.emit(True, f"Ollama {client.version()} · loading {a.model}")
                self.agent.preload()
            except OllamaError as e:
                self.abridge.health.emit(False, str(e))
        threading.Thread(target=work, name="ollama-health", daemon=True).start()

    @Slot(bool, str)
    def _on_health(self, ok: bool, msg: str) -> None:
        self.assist_pill.set_state("ready" if ok else "offline")
        if not ok:
            self.transcript.add_system(f"⚠ {msg}. Transcription still works; replies need Ollama.")

    # -- actions -------------------------------------------------------------
    @Slot()
    def send_text(self) -> None:
        text = self.text_input.text().strip()
        if not text:
            return
        self.text_input.clear()
        self.transcript.add_user_text(text)
        if self.phone:
            self.phone.use_device("laptop")
            self._to_phone({"type": "user", "id": f"t{time.time_ns()}", "text": text, "final": True})
        if self.summarizer:
            self.summarizer.activity()
        self.turns.typed(text)

    @Slot()
    def toggle_listening(self) -> None:
        if self.pipeline.running:
            self.mic_btn.setEnabled(False)  # re-enabled when the pipeline reports idle
            self.pipeline.stop(timeout=0)    # non-blocking; the worker finishes in background
            if self.phone:
                self.phone.mic_route = "laptop"
        else:
            if self.phone:
                self.phone.mic_route = "laptop"
                self.phone.use_device("laptop")
            self.pipeline.update_settings(self.settings)
            self.pipeline.start()
            self._set_active(True)

    def _set_active(self, active: bool) -> None:
        self.mic_btn.setProperty("active", active)
        self.mic_btn.style().unpolish(self.mic_btn)
        self.mic_btn.style().polish(self.mic_btn)
        self.device_combo.setEnabled(not active)

    def _refresh_devices(self) -> None:
        self.device_combo.clear()
        self.device_combo.addItem("System default", None)
        try:
            for label in self._device_lister():
                self.device_combo.addItem(label, label)
        except Exception as e:
            log.warning("Could not list audio devices: %s", e)
        idx = self.device_combo.findData(self.settings.audio.input_device)
        self.device_combo.setCurrentIndex(max(0, idx))

    @Slot(int)
    def _device_chosen(self, _i: int) -> None:
        self.settings.audio.input_device = self.device_combo.currentData()
        self.store.save(self.settings)

    @Slot()
    def open_settings(self) -> None:
        try:
            outputs = self._output_lister()
        except Exception:  # noqa: BLE001
            outputs = []
        dlg = SettingsDialog(self.settings, [self.device_combo.itemData(i)
                                             for i in range(1, self.device_combo.count())], self,
                             model_lister=self._model_lister, output_devices=outputs)
        if dlg.exec():
            old_model = self.settings.assistant.model
            self.settings = dlg.result_settings()
            self.store.save(self.settings)
            self._refresh_devices()
            self.pipeline.update_settings(self.settings)
            self.agent.update_settings(self.settings.assistant)
            self.turns.update_settings(self.settings.voice)
            if self.speaker is not None:
                self.speaker.update_settings(self.settings.voice)
            self._sync_voice_btn()
            self.llm_label.setText(self.settings.assistant.model)
            if self.settings.assistant.model != old_model:
                self._check_ollama()
            if self.pipeline.running:
                self.transcript.add_system("Speech settings apply the next time you start listening.")

    # -- pipeline events -----------------------------------------------------
    @Slot(str)
    def _on_state(self, state: str) -> None:
        self._hearing = state == "hearing"
        self.pill.set_state(state)
        if self.phone:
            self.phone.set_state(listen=state)
        if state == "listening":
            self._set_active(True)      # also when the phone started it
        if state in ("idle", "error"):
            self._set_active(False)
            self.meter.clear()
        self.mic_btn.setEnabled(True)

    @Slot(object)
    def _on_transcript(self, u: TranscriptUpdate) -> None:
        if u.final:
            s = self.pipeline.stats.summary()
            if s["final_p50_ms"] is not None:
                self.metric_label.setText(
                    f"STT turn end→text  last {u.latency_ms:.0f} ms · median {s['final_p50_ms']:.0f} ms"
                )
            # reconstruct when the turn ended, for end-to-end latency
            speech_end = time.perf_counter() - u.latency_ms / 1000
            outcome = self.turns.final(u.utt_id, u.text, speech_end) if u.text else "empty"
            if outcome == "echo":
                self.transcript.finalize(u.utt_id, "")   # its own voice: drop the bubble
                self._to_phone({"type": "user_drop", "id": f"u{u.utt_id}"})
                return
            self._to_phone({"type": "user", "id": f"u{u.utt_id}", "text": u.text, "final": True})
            meta = f"{u.audio_seconds:.1f}s · STT {u.latency_ms:.0f} ms"
            self.transcript.finalize(u.utt_id, u.text, meta + (" · stop" if outcome == "stop" else ""))
        else:
            self.transcript.update_partial(u.utt_id, u.text)
            self.turns.partial(u.utt_id, u.text)
            self._to_phone({"type": "user", "id": f"u{u.utt_id}", "text": u.text, "final": False})

    # -- agent events --------------------------------------------------------
    @Slot(str)
    def _on_agent_state(self, state: str) -> None:
        self._agent_state = state
        self._refresh_assist_state()

    def _refresh_assist_state(self) -> None:
        state = "speaking" if self._speaking else ("ready" if self._agent_state == "idle" else self._agent_state)
        if self.assist_pill.state != "offline" or state != "ready":
            self.assist_pill.set_state(state)
        if self.phone:
            self.phone.set_state(assist=state)
        self.stop_btn.setEnabled(self._speaking or self._agent_state in ("thinking", "replying"))

    # -- voice events --------------------------------------------------------
    @Slot(bool)
    def _on_speaking(self, on: bool) -> None:
        self._speaking = on
        self._refresh_assist_state()

    @Slot(str)
    def _on_voice_info(self, msg: str) -> None:
        if msg.startswith("Voice ready: "):
            self.voice_label.setText(msg.removeprefix("Voice ready: "))
        else:
            self.voice_label.setText(msg)

    @Slot(str)
    def _on_voice_error(self, msg: str) -> None:
        self.voice_label.setText("Voice unavailable")
        self.transcript.add_system(f"⚠ {msg}")

    @Slot(int, float, bool)
    def _on_voice_latency(self, _rid: int, ms: float, from_speech: bool) -> None:
        what = "turn end→first sound" if from_speech else "send→first sound"
        self.voice_metric_label.setText(f"Voice: {what} {ms:.0f} ms")

    def _sync_voice_btn(self) -> None:
        on = self.speaker is not None and self.settings.voice.enabled
        self.voice_btn.blockSignals(True)
        self.voice_btn.setChecked(on)
        self.voice_btn.blockSignals(False)
        self.voice_btn.setText("🔊 Voice" if on else "🔇 Voice")

    @Slot(bool)
    def _voice_toggled(self, on: bool) -> None:
        if not on and self._speaking:
            self.turns.stop_all()
        self.settings.voice.enabled = on
        self.store.save(self.settings)
        self._sync_voice_btn()

    # -- background tasks (Hermes) --------------------------------------------
    def _make_worker(self, worker_factory):
        w = self.settings.worker
        if worker_factory is not None:
            return worker_factory(self.settings)
        if not w.enabled:
            return None
        key_path = data_dir() / w.key_file
        if not key_path.exists():
            self._worker_note = ("Hermes isn't set up on this computer (no API key file), so background tasks "
                                 "are off. See docs/HERMES.md.")
            return None
        return HermesWorker(w.url, key_path.read_text(encoding="utf-8").strip())

    def _resume_tasks(self) -> None:
        """Re-attach to tasks still running on Hermes (in the background: the worker may be slow
        or offline); mark the rest as no longer followed."""
        if self.memory is None:
            return
        rows = self.memory.resumable_tasks() if self.coordinator is not None else []

        def work():
            kept = self.coordinator.reattach(rows) if rows else []
            self.memory.mark_stale_tasks(keep=tuple(kept))
            for tid in kept:
                self.abridge.task_update.emit(self.coordinator.tasks[tid])
        if rows:
            threading.Thread(target=work, name="resume-tasks", daemon=True).start()
        else:
            self.memory.mark_stale_tasks()

    def _recent_context(self) -> str:
        turns = [t for t in list(getattr(self.agent, "history", []))[-8:] if t.role in ("user", "assistant")]
        return "\n".join(f"{'User' if t.role == 'user' else 'Assistant'}: {t.content[:400]}" for t in turns)

    def _check_worker(self) -> None:
        def work():
            ok, msg = self.coordinator.worker.health()
            self.abridge.worker_health.emit(ok, msg)
        threading.Thread(target=work, name="worker-health", daemon=True).start()

    @Slot(bool, str)
    def _on_worker_health(self, ok: bool, msg: str) -> None:
        active = len(self.coordinator.active()) if self.coordinator else 0
        self.worker_label.setText(("Hermes: connected" if ok else "Hermes: offline")
                                  + (f" · {active} active" if active else ""))
        self.worker_label.setToolTip(msg)

    @Slot(int, str, object, str)
    def _on_tool(self, _rid: int, name: str, args: object, result: str) -> None:
        label = {"delegate_task": "handed to Hermes", "task_status": "checked Hermes", "stop_task": "stop sent",
                 "change_task": "change sent", "approve_plan": "plan approval", "answer_approval": "permission answer"}
        self.transcript.add_system(f"🛠 {label.get(name, name)}: {result[:160]}")

    @Slot(object)
    def _on_task_update(self, _task) -> None:
        if self.phone:
            self.phone.tasks_changed()
        if self.coordinator is not None:
            active = len(self.coordinator.active())
            base = self.worker_label.text().split(" · ")[0]
            self.worker_label.setText(base + (f" · {active} active" if active else ""))
        dlg = getattr(self, "_tasks_dialog", None)
        if dlg is not None and dlg.isVisible():
            dlg.refresh()

    @Slot(object, str, str)
    def _queue_announcement(self, _task, text: str, importance: str) -> None:
        now = time.time()
        if importance != "high":
            if not self.settings.worker.announce_milestones or now - self._last_milestone < self.settings.worker.milestone_gap_s:
                return
            self._last_milestone = now
        self._announce_queue.append((now, text, importance))
        if importance == "high":
            self.transcript.add_system(f"📣 {text[:200]}")

    def _deliver_announcements(self) -> None:
        """Speak background news only when nobody is talking and nothing is being said."""
        if not self._announce_queue or self._is_busy() or getattr(self.agent, "busy", False):
            return
        now = time.time()
        self._announce_queue = [a for a in self._announce_queue if a[2] == "high" or now - a[0] < 300]
        if not self._announce_queue:
            return
        ts, text, imp = self._announce_queue[0]
        if hasattr(self.agent, "announce") and self.agent.announce(text):
            self._announce_queue.pop(0)

    @Slot()
    def open_tasks(self) -> None:
        if self.coordinator is None:
            return
        self._tasks_dialog = TasksDialog(self.coordinator, self)
        self._tasks_dialog.exec()
        self._tasks_dialog = None

    # -- phone app ------------------------------------------------------------
    def _make_source(self, settings):
        return self.phone.make_source(settings) if self.phone else _default_source_factory(settings)

    def _start_phone(self, phone_factory) -> None:
        if not self.settings.phone.enabled or (phone_factory is None and os.environ.get("VA_PHONE_OFF")):
            self.phone_btn.setEnabled(False)
            self.phone_label.setText("Phone: off")
            return
        try:
            from .phone_link import PhoneLink
            self.phone = (phone_factory or PhoneLink)(self)
        except ImportError as e:      # aiohttp not installed
            self.phone_btn.setEnabled(False)
            self.phone_label.setText("Phone: unavailable")
            self.transcript.add_system(f"⚠ Phone app unavailable ({e}).")
            return
        if self.phone.error:
            self.transcript.add_system(f"⚠ {self.phone.error}")
            self.phone_label.setText("Phone: off")
            self.phone = None
            self.phone_btn.setEnabled(False)
            return
        self.phone.attach_speaker(self.speaker)
        self.phone.notice.connect(self.transcript.add_system)
        self.phone.clients_changed.connect(self._refresh_phone_label)
        add_system = self.transcript.add_system

        def add_system_too(text, *a, **kw):        # notices show on the phone as well
            add_system(text, *a, **kw)
            self._to_phone({"type": "system", "text": text})
        self.transcript.add_system = add_system_too
        self._refresh_phone_label()

    def _to_phone(self, event: dict) -> None:
        if self.phone is not None:
            self.phone.emit(event)

    @Slot()
    def _refresh_phone_label(self) -> None:
        if self.phone is None:
            return
        names = self.phone.hub.connected_names()
        self.phone_label.setText(f"Phone: {', '.join(names)} connected" if names else "Phone: none connected")

    @Slot()
    def open_phone(self) -> None:
        if self.phone is None:
            return
        PhoneDialog(self.phone, self).exec()

    # -- memory --------------------------------------------------------------
    def _is_busy(self) -> bool:
        """Read from the summarizer thread: plain attributes only."""
        return self._hearing or self._speaking or self._agent_state != "idle"

    def _restore_transcript(self) -> None:
        if self.memory is None or not getattr(self.agent, "history", None):
            return
        turns = list(self.agent.history)[-30:]
        for t in turns:
            self.transcript.add_restored(t.role, t.content.replace(" [cut off]", ""), t.ts, t.interrupted)
        total = self.memory.turn_count()
        self.transcript.add_system(f"Restored from memory: the last {len(turns)} of {total} turns. "
                                   "Earlier ones are summarized and searchable (Memory button).")

    @Slot()
    def _refresh_memory_label(self) -> None:
        if self.memory is None:
            self.memory_label.setText("Memory off")
            return
        st = self.memory.stats()
        tops = self.memory.topics(1)
        topic = f" · topic: {tops[-1]['label']}" if tops else ""
        self.memory_label.setText(f"Memory: {st['turns']} turns · {st['facts']} facts{topic}")

    @Slot()
    def open_memory(self, turn_id: int | None = None) -> None:
        if self.memory is None:
            return
        dlg = MemoryDialog(self.memory, self, on_changed=self._refresh_memory_label,
                           on_forget_all=self.agent.clear_history,
                           on_turn_deleted=getattr(self.agent, "forget_turn", lambda _i: None))
        if turn_id is not None:
            dlg.show_turn(turn_id)
        dlg.exec()

    @Slot(int, str, object)
    def _on_reply_done(self, rid: int, text: str, m: ReplyMetrics) -> None:
        if self.summarizer:
            self.summarizer.poke()
        self._refresh_memory_label()
        bits = []
        if m.interrupted:
            bits.append("interrupted")
        if m.first_token_ms is not None:
            bits.append(f"first word {m.first_token_ms:.0f} ms")
        if m.tokens_per_s:
            bits.append(f"{m.tokens_per_s:.1f} tok/s")
        self.transcript.finish_reply(rid, text, " · ".join(bits))
        self._to_phone({"type": "reply_done", "id": rid, "text": text, "cut": bool(m.interrupted)})
        parts = []
        if m.speech_to_first_token_ms is not None:
            parts.append(f"turn end→first word {m.speech_to_first_token_ms:.0f} ms")
        elif m.first_token_ms is not None:
            parts.append(f"first word {m.first_token_ms:.0f} ms")
        if m.tokens_per_s:
            parts.append(f"{m.tokens_per_s:.1f} tok/s")
        if parts:
            self.llm_metric_label.setText("Reply: " + " · ".join(parts))

    @Slot(str)
    def _on_error(self, msg: str) -> None:
        self.transcript.add_system(f"⚠ {msg}")

    @Slot(str)
    def _on_info(self, msg: str) -> None:
        self.engine_label.setText(msg.removeprefix("Speech model ready: "))

    def closeEvent(self, ev) -> None:
        if self.pipeline.running:
            self.pipeline.stop(timeout=3)
        if self.phone is not None:
            self.phone.close()
        self.agent.close()
        if self.speaker is not None:
            self.speaker.close()
        if self.summarizer is not None:
            self.summarizer.close()
        if self.coordinator is not None:
            self.coordinator.worker.close()
        if self.memory is not None:
            self.memory.close()
        super().closeEvent(ev)


def _list_output_labels() -> list[str]:
    from ..audio.output import list_output_labels

    return list_output_labels()


def _list_device_labels() -> list[str]:
    from ..audio.capture import list_input_devices

    return [d.label for d in list_input_devices()]
