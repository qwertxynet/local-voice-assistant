"""Settings: defaults merged with a user settings file, persisted as YAML.

The data directory is resolved in this order:
1. ``VA_DATA_DIR`` environment variable
2. Packaged build: ``%LOCALAPPDATA%/LocalVoiceAssistant`` on Windows,
   ``$XDG_DATA_HOME/LocalVoiceAssistant`` (``~/.local/share/...``) on Linux
3. ``<repo>/data`` when running from source
"""
from __future__ import annotations

import copy
import os
import sys
import threading
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any

import yaml

APP_NAME = "LocalVoiceAssistant"


def data_dir() -> Path:
    env = os.environ.get("VA_DATA_DIR")
    if env:
        p = Path(env)
    elif getattr(sys, "frozen", False):
        if sys.platform == "win32":
            p = Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME
        else:  # Linux: XDG base directory spec
            p = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP_NAME
    else:
        p = Path(__file__).resolve().parents[2] / "data"
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class AudioSettings:
    input_device: str | None = None   # device name; None = system default
    block_ms: int = 32                # capture block size (512 samples @16 kHz)
    speech_diagnostics: bool = False  # save recent microphone and STT audio locally


@dataclass
class VadSettings:
    speech_threshold: float = 0.5     # Silero probability to count a frame as speech
    min_speech_ms: int = 200          # speech must last this long to open a turn
    end_silence_ms: int = 700         # silence that closes your turn
    pre_roll_ms: int = 300            # audio kept before speech onset
    max_utterance_s: float = 28.0     # force a final transcript after this long


@dataclass
class SttSettings:
    model: str = "tiny.en"            # faster-whisper model name or local path (benchmarked: see docs/STATUS.md)
    device: str = "cpu"               # cpu | cuda | auto | npu (Intel NPU through OpenVINO)
    compute_type: str = "int8"        # int8 for CPU, float16/float32 for GPU
    cpu_threads: int = 4
    partial_interval_ms: int = 700    # how often to refresh the live partial
    caption_device: str = ""          # "npu" = live captions on the Intel NPU, finals stay on `device`
    final_beam_size: int = 1
    language: str = "en"


DEFAULT_PERSONA = """You are the user's personal voice assistant: a witty, capable friend, male, calm by default.
Your replies are spoken aloud, so write plain conversational sentences: no markdown, no lists, no emoji, no headings.
Keep it short: usually one to three sentences. Be direct. If the user needs to do something, give one step at a time.
Dry humor and quips are welcome when they fit; don't force jokes. Push back honestly on genuinely bad plans.
If you don't know something, say so plainly. Never invent facts about the user or past conversations.
You can do simple things on either laptop with your quick tools (make, read and list files, check memory, open approved apps); \
you can't change settings or delete files. Bigger computer work goes to Hermes.
If one of your earlier replies ends with "[cut off]", the user interrupted you there and only heard the part before it.
You have a memory of earlier conversations, shown to you in notes. Only claim to remember what is in the notes or in \
this conversation; if it isn't there, say you don't remember. Never invent past conversations, names or details."""


@dataclass
class AssistantSettings:
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "huihui_ai/qwen3.5-abliterated:4b"   # 2b is faster but less accurate (docs/STATUS.md)
    persona: str = DEFAULT_PERSONA
    temperature: float = 0.7
    num_ctx: int = 8192               # context window given to Ollama (the quick tools need ~3.1k tokens)
    max_reply_tokens: int = 300
    history_chars: int = 9000         # recent verbatim history kept in the prompt (~2.5k tokens)
    num_gpu: int = -1                 # -1 = let Ollama decide; 0 = CPU only
    keep_alive: str = "30m"
    fast_tools: bool = True           # the chat model's own quick tools on both laptops (off = everything goes to Hermes)


@dataclass
class VoiceSettings:
    enabled: bool = True              # speak replies aloud
    engine: str = "kokoro"
    voice: str = "am_michael"         # Kokoro voice id (am_/bm_ = US/UK male)
    speed: float = 1.0
    device: str = "auto"              # auto | cpu | cuda (TTS inference)
    output_device: str | None = None  # speaker name; None = system default
    # Interrupting the assistant while it talks:
    #   careful: stop once your first words are recognised and don't match its own
    #            voice (works without echo cancellation, ~0.8 s to react)
    #   fast:    stop after barge_confirm_ms of continuous speech (needs echo
    #            cancellation or headphones, otherwise its own voice interrupts it)
    #   off:     no early stop: it talks until your sentence is transcribed (or "stop")
    barge_in: str = "careful"
    barge_confirm_ms: int = 300
    duck_gain: float = 0.3            # volume while you might be interrupting


@dataclass
class MemorySettings:
    enabled: bool = True              # store the conversation in data/memory.db
    verbatim_chars: int = 2400        # recent turns sent word for word (~600 tokens)
    memory_chars: int = 1500          # facts + summaries + topics + recalled excerpts
    summarize_chunk_chars: int = 2500  # summarize older turns in stretches this long
    recall_k: int = 3                 # earlier passages retrieved per message (full-text search)
    facts_k: int = 14                 # facts included per prompt
    summaries_k: int = 4              # most recent summaries included
    summarize_when_idle_s: float = 20.0  # only in real pauses: it shares the model and its prompt cache
    summary_device: str = ""         # "npu" = summaries on the Intel NPU (Phi-3.5-mini), off the chat model


@dataclass
class WorkerSettings:
    enabled: bool = True                      # off if no key file is found
    url: str = "http://127.0.0.1:8642"        # Hermes Agent API (local, or a tunnel to the other laptop)
    key_file: str = "hermes_api_key.txt"      # in the data folder; never stored in settings.yaml
    announce_milestones: bool = True          # speak Hermes's progress notes (rate-limited), not only results
    milestone_gap_s: float = 120.0
    hermes_model: str = ""                    # model for new Hermes tasks; "" = Hermes's own default
    work_dir: str = ""                        # where Hermes saves files on the worker laptop (told to the chat model)
    hermes_effort: str = ""                   # none|minimal|low|medium|high|xhigh; "" = Hermes's own default
    advisor_enabled: bool = False
    advisor_bridge: bool = False
    auto_approve: bool = False
    models_url: str = ""                      # model service on the worker laptop, e.g. http://<ip>:8643
    models_key_file: str = "modelhost_key.txt"  # in the data folder; never stored in settings.yaml


def _local_worker() -> "WorkerSettings":
    """Hermes on this laptop (the 3591), on the shared chat 4B. Off until its URL is set."""
    return WorkerSettings(enabled=False, url="", key_file="hermes_local_key.txt", models_key_file="")


@dataclass
class PhoneSettings:
    enabled: bool = True                      # the phone app server (needs aiohttp)
    port: int = 8765                          # bound to 127.0.0.1 only; `tailscale serve` brings it to the phone
    require_tailscale: bool = True            # only accept requests that came through `tailscale serve`
    allowed_login: str = ""                   # Tailscale account allowed in; "" = this computer's own account


@dataclass
class Settings:
    audio: AudioSettings = field(default_factory=AudioSettings)
    vad: VadSettings = field(default_factory=VadSettings)
    stt: SttSettings = field(default_factory=SttSettings)
    assistant: AssistantSettings = field(default_factory=AssistantSettings)
    voice: VoiceSettings = field(default_factory=VoiceSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    worker: WorkerSettings = field(default_factory=WorkerSettings)          # Hermes on the 3520 (35B)
    worker_local: WorkerSettings = field(default_factory=_local_worker)     # Hermes on the 3591 (4B)
    phone: PhoneSettings = field(default_factory=PhoneSettings)

    # ---- (de)serialisation -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "Settings":
        s = cls()
        raw = raw or {}
        for f in fields(cls):
            section = getattr(s, f.name)
            values = raw.get(f.name) or {}
            if not isinstance(values, dict):
                continue
            known = {sf.name: sf.type for sf in fields(section)}
            for key, val in values.items():
                if key in known:
                    setattr(section, key, val)
        return s

    def copy(self) -> "Settings":
        return copy.deepcopy(self)


def nvidia_vram_mb() -> int | None:
    """Total VRAM of the first NVIDIA GPU, or None if there isn't one."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return int(out.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def hardware_defaults(s: Settings, vram_mb: int | None = -1) -> Settings:
    """First-run tuning, from measurements:
    - 3520 (2 GB GPU): Ollama's partial offload made the first word ~20x slower than pure
      CPU, so small GPUs get CPU-only chat.
    - 3591 (6 GB RTX 1000 Ada): small.en on CUDA float16 transcribes in ~107 ms with the
      4B chat model also on the GPU, so GPUs with 4 GB+ get the more accurate small.en."""
    if vram_mb == -1:
        vram_mb = nvidia_vram_mb()
    if vram_mb is None:
        return s
    if vram_mb < 4096:
        s.assistant.num_gpu = 0
    else:
        s.stt.model, s.stt.device, s.stt.compute_type = "small.en", "auto", "float16"
    return s


# Default persona lines that later versions changed. A saved persona still containing
# one (unedited default text) gets the new line; anything the user wrote is left alone.
_PERSONA_MIGRATIONS = [
    ("You have no tools yet: you cannot change settings, open apps or files, or act on the computer. "
     "If asked to, say so and tell the user how to do it.",
     "You cannot change settings, open apps or files, or act on the computer yourself. "
     "If asked to, say so and tell the user how to do it."),
]


def migrate(settings: "Settings") -> "Settings":
    persona = settings.assistant.persona
    flat = " ".join(persona.split())
    for old, new in _PERSONA_MIGRATIONS:
        if old in flat and old not in persona:   # stored with YAML line wrapping
            persona = flat
        persona = persona.replace(old, new)
    settings.assistant.persona = persona
    return settings


class SettingsStore:
    """Thread-safe load/save of the settings file."""

    def __init__(self, path: Path | None = None):
        self.path = path or (data_dir() / "settings.yaml")
        self._lock = threading.Lock()

    def load(self) -> Settings:
        with self._lock:
            if not self.path.exists():
                return hardware_defaults(Settings())
            try:
                raw = yaml.safe_load(self.path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                # A corrupt file must not stop the app from starting.
                backup = self.path.with_suffix(".corrupt.yaml")
                try:
                    self.path.replace(backup)
                except OSError:
                    pass
                return Settings()
            return migrate(Settings.from_dict(raw))

    def save(self, settings: Settings) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(yaml.safe_dump(settings.to_dict(), sort_keys=False), encoding="utf-8")
            os.replace(tmp, self.path)
