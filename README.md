# Local Voice Assistant

A local, real-time voice assistant: live transcription, a fast conversational
model (small Qwen via Ollama), and a background worker (Qwen 35B via Hermes
Agent) on a second laptop.

**Current state: Phase 3 of 8.** You talk, it transcribes live, replies with
small Qwen (Ollama) and speaks the reply (Kokoro), starting before the reply is
finished. You can talk over it to interrupt, or say "stop". See
[docs/STATUS.md](docs/STATUS.md) for what's tested and what isn't.

Requires [Ollama](https://ollama.com) running locally with the chat model
pulled, e.g. `ollama pull qwen3.5-voice:4b`.

## Machines & Runtime Configuration

| Machine | OS | Role |
|---|---|---|
| Precision 3591 (RTX 1000 Ada 6 GB, 15 GB RAM) | Linux Mint 22.3 | Voice app, STT, TTS, `qwen3.5-voice:4b` (all on the GPU) |
| Precision 3520 (i7-7820HQ, Quadro M620 2 GB, 32 GB RAM) | Windows 10 | Hermes + `qwen36-35b-hermes` worker (`100.66.59.70:8642` / `:8643`); dev machine |

### 3591 Hardware, Ollama & Swap Setup
- **Ollama**: `qwen3.5-voice:4b` with `num_ctx: 8192` in `data/settings.yaml`, `OLLAMA_NUM_PARALLEL=1`, `q8_0` KV cache, and `FLASH_ATTENTION=1`.
- **Memory / Swap**: 6 GiB `zstd` zram swap at priority `100` with `vm.swappiness=120`.

### 3520 Worker
- **Hermes / Model Endpoints**: `http://100.66.59.70:8642` (task/chat worker) and `http://100.66.59.70:8643` (models endpoint), running `qwen36-35b-hermes`.

The app is cross-platform (Python + PySide6). Single-laptop mode runs everything on one machine.

## Install and run

Windows (Python 3.13 required; 3.14+ not supported yet):

```powershell
scripts\install.ps1
scripts\run.ps1
```

Linux (tested on the 3591; with an NVIDIA GPU it installs the GPU builds):

```bash
scripts/install.sh
scripts/run.sh
```

The first time you press the mic button, the speech model downloads from
Hugging Face (~75–500 MB depending on model); the first start also downloads
the Kokoro voice (~350 MB). After that, everything runs offline.

## Using it

- Click the mic button (or **Ctrl+Space**) to start listening. Talk normally.
- Grey dashed bubble = live partial text; it turns solid when your turn ends.
- The meter turns green while speech is detected.
- When your turn ends, the assistant replies in a purple bubble, streaming as it generates.
- Or type in the message box and press Enter.
- Replies are spoken aloud (🔊 Voice button toggles it). The status shows **Speaking**.
- **Interrupt** by talking over it: its voice ducks at once and stops when it's sure it's you.
  The reply bubble then shows what you heard, with the unspoken rest struck through, and the
  assistant's memory of that turn only contains what you heard.
- Say **"stop"** (or "shut up", "be quiet") to silence it without a reply.
  **Stop** button / Esc does the same.
- Speakers + mic without echo cancellation: the assistant can hear itself. It filters its own
  words, but headphones or echo cancellation (Linux: see TROUBLESHOOTING) work best.
- **Memory**: everything you say is kept in `data/memory.db` (one conversation, forever).
  The assistant keeps recent turns word for word. It also uses summaries, facts it learned from you,
  and passages it looks up by date. When it can't find something, it says it doesn't remember.
  Replies that used memory show a **Recalled** line; click a date to see the passage in context.
  The **Memory** button lets you search, correct, delete or export everything, or forget it all.
  After a restart the conversation picks up where it left off.
- **Settings**: microphone, speech model, CPU/GPU, turn-taking sensitivity,
  chat model, temperature, CPU-only mode, the personality prompt, and the voice
  (voice, speed, speaker, interrupt mode: careful / fast / off).
  Saved to `data/settings.yaml` (packaged builds: `%LOCALAPPDATA%` / `~/.local/share`).

## Architecture & Implemented Features

### Voice Context Limits & Shrinking
- `MemorySettings` (`src/voice_assistant/config.py`): `verbatim_chars=2400` (recent turns sent word-for-word, ~600 tokens) and `memory_chars=1500` (facts, summaries, topics, and recalled excerpts).
- `TOOL_RULES` prompt instructions are capped at `<= 2000` chars, and learned skills are capped at `1x500` chars.
- **Auto-compaction**: `ConversationAgent.compact` / `ConversationAgent.auto_compact_if_needed` (`src/voice_assistant/llm/conversation.py`) automatically compacts conversation context when prompt usage reaches the 50% threshold.

### Usage & Context Pie Gauge
- `src/voice_assistant/ui/usage_pie.py` renders a live usage/context pie gauge in `MainWindow` and in `tools/irc_discord_viewer.py`.

### Phone Camera & Photo Upload
- **Phone Web UI** (`src/voice_assistant/phone/web/index.html`, `app.js`): `#cam-btn` opens `#camera-overlay` to capture a photo; `#photo-btn` opens the file picker.
- **Backend**: `POST /api/photo` (`src/voice_assistant/phone/hub.py`) receives uploaded images and passes them to `ConversationAgent` as vision images.

### Google Antigravity Bridge
- `src/voice_assistant/antigravity_bridge.py` connects the assistant to the `agy` remote-control daemon (`3591workstation`).
- Accessible from the Phone UI via **More -> Direct -> Antigravity** (`src/voice_assistant/ui/phone_link.py`).

### Discord-Style Interactive IRC Viewer
- `tools/irc_discord_viewer.py` tails `hermes-irc.log` in a Discord-style interactive UI with `@Antigravity`, `@Hermes`, and `@all` mention support and context usage display.

### Hermes Auto-Approve & TTS Dedupe
- `auto_approve: true` is enabled in `data/settings.yaml` for Hermes/worker tasks.
- `src/voice_assistant/ui/main_window.py` enforces a 60-second TTS announcement deduplication window so repeated task announcements are not spoken back-to-back.

### Pressure-Aware Offloading
- `src/voice_assistant/models/pressure.py` (`MemoryPressureMonitor`, `read_memory_pressure`) monitors `/proc/pressure/memory` (PSI) and available RAM with hysteresis.
- `src/voice_assistant/tasks/desk.py` and `service.py` (`/chat` passthrough) offload heavy tasks from the 3591 to the 3520 worker when the 3591 is under memory pressure.

## Tests and benchmarks

```powershell
scripts\test.ps1          # fast tests (fake STT engine, simulated mic)
scripts\test.ps1 -Slow    # also runs the real Whisper model
.venv\Scripts\python.exe tools\bench_stt.py   # measure STT on this machine
.venv\Scripts\python.exe tools\bench_llm.py   # measure chat models (needs Ollama)
.venv\Scripts\python.exe tools\bench_tts.py   # measure the Kokoro voice
.venv\Scripts\python.exe tools\memory_check.py  # memory with the real model (silent)
.venv\Scripts\python.exe tools\model_compare.py MODEL...  # compare chat models side by side (silent)
# Linux, end to end with real mic/speakers/models (plays test clips aloud):
PYTHONPATH=src .venv/bin/python tools/live_check.py
```

Benchmark results are saved to `docs/benchmarks/`.

## Layout

```
src/voice_assistant/
  audio/      capture.py (mic), resample.py, vad.py (streaming Silero), endpointing.py (turns)
  stt/        engine.py (faster-whisper), streaming.py (partial/final worker)
  audio/      output.py (speaker sink, virtual sink: swappable output, e.g. the phone later)
  llm/        ollama_client.py (streaming, cancellable), conversation.py (history, persona, interrupts, auto-compaction)
  tts/        engine.py (Kokoro, model download)
  speech/     chunker.py (reply -> phrases), speaker.py (synthesize, play, track what was heard)
  memory/     store.py (SQLite + FTS5), summarizer.py (background), context.py (prompt building, recall)
  models/     pressure.py (3591 -> 3520 memory-pressure offloading)
  phone/      hub.py (/api/photo, WebSocket/HTTP), web/ (camera & photo upload UI)
  tasks/      desk.py (Hermes task routing & pressure-aware offloading)
  antigravity_bridge.py  Google Antigravity remote-control bridge (3591workstation)
  turns.py    barge-in, "stop", echo filtering
  pipeline.py mic -> VAD -> turn detection -> STT, framework-free
  ui/         PySide6 main window, usage_pie.py, phone_link.py, widgets, settings and memory dialogs, theme
  config.py   settings + data directory
tests/        unit, pipeline and UI tests; fixtures are synthetic speech WAVs
tools/        bench_*.py, live_check.py, memory_check.py, model_compare.py, irc_discord_viewer.py
```

See also [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Optional face-input preview

On Linux, run `scripts/install-face-input.sh` once, then open **Face input** in the desktop assistant. The camera starts only when requested. Iris/head calibration and dwell selection currently operate in a preview grid; wake and stop gestures are opt-in.
- **Preview stability fixes**: `face_worker.py` includes a landmark guard for missing/invalid face landmarks, and `face_dialog.py` resets its watchdog timer properly on preview restart.
- See [docs/FACE-INPUT.md](docs/FACE-INPUT.md) for setup, controls and limitations.
