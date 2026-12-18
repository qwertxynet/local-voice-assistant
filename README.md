# Local Voice Assistant

A local, real-time voice assistant: live transcription, a fast conversational
model (small Qwen via Ollama), and a background worker (Qwen 35B via Hermes
Agent) on a second laptop.

**Current state: Phases 1–7 of 9 done.** You talk, it transcribes live, replies with
small Qwen (Ollama) and speaks the reply (Kokoro), starting before the reply is finished.
You can talk over it to interrupt, or say "stop". It remembers the conversation (SQLite),
hands real work to Hermes Agent on a 35B model running on a second laptop, reports
Hermes's real progress, and has a phone app (an installable web app over Tailscale).
Still to come: an agent dashboard and packaged builds. See
[docs/STATUS.md](docs/STATUS.md) for what's tested and what isn't.

Requires [Ollama](https://ollama.com) running locally with the chat model
pulled, e.g. `ollama pull huihui_ai/qwen3.5-abliterated:2b`.

## Machines

| Machine | OS | Role |
|---|---|---|
| Precision 3591 (RTX 1000 Ada 6 GB, 15 GB) | Linux Mint 22.3 | Voice app, STT, TTS, small Qwen (all on the GPU) |
| Precision 3520 (i7-7820HQ, Quadro M620 2 GB, 32 GB) | Windows 10 | Hermes + large Qwen worker; dev machine |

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
- **Background work (Hermes)**: ask for real work ("build me a landing page", "write a script that…")
  and the assistant hands it to Hermes Agent on the 35B model. Small, safe jobs start right away;
  big ones get a plan you approve first. Ask "what is Hermes doing?" or "how far is it?" and you get
  its real events (no made-up percentages). "Stop the task" / "change it to blue" work by voice.
  Saying just "stop" only silences the voice; it never touches background work.
  Hermes asks before risky actions (deleting files etc.); answer by voice or with the buttons in **Tasks**.
  While it works, Hermes writes a short note before every step ("Running the tests again, because
  the last run crashed"). Ask "what's it doing?" and the assistant answers from those notes. If they
  don't say, it puts your question in Hermes's mailbox ("Good question, I'm asking the big model").
  Hermes answers between steps, and you hear the answer. It never guesses.
  The **Tasks** button shows each task's brief, live timeline, approvals, stop, change and Ask Hermes.
  Setup: docs/HERMES.md (Hermes) and docs/NETWORK.md (two laptops over Tailscale).
- **Phone app**: the voice app serves a small web app on 127.0.0.1 only; `tailscale serve`
  brings it to your phone over HTTPS, inside your own tailnet. Pair a phone once with a 6-digit
  code (**Phone** button), then add it to the home screen. Tap the mic once and talk hands-free;
  the reply plays on the phone. Approve Hermes's requests and follow tasks there too.
  Plan and details: docs/PHONE-PLAN.md.
- **Settings**: microphone, speech model, CPU/GPU, turn-taking sensitivity,
  chat model, temperature, CPU-only mode, the personality prompt, and the voice
  (voice, speed, speaker, interrupt mode: careful / fast / off).
  Saved to `data/settings.yaml` (packaged builds: `%LOCALAPPDATA%` / `~/.local/share`).

## Tests and benchmarks

```powershell
scripts\test.ps1          # fast tests (fake STT engine, simulated mic)
scripts\test.ps1 -Slow    # also runs the real Whisper model
.venv\Scripts\python.exe tools\bench_stt.py   # measure STT on this machine
.venv\Scripts\python.exe tools\bench_llm.py   # measure chat models (needs Ollama)
.venv\Scripts\python.exe tools\bench_tts.py   # measure the Kokoro voice
.venv\Scripts\python.exe tools\memory_check.py  # memory with the real model (silent)
.venv\Scripts\python.exe tools\model_compare.py MODEL...  # compare chat models side by side (silent)
.venv\Scripts\python.exe tools\tool_call_check.py MODEL 3  # does the chat model pick the right Hermes tool?
.venv\Scripts\python.exe tools\hermes_check.py hello|build|approval|stop  # real Hermes task via the coordinator
.venv\Scripts\python.exe tools\bluff_check.py MODEL 3  # does the chat model stick to Hermes's notes? (silent)
# Linux, end to end with real mic/speakers/models (plays test clips aloud):
PYTHONPATH=src .venv/bin/python tools/live_check.py
```

Benchmark results are saved to `docs/benchmarks/`.

## Layout

```
src/voice_assistant/
  audio/      capture.py (mic), resample.py, vad.py (streaming Silero), endpointing.py (turns)
  stt/        engine.py (faster-whisper), streaming.py (partial/final worker)
  audio/      output.py (speaker sink, virtual sink: swappable output)
  llm/        ollama_client.py (streaming, cancellable), conversation.py (history, persona, interrupts)
  tts/        engine.py (Kokoro, model download)
  speech/     chunker.py (reply -> phrases), speaker.py (synthesize, play, track what was heard)
  memory/     store.py (SQLite + FTS5), summarizer.py (background), context.py (prompt building, recall)
  tasks/      worker.py (Hermes HTTP + SSE client), coordinator.py (task states, real progress),
              brief.py (request -> structured brief), tools.py (tool schemas + rules), desk.py (tool calls)
  phone/      hub.py (web server + WebSocket), pairing.py, audio.py (phone mic/speaker), web/ (the app)
  turns.py    barge-in, "stop", echo filtering
  pipeline.py mic -> VAD -> turn detection -> STT, framework-free
  ui/         PySide6 main window, widgets, settings, memory and tasks dialogs, theme
  config.py   settings + data directory
tests/        unit, pipeline and UI tests; fixtures are synthetic speech WAVs
tools/        bench_*.py, live_check.py, memory_check.py, model_compare.py
```

See also [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).
