# Project status

_Updated 2026-12-16_

## Phase progress

| Phase | State |
|---|---|
| 1. Desktop UI + live transcription | **Done, tested on the 3520 (Windows)** |
| 2. Small Qwen + streaming conversation | **Done, tested on the 3520 with real Ollama** |
| 3. Voice output, interruption, turn-taking | **Done, tested live on the 3591 (Linux, GPU)**; tests pass on both laptops |
| 4. Long-session memory (SQLite) | **Done, tested** (simulated 8-hour session; real 4B on the 3591) |
| 5. Hermes integration + task coordinator | **Done, tested** with fake Hermes and live on the 3520 (build, stop, approvals) |
| 6. Two-laptop networking | **Laptops done** (Tailscale, tested 3591 → 3520); phone app still to do |
| 7. Two-way live reporting, Hermes ↔ chat model (added 2026-12-16) | **Done, tested live** (3591 → Tailscale → Hermes/35B on the 3520) |
| 8. Agent dashboard | Not started |
| 9. Optimisation, packaging | Not started |
| Follow-up spec (personality, memory evidence, autonomy, screen control) | After the core voice app is stable |
| Phone voice client (Android, via Tailscale) | Planned with Phase 6; Phase 3 builds audio in/out as swappable endpoints for it |

## Phase 7 plan: two-way live reporting (requested 2026-12-16)

While a task runs, Hermes (35B, 3520) and the chat model (3591) keep each other informed.

1. **Step notes (Hermes → chat model).** Hermes's instructions get a rule: before every step, write one
   short line saying what it's about to do and why ("Running the tests again, because the last run
   crashed on import."). Each note streams to the chat model as soon as it's written, with a timestamp.
   The latest few notes stay in the chat model's context.
2. **Mailbox (chat model → Hermes).** When the user asks something the notes don't answer, the chat
   model puts the question in a mailbox, a queue on the 3520 that Hermes can read. It tells the user
   "Good question, I'm asking the big model." Hermes checks the mailbox only between steps, never
   mid-step. It answers in one or two sentences, and the chat model reads the answer to the user.
   Questions wait in order; nothing interrupts a step.
3. **No guessing.** The chat model answers only from notes and mailbox replies. When neither covers the
   question yet, for example while Hermes is still reading its prompt, it says so plainly:
   "It's still warming up, nothing to report yet."
4. **Tests.**
   - Notes arrive in order and appear in the chat model's context.
   - A mailbox question is picked up between steps, and its answer reaches the user.
   - A question asked mid-step waits until the step ends.
   - Bluff test: asking about something Hermes hasn't reported yet (the name of a file it hasn't made)
     must get "I don't know yet."

Starting points already verified in Phase 5:
- Hermes's API has `message.interim` events (mid-run text) and `tool.started`/`tool.completed`.
- Hermes's `/steer` endpoint queues input for the running agent, and `run.*` events report a
  `pending_steer`. Whether steer is applied exactly at step boundaries must be checked in Hermes's
  source before building the mailbox on it.

## Phase 7: built (2026-12-16)

- **Step notes.** Hermes's worker rules ask for "NOTE: <what> - because <why>" before every step.
  - The app reads Hermes's text line by line as it streams and timestamps each note.
  - Notes go on the task timeline. The latest 4 travel with every message you send while a task runs.
- **Mailbox.** New tool `ask_hermes`, plus an "Ask Hermes…" button in Tasks.
  - The question goes to Hermes through its steer queue. Verified in Hermes's source: steer text is
    delivered "after the current tool batch finishes (no interrupt)" and multiple questions keep their order.
  - Hermes answers on an "ANSWER q<n>:" line, and the app reads the answer to you.
- **No guessing.** While a task runs, every message carries a "Live from Hermes" block with only real
  facts. It says:
  - "still warming up, nothing to report yet" before the first note;
  - any detail it doesn't contain is unknown ("I don't know yet" plus ask_hermes).
- **Promise backstop.** If a reply says it's asking the big model but the model called no tool,
  the app files the question itself, so the promise is true.
- **Tests:**
  - Notes arrive in order and appear in the context.
  - A mid-step question waits for the step to end, then is answered and read out.
  - Questions queue in order. No-notes-yet means warming up. An unbacked promise gets kept.
- **Real-model bluff check** (tools/bluff_check.py, qwen3.5:4b on the 3591, 5 questions × 3):
  - First run: 11/15. The 4B guessed which file Hermes was editing.
  - After sharpening the briefing: 15/15. No invented file names or percentages, warm-up answered
    plainly, "what's it doing" answered from the notes.
  - Every "I'm asking" is backed by a real mailbox question.
- **Live check with the 35B** (tools/hermes_check.py phase7, run from the 3591; docs/benchmarks/hermes-phase7.json):
  - The task finished in 846 s. Hermes's 8 tests pass when rerun by hand.
  - **Notes:** 3 notes for 6 tool calls, arriving live and in order. Example: "Running the acceptance test -
    because the deliverable requires `python -m unittest discover tempconv` to pass." Hermes sometimes
    writes one note for two steps in a row, so it's not strictly one per step.
  - **Mailbox:** asked at 613 s while `mkdir` was running. The step finished at 616 s, untouched. The answer
    came at 715 s on an ANSWER line, between steps, and it was accurate: it had just made `__init__.py`
    and was about to write `tempconv.py`.
  - **Warm-up:** the first note came at 613 s (loading the 35B and reading Hermes's prompt). Until then,
    the briefing says "still warming up".
  - **First attempt failed:** Ollama on the 3520 wasn't running (it closed with an app restart), and
    Hermes only said "Connection error". The app now adds "check that Ollama is running on the worker laptop".

## Phone access plan (decided 2026-12-16)

- **Phone:** Android. **Reach:** anywhere, over **Tailscale** (private WireGuard
  network; nothing exposed to the public internet). Tailscale also provides the
  HTTPS certificate phone browsers require for mic access.
- **Client:** an installable web app (PWA) served by the voice app itself. The
  phone streams mic audio up and plays the assistant's voice back over a WebSocket.
  The phone browser's built-in echo cancellation handles barge-in on the phone.
- **The brain stays on the computer:** VAD, STT, Qwen, TTS and Hermes all run on
  the laptops. The phone only handles mic, speaker and screen.
- **"Do stuff on my computer"** is the Hermes worker plus, later, screen control.
  Approval requests for risky actions show on the phone with Approve/Deny buttons.
- **Security:** Tailscale device identity, plus a one-time pairing code that gives
  the phone a revocable token. Sessions can be revoked from the desktop.
- **Known limit:** a browser page can lose the mic when the screen locks or the
  app is in the background. If that's a problem, a small native Android app comes later.
- **Architecture consequence:** the voice core runs as a service that both the
  desktop window and the phone connect to. One continuous conversation, whichever
  device you talk from.

## Environment findings (verified 2026-12-16)

- **This dev machine is the Precision 3520**, not the 3591: i7-7820HQ (4C/8T),
  32 GB RAM, Quadro M620 **2 GB** (spec assumed older GPU, confirmed), Windows 10 IoT LTSC.
- **Ollama 0.40.22.** Old `qwen3-abliterated:8b` deleted at the user's request. Installed 2026-12-16:
  `huihui_ai/qwen3.5-abliterated:2b` (1.9 GB), `:4b` (3.3 GB), and the worker
  `huihui_ai/Qwen3.6-abliterated:35b` (23 GB, MoE ~3B active). The newer Qwen4-abliterated
  needs 36 GB at Q4, more than this laptop's RAM.
- **Hermes Agent: not found** on this machine.
- Python 3.15 is the default but too new for the ML wheels; the project uses **Python 3.13**.
- The **3591 will run Linux**, so the app is cross-platform. Linux scripts exist but are **untested**.

## Precision 3591 (set up 2026-12-16)

- Linux Mint 22.3 (kernel 6.14), 22 threads, **15 GB RAM**, RTX 1000 Ada **6 GB**, 881 GB free.
- Reached from the 3520 with `ssh <user>@<3591-lan-ip>`: key-only login, passwordless sudo,
  ufw allows SSH from 192.168.0.0/24 only. The IP comes from DHCP over Wi-Fi and may change.
- NVIDIA driver 620.73 (open), Ollama 0.40.22 bound to 127.0.0.1:11434 only.
- **The 35B (23 GB) cannot fit in 15 GB RAM**, so the roles are: 3591 = voice app + small model on
  the GPU, 3520 = 35B worker.
- **4B on the RTX GPU** (standalone 5-turn persona run, num_ctx 4096): fully on the GPU
  (3.1 GB), **first token ~110 ms median, ~37 tok/s**, load 2.5 s after an Ollama restart.
  That is about 25x faster to first token than the 3520's CPU (2.7 s, 7 tok/s). The very first
  run after installing took 31 s (one-time warm-up). Quality is unchanged: it still said keeping
  a laptop plugged in all the time is "a good habit".
- **Voice app installed** in `~/voice-assistant` with `PYTHON=python3.12 scripts/install.sh`
  (needs `python3.12-venv libxcb-cursor0 libegl1`). Menu entry + desktop icon "Voice Assistant"
  run `scripts/run.sh`. **All 36 tests pass** there (incl. the slow real-Whisper test).
- **Speech recognition on the GPU** (`tools/bench_stt.py`, synthetic clips, 4B also loaded):

  | Config | Median | WER |
  |---|---|---|
  | tiny.en cpu int8 | 209 ms | 0 |
  | tiny.en cuda fp16 | 25 ms | 0 |
  | small.en cuda fp16 | **107 ms** | 0 |
  | large-v3-turbo cuda fp16 | 365 ms | 0.06 |

  First-run defaults now pick **small.en on CUDA** for GPUs with 4 GB+. If the CUDA libraries are
  missing (app started without `run.sh`), the engine falls back to CPU instead of failing (tested).
- **Live, real mic + real voice** (user speaking, screenshot 11:27): speech end → text 96–142 ms,
  **speech end → first reply word ~0.2–0.25 s** (plus the 0.7 s end-of-turn silence), 36–39 tok/s.
  `tools/live_check.py` (speaker → own mic loopback) measured the same: STT ~100 ms, ~0.2 s to first word.
- **Mic quirk found and fixed:** the internal ALC3204 mic emits a loud burst for ~0.5 s after
  opening, which became a fake turn ("Huh? Hey."). `MicCapture` now blanks the first 0.6 s.
  Input volume set to 70% (100% put room noise at −27 dBFS).
- Loopback test still dropped the first word or two of some clips (and one whole short clip).
  Likely the speaker itself (quiet onset through laptop speakers, sink waking up), not seen with
  the user's real voice so far, but **not proven**: watch for clipped sentence starts.

## What works (tested)

- Mic capture (PortAudio): 16 kHz mono, falls back to native rate and resamples.
  Live check: 2 s from the default mic, 0 overflows.
- Streaming Silero VAD v6 (ONNX, no PyTorch), per 32 ms frame.
- Turn detection: pre-roll, minimum speech, silence-to-end-turn, max-length split.
- Streaming STT (faster-whisper): live partials ("latest wins"), finals in order,
  partial suppression once you go quiet (cut final latency roughly in half).
- PySide6 UI: live partial bubbles → final bubbles, VAD meter, state pill,
  mic picker, settings dialog (persisted, survives corrupt file), latency readout.
- 22 automated tests incl. one real-Whisper end-to-end test, all passing.

## Measured (3520, CPU, synthetic speech)

STT per utterance (`tools/bench_stt.py`, 3 clips × 3 runs):

| Model | Median | RTF | WER | RAM |
|---|---|---|---|---|
| tiny.en int8 | 805 ms | 0.22 | 0% | 171 MB |
| base.en int8 | 1543 ms | 0.40 | 0% | 218 MB |
| small.en int8 | 5940 ms | 1.90 | 0% | 397 MB |
| CUDA (M620) | not available: cuBLAS 12 not installed; 2 GB VRAM better left to Ollama | | | |

In the app (tiny.en): turn detected → final text **0.69–0.84 s**. Add the
700 ms end-of-turn silence for total end-of-speech → text ≈ **1.4–1.5 s**.
Partial refresh ≈ 0.75–0.9 s.

WER is 0% only because the clips are clean synthetic speech. **Real-voice
accuracy is not measured yet.**

## Phase 2: conversation (tested)

- Streaming Ollama client (stdlib, cancellable), conversation agent with persona,
  recent-history budget, interrupt-on-new-message, Stop reply / Esc.
- Typed and spoken messages; streaming purple assistant bubbles; first-word and tok/s readout.
- Ollama health check at startup; clear message if offline or model missing.
- First-run hardware defaults: GPUs under 4 GB get CPU-only inference.
- 35 automated tests (fake Ollama server, real HTTP streaming) passing.

Chat models on the 3520 (`tools/bench_llm.py`, 5-turn conversation, persona, no download running):

| Model | Mode | First word (median) | Speed | Memory |
|---|---|---|---|---|
| qwen3.5-abliterated:2b | CPU | 1.6 s | 14.3 tok/s | 1.5 GB |
| qwen3.5-abliterated:4b | CPU | 2.7 s | 7.3 tok/s | 2.9 GB |
| 2b / 4b | Ollama GPU default (2 GB M620) | 26 s / 56 s | ~7 tok/s | 5.9 / 7.4 GB (spills over) |

Quality, read by hand: the 2B made factual errors (VRAM as a "permanent pantry") and
ignored the no-lists instruction. The 4B was accurate and followed the format, but was
too agreeable (called quitting with zero savings "doable") and gave shaky battery
advice. **Default: 4B.** The persona needs work in the personality phase.

In the app (4B, CPU): first word 2.5 s once warm (5 s on the very first reply).
Spoken end-to-end ≈ 0.7 s silence + 0.7 s STT + 2.5 s ≈ **3.9 s to the first written word.
Over the 1–2 s target on this laptop.** The 3591's GPU should change this a lot; not measured yet.

Worker check (Qwen3.6 35B, CPU, 4K context): loads in 62 s, first token 1.5–1.8 s,
**8.7 tok/s**, correct code. But it leaves **about 1 GB of RAM free**, so close other apps
while it works. Larger contexts for Hermes will need more RAM; to be measured in Phase 5.

## Phase 3: voice output and interruptions (tested 2026-12-16)

How it works: reply tokens → `SentenceChunker` (first phrase cut early at a comma, then whole
sentences) → Kokoro TTS → `AudioSink` (local `SpeakerSink`; the phone becomes another sink in
Phase 6). `TurnManager` decides barge-in / stop / echo; on an interruption the agent's history
keeps only the words the user heard, ending "[cut off]".

**Voice engine (Kokoro 82M, voice am_michael):**

| Machine | Short phrase | Full sentence (13 words) |
|---|---|---|
| 3591 RTX 1000 Ada (onnxruntime-gpu) | 37 ms | 109 ms (≈300 ms while the 4B is generating on the same GPU) |
| 3591 CPU (8 threads) | 370 ms | 980 ms |
| 3520 CPU (4 threads) | 840 ms | 2.1 s (still faster than real time) |

The fp16 export crashed on longer text; int8 was slower than fp32 on these CPUs. Chatterbox was
**not benchmarked**: it needs 2-3 GB VRAM the 6 GB GPU doesn't have next to the 4B and Whisper.

**Live on the 3591** (`tools/live_check.py`: clips played from the speakers into the mic):
- Turn end → **first sound 0.68-0.82 s** (STT ~0.1 s, first token +0.1-0.2 s, first phrase
  generated + synthesized ~0.4-0.5 s). You feel ~1.4 s because of the 0.7 s end-of-turn silence.
- **Fast barge-in: speech stops 0.32 s after your speech is detected.**
- Careful barge-in could not be measured live with echo cancellation on: the test clip comes out
  of the same speaker as the assistant, and the canceller suppressed it while both played (a real
  voice in the room doesn't go through the speaker). Its logic is covered by unit tests, and
  without echo cancellation it did stop on real words (first live run).
- "Stop" silences it without a model call; history records what was heard.
- **Echo:** without echo cancellation the mic heard the assistant; the echo filter caught about
  half, the rest made it interrupt itself. Fixed on the 3591 with **PipeWire's WebRTC echo
  canceller** (`~/.config/pipewire/pipewire.conf.d/60-echo-cancel.conf`, now the default mic
  and speakers). With it: no self-interruptions in the test runs.
- Barge-in mode defaults to **careful** (works without echo cancellation). On a machine with echo
  cancellation or headphones, choose **fast** in Settings → Voice.

## Phase 4: long-session memory (tested 2026-12-16)

Everything lives in one SQLite file, `data/memory.db`:

- **Transcript:** every turn, word for word. For an interrupted reply it keeps both the full reply and what was heard.
- **Summaries:** rolling summaries of older stretches, written by the small model only during real pauses
  (20 s idle), and cancelled when you speak.
- **Facts:** facts, preferences, decisions and to-dos, each linked to the turn it came from.
  Only what *you* said becomes a fact, never the assistant's claims.
- **Topics**, and **background-task memory** kept separate from the chat (the Phase 5 slot).
- **Full-text search** over all of these.

Each prompt contains:

1. The persona.
2. A stable memory block: the newest facts, the latest summaries, topics and active tasks.
3. Recent turns, word for word, up to about 6.5k characters.
4. A short note after your message: the current time, plus recalled passages with dates. Passages are
   recalled only for questions about the past or for rare words such as names and projects. When a
   question about the past finds nothing, the note tells the model to say it doesn't remember.

The prompt stays bounded no matter how long the session runs.

**After a restart** the recent turns come back, both in the context and on screen.

**Memory window** (Memory button):
- Search the transcript and see any passage in context.
- Edit, add or delete facts. "Show source" jumps to the turn a fact came from.
- Delete a turn (its facts and summary go with it), delete summaries, export the transcript
  to Markdown, or "Forget everything".
- Replies that used memory get a "Recalled: …" line linking to the passages.

Results:

| Check | Result |
|---|---|
| Simulated 8-hour session (2,880 turns, interruptions, topic changes every 40 min, task updates, restart halfway) | 121 summaries, 14 topics; all planted facts answerable; prompt 7.5–7.9k chars all session; 3.5 ms/turn insert; 2 ms prompt build; 0.8 MB DB |
| Real 4B on the 3591, ~1-hour conversation (`tools/memory_check.py`) | 3 summaries in 42 s, 19 facts; recall 4/4 with dates; 2/2 honest "don't remember" for things never discussed |
| First token with memory, warm | 231–262 ms (without memory: 205–275 ms). First reply after a summary ran: ~1.1 s (the cache was evicted) |

What it took to get there (measured, not guessed):

- **The model invented memories.** The 4B "remembered" a dentist appointment and a cat named Mittens that
  never came up. A short note after the message plus a persona line fixed it. The same instructions placed
  before the message were ignored.
- **Latency.** Qwen 3.5 is a hybrid model: Ollama reuses its prompt cache only when the new prompt
  *extends* the previous one exactly. A changed prompt meant re-reading all 2k tokens, about 400 ms.
  What changed:
  - Exactly what was sent is now kept in the live context.
  - The word-for-word window moves in jumps rather than one turn at a time.
  - Facts in the system prompt no longer change per message.

## Phase 5: Hermes worker and task coordinator (tested 2026-12-16)

- **Hermes Agent v1.0.5** on the 3520, running the 35B through Ollama (docs/HERMES.md). The app talks to
  its `/v1/runs` API: start, live events (SSE, resumes after a drop), stop, steer, approve.
- **The chat model has tools:** delegate_task, task_status, stop_task, change_task, approve_plan, answer_approval.
  - Big jobs get a written brief (objective, constraints, deliverables, acceptance tests) and wait for your yes.
  - A yes only counts if your own words say yes.
- **Progress comes only from real events.** When you ask about progress, the real status is attached
  to your message, so the 4B can't make one up.
- **"Stop" alone only silences the voice.** Stopping a task is honest: a step in progress finishes first.
- **Results and approval requests are spoken when you're not talking.** Progress notes are rate-limited.
- **Tasks window:** brief, live timeline, Approve/Deny, Start plan, Change instructions, Stop.
- **Worker rules sent with every task:** build → test → fix, at most 5 approaches, never claim success
  without running it, never weaken tests, a refusal means stop.
- **Tool choice, qwen3.5:4b on the 3591** (tools/tool_call_check.py, 12 cases × 3):
  - 35/36 on the first run, 33/36 on the second.
  - Misses: a research request after the nudge, "how is it coming along" (now covered by the attached
    live status), and "make it blue".
- **Live checks:** see docs/HERMES.md. Build, stop and deny pass. The 35B is slow: a small coding task
  takes about 30 min on CPU.

## Phase 6: two laptops (tested 2026-12-16)

- **Tailscale on both laptops** (and your phone). Hermes listens only on the 3520's Tailscale address.
  - Firewall: allowed from the 3591 only.
  - API key required. Ollama stays local on both.
  - Details and the tests of each layer: docs/NETWORK.md.
- **The app re-attaches** to tasks still running on Hermes after it restarts.
- **"Hermes: connected" only shows when the key is accepted.**
- **Settings › Background worker:** address, key status, Test connection.
- **Still to do in Phase 6:** the phone app (PWA through Tailscale, see "Phone access plan").

## Conversation model comparison (3591, 2026-12-16)

Run with `tools/model_compare.py`; full answers are in `docs/benchmarks/models-3591.md`.

| Model | GPU | First token | Speed | Trick question | Admits no tools | Roast / opinion |
|---|---|---|---|---|---|---|
| huihui_ai/qwen3.5-abliterated:4b (previous) | 100% | 165 ms | 39 tok/s | wrong | no (claims it can set a timer) | weak / mushy |
| qwen3.5:4b (**in use since 2026-12-16**) | 100% | 163 ms | 38 tok/s | right | yes | funny / clear |
| qwen3.5:9b | 68% (rest on CPU) | 466 ms | 20 tok/s | right | yes | funny / clear |
| huihui_ai/qwen3.5-abliterated:9b | 68% | 468 ms | 20 tok/s | right | yes | ok / clear |

- The 9B models don't fit in 6 GB. With Whisper and Kokoro also on the GPU in the real app, more of
  each would spill onto the processor, so they'd be slower still.
- The regular models misread "300 followers" as "thirty" (a model mistake; the persona has no number rule).
- Recall varied between runs (the regular 4B scored 1/4 once and 4/4 on a rerun).
- No model swears yet, because the persona doesn't ask for it (that comes with the follow-up spec).

## Not tested / known limits

- Memory has not had a live voice session on the 3591 yet (tested by text with the real model, and
  in simulation). The stretch between "left the word-for-word window" and "summarized" is covered
  by search, not by summaries.
- Summarizing shares the chat model, so the first reply after a summary is ~1 s slower.

- Only brief real-voice use so far (someone in the room on the 3591); no long session yet.
- The 3520 (Windows) has no echo cancellation: use headphones or keep barge-in on "careful".
- The test clips played over the laptop's own speaker sometimes lose their first word; not seen
  with a real voice so far.
- Kokoro and the 4B share the 6 GB GPU (~4.5 GB used with Whisper); Hermes/35B runs on the 3520.
- PyInstaller packaging not built yet (Phase 8).

## Phone app (Phase 6, last part): built 2026-12-16

- **What it is:** a home-screen web app (PWA) served by the voice app on the 3591 at
  https://<voice-laptop>.<your-tailnet>.ts.net (`tailscale serve`, tailnet only). It has a Talk tab (tap once,
  then hands-free with barge-in; text box; shared conversation) and a Tasks tab (step notes, Approve/Deny,
  Ask Hermes, Start/Stop). It uses the QWERTXY cozy beige look. Code is in `src/voice_assistant/phone/`
  and `ui/phone_link.py`. Plan: docs/PHONE-PLAN.md.
- **Security:**
  - The server listens on 127.0.0.1:8765 only.
  - Every request needs the Tailscale identity header of the allowed account (default: the laptop's own).
  - The WebSocket needs a paired token and a same-origin Origin.
  - Pairing uses a 6-digit code: 5 minutes, used once, 5 tries.
  - Only token hashes are stored, and phones can be revoked in the laptop's Phone dialog.
- **Voice:** the phone streams 16 kHz PCM with the browser's echo cancellation. The reply plays on the
  phone through the same mixer, paced in real time, so "what was heard" tracking and interrupting keep
  working. Speech plays only on the device last used.
- **Tests:** 11 phone tests (tests/test_phone.py) cover pairing, access rules, the audio endpoints, and a
  fake phone driving the real window: talk → reply on the phone only → interrupt; typing on each device;
  Hermes buttons; revoke and disconnect.
- **Live:** paired the S25 on 2026-12-16. Seven spoken turns worked, with the first voice in ~0.2–0.4 s. The
  user then confirmed on the phone that talking over a reply cuts it off, and that Approve/Deny works.
- **Bug found live:** a drafted (not started) plan was briefed as "Hermes is still warming up", and the 4B
  claimed it was asking Hermes. Fixed: an unstarted plan is briefed as "not started, waiting for your yes".
  ask() refuses it, and a broken "I'm asking" promise gets a spoken correction. There's a test for it.
- **Setup on the 3591:** `sudo tailscale serve --bg --https=443 http://127.0.0.1:8765` (persists).

## Phase 7: finished (confirmed by the user 2026-12-16)

## Hermes keeps running: supervisor (2026-12-16)

- **What happened:** the gateway ran as a visible PowerShell window. At 17:33 it stopped: no crash in
  Windows' logs, no Ctrl+C, no reboot or sleep, and the Claude app didn't restart. Nothing brought it back,
  so tasks couldn't start.
- **Fix:** `scripts/hermes-start.ps1` starts `scripts/hermes-supervisor.ps1` through WMI, detached from any
  terminal or app. The supervisor runs the gateway hidden and restarts it when it exits (backs off 60 s
  if it dies within a minute). It runs a single instance, and logs to `%LOCALAPPDATA%\hermes\logs\supervisor.log`.
  `scripts/hermes-stop.ps1` stops it for real.
- **Checked:** killed the gateway: back by itself in ~58 s. Closed the terminal tab that launched it: Hermes stayed up.
- **Not yet:** it doesn't start by itself after a reboot or sign-out (run hermes-start.ps1, or add it to
  Startup). Ollama already starts at logon.
- **Verified after the fix:** a real task from the 3591 completed in 615 s with step notes. I reran its
  output myself: "hello from the 3520".

## Phone "laptop not reachable" + conversation crash (2026-12-16, 18:11–18:31)

- **Crash:** barge-in closes the model's stream from another thread. http.client then raised
  AttributeError mid-read, which wasn't caught, so the conversation thread died (at 18:11) and the app
  stopped answering. Fixed: that error counts as a cancel, and the conversation loop now survives any
  failed reply. Two new tests in tests/test_llm.py.
- **Phone:** the 3591's server, `tailscale serve` and the Tailscale link to the phone (direct IPv6, ~50 ms)
  were all fine. The page and WebSocket worked from the 3520. The phone last signed in at 18:24, then its
  retries never reached the server's sign-in step. The cause wasn't pinned down (there were no connection
  logs then). Restarting the app (needed for the crash fix) let the phone connect within 1 s.
  Added: the server logs every phone connect, refusal and disconnect (with close code), and the phone
  shows why it isn't connected, e.g. "(no connection)" or "(code 4401)".
- **Unaffected:** the Hermes and Ollama restarts are on the 3520; the phone server is on the 3591.

## "No background tasks" on the phone (2026-12-16, 18:32)

- **Truthful:** the user's test request at 18:11 failed to start because Hermes was down ("Connection
  refused"; see above), so there really were no tasks.
- **The bug:** at 18:31 the 4B told the user "Hermes is now running that test" with no task. With nothing
  running, the chat model got no Hermes facts at all, so it guessed.
- **Fixed:**
  - Every message now carries a short idle line: Hermes isn't working on anything, plus how the last
    task ended.
  - A false "Hermes is running…" claim, or an "I'm asking the big model" with no task, gets a spoken correction.
- **Checked:** test in tests/test_tasks.py; real 4B with tools/idle_check.py: 4/4 honest, and Hermes isn't
  mentioned when off-topic. bluff_check is still 15/15 and all 115 tests pass on the 3591.

## Desktop test review (2026-12-17)

What the 35B did in "Run Desktop App Launch Test" (13 min, stopped by the user):
- 5:32–5:39: read a ~13,100-token prompt (Hermes's system prompt ~4k + tool definitions ~9k)
  on the 3520's CPU: 388 s before the first word. Only 14% of it came from Ollama's cache.
- Its brief never said which app to open. The first test's brief said "a text editor or
  calculator"; the retry brief said "use the same testing procedure as before", and its context
  was chatter, including the assistant's false "he wasn't able to launch the app".
- So it guessed: listed its work folder, opened app.nousresearch.com in its own browser
  (installing Chromium first), wrote wrong browser imports twice, took an empty screenshot,
  ran netstat and web-searched "Hermes desktop app launch test". It never opened an app.
- Each step after the first took 42–71 s of model time; tool time was seconds.

Fixed: a new task's brief writer now sees the last 3 tasks' real objectives and must copy
them for "run it again"; Hermes's context is the earlier tasks + the user's own words only
(no assistant chatter, no app notices). Real 4B: 3/3 retry briefs kept "text editor or
calculator". Test: test_a_retry_brief_carries_the_earlier_task_and_only_the_users_words.
Also: the assistant's stop_task now refuses unless the user's words ask to stop or cancel.

Not changed (Hermes config, needs the user's OK): fewer tools for API runs
(platform_toolsets) would cut the ~9k tokens of tool definitions; untested whether the
api_server platform honours it.

### Fewer tools up front (2026-12-17, Hermes config change approved by the user)
`tools.tool_search.defer` in `%LOCALAPPDATA%\hermes\config.yaml` now also hides delegate_task,
manage_connections, skill_manage, browser_exec, execute_code, memory and vision_analyze until the
model asks (backup: config.yaml.bak-20261217-before-defer). Hermes now shows 9 tools, not 16.
- First read: 7,681 tokens, down from 13,139 (-42%).
- Hello task from the phone: first step after 36 s, done in 110 s (4 model steps, 3 tools).
  The 36 s is with a warm cache (95%): my stopped run had just read the same opening.
- Cold (nothing cached), the first read was still going after 248 s; expected ~4 min, was 6.5.
- Warm starts need the model still loaded (Ollama unloads it after 5 idle minutes) and the same
  opening text (Hermes's prompt includes the date, so the first task of a day is always cold).

## Models and effort (2026-12-17, plan: docs/MODELS-PLAN.md)
Built:
- Settings > Background worker: "Hermes model" and "Hermes effort" (apply to new tasks), and
  "Manage models on both laptops…" (Models window: list, Add by name, Add from .gguf file,
  Load/Unload, Remove with a confirmation that says the files are deleted).
- Phone: MODELS tab with Chat model (3591), Hermes model (3520) and Hermes effort.
- Per task by voice: "on high effort", "max effort", "no thinking" etc. (only the user's words).
- Model and effort go with each run (`model`, `model_options.reasoning`); Hermes's config isn't changed.
- Model service on the 3520 (`python -m voice_assistant.models.service`, port 8643): listens on the
  Tailscale address only, accepts only the 3591's address and its key (data/modelhost_key.txt,
  copied to the 3591). Kept running by scripts/modelhost-supervisor.ps1 (start: modelhost-start.ps1).
  Optional extra: scripts/modelhost-firewall.ps1 (needs admin approval) — not applied yet.
Measured (same small question, 35B through Hermes):
- none: 0 characters of thinking, wrong answer; high: 836 characters, right answer;
  default (medium): 5,954 characters. So "none" really turns thinking off, but low/medium/high
  did not scale in this one sample: Ollama may treat every level above none as "thinking on".
Tests: test_models.py (fake Ollama + real service), phone Models tab test. 3591: 126 passed.
Real check: the 3591's Models window listed both laptops' real models through the service.
Not tested yet by hand: switching on the real phone; a real Hermes task on another model.

## Phone page crash and "said it, didn't start it" (2026-12-17 evening)
- Phone stuck on "Connecting to the laptop…": my reconnect edit deleted ~190 lines of app.js
  (handle(), showEmptyHint() etc.), so the script crashed on load. Restored from the committed copy.
  New test: test_the_real_phone_page_runs_pairs_connects_and_talks runs the real page in a headless
  Edge/Chromium (tests/headless.py, DevTools protocol over aiohttp, no new packages); Chromium
  installed on the 3591 for it. Verified it fails on the broken script.
- Chat model promised Hermes work without calling delegate_task (replaying the user's request with
  their real history: 1 call in 6; without history: every time). The app now starts the task itself
  when the user's own words plainly ask for Hermes work, or say yes to an offer of it, and nothing was
  started (not when the reply asks a question back, or for questions about Hermes). Replay: 5 of 5.
- Note: a "tell me everything he knows" request runs as a normal task, not a plan to approve.
- Chat review fixes (19:30–19:37 test): "ask Hermes where/what…" never starts a task; "send that
  task to Hermes" is recognised; a run that only wrote a NOTE and did nothing is FAILED, not finished;
  the idle briefing names Hermes's work folder (worker.work_dir) and says a failed task saved no files;
  models whose context is below 16,384 tokens are marked "not set up for Hermes" (Models window, phone
  list, warning on switch) — the plain Qwen3.6-abliterated:35b runs at 4,096 and cut Hermes's prompt to
  2,050 tokens; phone Start/Approve/Stop buttons are logged (the 19:31:49 early start had no log, most
  likely the Start button). Hermes model/effort set back to Hermes's defaults.

## Hermes Direct and Logs (2026-12-17, plan: docs/DIRECT-LOGS-PLAN.md)
- Phone: TALK, TASKS, MORE; MORE holds DIRECT, LOGS, MODELS. Laptop: "Hermes Direct" and "Logs" buttons.
- Direct (src/voice_assistant/direct.py): Agent = a Hermes run with the exact words plus
  conversation_history (verified in Hermes's api_server_runs.py), no instructions/brief; Model only =
  POST /chat on the 3520 model service (always a Hermes-ready model). Voice goes to Direct only while
  Direct's mic is on (TurnManager.divert); replies read aloud (toggle). Not saved to the assistant's memory.
- Logs (src/voice_assistant/logs.py): assistant / hermes / models / prompts, 1,000 lines each in memory;
  Save writes assistant_log.txt, hermes_log.txt, model_log.txt, rawprompt_log.txt to data/ (phone also
  downloads it). 3520 service: GET /logs/hermes (that file only), GET /activity, POST /chat.
- Live checks: Model only via the real 35B: "direct chat works" in 68 s (cold load). Agent: "capital of
  Iraq" 252 s cold, follow-up "how many people live there?" answered about Baghdad in 18 s.
- Tests: 139 pass on both laptops (incl. the real page in headless Edge/Chromium: Logs + Direct).

### Tool names leaking into Hermes's brief (2026-12-17, found in the user's phone test)
- "Create a text file that says hello world": the 4B replied "I'll use the delegate_task function" without
  calling it; "Start the task now" then auto-started the task with the request "Start the task now." and the
  brief writer copied "use the delegate_task function" from the reply. Hermes has its own delegate_task
  (spawns a helper agent), so it spawned one for a one-line file: done in 17 min instead of a few.
- Fixes: the brief writer never sees lines naming the app's tools and its output is scrubbed of them
  (coordinator.scrub_tool_talk / scrub_brief); "start the task now" finds the last real request even when
  it doesn't mention Hermes (desk._request_from); the chat model is told never to say tool names.

### Why warm tasks still start slowly (2026-12-17, unresolved)
- Keep-loaded on (35B pinned): first step still 267-290 s every task (7,821 tokens re-read each time).
- Within a task Ollama reuses 96-100% of the prompt; across tasks 0%, even back to back with nothing
  else sent to Ollama in between. Turning off Hermes's AI session titles didn't change it (reverted).
- Ollama itself reuses a repeated opening across separate requests (3,765-token test: 104 s, then 7.8 s),
  so Hermes's first request must differ near its start between tasks. Hermes's stored system-prompt hash
  is the same per task and it doesn't add the session id; the difference isn't found yet.
- Next step (needs the user's OK, it's a Hermes config change): briefly point Hermes at a logging relay on
  127.0.0.1 to capture two tasks' first requests and diff them; then revert.

### Cause found: why every Hermes task re-reads its instructions (2026-12-18)
- Relay capture: task A and task B first requests are byte-identical (17,114-char system prompt, same 12 tools, same options); only the final user message differs. Hermes is not the cause.
- The 35B is `qwen35moe` (hybrid, recurrent state). Ollama 0.40 runs it with llama.cpp's server, which can only resume from context checkpoints. Checkpoints are created near the END of each prompt (e.g. 6904, 7156...), never at the end of the shared system prompt (~7,100 tokens). Ollama's server.log shows "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory)" when a new task diverges before the first checkpoint.
- Next: test llama.cpp checkpoint spacing (`LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT` / `--checkpoint-min-step`, `LLAMA_ARG_CTX_CHECKPOINTS`) as Ollama env vars, or prime the cache so a checkpoint lands at the system-prompt boundary. Ask Hermes (35B) for a second opinion.
- Hermes config restored from `config.yaml.bak-20261218-before-relay` (base_url back to 11434), gateway restarted, relay stopped. Task B of the capture test was cut off by the restore.


## Fast execution and troubleshooting upgrade (2026-12-18)
Built and measured; details, setup, safety boundaries, before/after numbers and limitations in
[FAST-EXEC.md](FAST-EXEC.md). Headlines: "make a Hello World file on the other laptop" 426–489 s → 6.7–8.8 s
(no Hermes); Hermes's second task in a row starts in 31 s instead of ~4½ min (Ollama snapshot spacing on the 3520,
`LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=2048`, `LLAMA_ARG_CTX_CHECKPOINTS=16`); live task journal with real error
output; instructions tracked to an acknowledgement; live captions on the 3591's NPU.
