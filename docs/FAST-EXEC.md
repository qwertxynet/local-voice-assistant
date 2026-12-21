# Fast execution and collaborative troubleshooting (built 2026-12-18)

What was built from the "Fast Execution and Collaborative Troubleshooting Upgrade" spec, how it is set up,
its safety boundaries, the measured before/after numbers, and what it can't do. The plan it follows, with
your answers, is [FAST-EXEC-PLAN.md](FAST-EXEC-PLAN.md).

## What changed for you

- **Simple computer jobs no longer go to Hermes.** The chat model (the 4B on the 3591) has its own quick
  tools: make, read, edit and list files, find files, check memory/disk/models, open an approved app, and
  read the app's logs. They work on **this laptop (3591)** or **the other laptop (3520)**. If you don't say
  which, it uses this laptop.
- **Hermes is for real work**: scripts, programs, websites, research, anything multi-step. If a quick job
  fails twice in a row, the assistant offers to hand it to Hermes.
- **It asks before changing an existing file** (writing over it or editing it), and it can't delete anything.
- **A live journal of every task**: each file Hermes reads or writes (with a diff of what changed), each
  command, each error, and your instructions. Ask "what has Hermes done since I last asked?", "what was the
  error?", "show me what it changed in index.html".
- **Instructions to a running task are tracked honestly**: sent → received (Hermes's API confirms delivery) →
  delivered to the model (Hermes's log says it was put in front of the 35B) → acknowledged (Hermes replies
  `ACK i<n>`). The assistant only says "Hermes got it" / "Hermes is acting on it"
  when that step really happened.
- **The 3591's NPU is used** for the live captions while you talk (the final transcript stays on the GPU,
  which is 3x faster for it).
- **Hermes starts warm tasks in about 30 s** instead of about 4½ minutes (Ollama snapshot setting on the 3520).

## Setup

### 3591 (runs the app)
- Nothing to do beyond updating the code. Settings (in `data/settings.yaml`):
  - `assistant.fast_tools: true` (default): the quick tools.
  - `assistant.num_ctx: 8192` (was 4096: the tools and rules need ~3,100 tokens).
  - `stt.caption_device: npu`: live captions on the NPU. Empty = captions use the main speech engine.
  - `stt.device: auto` (GPU). `npu` is also possible (all speech-to-text on the NPU: works, but 0.25 s
    slower per sentence).
  - `memory.summary_device`: leave empty (see "NPU" below).
- NPU software installed (Intel's official packages): `intel-driver-compiler-npu`, `intel-fw-npu`,
  `intel-level-zero-npu` 1.39.1, `libze1` 1.37.0; user `mojo` in the `render` group; `openvino` and
  `openvino-genai` 2026.5 in the venv. Models in `data/models/ov/` (Intel's OpenVINO Whisper small.en int8/fp16,
  and Phi-3.5-mini int4, which is downloaded but not used).

### 3520 (Hermes worker)
- The model service (`voice_assistant.models.service`, port 8643) now also serves `POST /tools/{name}` for the
  quick tools. Same protections as before: listens on the Tailscale address only, accepts only the 3591's
  Tailscale address, needs the key in `data/modelhost_key.txt`. It restarts itself under
  `scripts/modelhost-supervisor.ps1`.
- Ollama snapshot setting (user environment variables, then restart Ollama):
  `LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=2048` and `LLAMA_ARG_CTX_CHECKPOINTS=16`.
  To undo: delete both variables and restart Ollama (they weren't set before, so nothing else to restore).
- Hermes's own config is **unchanged**.

## Safety boundaries

- **Folders:** your home folder on each laptop only. Refused: hidden/dot folders (`.ssh`, `.config`...),
  `AppData`, browser profiles, keychains/password stores, `snap`, the app's own data folder (keys), and any file
  whose name looks like a secret (`*.key`, `*.pem`, `id_rsa`, `.env`, `credentials`, `secrets`, `token`...).
- **Changes:** new files are made straight away; writing over or editing an existing file needs your clear yes
  ("yes" from **you** — the model can't confirm for you). No deleting, no moving, no shell commands.
- **Apps:** only file manager, text editor, browser (http/https links only), terminal window (opens it; nothing
  is typed into it), calculator, VS Code.
- **Files Hermes is working on** can't be written by the quick tools at the same time.
- **Secrets are redacted** in everything the journal and the tools show (API keys, tokens, Bearer headers,
  passwords, private keys).
- **Network:** nothing new is exposed. The 3520 service stays Tailscale-only, 3591-only, key-protected; Ollama
  and Hermes stay where they were.

## Measured results (before → after)

| | Before | After |
|---|---|---|
| **A.** "Create a Hello World text file on the other laptop" | 426–489 s (went to Hermes) | **6.7–8.8 s**, 5/5 correct, no Hermes |
| Chat reply (short, warm) | 1.73 s median | 1.72 s (unchanged) |
| Hermes, second task in a row: first step | 268–289 s | **31 s** (whole task 77 s) |
| Hermes, first task after a model load | 289 s | 260 s (still cold: the instructions are read once) |
| Live captions | GPU, 0.11 s | NPU, 0.37 s, in parallel with the GPU (finals 0.12 s, unchanged) |

**E. Long session** (real 4B, real memory code, synthetic history, 3 questions each):

| History | Prompt tokens | First word | Whole reply | Recalled "favourite colour = teal" |
|---|---|---|---|---|
| 2 turns | 3,186–3,359 | 0.12–0.93 s (4.7 s: model load) | 0.7–1.3 s | yes |
| 1,002 turns (82k chars) | 4,186–4,324 | 0.13–0.78 s | 0.5–1.2 s | yes |
| 6,002 turns (494k chars) | 4,177–4,360 | 0.14–0.95 s | 0.7–1.8 s | yes |

The prompt is capped (recent turns word for word, older ones as summaries, facts and recalled excerpts), so
replies don't slow down as a session grows.

**B–D** (one real Hermes task, 03:23–03:27, on the warm 35B): "run `type C:\no_such_folder\missing.txt` and
report its exact error, then create bench_d2.txt containing 'step one'", plus an instruction mid-task.

- **B. Doing other things while Hermes works:** quick tools answered in 4–43 ms (a file write on the 3520 with its
  contents checked, a memory check on the 3520, a folder listing on the 3591); a chat reply took 3.3 s (the brief
  writer had just used the 4B). Hermes's first step came 31 s after the task started.
- **C. Planted error:** the journal and "what was the error?" show the failing call and its real output:
  `/usr/bin/bash: line 30: type: C:no_such_foldermissing.txt: not found` (exit code 1). Hermes's run stream
  doesn't include tool results (v1.0.5 leaves them out on this path), so the app takes them from Hermes's own log,
  which it already streams for the Logs tab, matched by run id.
- **D. Instruction mid-task** ("also add a second line that says: step two"): sent and received at 03:24:34,
  delivered to the model at 03:24:43, **acknowledged at 03:25:36** ("ACK i1: Adding a second line…"), and the
  file came out as `step one` / `step two`. In the first try the 35B followed the instruction but wrote a NOTE
  instead of the ACK, so the journal (correctly) never said "acknowledged"; the ACK reminder now travels with
  each instruction, and the second try acknowledged it.

### NPU findings (honest)
- Whisper on the NPU: 0.32–0.37 s per sentence vs 0.10–0.12 s on the GPU (RTX 1000). So the final transcript
  stays on the GPU; the NPU does the live captions, in parallel, so a final never waits behind a caption.
- Freeing GPU memory let the 4B run 100% on the GPU (was 20% CPU), but replies only got ~6% faster
  (36.9 vs 34.8 tokens/s, same 1.72 s median).
- Summaries on the NPU (Phi-3.5-mini): 46.6 s vs 6.7 s on the 4B, and worse: malformed keys, and it turned the
  assistant's claims into "facts". Per your condition, summaries stay on the 4B (they only run when you're quiet).

### Why the chat model "thinks" for computer jobs
Without thinking, the 4B wrote a broken tool call (Ollama: HTTP 500 "expected `<function>` but have
`<parameter>`") for every "create a file called X on the other laptop" request we tried (0/5); with thinking,
5/5 were right. So requests that look like a simple computer job think on the first try (~6 s), and any other
broken tool call gets one quiet retry with thinking. Ordinary replies don't think (stay ~1.7 s).

## Known limitations
- **No pause/resume for Hermes tasks**: Hermes's API only has stop. "Stop" in the app still only silences speech.
- **"Acknowledged" depends on the model**: Hermes confirms it *received* an instruction; whether it *acts* on it
  is only known when the 35B writes `ACK i<n>`. If it never does, the journal says "received, not acknowledged".
- **Diffs are "since the app last saw the file"** (a snapshot taken when a tool read it), not full history.
- **The first Hermes task after the 35B loads is still slow** (~4½ min reading its ~7,800-token instructions);
  after that, tasks reuse the snapshot. Keep the 35B loaded (tray switch) for warm starts.
- **Benchmark A's stretch goal (< 5 s) isn't met**: thinking costs ~5 s; without it the 4B gets these calls wrong.
- The quick tools can't run shell commands, install software, or delete — by design.

## Files changed

New:
- `src/voice_assistant/fasttools.py`: the quick tools and their folder/secret rules (shared by both laptops)
- `src/voice_assistant/tasks/fastdesk.py`: runs quick tools on the right laptop, asks before changes,
  escalates to Hermes after two failures
- `src/voice_assistant/memory/npu_llm.py`: optional NPU model for background summaries (off; see NPU findings)
- `tests/test_fast.py`, `docs/FAST-EXEC-PLAN.md`, `docs/FAST-EXEC.md`

Changed:
- `src/voice_assistant/models/service.py`, `models/manager.py`: `POST /tools/{name}` on the 3520 service
- `src/voice_assistant/tasks/tools.py`: routing rules, journal/show_error/show_diff tools
- `src/voice_assistant/tasks/desk.py`: quick tools and journal; simple jobs aren't sent to Hermes
- `src/voice_assistant/tasks/coordinator.py`: live journal (files, diffs, commands, errors), instructions
  with sent/received/delivered/acknowledged, error output and steer delivery from Hermes's log, first-step timing
- `src/voice_assistant/memory/store.py`: task events keep source and details; journal search
- `src/voice_assistant/llm/conversation.py`: thinking for simple computer jobs, one thinking retry for a
  broken tool call
- `src/voice_assistant/config.py`: `fast_tools`, `num_ctx` 8192, `stt.caption_device`, `memory.summary_device`,
  persona sentence about the quick tools
- `src/voice_assistant/stt/engine.py`, `stt/streaming.py`, `pipeline.py`, `ui/settings_dialog.py`: NPU speech
  engine, separate caption worker, "npu" option
- `src/voice_assistant/ui/main_window.py`: wires the quick tools, the journal and Hermes's log into the app
- `tests/fake_hermes.py`, `tests/fake_ollama.py`, `tests/test_tasks.py`
- On the 3591: `data/settings.yaml` (backup `settings.yaml.bak-20261218-before-fasttools`). On the 3520: the two
  Ollama environment variables. Hermes's config: unchanged.
