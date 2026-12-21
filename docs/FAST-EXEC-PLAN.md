# Fast execution and collaborative troubleshooting: plan

**Status: DRAFT, waiting for your approval.** Nothing below is built yet.

## 1. Audit: what exists today (checked against the code, 2026-12-18)

| Spec item | Today |
|---|---|
| Qwen's tools | 7 app tools only: `delegate_task`, `task_status`, `stop_task`, `change_task`, `approve_plan`, `ask_hermes`, `answer_approval` (`tasks/tools.py`). No file or system tools: every computer action goes to Hermes. |
| Chat model | `huihui_ai/qwen3.5-abliterated:4b` on the 3591. Measured: 0.11 s per short reply when warm, 4.4 s cold. Tool calls work (it picked `delegate_task` correctly). |
| Remote service on the 3520 | Exists: `models/service.py` (port 8643). Tailscale IP only, only the 3591, Bearer key. Today: models, Hermes log, activity, Direct chat. No file tools. |
| Task journal | Partly: `tasks` + `task_events` tables in `memory.db`. Records state changes, NOTE lines, tool name + 120-char preview, tool done/failed + duration. Not recorded: tool result previews, files touched, diffs, timing of the prompt read, user instructions as their own events. |
| Hermes events (real API) | `tool.started` (tool, argument preview), `tool.completed` (duration, error flag, result preview up to 500 chars, secrets redacted), `reasoning.available`, `approval.request`, `run.steered`, `run.completed/failed/cancelled`. |
| Talking to Hermes mid-task | Exists: `POST /v1/runs/{id}/steer` (injects at Hermes's next step). Used by `change_task` and the mailbox (`ask_hermes`, answers come back as `ANSWER q<n>:`). Hermes replies `run.steered accepted=true`: that proves Hermes **received** it, not that the model **acted** on it. |
| Pause / resume | Not in Hermes's API. Only stop. |
| Hermes's slow start | Cause found 2026-12-18: the 35B (`qwen35moe`, hybrid) can only resume from llama.cpp snapshots, which sit near the end of each prompt, never at the end of Hermes's shared 7,100-token opening. Every task re-reads it: **289 s** before the first step. |

**Baseline numbers (measured):**
- Benchmark A today ("hello world file on the other laptop"): goes to Hermes, **489 s cold / 426 s warm**.
- Chat reply: 0.11 s warm.

## 2. What I'll build (in your order)

### Step 1: Qwen's own tools (no Hermes)
New tools for the chat model, each with checked parameters (no free-form shell):
`read_file`, `write_file` (create/overwrite), `edit_file` (replace exact text), `list_dir`, `find_files`, `system_info` (CPU, memory, disk, loaded models, uptime), `open_app` (from an approved list), `read_log` (assistant / Hermes / model logs), plus the existing `task_status`.
- Every tool takes `computer: "this laptop" | "other laptop"` (3591 or 3520).
- Paths are limited to **allowed folders** (see question 1). `..`, links out of those folders, and system folders are refused.
- Deleting is not a tool. Overwriting an existing file asks you first.
- These tool results never pull in Hermes's instructions.

### Step 2: Remote tools on the 3520
Extend the existing 3520 service (same port, same key, same 3591-only + Tailscale-only rules) with `POST /tools/<name>`. Same allowed-folder checks run **on the 3520 itself**, so the 3591 can't bypass them.
- **Write conflicts:** a per-file lock. If an active Hermes task's journal shows it touched a file in the last 10 minutes, Qwen won't write it and says why.

### Step 3: Routing
Three routes: **conversation**, **fast** (Qwen's tools), **complex** (Hermes).
- Qwen decides with its tools, and the app adds fixed rules: a request matching one supported operation (make a file, read, list, find, check memory...) goes fast. Coding, research, multi-step builds and anything after **2 failed fast attempts** escalate to Hermes, with what was tried.
- Qwen never asks Hermes whether Hermes is needed.

### Step 4: Live task journal
Extend `task_events` into a structured journal: `ts, task_id, source (hermes|qwen|user|app), kind, text, meta JSON`.
- Recorded automatically from Hermes's real events: objective, state, "reading instructions" with elapsed time, every tool call with argument preview, result preview and errors, commands run, files read/written (from tool arguments), user instructions, steer deliveries + acceptances, blockers (approval waits), final outcome.
- **Diffs:** when Hermes writes or patches a file, the 3520 service saves a before/after copy, so Qwen can show what changed.
- Redaction of keys, tokens and passwords before anything is stored or shown to a model. Raw records are kept; summaries point at them.
- Nothing is invented: if Hermes is still reading its instructions, the journal says exactly that and for how long.

### Step 5–7: Talking about Hermes, and troubleshooting together
New tools for Qwen: `journal` (recent / since last update / errors / files / search), `show_diff`, `show_error` (full error text + the tool call that caused it), and read-only diagnostics (`read_file`, `find_files`, `system_info` on either laptop).
- Qwen answers "what is it doing / what changed / how bad is that error / what would you do" from these, and labels **"Hermes did / the log shows"** vs **"my guess"**.
- Only the slice it needs is fetched; full logs never go into the prompt.

### Step 8: Instructions to Hermes
Already partly there (`change_task`, mailbox). Add:
- Every instruction is a journal entry: **sent → received by Hermes (`run.steered`) → acknowledged by the model** (Hermes is told to start its next message with `ACK i<n>:`).
- Qwen only says "Hermes got it" after `run.steered`, and "Hermes is acting on it" after the `ACK`.
- Supported: extra instructions, redirection, priority notes, cancel (only when you say so). **Pause/resume isn't in Hermes's API**, so I won't fake it.

### Step 9: Long sessions
Already have rolling context + summaries + facts. Add journal search (SQLite FTS) and a hard cap on journal text per prompt. Measure memory and reply time over a long run.

### Step 10: Hermes's slow start (optional fix)
Try llama.cpp's snapshot settings as Ollama environment settings on the 3520 (`checkpoint` spacing/count), so a snapshot lands at the end of Hermes's opening. That **changes Ollama's settings on the 3520** (backed up first, reverted if it doesn't help). If it works, Hermes's first step should drop from 289 s to roughly 30 s (to be measured).

## 3. Benchmarks I'll run (real measurements, before vs after)
- **A:** "Create a Hello World text file on the other laptop" → fast route, no Hermes, file verified on the 3520. Target < 30 s, stretch < 5 s.
- **B:** a Hermes task running while I ask unrelated questions, do a remote file operation, and ask for progress; time each.
- **C:** a Hermes task with a planted, repeatable error; Qwen fetches and explains the real error before Hermes finishes.
- **D:** a correction sent mid-task; check sent → received → ACK → used.
- **E:** a long scripted session (many turns + several tasks): memory, context size, reply time, journal answers checked against the raw records.

## 4. Safety boundaries
- No shell for Qwen. Fixed tools, checked arguments, allowed folders only, on both laptops.
- 3520 service: Tailscale IP only, only the 3591, key required (unchanged). Nothing on Wi-Fi or the internet.
- No deleting. Overwrites ask first. Opening apps only from your list.
- Hermes and Ollama configs untouched except step 10 (backed up, needs this approval).
- Rollback: every change is additive; the old routing stays behind a setting (`fast_tools: off` restores today's behaviour).

## 5. Your answers (2026-12-18)
1. **Folders:** home folders on both laptops (Desktop, Documents, Downloads, hermes-work, project folders), never .ssh, browser profiles, password stores, AppData/.config or system folders.
2. **Apps:** starter list: file manager, text editor, browser, terminal window (open only), calculator, VS Code; more can be added in Settings.
3. **Existing files:** ask every time before editing or overwriting; new files are made straight away.
4. **Ollama snapshot settings on the 3520:** yes, try it (backed up, reverted if it doesn't help).
