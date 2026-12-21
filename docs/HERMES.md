# Hermes Agent: the background worker

Hermes Agent v1.0.5 (NousResearch) does the background work. It runs the 35B model
(`huihui_ai/Qwen3.6-abliterated:35b`) through Ollama. Everything below was verified on the
3520 on 2026-12-16, against Hermes's own source and live runs.

## What is installed (3520, Windows)

- Hermes: `%LOCALAPPDATA%\hermes` (`bin\hermes.exe`, config `config.yaml`). Python 3.14 through uv.
  Installed without the browser, computer-use or messaging extras.
- Model: `qwen36-35b-hermes` in Ollama. This is the **same weights** as your 35B under a new name,
  with `num_ctx 65536`, because Hermes needs a 64k context. Your original model and its settings
  are untouched.
- Hermes config (set by `scripts\hermes-setup.ps1` and `scripts\hermes-api-setup.ps1`):
  - `model.provider custom`, `model.base_url http://127.0.0.1:11434/v1`, `model.context_length 65536`
  - `platforms.api_server.enabled true`, `extra.key <key>`
  - `terminal.cwd C:\Users\you\hermes-work` (Hermes works in this folder)
- `platforms.api_server.extra.host` is the 3520's Tailscale address since Phase 6 (docs/NETWORK.md)
- API key: `data\hermes_api_key.txt` (random, 32 bytes). The app reads it from there; it isn't
  stored in settings.yaml. Requests with a wrong key get 401 (tested).
- Approvals: `approvals.mode manual` (`scripts\hermes-approvals.ps1`). Every command Hermes flags as
  dangerous waits for your answer, by voice or with the Tasks buttons. Hermes's default "smart" mode
  let a helper AI approve `rm -rf` on a temp folder without asking (seen in a live test), so it's off.

## Running it

```powershell
scripts\hermes-gateway.ps1
```

This serves the API on the 3520's Tailscale address, port 8642; leave the window open. The app shows **Hermes: connected**
next to the Tasks button.

## How the app uses it

These endpoints are documented in Hermes's `/v1/capabilities` and in `gateway/platforms/api_server_runs.py`:

| App action | Hermes endpoint |
|---|---|
| Start a task | `POST /v1/runs` {input: the brief, instructions: worker rules} |
| Live progress | `GET /v1/runs/{id}/events` (SSE; resumes with `Last-Event-ID` after a drop) |
| Stop | `POST /v1/runs/{id}/stop` |
| Change instructions | `POST /v1/runs/{id}/steer` |
| Approve / deny | `POST /v1/runs/{id}/approval` {choice: once / deny} |
| Health | `GET /health` |

Progress comes only from real events: tool started/finished (with errors), Hermes's own interim
notes, approval requests, and the final report. The app never shows a percentage, because Hermes
doesn't report one.

**Stopping.** A task that hasn't started yet (a proposed plan) is cancelled at once. For a running
task, the stop goes to Hermes. If a tool call (a command, a file write) is in progress, that step
finishes first, and the app says so.

**Plans.** The chat model marks big jobs (`major`). Those become a written brief with deliverables
and acceptance tests, and wait for your yes. A yes only counts if your own words say yes:
"hmm, what would it cost?" doesn't start anything (tested).

## Two laptops

Done in Phase 6, over Tailscale: see docs/NETWORK.md.

## Speed (measured)

- The 35B runs mostly on CPU (30 GB at 64k context, 96% CPU / 4% GPU, ~1 GB RAM left).
- A two-step probe (write hello.py, run it) took 344 s. The first tool call came after about
  286 s, mostly spent reading Hermes's ~15k-token system prompt.
- Background tasks take minutes, not seconds. The assistant says so and keeps talking with you meanwhile.

## Live checks (3520, 2026-12-16, `tools/hermes_check.py`)

| Check | Result |
|---|---|
| Build a word counter with tests | Done in 29 min, 13 tool calls. The tests failed twice on an import mistake; Hermes fixed it before reporting. Its 9 tests pass when rerun by hand. |
| Stop mid-task | The app said the running step would finish first. Cancelled cleanly after 132 s. |
| Approval, smart mode | **Failed:** Hermes ran `rm -rf` on a temp folder without asking. Fixed by switching to manual mode. |
| Approval, manual mode | Hermes asked before every delete attempt; the folder survived. The app's answer was rejected (HTTP 400): v1.0.5 wants `{request_id, execution_generation, choice}` from the run's status. Fixed. |
| Deny, after the fix | Accepted immediately. The 35B then tried another delete command anyway, despite Hermes's own "do not retry" notice. That attempt asked too, and nothing was deleted. The app now sends Hermes a "don't do it another way" message on every deny, and labels a repeat request "asking again after you refused". |

Approvals that nobody answers time out after 5 minutes, and Hermes treats the timeout as a refusal.

## Keeping it running

Start Hermes with `powershell -ExecutionPolicy Bypass -File scripts\hermes-start.ps1`. It runs hidden,
restarts itself if the gateway exits, and doesn't depend on any window staying open. Stop it with
`scripts\hermes-stop.ps1`. Log: `%LOCALAPPDATA%\hermes\logs\supervisor.log`. (`scripts/hermes-gateway.ps1` still
runs it in the foreground for debugging.)

## Keep the 35B loaded (tray switch on the 3520)
`scripts\hermes-model-tray-start.ps1` starts a tray icon by the clock (it may be under the ^ arrow)
and adds a Startup shortcut, so it appears at every sign-in. It always starts OFF.
- Click it (or right-click > Keep 35B loaded) to turn it ON: it loads the model if needed and pins it
  in Ollama (keep_alive -1), so Hermes tasks start warm. It checks every 20 s and pins again if needed.
- Click again (or Unload now) for OFF: the model unloads at once and frees ~30 GB (e.g. before a
  call). The next Hermes task loads it again and it unloads 5 minutes after its last request.
- Blue key = ON, grey key = OFF. Hover for the model's state and free memory.
- Tested 2026-12-17: pin held through a Hermes-style request; OFF took free memory from 1.6 to 25.6 GB.
