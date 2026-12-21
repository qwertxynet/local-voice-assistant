# Plan: effort level and model switching from the app

Approved and built 2026-12-17 (see docs/STATUS.md "Models and effort").

## What you asked for
1. Set how hard Hermes's model thinks (its effort level), like Claude's effort setting.
2. Switch models on both laptops from the app (laptop window and phone).
3. Make it portable: someone else using the app can add their own models.

## 1. Hermes effort level
- **Levels:** none, minimal, low, medium, high, xhigh. Hermes uses medium today.
- **Default in Settings** (laptop and phone): every new task uses it.
- **Per task by voice:** "do this on high effort" or "quick and low effort" sets it for that task
  only. The task card shows its level.
- **How:** Hermes accepts an effort level with each task (`model_options.reasoning.effort` on
  `POST /v1/runs`, in Hermes's own source). Hermes's settings file is not changed.
- **Check first:** I haven't confirmed that the effort level changes anything for the 35B through
  Ollama. Before building, I'll run one small task on `none` and one on `high`, and compare the
  thinking length and time. If it makes no difference, I'll tell you before building the picker.

## 2. Model pickers
- **Settings gets a "Models" section** on the laptop and a new **Settings tab** on the phone, with:
  - **Chat model (3591):** the list of models installed on the 3591.
  - **Hermes model (3520):** the list of models installed on the 3520.
  - **Hermes effort:** the default level.
- **Switching the chat model** keeps the conversation and memory; only replies from then on use the
  new model. The status line shows when the new model is loading.
- **Switching the Hermes model** applies to new tasks; a running task keeps its model. Hermes accepts
  a model with each task, so its settings file isn't changed.
- **The 3520 only fits one 35B in memory.** Picking another 35B model unloads the current one. The
  keep-loaded switch follows the model you picked.

## 3. Adding your own models (portable)
- **"Add a model…"** in the Models section, for either laptop, two ways:
  - **By name** from Ollama's model library (e.g. `qwen3:8b`): it downloads with a progress bar.
  - **From a file** (a `.gguf` model file you have): it's imported into Ollama under a name you choose.
- **Remove a model** too. Removing asks for confirmation first, because it deletes the files.
- **Shows each model's size and free disk/memory,** and warns when a model won't fit in memory.
- **Works in the packaged app (Phase 9)** with whatever models a user has; nothing is hard-coded to
  your models. On a single laptop, both pickers use the same machine.

## What it needs on the 3520
Hermes can't list, add or remove Ollama models, and Ollama on the 3520 must stay private to that
laptop. So the 3520 gets a **small model service**:
- Listens on the 3520's Tailscale address only, and the firewall lets in only the 3591.
- Requires its own secret key, like Hermes does.
- Does only list / download / import / remove / load / unload, nothing else.
- Started by the same supervisor as Hermes, so it restarts if it stops.

## Tests
- Fake Ollama and fake model service: list, switch, add by name, import, remove with confirmation.
- Effort per task reaches Hermes; voice "on high effort" sets it for that task only.
- Phone Settings tab: pickers change the laptop's settings and back.
- Real run: switch chat model mid-conversation on the 3591; a Hermes task on the other 35B.

## Open questions for you
- Is the small model service on the 3520 OK (Tailscale-only, 3591-only, with a key)?
- Should the phone also be able to add and remove models, or only switch? (Adding means
  downloading many GB.)
