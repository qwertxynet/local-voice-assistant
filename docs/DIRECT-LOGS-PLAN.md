# Plan: Hermes Direct and a live log view

Approved and built 2026-12-17 (Agent mode uses the Hermes model picked in Settings).

## What you asked for
1. **Hermes Direct:** your exact words go to the 35B and you talk to it directly from the phone.
2. **Logs:** see everything going on behind the scenes, live.

## Your choices
- Direct can talk to the **Hermes agent** or to the **bare 35B model**, with a switch.
- **Type and voice:** speech is transcribed and sent word for word.
- **One ongoing chat, with a New chat button.**
- **Four log tabs:** Assistant (3591), Hermes (3520), Model activity, Raw prompts.
- **Phone:** a new **MORE** tab holds DIRECT, LOGS and MODELS, so the top row is TALK, TASKS, MORE.
- **Laptop app too:** a Hermes Direct window and a Logs window.
- The small model service on the 3520 gets extended. Same protections as now: its own key, only the 3591, Tailscale only.
- **Logs are live only** (last 500 lines in memory), with a **Save** button on each tab.

## 1. Hermes Direct
- **Switch at the top: Agent / Model only.**
  - **Agent:** each message is sent to Hermes as-is, as a run in one ongoing Hermes session, so follow-ups keep context. The small model doesn't rewrite it, and there's no brief, plan or step-note rules. Hermes can still search, run commands and edit files. Its reply streams back, and its tool steps show as small grey lines.
  - **Model only:** plain chat with the 35B, passed through the 3520's model service to Ollama. No tools. It's fast once the model is loaded. It always uses a model that's set up for Hermes, with a big enough memory.
- **Input:** a text box, plus the mic key. In Direct mode the mic sends your transcribed words straight to Direct, not to the small assistant.
- **Replies** are shown as text and read aloud. There's a "Read replies aloud" toggle.
- **New chat** starts a fresh conversation.
- **Permission requests** from Hermes still show the Approve/Deny card, as in Tasks.
- **Stop** ends the current reply or run.
- **Separate from the assistant:** Direct chats don't go into the assistant's memory or Tasks. The Logs tab shows them.

## 2. Logs
Four tabs. Each streams live, keeps its last 500 lines, and has a pause/scroll lock, a **Clear** (view only) and a **Save** button.
- **Assistant (3591):** the app's own log, including what it heard, replies, tool calls, phone connections and errors.
- **Hermes (3520):** Hermes's agent log, read live by the model service. Read-only.
- **Model activity:** what Ollama is doing on each laptop: which model is loaded, loading or unloading, memory and context size. Checked every few seconds.
- **Raw prompts:** the full text sent each time to the chat model and to Hermes, and in Direct. These are long, so each is shown folded.
- **Save** writes the last 1,000 lines of that tab to a text file in the 3591's data folder: `assistant_log.txt`, `hermes_log.txt`, `model_log.txt` and `rawprompt_log.txt`. The phone gets a download of the same file. You wrote both "log.xml" and "rawprompt_log.txt", so I've used the plain `.txt` names; tell me if you want XML instead.
- Nothing is saved to disk unless you press Save.

## 3. 3520 model service additions
- `GET /logs/hermes` streams new lines of Hermes's agent log.
- `GET /activity` reports what Ollama has loaded and the free memory.
- `POST /chat` handles Model-only chat with the 35B.
- **Protections stay the same:** listens on the Tailscale address only, accepts only the 3591, and needs its key. The log endpoint is read-only and limited to Hermes's log folder.

## 4. Testing
- Fake Hermes and fake Ollama tests for: Direct in both modes, follow-up context, New chat, Stop, and voice going to Direct.
- The log stream, Save files and the service's refusals (wrong key, wrong computer, paths outside the log folder).
- The real phone page in the headless browser: the MORE tab, Direct and Logs.
- A live check on both laptops with the real 35B.

## Open question
Should Direct's **Agent** mode use the Hermes model chosen in Settings, or always Hermes's default?
