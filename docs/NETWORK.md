# Two laptops: how they talk, and why it's safe

Set up and tested on 2026-12-16.

## Layout (Mode A)

| | 3591 (Linux Mint) | 3520 (Windows) |
|---|---|---|
| Runs | Voice app, small Qwen (Ollama, GPU) | Hermes Agent + 35B (Ollama, CPU) |
| Tailscale name / address | `laptop-3591` / <voice-laptop-tailscale-ip> | `worker-pc` / <worker-tailscale-ip> |
| Listens on the network | nothing | Hermes API, `<worker-tailscale-ip>:8642` only |

Your phone (`<phone>`, <phone-tailscale-ip>) is on the same Tailscale network. It can't reach Hermes:
the firewall allows only the 3591. Phone access comes through the voice app later.

## Security layers (each tested)

1. **Tailscale.** Traffic between the laptops is encrypted (WireGuard), and only devices signed in to
   your Tailscale account can join. Nothing is exposed to the internet.
2. **Hermes listens on the Tailscale address only.** Through the home Wi-Fi address (192.168.0.9) the
   connection is refused, and on 127.0.0.1 too.
3. **Windows firewall.** Rules in the group "Hermes API 8642" allow port 8642 only from <voice-laptop-tailscale-ip>
   (the 3591) and block it from every other address. Block rules beat any broad "allow Python"
   rule Windows may have made.
4. **API key.** A random 32-byte key, in `data/hermes_api_key.txt` on both laptops (on the 3591 only
   your user can read it). A wrong key gets 401.
5. **Ollama stays private.** Both Ollamas listen on 127.0.0.1 only. The 3591 never talks to the
   3520's Ollama; Hermes does that locally.
6. **Approvals.** Hermes runs with `approvals.mode: manual`. Every command its rules flag as dangerous
   (recursive deletes, destructive PowerShell, scripts run through `-c` and similar) waits for your
   yes. A plain single-file delete (`del note.txt`) isn't on Hermes's list, so it doesn't ask for that.

Hermes itself warns that its terminal isn't sandboxed: whatever it runs, runs as your Windows user.
That's why the layers above matter, and why approvals are manual.

## Start it

On the 3520, open a window and run the gateway; leave the window open:

```powershell
C:\Users\you\claude\voice-assistant\scripts\hermes-gateway.ps1
```

Then start the voice app on the 3591 as usual. It shows **Hermes: connected** next to the Tasks button.
Settings › Background worker has the address (`http://<worker-tailscale-ip>:8642`) and a Test connection button.

## Change it

- **One laptop only (Mode B)** on the 3520: `scripts\hermes-network.ps1 -Local` puts Hermes back on
  127.0.0.1 and removes the firewall rules. Then set the app's worker address to
  `http://127.0.0.1:8642`. (The 3591 can't run the 35B: it has 15 GB RAM and a 6 GB GPU.)
- **Different 3591 address:** `scripts\hermes-network.ps1 -Peer <its tailscale ip -4>`.
- Both need a gateway restart, and the firewall part asks for admin approval on the 3520's own screen.

## If it says "Hermes: offline"

1. Is the gateway window open on the 3520? `curl http://<worker-tailscale-ip>:8642/health` from the 3591
   should say `"status": "ok"`.
2. Is Tailscale connected on both? Run `tailscale status`; each laptop should list the other.
3. "Refused the app's key": copy `data/hermes_api_key.txt` from the 3520 to the 3591 again.
4. Tasks that were running survive app restarts: the app re-attaches when it starts. If Hermes
   restarted, the task shows as "unknown" instead.

## Live check (2026-12-16)

A real task ran from the 3591 through Tailscale to Hermes on the 3520 (`tools/hermes_check.py hello`).
It finished in 714 s with 3 tool calls. Every event arrived live on the 3591, and the result was
announced there. The script prints "hello from the 3520" when run by hand. The first tool call came
after 621 s, because the 35B had to load back into memory first (Ollama unloads it after a few idle
minutes) and then read Hermes's ~15k-token prompt on CPU.
