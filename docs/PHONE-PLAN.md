# Phone app: plan (draft for your approval)

Your choices so far:
- tap once, then hands-free;
- chat + tasks on screen;
- voice only on the device you're using;
- QWERTXY cozy beige look.

## What you get

- **An app icon on your phone's home screen** (the blue X key). It opens full-screen like a normal app.
  Technically it's a web app (PWA) served by the voice app on the 3591, so there's no app store and no
  separate install.
- **Talk tab:**
  - A big Bondi-blue mic key. Tap it once, then just talk. It hears you whenever you speak, and you can
    interrupt it mid-sentence, like on the laptop. Tap again to stop listening.
  - Status line under it: Listening · Thinking · Speaking · Hermes working.
  - The conversation as bubbles, the same one as on the laptop (one shared conversation).
  - A text box for when you can't talk.
- **Tasks tab:** each Hermes task with its live step notes, Approve / Deny buttons when Hermes asks
  permission (the phone vibrates), and Ask Hermes.
- **Voice plays only where you talk.** When you talk from the phone, you hear the answer on the
  phone and the 3591's speakers stay silent. The laptop window still shows the text.
- **Look:** cream and beige plastic, warm charcoal text (#4a4038), Bondi-blue accents. Headings use the
  same 5×7 pixel letters as the QWERTXY logo. Chat text uses a plain, readable font, since long pixel
  text is hard to read.

## How it connects (and why it's private)

```
phone --Tailscale (encrypted)--> https://<voice-laptop>.<your-tailnet>.ts.net
                                   | `tailscale serve` (HTTPS certificate from Tailscale)
                                   v
                     voice app on the 3591, listening on 127.0.0.1 only
```

- **Nothing is on the home Wi-Fi or the internet.** The app listens only on the 3591 itself, and
  Tailscale's `serve` hands it requests from your own devices.
- **Pairing, once per phone.** On the laptop, Settings › Phone › "Pair a phone" shows a 6-digit code,
  valid for 5 minutes. You type it on the phone, and the phone gets its own token. The laptop lists
  paired phones with a **Revoke** button.
- **Account check.** Tailscale tells the app which account each request comes from, and the app only
  accepts yours.

## How the audio works

- The phone records with the browser's own echo cancellation and noise suppression switched on
  (that's what makes interrupting work on a phone speaker), and streams it to the 3591.
- On the 3591, the same pieces as now: voice detection, Whisper, the 4B, the Kokoro voice. The voice
  streams back to the phone, and the phone reports what has actually played. That way "what you heard"
  tracking and interrupting work just like on the laptop.
- The 3520 isn't involved, except when Hermes works on a task.

## What you'd do (two small steps)

1. **Switch on HTTPS in Tailscale** (one switch): https://login.tailscale.com/admin/dns →
   "HTTPS Certificates" → Enable. Phone browsers only allow the mic on HTTPS pages.
2. **When it's built:** open the address on your phone, type the pairing code, and tap
   "Add to Home screen".

## What I'd build

1. A small web server inside the voice app (127.0.0.1 only), with pairing, tokens and the account check.
2. Phone audio in and out as one more source and speaker for the existing voice core (the
   swappable endpoints from Phase 3). The laptop window and the phone share the conversation.
3. The phone page: Talk and Tasks tabs, mic streaming, playback, approvals, the QWERTXY look.
4. Tests, using a fake phone in the test suite: pairing, wrong or revoked tokens, audio round trip,
   interrupting, approvals from the phone, voice only on the active device.
5. A live test on your phone (you hold the phone; I watch the logs).

New on the 3591: the `aiohttp` library. Nothing changes on the 3520.

## Known limits

- **Locked screen:** a phone browser can lose the mic when the screen locks or you switch apps. If
  that's a problem, a small native Android app is the fix, later.
- **The 3591 has to be on, with the voice app running.**
- **Away from home,** it works anywhere your phone has internet and Tailscale is on. Voice delay
  depends on your connection.
