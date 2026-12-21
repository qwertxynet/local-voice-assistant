'use strict';
// Script errors on the phone are invisible from the laptop: report them to its log.
(() => {
  const report = (what) => { try { fetch('/api/client-error', { method: 'POST', body: String(what).slice(0, 3000), keepalive: true }); } catch {} };
  window.addEventListener('error', (e) => report(`${e.message} at ${e.filename}:${e.lineno}:${e.colno} ${navigator.userAgent}`));
  window.addEventListener('unhandledrejection', (e) => report(`unhandled: ${e.reason && (e.reason.stack || e.reason)} ${navigator.userAgent}`));
})();
// Phone app for the local voice assistant. Everything runs on the laptop; this page is the
// phone's mic, speaker and screen. All text from the laptop is inserted with textContent.

const $ = (sel, el = document) => el.querySelector(sel);

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

// ---------------------------------------------------------------- pixel letters
// 5x7, the QWERTXY logo's own letter shapes (the rest drawn to match); bold = OR with itself shifted right.
const FONT = {
  A: '01110 10001 10001 11111 10001 10001 10001', B: '11110 10001 10001 11110 10001 10001 11110',
  C: '01111 10000 10000 10000 10000 10000 01111', D: '11110 10001 10001 10001 10001 10001 11110',
  E: '11111 10000 10000 11110 10000 10000 11111', F: '11111 10000 10000 11110 10000 10000 10000',
  G: '01111 10000 10000 10011 10001 10001 01111', H: '10001 10001 10001 11111 10001 10001 10001',
  I: '11111 00100 00100 00100 00100 00100 11111', J: '00111 00010 00010 00010 00010 10010 01100',
  K: '10001 10010 10100 11000 10100 10010 10001', L: '10000 10000 10000 10000 10000 10000 11111',
  M: '10001 11011 10101 10101 10001 10001 10001', N: '10001 11001 10101 10101 10011 10001 10001',
  O: '01110 10001 10001 10001 10001 10001 01110', P: '11110 10001 10001 11110 10000 10000 10000',
  Q: '01110 10001 10001 10001 10101 10010 01101', R: '11110 10001 10001 11110 10100 10010 10001',
  S: '01111 10000 10000 01110 00001 00001 11110', T: '11111 00100 00100 00100 00100 00100 00100',
  U: '10001 10001 10001 10001 10001 10001 01110', V: '10001 10001 10001 10001 10001 01010 00100',
  W: '10001 10001 10001 10101 10101 10101 01010', X: '10001 10001 01010 00100 01010 10001 10001',
  Y: '10001 10001 01010 00100 00100 00100 00100', Z: '11111 00001 00010 00100 01000 10000 11111',
  ' ': '000 000 000 000 000 000 000',
};
const BOLD7 = { W: '1100011 1100011 1101011 1101011 1111111 1110111 1100011', M: '1100011 1110111 1111111 1101011 1100011 1100011 1100011' };
const MIC = ['0011100', '0111110', '0111110', '0111110', '1011101', '1000001', '0111110', '0001000', '0111110'];

function glyph(ch) {
  if (BOLD7[ch]) return BOLD7[ch].split(' ');
  const g = (FONT[ch] || FONT[' ']).split(' ');
  if (ch === ' ') return g;
  return g.map((row) => { const r = '0' + row; let o = ''; for (let i = 0; i <= row.length; i++) o += (r[i + 1] === '1' || r[i] === '1') ? '1' : '0'; return o; });
}

function pixelSVG(rowsList, scale) {
  const gap = 1;
  let x = 0, d = '';
  const height = rowsList.reduce((m, r) => Math.max(m, r.length), 0);
  rowsList.forEach((rows, i) => {
    rows.forEach((row, y) => { for (let c = 0; c < row.length; c++) if (row[c] === '1') d += `M${x + c} ${y}h1v1h-1z`; });
    x += rows[0].length + (i < rowsList.length - 1 ? gap : 0);
  });
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', `0 0 ${x} ${height}`);
  svg.setAttribute('width', x * scale);
  svg.setAttribute('height', height * scale);
  svg.setAttribute('class', 'px');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  path.setAttribute('d', d);
  svg.append(path);
  return svg;
}

function pixelText(el) {
  const text = el.dataset.px.toUpperCase();
  el.replaceChildren(pixelSVG([...text].map(glyph), Number(el.dataset.scale || 3)));
  if (!el.closest('[aria-label]')) el.setAttribute('aria-label', el.dataset.px);
}
document.querySelectorAll('[data-px]').forEach(pixelText);
$('#mic-glyph').replaceChildren(pixelSVG([MIC], 5));

// ---------------------------------------------------------------- state
const S = {
  token: localStorage.getItem('va-token'),
  ws: null, connected: false, retry: 0,
  state: {}, tasks: [], tasksOn: true,
  listening: false, listenAt: 0, stream: null, node: null, src: null, wake: null,
  ctx: null, out: null, playAt: 0, playing: new Set(),
  shownApproval: null, laterApproval: new Set(), askDrafts: {},
  planOpen: {},          // task id -> true/false once you've opened or closed its Plan
};

// ---------------------------------------------------------------- connection
function connect() {
  if (!S.token) { showPair(); return; }
  clearTimeout(S.retryTimer); S.retryTimer = null;
  if (S.ws) { try { S.ws.onclose = null; S.ws.close(); } catch {} S.ws = null; }
  setStatus(S.retry ? 'Laptop not reachable — retrying…' : 'Connecting to the laptop…');
  const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  S.ws = ws;
  S.lastMsg = Date.now();
  // A connection attempt can hang without ever failing (e.g. sent while the laptop app restarts):
  // give up on it after 8 s and try again.
  const giveUp = setTimeout(() => { if (S.ws === ws && !S.connected) ws.close(); }, 8000);
  const born = Date.now();
  const note = (what) => { try { fetch('/api/client-error', { method: 'POST', body: `ws ${what} after ${Date.now() - born} ms`, keepalive: true }); } catch {} };
  ws.onopen = () => { note('open'); ws.send(JSON.stringify({ type: 'auth', token: S.token })); };
  ws.onmessage = (ev) => {
    S.lastMsg = Date.now();
    if (typeof ev.data !== 'string') { playChunk(ev.data); return; }
    let m; try { m = JSON.parse(ev.data); } catch { return; }
    if (m.type === 'auth' && m.ok) clearTimeout(giveUp);
    handle(m);
  };
  ws.onclose = (ev) => {
    clearTimeout(giveUp);
    note(`closed code=${ev.code} reason=${ev.reason || '-'} clean=${ev.wasClean} connected=${S.connected}`);
    if (S.ws !== ws) return;
    const was = S.connected;
    S.connected = false; S.ws = null;
    stopMic(false);
    if (ev.code === 4401) return;              // unpaired: the pairing card is up
    const delay = Math.min(5000, 600 * 2 ** S.retry++);
    const why = ev.code === 1006 ? 'no connection' : `code ${ev.code}${ev.reason ? ': ' + ev.reason : ''}`;
    setStatus(was ? `Lost the laptop (${why}) — reconnecting…` : `Laptop not reachable (${why}) — retrying…`);
    S.retryTimer = setTimeout(connect, delay);
  };
}

function send(obj) {
  if (S.ws && S.ws.readyState === WebSocket.OPEN) { S.ws.send(JSON.stringify(obj)); return true; }
  return false;
}

function handle(m) {
  switch (m.type) {
    case 'auth':
      if (m.ok) { S.connected = true; S.retry = 0; refreshStatus(); S.logsOn = false; onSubShown(); }
      else { localStorage.removeItem('va-token'); S.token = null; showPair(m.message); }
      break;
    case 'hello':
      $('#chat').replaceChildren();
      for (const t of m.conversation || []) addBubble(t.role, t.text, { cut: t.cut });
      if (!(m.conversation || []).length) showEmptyHint();
      S.tasksOn = m.tasks_on !== false;
      setTasks(m.tasks || []);
      requestDetail();
      applyState(m.state || {});
      scrollChat(true);
      break;
    case 'user': upsertUser(m); break;
    case 'user_drop': $(`#b-${cssId(m.id)}`)?.remove(); break;
    case 'reply_start': replyBubble(m.id); break;
    case 'token': { const b = replyBubble(m.id); b.textContent += m.text; scrollChat(); break; }
    case 'reply_done': {
      const b = replyBubble(m.id);
      if (m.text) b.textContent = m.text;
      b.classList.toggle('cut', !!m.cut);
      if (!b.textContent.trim()) b.remove();
      break;
    }
    case 'cut': $(`#b-r${m.id}`)?.classList.add('cut'); break;
    case 'system': addBubble('system', m.text); break;
    case 'state': applyState(m); break;
    case 'advisor': {
      const box = $(m.computer === '3591' ? '#m-advisor-local' : '#m-advisor');
      box.checked = m.enabled;
      box.disabled = false;
      $('#advisor-status').textContent = m.message || '';
      break;
    }
    case 'models': setModels(m); break;
    case 'direct': handleDirect(m); break;
    case 'logs': handleLogs(m); break;
    case 'log_file': saveFile(m); break;
    case 'ping': break;
    case 'tasks': setTasks(m.tasks || []); break;
    case 'task_voice':
      if (m.task === selectedTask) {
        if (m.text) tc('input').value = (tc('input').value + ' ' + m.text).trim().slice(0,400);
        tc('info').textContent = m.error || (m.text ? 'Review the message, then tap Send.' : 'No speech detected.');
        noticeUntil = Date.now() + 7000;
      }
      break;
    case 'task_detail': renderDetail(m); break;
    case 'task_receipt': taskReceipt(m); break;
    case 'flush': stopPlayback(); break;
  }
}

// ---------------------------------------------------------------- conversation
const cssId = (id) => String(id).replace(/[^\w-]/g, '_');

function showEmptyHint() {
  $('#chat').append(h('p', { class: 'empty-hint', id: 'empty-hint' },
    'Tap the key and talk, or type below. This is the same conversation as on the laptop.'));
}

function addBubble(role, text, { id, cut, partial } = {}) {
  $('#empty-hint')?.remove();
  const b = h('div', { class: `b ${role}${cut ? ' cut' : ''}${partial ? ' partial' : ''}`, id: id ? `b-${cssId(id)}` : null }, text || '');
  $('#chat').append(b);
  scrollChat();
  return b;
}

function upsertUser(m) {
  let b = $(`#b-${cssId(m.id)}`);
  if (!b) b = addBubble('user', m.text, { id: m.id, partial: !m.final });
  b.textContent = m.text;
  b.classList.toggle('partial', !m.final);
  scrollChat();
}

function replyBubble(id) {
  return $(`#b-r${id}`) || addBubble('assistant', '', { id: `r${id}` });
}

function scrollChat(force) {
  const c = $('#chat');
  if (force || c.scrollHeight - c.scrollTop - c.clientHeight < 140) c.scrollTop = c.scrollHeight;
}

// ---------------------------------------------------------------- status + lights
function setStatus(text) { $('#status').textContent = text; }

function applyState(st) {
  S.state = { ...S.state, ...st };
  // the laptop took the mic (or listening stopped there): let go of ours
  if (S.listening && st.phone_listening === false && Date.now() - S.listenAt > 2500) stopMic(false);
  refreshStatus();
}

function refreshStatus() {
  const st = S.state;
  const mine = S.listening;
  const hearing = mine && st.listen === 'hearing';
  const speaking = st.assist === 'speaking';
  const thinking = st.assist === 'thinking' || st.assist === 'replying';
  const mic = $('#mic-btn');
  mic.classList.toggle('on', mine);
  mic.classList.toggle('hearing', hearing);
  mic.classList.toggle('busy', mine && (st.listen === 'loading' || st.listen === 'idle'));
  mic.setAttribute('aria-pressed', mine ? 'true' : 'false');
  mic.setAttribute('aria-label', mine ? 'Stop listening' : 'Start listening');
  const led = (id, on, blink) => { const e = $(id); e.classList.toggle('on', !!on); e.classList.toggle('blink', !!(on && blink)); };
  led('#led-listen', mine, hearing);
  led('#led-think', speaking || thinking, thinking);
  const active = S.tasks.filter((t) => ['queued', 'running', 'waiting_approval', 'stopping'].includes(t.state));
  led('#led-hermes', active.length, active.some((t) => t.approval));
  $('#stop-btn').disabled = !(speaking || thinking);
  if (!S.connected) return;
  let text = 'Tap the key to talk';
  if (mine && st.listen === 'loading') text = 'Starting the mic…';
  else if (hearing) text = 'Hearing you…';
  else if (speaking && st.speaker === 'phone') text = 'Speaking — talk to interrupt';
  else if (speaking) text = 'Speaking on the laptop';
  else if (thinking) text = 'Thinking…';
  else if (mine) text = 'Listening — just talk';
  else if (st.listen && !['idle', 'error'].includes(st.listen)) text = "The laptop's mic is on";
  setStatus(text);
}

// ---------------------------------------------------------------- audio
function ensureAudio() {
  if (!S.ctx) {
    S.ctx = new AudioContext({ latencyHint: 'interactive' });
    S.out = S.ctx.createGain();
    S.out.connect(S.ctx.destination);
  }
  if (S.ctx.state !== 'running') S.ctx.resume();
}

function playChunk(buf) {
  if (!S.ctx) return;                                    // no tap yet: the browser won't play
  const pcm = new Int16Array(buf);
  const ab = S.ctx.createBuffer(1, pcm.length, 24000);
  const ch = ab.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  const src = S.ctx.createBufferSource();
  src.buffer = ab;
  src.connect(S.out);
  const now = S.ctx.currentTime;
  if (S.playAt < now + 0.02) S.playAt = now + 0.12;      // (re)start with a small cushion for network jitter
  src.start(S.playAt);
  S.playAt += ab.duration;
  S.playing.add(src);
  src.onended = () => S.playing.delete(src);
}

function stopPlayback() {
  if (!S.ctx) return;
  const old = S.out, sources = S.playing, t = S.ctx.currentTime;
  old.gain.setTargetAtTime(0, t, 0.012);                // quick fade, no click
  setTimeout(() => { for (const s of sources) { try { s.stop(); } catch { /* already ended */ } } old.disconnect(); }, 80);
  S.out = S.ctx.createGain();
  S.out.connect(S.ctx.destination);
  S.playing = new Set();
  S.playAt = 0;
}

async function startMic() {
  ensureAudio();
  try {
    S.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
  } catch (e) {
    addBubble('system', `The phone didn't allow the mic (${e.name}). Allow it in Chrome's site settings, then tap again.`);
    return false;
  }
  if (!S.workletLoaded) { await S.ctx.audioWorklet.addModule('mic-worklet.js'); S.workletLoaded = true; }
  S.src = S.ctx.createMediaStreamSource(S.stream);
  S.node = new AudioWorkletNode(S.ctx, 'mic-16k');
  const mute = S.ctx.createGain();
  mute.gain.value = 0;
  S.src.connect(S.node).connect(mute).connect(S.ctx.destination);   // keeps the worklet running
  S.node.port.onmessage = (e) => { if (S.listening && S.ws && S.ws.readyState === 1) S.ws.send(e.data); };
  S.stream.getAudioTracks()[0].onended = () => {
    if (S.listening) { addBubble('system', 'The phone stopped the mic (screen locked or app switched).'); stopMic(true); }
  };
  S.listening = true;
  S.listenAt = Date.now();
  keepAwake(true);
  return true;
}

function stopMic(tell) {
  if (tell && S.listening) send({ type: 'listen', on: false });
  S.listening = false;
  if (S.stream) S.stream.getTracks().forEach((t) => t.stop());
  try { S.src?.disconnect(); S.node?.disconnect(); } catch { /* gone */ }
  S.stream = S.src = S.node = null;
  keepAwake(false);
  refreshStatus();
}


// The laptop sends a ping every 15 s. If nothing arrives for 40 s the socket is dead even if the
// phone thinks it's open: drop it and reconnect.
setInterval(() => {
  if (S.ws && S.connected && Date.now() - (S.lastMsg || 0) > 40000) S.ws.close();
}, 5000);

// Coming back to the app, or the network coming back: reconnect at once instead of waiting.
function reconnectNow() {
  if (S.token && !S.connected) { S.retry = 0; connect(); }
}
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible') reconnectNow(); });
window.addEventListener('online', reconnectNow);
window.addEventListener('pageshow', reconnectNow);

async function keepAwake(on) {
  try {
    if (on && 'wakeLock' in navigator && !S.wake) S.wake = await navigator.wakeLock.request('screen');
    if (!on && S.wake) { await S.wake.release(); S.wake = null; }
  } catch { S.wake = null; }
}
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && S.listening) { S.wake = null; keepAwake(true); }
});

$('#mic-btn').addEventListener('click', async () => {
  if (!S.connected) { setStatus('Not connected to the laptop yet'); return; }
  if (S.listening) { stopMic(true); return; }
  if (await startMic()) { send({ type: 'listen', on: true }); refreshStatus(); }
});

$('#stop-btn').addEventListener('click', () => { ensureAudio(); stopPlayback(); send({ type: 'stop' }); });

// ---------------------------------------------------------------- camera & photo upload
let pendingPhoto = null;
let camStream = null;
let camFacing = 'environment';

function clearPhoto() {
  if (pendingPhoto && pendingPhoto.url) URL.revokeObjectURL(pendingPhoto.url);
  pendingPhoto = null;
  $('#photo-bar').hidden = true;
  $('#photo-thumb').removeAttribute('src');
  $('#photo-info').textContent = '';
}

function attachPhoto(blob, label) {
  clearPhoto();
  const url = URL.createObjectURL(blob);
  pendingPhoto = { blob, url, name: label || 'photo.jpg' };
  $('#photo-thumb').src = url;
  const kb = Math.max(1, Math.round(blob.size / 1024));
  $('#photo-info').textContent = `${pendingPhoto.name} (${kb} KB)`;
  $('#photo-bar').hidden = false;
  $('#text-in').focus();
}

function resizeToJpeg(source, w, h, maxSide = 1280, quality = 0.82) {
  const scale = Math.min(1, maxSide / Math.max(w, h));
  const cw = Math.max(1, Math.round(w * scale));
  const ch = Math.max(1, Math.round(h * scale));
  const canvas = document.createElement('canvas');
  canvas.width = cw;
  canvas.height = ch;
  canvas.getContext('2d').drawImage(source, 0, 0, cw, ch);
  return new Promise((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not encode photo'))), 'image/jpeg', quality);
  });
}

async function handlePickedFile(file, fallbackLabel) {
  if (!file) return;
  try {
    if (file.type && !file.type.startsWith('image/')) {
      setStatus('Please choose an image file');
      return;
    }
    const bmp = await createImageBitmap(file);
    try {
      const blob = await resizeToJpeg(bmp, bmp.width, bmp.height);
      attachPhoto(blob, file.name || fallbackLabel);
    } finally {
      bmp.close();
    }
  } catch {
    // Fallback to raw file if browser cannot decode into ImageBitmap
    attachPhoto(file, file.name || fallbackLabel);
  }
}

function closeCamera() {
  if (camStream) { camStream.getTracks().forEach((t) => t.stop()); camStream = null; }
  const vid = $('#cam-video');
  if (vid) vid.srcObject = null;
  $('#cam-err').textContent = '';
  $('#camera-overlay').hidden = true;
}

async function startCameraStream() {
  if (camStream) { camStream.getTracks().forEach((t) => t.stop()); camStream = null; }
  $('#cam-err').textContent = '';
  camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: camFacing } }, audio: false });
  const vid = $('#cam-video');
  vid.srcObject = camStream;
  await vid.play().catch(() => {});
}

$('#cam-btn').addEventListener('click', async () => {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $('#cam-fallback').click();
    return;
  }
  $('#camera-overlay').hidden = false;
  try {
    await startCameraStream();
  } catch {
    closeCamera();
    $('#cam-fallback').click();
  }
});

$('#cam-flip').addEventListener('click', async () => {
  camFacing = camFacing === 'environment' ? 'user' : 'environment';
  try {
    await startCameraStream();
  } catch (err) {
    $('#cam-err').textContent = `Could not switch camera: ${err.message || err}`;
  }
});

$('#cam-snap').addEventListener('click', async () => {
  const vid = $('#cam-video');
  if (!vid.videoWidth || !vid.videoHeight) { $('#cam-err').textContent = 'Camera is still starting…'; return; }
  try {
    const blob = await resizeToJpeg(vid, vid.videoWidth, vid.videoHeight);
    closeCamera();
    attachPhoto(blob, 'camera.jpg');
  } catch (err) {
    $('#cam-err').textContent = err.message || 'Could not capture photo';
  }
});

$('#cam-close').addEventListener('click', closeCamera);
$('#photo-btn').addEventListener('click', () => $('#photo-file').click());
$('#photo-file').addEventListener('change', (e) => {
  const f = e.target.files && e.target.files[0];
  e.target.value = '';
  handlePickedFile(f, 'photo.jpg');
});
$('#cam-fallback').addEventListener('change', (e) => {
  const f = e.target.files && e.target.files[0];
  e.target.value = '';
  handlePickedFile(f, 'camera.jpg');
});
$('#photo-clear').addEventListener('click', clearPhoto);

$('#text-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const input = $('#text-in');
  const text = input.value.trim();
  if (pendingPhoto) {
    if (!S.token) { setStatus('Not paired — cannot upload photo'); return; }
    ensureAudio();
    const form = new FormData();
    form.append('photo', pendingPhoto.blob, pendingPhoto.name);
    if (text) form.append('caption', text);
    setStatus('Uploading photo…');
    try {
      const r = await fetch('/api/photo', { method: 'POST', headers: { 'X-Phone-Token': S.token }, body: form });
      const res = await r.json().catch(() => ({}));
      if (!r.ok || !res.ok) {
        setStatus(res.message || `Upload failed (${r.status})`);
        return;
      }
      clearPhoto();
      input.value = '';
      refreshStatus();
    } catch {
      setStatus('Photo upload failed — check connection');
    }
    return;
  }
  if (!text) return;
  ensureAudio();                                         // so the spoken reply can play here
  if (send({ type: 'text', text })) input.value = '';
  else setStatus('Not connected — not sent');
});

// ---------------------------------------------------------------- tabs
document.querySelectorAll('.tab').forEach((tab) => tab.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach((t) => { t.classList.toggle('active', t === tab); t.setAttribute('aria-selected', t === tab); });
  if (tab.dataset.tab !== 'tasks' && selectedTask) closeConsole();
  document.querySelectorAll('.pane').forEach((p) => p.classList.toggle('active', p.id === tab.dataset.tab));
  onSubShown();
}));

// ---------------------------------------------------------------- MORE: sub-tabs
S.sub = 'direct';
document.querySelectorAll('.subtab').forEach((b) => b.addEventListener('click', () => {
  S.sub = b.dataset.sub;
  document.querySelectorAll('.subtab').forEach((x) => x.classList.toggle('active', x === b));
  document.querySelectorAll('.sub').forEach((x) => x.classList.toggle('active', x.id === S.sub));
  onSubShown();
}));
function moreOpen() { return $('#more').classList.contains('active'); }
function onSubShown() {
  const open = moreOpen();
  if (open && S.sub === 'setup') askModels();
  if (open && S.sub === 'direct') send({ type: 'get_direct' });
  const wantLogs = open && S.sub === 'logs';
  if (wantLogs !== !!S.logsOn) { S.logsOn = wantLogs; send({ type: 'logs_sub', on: wantLogs }); }
  // the mic only goes to Direct while Direct is on screen
  if (S.directVoice && !(open && S.sub === 'direct')) setDirectVoice(false);
}

// ---------------------------------------------------------------- Hermes Direct
S.dMode = 'agent'; S.dOpen = null; S.directVoice = false;
$('.mic-glyph-copy')?.replaceChildren(pixelSVG([MIC], 5));
function dBubble(cls, text) {
  const b = h('div', { class: `b ${cls}` }, text || '');
  $('#d-chat').append(b);
  $('#d-chat').scrollTop = $('#d-chat').scrollHeight;
  return b;
}
function setDirectVoice(on) {
  S.directVoice = on;
  send({ type: 'direct_voice', on });
  $('#d-mic').classList.toggle('on', on && S.listening);
  $('#d-mic').setAttribute('aria-pressed', on && S.listening ? 'true' : 'false');
}
function setDMode(mode) {
  S.dMode = mode;
  document.querySelectorAll('#direct .seg-btn').forEach((b) => { b.classList.toggle('active', b.dataset.mode === mode); b.setAttribute('aria-checked', b.dataset.mode === mode); });
  $('#d-hint').textContent = mode === 'antigravity'
    ? 'Talk directly to your Google Antigravity assistant on this laptop.'
    : mode === 'codex3591'
    ? 'Codex via the 3520. Hermes runs tools on the 3591. Enable in More → Models.'
    : mode === 'codex'
    ? 'Enable in More → Models. Codex sees each new message, answers or directs Hermes. Tool approvals still apply.'
    : mode === 'agent'
    ? 'Your exact words go to Hermes. It can search and use tools; it may take a few minutes to start.'
    : 'Plain chat with the 35B: no tools, no web search. Fast once the model is loaded.';
}
function handleDirect(m) {
  switch (m.kind) {
    case 'state':
      setDMode(m.mode);
      $('#d-chat').replaceChildren();
      for (const x of m.history || []) dBubble(x.role === 'user' ? 'user' : 'assistant', x.content);
      S.dOpen = null;
      $('#d-status').textContent = m.busy ? 'Answering…' : '';
      if (m.aloud !== undefined) $('#d-aloud').checked = m.aloud;
      showDApproval(m.approval);
      break;
    case 'user': dBubble('user', m.text); S.dOpen = null;
      $('#d-status').textContent = m.mode === 'antigravity' ? 'Asking Antigravity…'
        : m.mode === 'agent' ? 'Hermes is reading its instructions…' : 'Answering…'; break;
    case 'delta':
      if (!S.dOpen) S.dOpen = dBubble('assistant', '');
      S.dOpen.textContent += m.text; $('#d-chat').scrollTop = $('#d-chat').scrollHeight;
      $('#d-status').textContent = 'Answering…'; break;
    case 'tool': dBubble('tool', '· ' + m.text); S.dOpen = null; $('#d-status').textContent = 'Working…'; break;
    case 'approval': showDApproval(m); if (navigator.vibrate) navigator.vibrate([120, 80, 120]); break;
    case 'error': dBubble('error', m.text); break;
    case 'info': $('#d-status').textContent = m.text; break;
    case 'done': S.dOpen = null; $('#d-status').textContent = ''; showDApproval(null); break;
  }
}
function showDApproval(ap) {
  $('#d-approval').hidden = !ap;
  if (ap) $('#d-ap-text').textContent = `Hermes asks permission: ${ap.summary}`;
}
document.querySelectorAll('#direct .seg-btn').forEach((b) => b.addEventListener('click', () => {
  setDMode(b.dataset.mode); send({ type: 'direct_mode', mode: b.dataset.mode });
}));
$('#d-new').addEventListener('click', () => send({ type: 'direct_new' }));
$('#d-stop').addEventListener('click', () => { ensureAudio(); stopPlayback(); send({ type: 'direct_stop' }); send({ type: 'stop' }); });
$('#d-aloud').addEventListener('change', (e) => send({ type: 'direct_aloud', on: e.target.checked }));
$('#d-ap-yes').addEventListener('click', () => send({ type: 'direct_approve', yes: true }));
$('#d-ap-no').addEventListener('click', () => send({ type: 'direct_approve', yes: false }));
$('#d-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const t = $('#d-in').value.trim();
  if (!t) return;
  ensureAudio();
  if (send({ type: 'direct_send', text: t })) $('#d-in').value = '';
  else $('#d-status').textContent = 'Not connected — not sent';
});
$('#d-mic').addEventListener('click', async () => {
  if (!S.connected) { $('#d-status').textContent = 'Not connected to the laptop yet'; return; }
  if (S.listening && S.directVoice) { setDirectVoice(false); stopMic(true); return; }
  if (!S.listening) {
    if (!(await startMic())) return;
    send({ type: 'listen', on: true });
  }
  setDirectVoice(true);
  refreshStatus();
});

// ---------------------------------------------------------------- Logs
S.logCh = 'assistant';
S.logs = { assistant: [], hermes: [], models: [], prompts: [] };
function fmtTime(t) { return new Date(t * 1000).toTimeString().slice(0, 8); }
function renderLogs() {
  const v = $('#log-view');
  const atEnd = v.scrollTop + v.clientHeight >= v.scrollHeight - 30;
  v.replaceChildren(...S.logs[S.logCh].slice(-500).map(logLine));
  if (atEnd) v.scrollTop = v.scrollHeight;
}
function logLine(e) {
  const cls = /\b(ERROR|Traceback|failed)\b/.test(e.text) ? 'err' : /\bWARNING\b/.test(e.text) ? 'warn' : '';
  return h('div', { class: cls }, h('span', { class: 'ts' }, fmtTime(e.t) + '  '), e.text);
}
function handleLogs(m) {
  for (const [ch, entries] of Object.entries(m.channels || {})) {
    if (!S.logs[ch]) continue;
    S.logs[ch] = m.backlog ? entries.slice() : S.logs[ch].concat(entries).slice(-500);
  }
  if ($('#log-pause').checked) return;
  if (m.backlog) { renderLogs(); return; }
  const add = (m.channels || {})[S.logCh];
  if (add && add.length) {
    const v = $('#log-view');
    const atEnd = v.scrollTop + v.clientHeight >= v.scrollHeight - 30;
    for (const e of add) v.append(logLine(e));
    while (v.childElementCount > 500) v.firstChild.remove();
    if (atEnd) v.scrollTop = v.scrollHeight;
  }
}
document.querySelectorAll('.log-tabs .seg-btn').forEach((b) => b.addEventListener('click', () => {
  S.logCh = b.dataset.log;
  document.querySelectorAll('.log-tabs .seg-btn').forEach((x) => x.classList.toggle('active', x === b));
  renderLogs();
}));
$('#log-pause').addEventListener('change', (e) => { if (!e.target.checked) renderLogs(); });
$('#log-clear').addEventListener('click', () => { S.logs[S.logCh] = []; renderLogs(); });
$('#log-save').addEventListener('click', () => send({ type: 'logs_save', channel: S.logCh }));
function saveFile(m) {
  const url = URL.createObjectURL(new Blob([m.text], { type: 'text/plain' }));
  const a = h('a', { href: url, download: m.name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
  $('#log-status').textContent = m.message || `Saved ${m.name}`;
}

// ---------------------------------------------------------------- models
function askModels() {
  $('#m-status').textContent = send({ type: 'get_models' }) ? 'Reading the models on both laptops…' : 'Not connected to the laptop.';
}

function fillSelect(sel, side, emptyLabel) {
  const opts = [...(side.options || [])];
  if (side.current && !opts.includes(side.current)) opts.unshift(side.current);
  const kids = emptyLabel !== undefined ? [h('option', { value: '' }, emptyLabel)] : [];
  const bad = new Set(side.unready || []);
  for (const name of opts) kids.push(h('option', { value: name }, bad.has(name) ? `${name} (not set up for Hermes)` : name));
  sel.replaceChildren(...kids);
  sel.value = side.current || '';
  sel.disabled = !opts.length && emptyLabel === undefined;
}

document.querySelectorAll('.advisor-switch input').forEach(input => input.addEventListener('change', (e) => {
  const box = e.target;
  const enabled = box.checked;
  box.checked = !enabled;
  if (send({type: 'set_advisor', enabled, computer: box.id === 'm-advisor-local' ? '3591' : '3520'})) {
    box.disabled = true;
    $('#advisor-status').textContent = 'Saving…';
  } else $('#advisor-status').textContent = 'Reconnect to save.';
}));
function setModels(m) {
  if (m.chat) fillSelect($('#m-chat'), m.chat);
  if (m.hermes) fillSelect($('#m-hermes'), m.hermes, "Hermes's default");
  $('#m-hermes-local-row').hidden = !m.hermes_local;
  if (m.hermes_local) fillSelect($('#m-hermes-local'), m.hermes_local, 'Same as the chat model (recommended)');
  if (m.effort !== undefined) $('#m-effort').value = m.effort || '';
  const notes = [m.message, m.hermes && m.hermes.error ? `Worker laptop: ${m.hermes.error}` : ''].filter(Boolean);
  $('#m-status').textContent = notes.join(' ') || 'Up to date.';
}

for (const [id, key] of [['#m-chat', 'chat'], ['#m-hermes', 'hermes'], ['#m-hermes-local', 'hermes_local'], ['#m-effort', 'effort']]) {
  $(id).addEventListener('change', (e) => {
    $('#m-status').textContent = send({ type: 'set_models', [key]: e.target.value }) ? 'Switching…' : 'Not connected to the laptop.';
  });
}
$('#m-refresh').addEventListener('click', askModels);

// ---------------------------------------------------------------- tasks
const STATE_TEXT = {
  proposed: 'plan ready', queued: 'queued', running: 'working', waiting_approval: 'needs you',
  stopping: 'stopping', completed: 'done', failed: 'failed', cancelled: 'stopped',
};
const clock = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });

// A detail view is pinned to one task ID even if the list reorders.
let selectedTask = null, detail = null, detailStamp = '', noticeUntil = 0;
const taskDrafts = new Map();
const tc = id => document.getElementById('tc-' + id);
function requestDetail() {
  if (!selectedTask || document.hidden || !$('#tasks').classList.contains('active')) return;
  if (!send({type:'task_detail', task:selectedTask})) tc('info').textContent = 'Disconnected. Reconnecting…';
}
function openConsole(t) {
  selectedTask = t.id;
  detail = null; detailStamp = ''; noticeUntil = 0;
  $('#task-list').hidden = true;
  $('#task-console').hidden = false;
  tc('title').textContent = t.title;
  tc('target').textContent = t.label || t.computer;
  tc('state').textContent = STATE_TEXT[t.state] || t.state;
  tc('state').className = 'chip ' + t.state;
  tc('info').textContent = 'Loading activity…';
  tc('events').replaceChildren();
  for (const id of ['form','stop','reply','approval']) tc(id).hidden = true;
  tc('input').value = taskDrafts.get(t.id) || '';
  tc('action').value = 'ask';
  tc('back').focus({preventScroll:true});
  requestDetail();
}
let recording = null;
function finishDictation(submit) {
  const r = recording;
  if (!r) return;
  recording = null;
  clearTimeout(r.timer);
  if (r.node) { r.node.port.onmessage = null; r.node.disconnect(); }
  r.src?.disconnect();
  r.stream?.getTracks().forEach(t => t.stop());
  tc('mic').textContent = 'Dictate';
  tc('mic').setAttribute('aria-pressed','false');
  tc('send').disabled = false;
  if (!submit || r.id !== selectedTask) return;
  noticeUntil = Date.now() + 20000;
  if (!r.audio.length) { tc('info').textContent = 'No audio recorded.'; return; }
  const audio = btoa(r.audio.map(block => String.fromCharCode(...new Uint8Array(block))).join(''));
  tc('info').textContent = send({type:'task_voice',task:r.id,audio}) ? 'Transcribing on 3591…' : 'Disconnected. Try again.';
}
tc('mic').onclick = async () => {
  if (recording) { finishDictation(true); return; }
  noticeUntil = Date.now() + 30000;
  if (S.listening) { tc('info').textContent = 'Turn off the Talk mic before dictating.'; return; }
  const r = recording = {id:selectedTask,audio:[]};
  try {
    ensureAudio();
    tc('info').textContent = 'Opening microphone…';
    const stream = await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,channelCount:1}});
    if (recording !== r) { stream.getTracks().forEach(t=>t.stop()); return; }
    r.stream = stream;
    if (!S.workletLoaded) { await S.ctx.audioWorklet.addModule('mic-worklet.js'); S.workletLoaded = true; }
    if (recording !== r) return;
    r.src = S.ctx.createMediaStreamSource(stream);
    r.node = new AudioWorkletNode(S.ctx,'mic-16k');
    const mute = S.ctx.createGain(); mute.gain.value = 0;
    r.src.connect(r.node).connect(mute).connect(S.ctx.destination);
    r.node.port.onmessage = e => { if (r.audio.length < 625) r.audio.push(e.data); };
    tc('mic').textContent = 'Finish';
    tc('mic').setAttribute('aria-pressed','true');
    tc('send').disabled = true;
    tc('info').textContent = 'Listening · up to 20 seconds. Tap Finish to review.';
    r.timer = setTimeout(() => finishDictation(true),20000);
  } catch {
    if (recording === r) finishDictation(false);
    tc('info').textContent = 'Microphone unavailable. Check permission or type your message.';
  }
};
document.addEventListener('visibilitychange', () => { if (document.hidden) finishDictation(false); });
window.addEventListener('pagehide', () => finishDictation(false));

function closeConsole() {
  finishDictation(false);
  if (selectedTask) taskDrafts.set(selectedTask, tc('input').value);
  selectedTask = null; detail = null;
  $('#task-console').hidden = true;
  $('#task-list').hidden = false;
}
function renderDetail(m) {
  if (m.task !== selectedTask) return;
  if (m.missing) {
    finishDictation(false);
    tc('info').textContent = 'This task is no longer available.';
    for (const id of ['form','stop','approval']) tc(id).hidden = true;
    return;
  }
  const previous = detail;
  detail = m;
  tc('target').textContent = m.label;
  tc('state').textContent = STATE_TEXT[m.state] || m.state;
  tc('state').className = 'chip ' + m.state;
  tc('stop').hidden = !m.can_stop;
  tc('approval').hidden = !m.approval;
  tc('permission').textContent = m.approval || '';
  if (!m.mode) finishDictation(false);
  tc('form').hidden = !m.mode;
  tc('action').disabled = m.mode === 'plan';
  if (m.mode === 'plan') tc('action').value = 'change';
  const hints = {plan:'Update this plan before starting it.', steer:'Messages reach Hermes between steps.',
    next:'Queued for the next model turn.', irc:'Messages reach this IRC model on its next turn.'};
  if (Date.now() > noticeUntil) tc('info').textContent = hints[m.mode] || m.current ||
    (['failed','completed','cancelled'].includes(m.state) ? 'Task ended · saved activity' : 'Waiting for the worker…');
  const feed = tc('feed');
  const follow = !previous || feed.scrollHeight - feed.scrollTop - feed.clientHeight < 60;
  const stamp = JSON.stringify([m.events, tc('raw').checked]);
  if (stamp !== detailStamp) {
    detailStamp = stamp;
    const items = [];
    for (const e of m.events) {
      if (e.kind === 'log' && !tc('raw').checked) continue;
      const mine = e.source === 'user' || e.kind === 'question';
      const style = mine ? 'mine' : e.kind === 'log' ? 'raw' : ['failed','error'].includes(e.kind) ? 'fail' : '';
      items.push(h('li',{class:style},h('small',{},clock(e.t) + ' · ' + (mine ? 'You' : e.source) + ' · ' + e.kind),e.text));
    }
    tc('events').replaceChildren(...items);
  }
  const reply = m.result || m.partial || '';
  tc('reply').hidden = !reply;
  if (tc('reply').textContent !== reply) tc('reply').textContent = reply;
  if (follow) feed.scrollTop = feed.scrollHeight;
}
function taskAction(action) {
  const text = action === 'stop' ? '' : tc('input').value.trim();
  if (!selectedTask || (action !== 'stop' && !text)) return;
  noticeUntil = Date.now() + 6000;
  if (!send({type:'task_message',task:selectedTask,action,text})) {
    tc('info').textContent = 'Not connected. Your draft is saved.';
    return;
  }
  tc('info').textContent = action === 'stop' ? 'Requesting stop…' : 'Sending…';
}
function taskReceipt(m) {
  if (m.task !== selectedTask) return;
  tc('info').textContent = m.message;
  noticeUntil = Date.now() + 7500;
  if (m.accepted && m.text && tc('input').value.trim() === m.text) {
    tc('input').value = '';
    taskDrafts.delete(m.task);
  }
  requestDetail();
}
tc('back').onclick = closeConsole;
tc('raw').onchange = () => { if (detail) renderDetail(detail); };
tc('form').onsubmit = e => { e.preventDefault(); taskAction(tc('action').value); };
tc('stop').onclick = () => { if (confirm('Stop this task on ' + detail.label + '?')) taskAction('stop'); };
tc('yes').onclick = () => answer(selectedTask, true);
tc('deny').onclick = () => answer(selectedTask, false);
setInterval(() => {
  if (selectedTask && (!detail || !['failed','completed','cancelled'].includes(detail.state))) requestDetail();
}, 1200);
document.addEventListener('visibilitychange', requestDetail);

function setTasks(tasks) {
  S.tasks = tasks;
  const waiting = tasks.filter((t) => t.approval).length;
  const active = tasks.filter((t) => ['queued', 'running', 'waiting_approval', 'proposed'].includes(t.state)).length;
  const badge = $('#task-badge');
  badge.hidden = !(waiting || active);
  badge.textContent = waiting ? '!' : String(active);
  renderTasks();
  maybeShowApproval();
  refreshStatus();
}

function renderTasks() {
  const list = $('#task-list');
  list.querySelectorAll('.ask input').forEach((i) => { S.askDrafts[i.dataset.task] = i.value; });
  const focused = document.activeElement?.dataset?.task;
  list.replaceChildren();
  if (!S.tasksOn) { list.append(h('p', { class: 'empty-hint' }, 'Background tasks are off on the laptop.')); return; }
  if (!S.tasks.length) {
    list.append(h('p', { class: 'empty-hint' }, 'No tasks yet. Ask the assistant to have Hermes do something, like “write a script that…”.'));
    return;
  }
  for (const t of S.tasks) {
    const live = ['queued', 'running', 'waiting_approval', 'stopping'].includes(t.state);
    const card = h('article', { class: 'task' },
      h('div', { class: 'task-head' }, h('b', {}, t.title), h('span', { class: `chip ${t.state}` }, STATE_TEXT[t.state] || t.state)),
      h('p', { class: 'task-where' }, t.label || ('Hermes · ' + t.computer)),
      planBox(t),
      t.current && live ? h('p', { class: 'now' }, `Doing now: ${t.current}`) : null,
      t.notes.length
        ? h('ol', { class: 'notes' }, t.notes.map((n) => h('li', {}, h('time', {}, clock(n.t)), n.text)))
        : (live ? h('p', { class: 'warm' }, 'Still warming up — no step notes yet.') : null),
      t.approval ? h('div', { class: 'approval-box' },
        h('p', {}, h('b', {}, 'Hermes asks permission: '), t.approval),
        h('div', { class: 'row2' },
          h('button', { class: 'key deny', onclick: () => answer(t.id, false) }, 'Deny'),
          h('button', { class: 'key approve', onclick: () => answer(t.id, true) }, 'Approve once'))) : null,
      t.mailbox.length ? h('div', { class: 'qa' }, t.mailbox.map((q) => h('div', {},
        h('span', { class: 'q' }, `You asked: ${q.q}`), h('br'),
        q.a ? `Hermes: ${q.a}` : h('i', {}, 'Waiting for Hermes to finish its current step…')))) : null,
      t.final && !live ? h('div', { class: 'final' }, t.final) : null,
      live && t.can_ask !== false ? h('form', { class: 'ask', onsubmit: (e) => { e.preventDefault(); ask(t.id, e.target); } },
        h('input', { placeholder: 'Ask Hermes about this task', 'data-task': t.id, maxlength: 500 }),
        h('button', { class: 'key small', type: 'submit' }, 'Ask')) : null,
      h('div', { class: 'task-actions' },
        t.state === 'proposed' ? h('button', { class: 'key approve', onclick: () => send({ type: 'start_task', task: t.id }) }, 'Start') : null,
        (live || t.state === 'proposed') && t.can_stop !== false ? h('button', { class: 'key deny', onclick: () => { if (confirm(`Stop "${t.title}"?`)) send({ type: 'stop_task', task: t.id }); } }, 'Stop task') : null));
    const open = h('button', {class:'link task-open', type:'button', onclick:() => openConsole(t)}, 'Live log & chat ›');
    card.querySelector('.task-actions').append(open);
    card.addEventListener('click', e => {
      if (!e.target.closest('button, input, form, details, a, select, textarea')) openConsole(t);
    });
    list.append(card);
  }
  list.querySelectorAll('.ask input').forEach((i) => {
    i.value = S.askDrafts[i.dataset.task] || '';
    if (i.dataset.task === focused) i.focus();
  });
}

function planBox(t) {
  const p = t.plan;
  if (!p || !(p.approach || p.objective)) return null;
  const list = (name, items) => (items && items.length
    ? [h('h4', {}, name), h('ul', {}, items.map((i) => h('li', {}, i)))] : []);
  const who = [p.model || "Hermes's default model", p.effort ? `${p.effort} effort` : 'default effort'].join(' · ');
  // a plan waiting for your Start opens by itself (until you close it); others stay closed until tapped
  const byDefault = t.state === 'proposed';
  const open = S.planOpen[t.id] ?? byDefault;
  const box = h('details', { class: 'plan' },
    h('summary', {}, 'Plan'),
    p.approach ? [h('h4', {}, 'Approach'), h('p', {}, p.approach)] : [],
    p.objective ? [h('h4', {}, 'Objective'), h('p', {}, p.objective)] : [],
    ...list('Deliverables', p.deliverables),
    ...list('Constraints', p.constraints),
    ...list('How it gets checked', p.checks),
    h('p', { class: 'plan-who' }, who));
  box.open = open;
  // remember only what differs from the default (setting .open above also fires 'toggle')
  box.addEventListener('toggle', () => {
    if (box.open === byDefault) delete S.planOpen[t.id]; else S.planOpen[t.id] = box.open;
  });
  return box;
}

function ask(taskId, form) {
  const input = form.querySelector('input');
  const q = input.value.trim();
  if (!q) return;
  if (send({ type: 'ask', task: taskId, question: q })) { input.value = ''; S.askDrafts[taskId] = ''; }
}

function answer(taskId, yes) {
  send({ type: 'approve', task: taskId, yes });
  $('#approval').hidden = true;
  S.shownApproval = null;
}

function maybeShowApproval() {
  const t = S.tasks.find((x) => x.approval && !(x.id === selectedTask && $('#tasks').classList.contains('active')) && !S.laterApproval.has(`${x.id}:${x.approval}`));
  const overlay = $('#approval');
  if (!t) { overlay.hidden = true; S.shownApproval = null; return; }
  const key = `${t.id}:${t.approval}`;
  if (S.shownApproval === key) return;
  S.shownApproval = key;
  $('#ap-title').textContent = t.title;
  $('#ap-summary').textContent = t.approval;
  $('#ap-yes').onclick = () => answer(t.id, true);
  $('#ap-deny').onclick = () => answer(t.id, false);
  overlay.hidden = false;
  if (navigator.vibrate) navigator.vibrate([200, 120, 200]);
}
$('#ap-later').addEventListener('click', () => {
  if (S.shownApproval) S.laterApproval.add(S.shownApproval);
  $('#approval').hidden = true;
  S.shownApproval = null;
});

// ---------------------------------------------------------------- pairing
function showPair(message) {
  $('#pair').hidden = false;
  $('#pair-err').textContent = message || '';
  if (!$('#pair-name').value) $('#pair-name').value = /Android/.test(navigator.userAgent) ? 'Android phone' : 'Phone';
  setStatus('Not paired');
}

$('#pair-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const code = $('#pair-code').value.replace(/\D/g, '');
  if (code.length !== 6) { $('#pair-err').textContent = 'The code has 6 digits.'; return; }
  $('#pair-err').textContent = '';
  try {
    const r = await fetch('api/pair', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ code, name: $('#pair-name').value.trim() }),
    });
    const res = await r.json().catch(() => ({ message: `The laptop said ${r.status}.` }));
    if (!res.ok) { $('#pair-err').textContent = res.message; return; }
    S.token = res.token;
    localStorage.setItem('va-token', res.token);
    $('#pair').hidden = true;
    $('#pair-code').value = '';
    S.retry = 0;
    connect();
  } catch {
    $('#pair-err').textContent = "Couldn't reach the laptop. Is Tailscale on?";
  }
});

// ---------------------------------------------------------------- start
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
showEmptyHint();
connect();
// one line in the laptop's log per page load: shows the script really ran (and how far it got)
try { fetch('/api/client-error', { method: 'POST', body: `page started: paired=${!!S.token} ws=${!!S.ws} ${navigator.userAgent}`, keepalive: true }); } catch {}
