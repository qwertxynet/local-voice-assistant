'use strict';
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
};

// ---------------------------------------------------------------- connection
function connect() {
  if (!S.token) { showPair(); return; }
  setStatus(S.retry ? 'Laptop not reachable — retrying…' : 'Connecting to the laptop…');
  const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  S.ws = ws;
  ws.onopen = () => ws.send(JSON.stringify({ type: 'auth', token: S.token }));
  ws.onmessage = (ev) => {
    if (typeof ev.data !== 'string') { playChunk(ev.data); return; }
    let m; try { m = JSON.parse(ev.data); } catch { return; }
    handle(m);
  };
  ws.onclose = (ev) => {
    const was = S.connected;
    S.connected = false; S.ws = null;
    stopMic(false);
    if (ev.code === 4401) return;              // unpaired: the pairing card is up
    const delay = Math.min(10000, 600 * 2 ** S.retry++);
    const why = ev.code === 1006 ? 'no connection' : `code ${ev.code}${ev.reason ? ': ' + ev.reason : ''}`;
    setStatus(was ? `Lost the laptop (${why}) — reconnecting…` : `Laptop not reachable (${why}) — retrying…`);
    setTimeout(connect, delay);
  };
}

function send(obj) {
  if (S.ws && S.ws.readyState === WebSocket.OPEN) { S.ws.send(JSON.stringify(obj)); return true; }
  return false;
}

function handle(m) {
  switch (m.type) {
    case 'auth':
      if (m.ok) { S.connected = true; S.retry = 0; refreshStatus(); }
      else { localStorage.removeItem('va-token'); S.token = null; showPair(m.message); }
      break;
    case 'hello':
      $('#chat').replaceChildren();
      for (const t of m.conversation || []) addBubble(t.role, t.text, { cut: t.cut });
      if (!(m.conversation || []).length) showEmptyHint();
      S.tasksOn = m.tasks_on !== false;
      setTasks(m.tasks || []);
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
    case 'tasks': setTasks(m.tasks || []); break;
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

$('#text-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const input = $('#text-in');
  const text = input.value.trim();
  if (!text) return;
  ensureAudio();                                         // so the spoken reply can play here
  if (send({ type: 'text', text })) input.value = '';
  else setStatus('Not connected — not sent');
});

// ---------------------------------------------------------------- tabs
document.querySelectorAll('.tab').forEach((tab) => tab.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach((t) => { t.classList.toggle('active', t === tab); t.setAttribute('aria-selected', t === tab); });
  document.querySelectorAll('.pane').forEach((p) => p.classList.toggle('active', p.id === tab.dataset.tab));
}));

// ---------------------------------------------------------------- tasks
const STATE_TEXT = {
  proposed: 'plan ready', queued: 'queued', running: 'working', waiting_approval: 'needs you',
  stopping: 'stopping', completed: 'done', failed: 'failed', cancelled: 'stopped',
};
const clock = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });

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
      live ? h('form', { class: 'ask', onsubmit: (e) => { e.preventDefault(); ask(t.id, e.target); } },
        h('input', { placeholder: 'Ask Hermes about this task', 'data-task': t.id, maxlength: 500 }),
        h('button', { class: 'key small', type: 'submit' }, 'Ask')) : null,
      h('div', { class: 'task-actions' },
        t.state === 'proposed' ? h('button', { class: 'key approve', onclick: () => send({ type: 'start_task', task: t.id }) }, 'Start') : null,
        live || t.state === 'proposed' ? h('button', { class: 'key deny', onclick: () => { if (confirm(`Stop "${t.title}"?`)) send({ type: 'stop_task', task: t.id }); } }, 'Stop task') : null));
    list.append(card);
  }
  list.querySelectorAll('.ask input').forEach((i) => {
    i.value = S.askDrafts[i.dataset.task] || '';
    if (i.dataset.task === focused) i.focus();
  });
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
  const t = S.tasks.find((x) => x.approval && !S.laterApproval.has(`${x.id}:${x.approval}`));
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
