// Lets the phone install the app. Nothing is cached: everything comes live from the laptop,
// so when the laptop can't be reached the app says so instead of showing stale data.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (e) => {
  if (e.request.mode !== 'navigate') return;
  e.respondWith(fetch(e.request).catch(() => new Response(
    '<!DOCTYPE html><meta name="viewport" content="width=device-width,initial-scale=1">' +
    '<body style="font:18px system-ui;background:#f2e3cc;color:#4a4038;padding:32px">' +
    '<h2>Can\'t reach the laptop</h2><p>Check that Tailscale is on, and that the laptop is awake ' +
    'with the assistant running. Then reopen the app.</p></body>',
    {headers: {'Content-Type': 'text/html'}})));
});
