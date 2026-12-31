// Offline shell: the page and icons are cached; the page and data.json always try the network first,
// so the app shows fresh data whenever there is signal and the last copy when there isn't.
// The listener (12 MB) is kept for good: its address changes when it changes (?v=).
const C = "draft-v2", EAR = "ear";
const SHELL = ["./", "index.html", "icon.svg", "icon-192.png", "apple-touch-icon.png", "manifest.webmanifest"];
self.addEventListener("install", e => { e.waitUntil(caches.open(C).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())); });
self.addEventListener("activate", e => { e.waitUntil(caches.keys().then(k => Promise.all(k.filter(x => x !== C && x !== EAR).map(x => caches.delete(x)))).then(() => self.clients.claim())); });
self.addEventListener("fetch", e => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.origin !== location.origin) return;
  if (/\/ear\.(bin|wasm|json)$/.test(u.pathname) && u.search) {
    e.respondWith(caches.open(EAR).then(c => c.match(e.request).then(h => h || fetch(e.request).then(r => {
      if (r.ok) { const cp = r.clone(); e.waitUntil(c.keys().then(ks => Promise.all(ks.filter(q => new URL(q.url).pathname === u.pathname).map(q => c.delete(q)))).then(() => c.put(e.request, cp)).catch(() => {})); }
      return r;
    }))));
    return;
  }
  e.respondWith(fetch(e.request).then(r => { if (r.ok) { const cp = r.clone(); caches.open(C).then(c => c.put(e.request, cp)); } return r; })
    .catch(() => caches.match(e.request, { ignoreSearch: true }).then(r => r || caches.match("index.html"))));
});
