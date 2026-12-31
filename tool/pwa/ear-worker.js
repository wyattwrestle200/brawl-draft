// Runs the listener (ear.wasm + ear.bin) away from the page, so nothing stutters. See ear/ear.c.
let X = null, VM = 200;
async function grab(url, say) {
  const r = await fetch(url); if (!r.ok) throw new Error("download " + r.status);
  const total = +r.headers.get("content-length") || 0;
  if (!r.body || !say) return new Uint8Array(await r.arrayBuffer());
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; say(n, total); }
  const o = new Uint8Array(n); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } return o;
}
async function load(m) {
  const [w, j] = await Promise.all([grab("ear.wasm?v=" + m.v), fetch("ear.json?v=" + m.v).then(r => { if (!r.ok) throw new Error("download " + r.status); return r.json(); })]);
  let last = 0;
  const b = await grab("ear.bin?v=" + m.v, n => { const p = Math.min(99, Math.round(100 * n / j.size)); if (p !== last) { last = p; postMessage({ t: "load", p }); } });
  if (b.length !== j.size) throw new Error("incomplete download");
  const e = (await WebAssembly.instantiate(w, {})).instance.exports;
  new Uint8Array(e.memory.buffer).set(b, e.ear_blob());
  if (e.ear_init() !== j.phones.length) throw new Error("wrong version");
  PH = j.phones; net(j); learn(m.own); X = e; run(new Float32Array(16000));   // warm up
}
/* Sounds -> words. lp[t][p] = log chance of sound p at step t (0 = nothing). Every word in the list is a chain of its sounds; the best path through the
   recording may use words, or "something else", which costs a bit per sound so that a name has to fit better than plain noise. */
const DEC = { other: 1, word: 3, short: 1.2, role: .6, cmd: 2, sure: .5, miss: 1.5, near: 0, bad: 9 };
let NET = null;
function net(lex) {
  const ix = {}; [...lex.phones].forEach((c, i) => ix[c] = i); const L = [];
  for (const k in lex.words) for (const s of lex.words[k]) L.push({ k, s: [...s].map(c => ix[c]) });
  return NET = { P: lex.phones.length, L };
}
const pen = (k, n) => (/^#(undo|new|lock|picks)$/.test(k) ? DEC.cmd : k[0] === "#" ? DEC.role : 0) + DEC.word + (n <= 2 ? DEC.short : n === 3 ? .4 : 0);
/* log score of the sounds s over steps a..b-1 */
function fit(lp, P, s, a, b) {
  const m = 2 * s.length + 1, v = new Float64Array(m).fill(-1e9); v[0] = 0; let first = true;
  for (let t = a; t < b; t++) {
    for (let j = m - 1; j >= 0; j--) {
      let x = first ? (j < 2 ? 0 : -1e9) : v[j];
      if (!first) { if (j > 0 && v[j - 1] > x) x = v[j - 1]; if (j > 1 && j % 2 && s[(j - 1) / 2] !== s[(j - 3) / 2] && v[j - 2] > x) x = v[j - 2]; }
      v[j] = x + Math.max(-DEC.bad, lp[t * P + (j % 2 ? s[(j - 1) / 2] : 0)]);
    }
    first = false;
  }
  return Math.max(v[m - 1], v[m - 2]);
}
function words(lp, T) {
  const { P, L } = NET, S = L.map(w => ({ v: new Float64Array(2 * w.s.length).fill(-1e9), b: new Int32Array(2 * w.s.length) }));
  const G = new Float64Array(T + 1), how = new Array(T + 1); G[0] = 0; how[0] = null; let prevBest = 0;
  for (let t = 0; t < T; t++) {
    let mx = 0; for (let p = 1; p < P; p++) if (lp[t * P + p] > lp[t * P + mx]) mx = p;
    // nothing said, or some other sound
    let g = G[t] + (mx ? lp[t * P + mx] - (mx !== prevBest ? DEC.other : .25) : lp[t * P]), h = { from: t, w: -1 };
    if (mx) { const q = G[t] + Math.max(-DEC.bad, lp[t * P]); if (q > g) g = q; } prevBest = mx;
    for (let i = 0; i < L.length; i++) {
      const s = L[i].s, { v, b } = S[i], m = v.length;                         // 0 = first sound, 1 = gap, 2 = second sound ...
      for (let j = m - 1; j >= 0; j--) {
        let x = v[j], y = b[j];
        if (j > 0 && v[j - 1] > x) { x = v[j - 1]; y = b[j - 1]; }
        if (j > 1 && !(j % 2) && s[j / 2] !== s[j / 2 - 1] && v[j - 2] > x) { x = v[j - 2]; y = b[j - 2]; }
        if (j === 0) { const e = G[t] - pen(L[i].k, s.length); if (e > x) { x = e; y = t; } }
        v[j] = x + Math.max(-DEC.bad, lp[t * P + (j % 2 ? 0 : s[j / 2])]); b[j] = y;
      }
      if (v[m - 2] > g) { g = v[m - 2]; h = { from: b[m - 2], w: i }; }
    }
    G[t + 1] = g; how[t + 1] = h;
  }
  const o = []; for (let t = T; t > 0;) { const h = how[t]; if (h.w >= 0) o.push([L[h.w].k, h.from, t]); t = h.from; } return o.reverse();
}
/* what the sounds were, as letters of the lexicon: kept when he corrects a name, so it learns how he says it */
function said(lp, a, b) { let p = 0, o = ""; for (let t = a; t < b; t++) { let m = 0; for (let i = 1; i < NET.P; i++) if (lp[t * NET.P + i] > lp[t * NET.P + m]) m = i; if (m && m !== p) o += PH[m]; p = m; } return o; }
let PH = "";
/* all the names scored on the same stretch: how sure it is, and what else it could have been */
function rank(lp, T, a, b) {
  const P = NET.P, best = {}; a = Math.max(0, a - 1); b = Math.min(T, b + 1);
  for (const w of NET.L) { if (w.k[0] === "#") continue; const v = fit(lp, P, w.s, a, b); if (!(best[w.k] > v)) best[w.k] = v; }
  const r = Object.entries(best).sort((x, y) => y[1] - x[1]).slice(0, 6), z = r.reduce((s, x) => s + Math.exp((x[1] - r[0][1]) * .7), 0);
  return r.map(x => [x[0], +(Math.exp((x[1] - r[0][1]) * .7) / z).toFixed(3), x[1]]);
}
function read(lp, T) {
  const P = NET.P, W = words(lp, T), out = []; let last = 0;
  const free = (a, b) => { let s = 0; for (let t = a; t < b; t++) { let m = -99; for (let p = 0; p < P; p++) m = Math.max(m, lp[t * P + p]); s += m; } return s; };
  const gap = (a, b) => {                                                      // talking that matched nothing: offer the closest names
    let i = a, j = b; while (i < j && lp[i * P] > -.7) i++; while (j > i && lp[(j - 1) * P] > -.7) j--;
    const q = said(lp, i, j); if (q.length < 2 || q.length > 11) return; const r = rank(lp, T, i, j), miss = (free(Math.max(0, i - 1), Math.min(T, j + 1)) - r[0][2]) / q.length;
    const same = NET.L.find(w => w.k[0] !== "#" && w.s.length === q.length && w.s.every((c, x) => PH[c] === q[x]));      // exactly how a name sounds, or nearly
    if (same) { out.push({ w: same.k, p: Math.max(.6, (r.find(x => x[0] === same.k) || [0, 0])[1]), t: i, said: q, alt: r.map(x => [x[0], x[1]]) }); return; }
    if (q.length >= 4 && r[0][1] > .9 && miss < DEC.near) { out.push({ w: r[0][0], near: 0, p: r[0][1], t: i, said: q, alt: r.map(x => [x[0], x[1]]) }); return; }
    if (miss < DEC.miss) out.push({ w: "", p: 0, t: i, said: q, alt: r.map(x => [x[0], x[1]]) });
  };
  for (const [k, a, b] of W) {
    gap(last, a); last = b;
    if (k[0] === "#") { out.push({ w: k, p: 1, t: a, alt: [] }); continue; }
    const r = rank(lp, T, a, b), i = r.findIndex(x => x[0] === k); out.push({ w: k, p: i < 0 ? 0 : r[i][1], t: a, said: said(lp, a, b), alt: r.map(x => [x[0], x[1]]) });
  }
  gap(last, T);
  // mostly other talk and no "ban" or "enemy": a name in there is a coincidence
  const all = said(lp, 0, T).length, hit = W.reduce((s, x) => s + said(lp, x[1], x[2]).length, 0) + out.reduce((s, x) => s + (x.w && x.near ? x.said.length : 0), 0);
  return all > 9 && hit < .45 * all && !W.some(x => /^#(ban|enemy|ally|me)$/.test(x[0])) ? [] : out;
}
function run(pcm) {
  const n = Math.min(pcm.length, 66000); new Float32Array(X.memory.buffer, X.ear_pcm(), n).set(pcm.subarray(0, n));
  const T = X.ear_run(n), L = new Float32Array(X.memory.buffer, X.ear_out(), T * VM), lp = new Float32Array(T * NET.P);
  for (let t = 0; t < T; t++) for (let p = 0; p < NET.P; p++) lp[t * NET.P + p] = L[t * VM + p];
  return read(lp, T);
}
/* his own ways of saying a name */
function learn(list) { if (!NET) return; const ix = {}; [...PH].forEach((c, i) => ix[c] = i); NET.L = NET.L.filter(w => !w.own); for (const [s, k] of Object.entries(list || {})) { const q = [...s].map(c => ix[c]); if (q.length > 1 && q.every(x => x > 0)) NET.L.push({ k, s: q, own: 1 }); } }
if (typeof module !== "undefined") module.exports = { net, read, learn, DEC, setPH: s => PH = s };
else onmessage = async e => {
  const m = e.data;
  try {
    if (m.t === "load") { await load(m); postMessage({ t: "ready" }); }
    if (m.t === "own") learn(m.own);
    if (m.t === "run") { const t0 = performance.now(), r = run(m.pcm); postMessage({ t: "heard", id: m.id, final: m.final, r, ms: performance.now() - t0 }); }
  } catch (x) { postMessage({ t: "error", at: m.t, id: m.id, msg: String(x && x.message || x) }); }
};
