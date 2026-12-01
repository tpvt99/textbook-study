// Progress sync across devices with a sync key (no accounts).
// Protocol: GET/PUT {base}/api/sync/<key>, compare-and-swap on a version number (see functions/api/sync/[key].js).
// On every sync: pull, merge (engine.mergeStates: union of history, tombstones for resets), push if anything is new.
import { mergeStates } from "./engine/engine.js";

const STORE = "textbook-study-sync-v1";
const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

export function makeKey() {
  const bytes = new Uint8Array(17);
  crypto.getRandomValues(bytes);
  let bits = 0, value = 0, out = "";
  for (const b of bytes) {
    value = (value << 8) | b; bits += 8;
    while (bits >= 5 && out.length < 26) { out += ALPHABET[(value >>> (bits - 5)) & 31]; bits -= 5; }
  }
  return out.slice(0, 26);
}
export const normalizeKey = (s) => String(s || "").toUpperCase().replace(/[^A-Z2-7]/g, "");
export const isKey = (k) => /^[A-Z2-7]{26}$/.test(k);
export const formatKey = (k) => k.match(/.{1,5}/g).join("-");

const canonical = (s) => JSON.stringify(mergeStates(s, s));

export function createSync({ engine, base = "", fetchFn = (...a) => fetch(...a), store = localStorage, debounceMs = 3000 }) {
  let saved = {};
  try { saved = JSON.parse(store.getItem(STORE) || "{}"); } catch { saved = {}; }
  let key = isKey(saved.key) ? saved.key : null;
  let status = { state: key ? "idle" : "off", at: saved.at || null, message: "" };
  const statusListeners = new Set(), remoteListeners = new Set();
  let timer = null, running = null, again = false;

  const persist = () => { try { store.setItem(STORE, JSON.stringify({ key, at: status.at })); } catch { /* storage blocked */ } };
  const setStatus = (s) => { status = { ...status, ...s }; persist(); for (const fn of statusListeners) fn(status); };
  const url = () => `${base}/api/sync/${key}`;

  async function request(method, body) {
    const r = await fetchFn(url(), {
      method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined,
      keepalive: method === "PUT" && JSON.stringify(body || {}).length < 60000,
    });
    let data = null;
    try { data = await r.json(); } catch { /* empty body */ }
    return { status: r.status, data };
  }

  async function once() {
    for (let attempt = 0; attempt < 4; attempt++) {
      const got = await request("GET");
      if (got.status !== 200 && got.status !== 404) throw new Error(got.data?.error || `Sync failed (${got.status}).`);
      const remote = got.status === 200 ? got.data : null;
      const local = engine.getState();
      const merged = remote ? mergeStates(local, remote.state) : mergeStates(local, local);
      if (canonical(local) !== JSON.stringify(merged)) {
        engine.replaceState(merged, { silent: true });
        for (const fn of remoteListeners) fn();
      }
      if (remote && JSON.stringify(merged) === canonical(remote.state)) return;   // nothing new to send
      const put = await request("PUT", { state: merged, base_version: remote ? remote.version : 0 });
      if (put.status === 200) return;
      if (put.status !== 409) throw new Error(put.data?.error || `Sync failed (${put.status}).`);
      // 409: another device wrote first. Loop: pull its state, merge, try again.
    }
    throw new Error("Another device keeps syncing at the same moment. Try again.");
  }

  async function syncNow() {
    if (!key) return;
    if (running) { again = true; return running; }
    setStatus({ state: "syncing", message: "" });
    running = (async () => {
      try {
        do { again = false; await once(); } while (again);
        setStatus({ state: "ok", at: Date.now(), message: "" });
      } catch (e) {
        const offline = typeof navigator !== "undefined" && navigator.onLine === false;
        setStatus({ state: "error", message: offline ? "You're offline. Changes will sync when you're back online." : e.message });
      } finally {
        running = null;
      }
    })();
    return running;
  }

  const schedule = () => { if (!key) return; clearTimeout(timer); timer = setTimeout(syncNow, debounceMs); };
  const unsubscribe = engine.subscribe(schedule);

  return {
    get key() { return key; },
    get status() { return status; },
    onStatus(fn) { statusListeners.add(fn); return () => statusListeners.delete(fn); },
    onRemoteChange(fn) { remoteListeners.add(fn); return () => remoteListeners.delete(fn); },
    async health() {
      try {
        const r = await fetchFn(`${base}/api/sync/health`);
        const d = await r.json();
        return r.ok && d.ok && d.storage;
      } catch { return false; }
    },
    /** Use a new or existing key on this device, then merge with whatever the key already holds. */
    async useKey(k) {
      const n = normalizeKey(k);
      if (!isKey(n)) throw new Error("A sync key has 26 letters and digits (A–Z, 2–7).");
      key = n; setStatus({ state: "idle", message: "" });
      await syncNow();
      return status;
    },
    turnOff() { key = null; clearTimeout(timer); setStatus({ state: "off", at: null, message: "" }); },
    syncNow,
    flush() { if (key && timer) { clearTimeout(timer); timer = null; syncNow(); } },
    stop() { unsubscribe(); clearTimeout(timer); },
  };
}
