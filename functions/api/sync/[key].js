// Cloudflare Pages Function: progress sync for the public study site.
//   GET  /api/sync/health          -> { ok, storage }
//   GET  /api/sync/:key            -> { state, version, updated_at } | 404
//   PUT  /api/sync/:key            -> body { state, base_version }; 200 { version } | 409 { state, version }
// The key is a 26-character random sync key (base32). Only its SHA-256 hash is stored.
// Writes are compare-and-swap on `version`, so two devices can't silently overwrite each other:
// the loser gets 409 with the current state, merges, and retries.
// Storage: a D1 database bound as DB (schema: functions/schema.sql).

const KEY = /^[A-Z2-7]{26}$/;
const MAX_BYTES = 2_000_000;
const CORS = {
  "Access-Control-Allow-Origin": "*",           // no cookies are used; the key itself is the secret
  "Access-Control-Allow-Methods": "GET, PUT, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
  "Access-Control-Max-Age": "86400",
};

const json = (status, data) => new Response(JSON.stringify(data), {
  status, headers: { "Content-Type": "application/json", "Cache-Control": "no-store", ...CORS },
});

async function hashKey(key) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(`textbook-study:${key}`));
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

/** The whole protocol, independent of Cloudflare so it can be tested with a fake database. */
export async function handleSync(request, key, db, now = () => new Date().toISOString()) {
  if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });
  if (key === "health") return json(200, { ok: true, storage: !!db });
  if (!db) return json(503, { error: "Sync storage isn't set up on this site yet." });
  if (!KEY.test(key)) return json(400, { error: "That isn't a valid sync key." });
  const h = await hashKey(key);

  if (request.method === "GET") {
    const row = await db.prepare("SELECT state, version, updated_at FROM progress WHERE key_hash = ?").bind(h).first();
    if (!row) return json(404, { error: "No progress saved for this key yet." });
    return json(200, { state: JSON.parse(row.state), version: row.version, updated_at: row.updated_at });
  }

  if (request.method === "PUT") {
    const text = await request.text();
    if (text.length > MAX_BYTES) return json(413, { error: "Progress is too large to sync." });
    let body;
    try { body = JSON.parse(text); } catch { return json(400, { error: "Body must be JSON." }); }
    const { state, base_version: base } = body || {};
    if (!state || typeof state !== "object" || state.v !== 1 || !Number.isInteger(base) || base < 0) {
      return json(400, { error: "Body must be { state, base_version }." });
    }
    const stateText = JSON.stringify(state), t = now();
    const res = base === 0
      ? await db.prepare("INSERT INTO progress (key_hash, state, version, updated_at) VALUES (?, ?, 1, ?) ON CONFLICT(key_hash) DO NOTHING")
          .bind(h, stateText, t).run()
      : await db.prepare("UPDATE progress SET state = ?, version = version + 1, updated_at = ? WHERE key_hash = ? AND version = ?")
          .bind(stateText, t, h, base).run();
    if (res.meta && res.meta.changes === 1) return json(200, { version: base + 1, updated_at: t });
    const row = await db.prepare("SELECT state, version, updated_at FROM progress WHERE key_hash = ?").bind(h).first();
    if (!row) return json(409, { error: "Progress for this key was removed; sync again.", version: 0, state: null });
    return json(409, { state: JSON.parse(row.state), version: row.version, updated_at: row.updated_at });
  }

  return json(405, { error: "Method not allowed." });
}

export async function onRequest({ request, env, params }) {
  return handleSync(request, String(params.key || ""), env.DB);
}
