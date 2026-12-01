-- D1 schema for progress sync (run once in the Cloudflare dashboard: D1 -> your database -> Console).
CREATE TABLE IF NOT EXISTS progress (
  key_hash   TEXT PRIMARY KEY,   -- SHA-256 of the sync key; the key itself is never stored
  state      TEXT NOT NULL,      -- the learner's progress (JSON)
  version    INTEGER NOT NULL,   -- incremented on every write (compare-and-swap)
  updated_at TEXT NOT NULL
);
