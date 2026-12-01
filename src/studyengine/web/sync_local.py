"""Local implementation of the progress-sync protocol, identical to the public site's Pages Function
(functions/api/sync/[key].js). tests/test_sync.py runs the same contract against both."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

KEY = re.compile(r"^[A-Z2-7]{26}$")
MAX_BYTES = 2_000_000


class SyncStore:
    CORS = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, PUT, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
        "Access-Control-Max-Age": "86400",
    }

    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        schema = (Path(__file__).resolve().parents[3] / "functions" / "schema.sql")
        sql = schema.read_text() if schema.is_file() else (
            "CREATE TABLE IF NOT EXISTS progress (key_hash TEXT PRIMARY KEY, state TEXT NOT NULL, "
            "version INTEGER NOT NULL, updated_at TEXT NOT NULL);")
        self._conn.executescript(sql)

    @staticmethod
    def _hash(key: str) -> str:
        return hashlib.sha256(f"textbook-study:{key}".encode()).hexdigest()

    def _row(self, h: str):
        return self._conn.execute("SELECT state, version, updated_at FROM progress WHERE key_hash = ?", (h,)).fetchone()

    def handle(self, method: str, key: str, body: bytes) -> tuple[int, Any]:
        if method == "OPTIONS":
            return 204, None
        if key == "health":
            return 200, {"ok": True, "storage": True}
        if not KEY.match(key):
            return 400, {"error": "That isn't a valid sync key."}
        h = self._hash(key)
        with self._lock:
            if method == "GET":
                row = self._row(h)
                if row is None:
                    return 404, {"error": "No progress saved for this key yet."}
                return 200, {"state": json.loads(row[0]), "version": row[1], "updated_at": row[2]}
            if method == "PUT":
                if len(body) > MAX_BYTES:
                    return 413, {"error": "Progress is too large to sync."}
                try:
                    data = json.loads(body)
                except ValueError:
                    return 400, {"error": "Body must be JSON."}
                state, base = (data or {}).get("state"), (data or {}).get("base_version")
                if not isinstance(state, dict) or state.get("v") != 1 or not isinstance(base, int) or isinstance(base, bool) or base < 0:
                    return 400, {"error": "Body must be { state, base_version }."}
                text = json.dumps(state, separators=(",", ":"))
                t = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                if base == 0:
                    cur = self._conn.execute(
                        "INSERT INTO progress (key_hash, state, version, updated_at) VALUES (?, ?, 1, ?) "
                        "ON CONFLICT(key_hash) DO NOTHING", (h, text, t))
                else:
                    cur = self._conn.execute(
                        "UPDATE progress SET state = ?, version = version + 1, updated_at = ? WHERE key_hash = ? AND version = ?",
                        (text, t, h, base))
                if cur.rowcount == 1:
                    return 200, {"version": base + 1, "updated_at": t}
                row = self._row(h)
                if row is None:
                    return 409, {"error": "Progress for this key was removed; sync again.", "version": 0, "state": None}
                return 409, {"state": json.loads(row[0]), "version": row[1], "updated_at": row[2]}
        return 405, {"error": "Method not allowed."}
