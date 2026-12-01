// Cloudflare Worker: serves the static site (dist/) and the progress-sync API.
// Static files and single-page routing are handled by Workers static assets (see wrangler.jsonc);
// only /api/* reaches this script (assets.run_worker_first).
import { handleSync } from "./sync.js";

const SYNC = /^\/api\/sync\/([^/]+)\/?$/;

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const m = url.pathname.match(SYNC);
    if (m) return handleSync(request, decodeURIComponent(m[1]), env.DB);
    if (url.pathname.startsWith("/api/")) {
      return new Response(JSON.stringify({ error: "Not found" }), { status: 404, headers: { "Content-Type": "application/json" } });
    }
    return env.ASSETS.fetch(request);
  },
};
