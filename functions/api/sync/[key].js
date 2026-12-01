// Legacy Cloudflare Pages route for progress sync. The protocol lives in worker/sync.js
// (the Workers deployment uses it directly from worker/index.js).
import { handleSync } from "../../../worker/sync.js";

export { handleSync };

export async function onRequest({ request, env, params }) {
  return handleSync(request, String(params.key || ""), env.DB);
}
