/**
 * Cloudflare Worker entrypoint (Workers with Static Assets) for TicketPilot.
 * Routes API endpoints to the shared handlers and serves the Web UI & /docs from env.ASSETS.
 */
import { onRequestGet as healthGet } from "./functions/health.js";
import { onRequestGet as presetsGet } from "./functions/api/presets.js";
import { onRequestPost as triagePost } from "./functions/triage.js";
import { onRequestPost as batchPost } from "./functions/triage/batch.js";

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const path = url.pathname.replace(/\/+$/, "") || "/";
    const method = request.method.toUpperCase();

    if (method === "GET" && path === "/health") {
      return healthGet({ request, env, ctx });
    }
    if (method === "GET" && path === "/api/presets") {
      return presetsGet({ request, env, ctx });
    }
    if (method === "POST" && path === "/triage") {
      return triagePost({ request, env, ctx });
    }
    if (method === "POST" && path === "/triage/batch") {
      return batchPost({ request, env, ctx });
    }

    if (env.ASSETS) {
      return env.ASSETS.fetch(request);
    }
    return new Response("Not Found", { status: 404 });
  },
};
