import { getQuotaSnapshot, getRuntimeConfig, jsonResponse } from "./_lib/engine.js";

export async function onRequestGet({ env }) {
  const cfg = getRuntimeConfig(env);
  return jsonResponse({
    status: "ok",
    service: "ticketpilot",
    version: "0.1.0",
    live_configured: cfg.liveConfigured,
    daily_quota: getQuotaSnapshot(cfg.dailyLiveLimit),
  });
}
