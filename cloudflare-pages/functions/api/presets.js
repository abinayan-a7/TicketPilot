import {
  getBatchPreset,
  getQuotaSnapshot,
  getRuntimeConfig,
  jsonResponse,
  listPublicPresets,
} from "../_lib/engine.js";

export async function onRequestGet({ env }) {
  const cfg = getRuntimeConfig(env);
  return jsonResponse({
    presets: listPublicPresets(),
    batch_preset: getBatchPreset(),
    runtime: {
      live_configured: cfg.liveConfigured,
      model: cfg.model || null,
      rate_limit_rpm: cfg.rateLimitRpm,
      max_batch_size: cfg.maxBatchSize,
      daily_quota: getQuotaSnapshot(cfg.dailyLiveLimit),
    },
  });
}
