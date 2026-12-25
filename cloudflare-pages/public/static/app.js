(() => {
  "use strict";

  const state = {
    mode: "live", // "live" | "replay"
    presets: [],
    batchPreset: [],
    selectedPresetId: null,
    runtime: null,
    byokKey: "", // Held strictly in memory; never persisted or logged.
    lastCurl: "",
    lastReplyText: "",
    lastFocusedEl: null,
    timerHandle: null,
  };

  const SHORT_LABELS = {
    "preset-claim-coa": "Torn bags & CoA for SO-10423",
    "preset-qc-privacy": "QC hold status on SO-10424",
    "preset-legal-esc": "EU 10/2011 compliance letter",
    "preset-commercial": "90-day credit terms & rebate",
    "preset-undocumented": "VMI storage & bag buyback?",
    "preset-guardrail": "Vague follow-up (guardrail)",
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function autoResizeTextarea() {
    const ta = $("body");
    ta.style.height = "auto";
    ta.style.height = `${Math.min(Math.max(ta.scrollHeight, 76), 240)}px`;
    $("clear-btn").classList.toggle("hidden", !ta.value.trim());
  }

  function deriveSubject(body) {
    const firstLine = (body || "").trim().split(/\r?\n/)[0].trim();
    if (!firstLine) return "";
    return firstLine.length > 90 ? `${firstLine.slice(0, 87).trim()}…` : firstLine;
  }

  function setMode(mode) {
    state.mode = mode;
    $("mode-chip-label").textContent = mode === "replay" ? "Instant replay" : "Live AI";
    $("modal-mode-live").classList.toggle("active", mode === "live");
    $("modal-mode-replay").classList.toggle("active", mode === "replay");
  }

  function updateQuotaDisplay(quota) {
    const el = $("quota-summary");
    if (!quota) {
      el.textContent = "";
      return;
    }
    if (!quota.enabled) {
      el.textContent = `${quota.used} live today`;
    } else {
      el.textContent = `${quota.remaining}/${quota.limit} live left today`;
    }
  }

  function updateRuntime(runtime) {
    state.runtime = runtime;
    $("status-label").textContent = runtime.live_configured ? "Online" : "Replay ready";
    updateQuotaDisplay(runtime.daily_quota);
    $("batch-cap-hint").textContent = `Max ${runtime.max_batch_size} tickets`;
    if (!runtime.live_configured && !state.byokKey) {
      setMode("replay");
    }
  }

  function updateByokUI() {
    $("byok-active-pill").classList.toggle("hidden", !state.byokKey);
  }

  function setContextOpen(open) {
    $("context-bar").classList.toggle("hidden", !open);
    $("toggle-context-btn").setAttribute("aria-expanded", String(open));
    $("toggle-context-btn").textContent = open ? "Hide order / email" : "+ Order / Email";
  }

  function setSettingsOpen(open) {
    const backdrop = $("settings-backdrop");
    if (open) {
      state.lastFocusedEl = document.activeElement;
      backdrop.classList.remove("hidden");
      document.body.classList.add("modal-open");
      $("settings-close-btn").focus();
    } else {
      backdrop.classList.add("hidden");
      document.body.classList.remove("modal-open");
      if (state.lastFocusedEl && typeof state.lastFocusedEl.focus === "function") {
        state.lastFocusedEl.focus();
      }
    }
  }

  function toggleDrawer(which) {
    const map = {
      sources: ["drawer-sources", "btn-sources"],
      trace: ["drawer-trace", "btn-trace"],
      raw: ["drawer-raw", "btn-raw"],
    };
    const [drawerId, btnId] = map[which];
    const isCurrentlyOpen = !$(drawerId).classList.contains("hidden");
    Object.values(map).forEach(([dId, bId]) => {
      $(dId).classList.add("hidden");
      $(bId).setAttribute("aria-expanded", "false");
    });
    if (!isCurrentlyOpen) {
      $(drawerId).classList.remove("hidden");
      $(btnId).setAttribute("aria-expanded", "true");
    }
  }

  function openSourcesDrawer() {
    ["drawer-trace", "drawer-raw"].forEach((id) => $(id).classList.add("hidden"));
    ["btn-trace", "btn-raw"].forEach((id) => $(id).setAttribute("aria-expanded", "false"));
    $("drawer-sources").classList.remove("hidden");
    $("btn-sources").setAttribute("aria-expanded", "true");
  }

  function renderSuggestions() {
    const row = $("presets-row");
    row.innerHTML = "";
    for (const preset of state.presets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "suggestion-pill";
      btn.dataset.presetId = preset.preset_id;
      btn.textContent = SHORT_LABELS[preset.preset_id] || preset.title;
      btn.addEventListener("click", () => selectPreset(preset.preset_id));
      row.appendChild(btn);
    }
  }

  function selectPreset(presetId) {
    const preset = state.presets.find((p) => p.preset_id === presetId);
    if (!preset) return;
    state.selectedPresetId = presetId;
    document.querySelectorAll(".suggestion-pill").forEach((el) => {
      el.classList.toggle("active", el.dataset.presetId === presetId);
    });
    const p = preset.payload;
    $("ticket-id").value = p.ticket_id || "";
    $("order-id").value = p.order_id || "";
    $("customer-email").value = p.customer_email || "";
    $("subject").value = p.subject || "";
    $("body").value = p.body || "";

    setContextOpen(Boolean(p.order_id || p.customer_email));
    autoResizeTextarea();
    $("body").focus();
  }

  function clearComposer() {
    state.selectedPresetId = null;
    document.querySelectorAll(".suggestion-pill").forEach((el) => el.classList.remove("active"));
    ["ticket-id", "order-id", "customer-email", "subject", "body"].forEach((id) => {
      $(id).value = "";
    });
    setContextOpen(false);
    autoResizeTextarea();
    $("body").focus();
  }

  function startLoading(message) {
    document.body.classList.add("has-response");
    $("error-card").classList.add("hidden");
    $("result-card").classList.add("hidden");
    $("batch-result-card").classList.add("hidden");
    $("loading-text").textContent = message;
    $("elapsed-timer").textContent = "0.0s";
    $("loading-card").classList.remove("hidden");

    if (window.innerWidth <= 680) {
      $("loading-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    const started = performance.now();
    clearInterval(state.timerHandle);
    state.timerHandle = setInterval(() => {
      $("elapsed-timer").textContent = `${((performance.now() - started) / 1000).toFixed(1)}s`;
    }, 100);
  }

  function stopLoading() {
    clearInterval(state.timerHandle);
    state.timerHandle = null;
    $("loading-card").classList.add("hidden");
  }

  function buildCurl(endpoint, payload, usingByok) {
    const origin = window.location.origin;
    const headers = [`-H "Content-Type: application/json"`];
    if (usingByok) {
      headers.push(`-H "X-LLM-API-Key: $GEMINI_API_KEY"`);
    }
    const body = JSON.stringify(payload, null, 2).replace(/'/g, "'\\''");
    return `curl -s -X POST "${origin}${endpoint}" \\\n  ${headers.join(" \\\n  ")} \\\n  -d '${body}'`;
  }

  function populateRawInspector(endpoint, reqPayload, status, resPayload, usingByok) {
    $("inspector-endpoint").textContent = `POST ${endpoint} · HTTP ${status}`;
    $("inspector-req").textContent = JSON.stringify(reqPayload, null, 2);
    $("inspector-res").textContent = JSON.stringify(resPayload, null, 2);
    state.lastCurl = buildCurl(endpoint, reqPayload, usingByok);
  }

  function renderError(status, data, canReplayFallback) {
    document.body.classList.add("has-response");
    $("error-card").classList.remove("hidden");
    $("error-status").textContent = status ? `HTTP ${status}` : "Network error";

    if (status === 422) {
      $("error-title").textContent = "Please enter a message before sending";
    } else if (data.error === "daily_quota_exceeded" || status === 429) {
      $("error-title").textContent = "Live demo limit reached";
    } else {
      $("error-title").textContent = "We couldn’t complete your request";
    }

    if (Array.isArray(data.detail)) {
      $("error-detail").textContent = data.detail.map((d) => `${(d.loc || []).join(".")}: ${d.msg}`).join(" · ");
    } else {
      $("error-detail").textContent = data.detail || "Please try again in a moment.";
    }

    const isReplayMiss = status === 404 && data.error === "replay_not_available";
    const canSwitchLive = isReplayMiss && Boolean((state.runtime && state.runtime.live_configured) || state.byokKey);
    const showRecovery = status === 429 || status === 503 || status === 504 || isReplayMiss;
    $("error-recovery").classList.toggle("hidden", !showRecovery);
    $("fallback-live-btn").classList.toggle("hidden", !canSwitchLive);
    $("fallback-replay-btn").classList.toggle("hidden", !canReplayFallback || isReplayMiss);
  }

  /**
   * XSS-safe lightweight markdown + inline citation formatter for customer replies.
   * Escapes all raw HTML first, then formats headings, bold, inline code, bullet lists,
   * Policy Sources footer, and interactive `[doc.txt#chunk-N]` citation chips.
   */
  function formatInline(escapedLine) {
    let out = escapedLine;
    // Inline code
    out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
    // Bold
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    // Interactive policy citation chips (handles single `[doc#chunk-1]` and grouped `[a#chunk-1, b#chunk-2]`)
    out = out.replace(/\[([^\]]+\.txt#chunk-\d+[^\]]*)\]/g, (_, inner) =>
      inner.replace(
        /([A-Za-z0-9_.-]+\.txt#chunk-\d+)/g,
        (chunkId) =>
          `<button type="button" class="cite-chip" data-chunk-id="${chunkId}" title="View policy source">${chunkId}</button>`
      )
    );
    return out;
  }

  function renderReplyHtml(rawText) {
    const lines = escapeHtml(rawText || "").split(/\r?\n/);
    const html = [];
    let inList = false;
    let paraLines = [];

    const flushPara = () => {
      if (paraLines.length) {
        html.push(`<p>${paraLines.map(formatInline).join("<br>")}</p>`);
        paraLines = [];
      }
    };

    const closeList = () => {
      if (inList) {
        html.push("</ul>");
        inList = false;
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        flushPara();
        closeList();
        continue;
      }
      if (/^#{1,4}\s+/.test(line)) {
        flushPara();
        closeList();
        html.push(`<h4>${formatInline(line.replace(/^#{1,4}\s+/, ""))}</h4>`);
        continue;
      }
      if (/^Policy Sources:/i.test(line)) {
        flushPara();
        closeList();
        const linkedFooter = line.replace(
          /\[?([A-Za-z0-9_.-]+\.txt#chunk-\d+)\]?/g,
          (_, chunkId) =>
            `<button type="button" class="cite-chip" data-chunk-id="${chunkId}" title="View policy source">${chunkId}</button>`
        );
        html.push(`<div class="policy-sources-footer">${linkedFooter}</div>`);
        continue;
      }
      if (/^[-*]\s+/.test(line)) {
        flushPara();
        if (!inList) {
          html.push("<ul>");
          inList = true;
        }
        html.push(`<li>${formatInline(line.replace(/^[-*]\s+/, ""))}</li>`);
        continue;
      }
      closeList();
      paraLines.push(line);
    }

    flushPara();
    closeList();
    return html.join("");
  }

  function renderSingleResult(data) {
    document.body.classList.add("has-response");
    state.lastReplyText = data.draft_reply || "";

    $("result-card").classList.remove("hidden");
    ["drawer-sources", "drawer-trace", "drawer-raw"].forEach((id) => $(id).classList.add("hidden"));
    ["btn-sources", "btn-trace", "btn-raw"].forEach((id) => $(id).setAttribute("aria-expanded", "false"));

    $("res-category").textContent = data.category;
    $("res-latency").textContent = `${(data.latency_ms / 1000).toFixed(2)}s`;

    const modeTag = $("res-mode-tag");
    if (data.demo_replay || data.auth_mode === "replay") {
      modeTag.textContent = "Demo replay";
      modeTag.classList.remove("hidden");
    } else if (data.auth_mode === "byok") {
      modeTag.textContent = "Your Gemini key";
      modeTag.classList.remove("hidden");
    } else {
      modeTag.classList.add("hidden");
    }

    // Formatted editorial reply
    const replyEl = $("draft-reply");
    replyEl.innerHTML = renderReplyHtml(data.draft_reply);

    // Calm specialist handoff notice
    const handoff = $("handoff-box");
    if (data.escalated) {
      handoff.classList.remove("hidden");
      $("handoff-team").textContent = `Routed to ${data.escalation_team || "Human Support"}`;
      $("handoff-guardrail-tag").classList.toggle("hidden", !data.guardrail_triggered);
      $("handoff-reason").textContent =
        data.escalation_reason || "A specialist will review your inquiry and follow up directly.";
    } else {
      handoff.classList.add("hidden");
    }

    // Sources drawer
    const chunks = data.policy_chunks_retrieved || [];
    const citedSet = new Set(data.cited_chunks || []);
    const btnSources = $("btn-sources");
    const chunksList = $("chunks-list");
    chunksList.innerHTML = "";

    if (chunks.length > 0) {
      btnSources.classList.remove("hidden");
      $("btn-sources-label").textContent = `Policy sources (${chunks.length})`;
      for (const chunk of chunks) {
        const isCited = citedSet.has(chunk.chunk_id);
        const card = document.createElement("div");
        card.className = `chunk-card ${isCited ? "cited" : ""}`;
        card.dataset.chunkId = chunk.chunk_id;
        const score = typeof chunk.score === "number" ? chunk.score.toFixed(3) : "—";
        card.innerHTML = `
          <div class="chunk-head">
            <div>
              <strong class="mono">${escapeHtml(chunk.chunk_id)}</strong>
              <span class="muted"> · ${escapeHtml(chunk.section || "")}</span>
            </div>
            <div>
              ${isCited ? '<span class="meta-tag meta-tag-warm">Cited</span>' : ""}
              <span class="mono muted">match ${score}</span>
            </div>
          </div>
          <div class="chunk-text">${escapeHtml(chunk.text || "")}</div>
        `;
        chunksList.appendChild(card);
      }
    } else {
      btnSources.classList.add("hidden");
    }

    // Citation chip clicks -> open Sources drawer & highlight chunk
    replyEl.querySelectorAll(".cite-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        openSourcesDrawer();
        const target = chunksList.querySelector(`[data-chunk-id="${CSS.escape(chip.dataset.chunkId)}"]`);
        if (!target) return;
        target.scrollIntoView({ behavior: "smooth", block: "nearest" });
        target.classList.add("flash");
        setTimeout(() => target.classList.remove("flash"), 1200);
      });
    });

    // Agent trace drawer
    const tools = data.tools_called || [];
    $("btn-trace-label").textContent = `How this was answered (${tools.length} tool${tools.length === 1 ? "" : "s"})`;
    $("trace-category").textContent = data.category;
    $("trace-confidence").textContent = `${data.category_confidence} confidence`;
    $("trace-steps").textContent = String(data.steps);

    const grLine = $("trace-guardrail-line");
    if (data.guardrail_triggered) {
      grLine.classList.remove("hidden");
      $("trace-guardrail-reasons").textContent = (data.guardrail_reasons || []).join(", ");
    } else {
      grLine.classList.add("hidden");
    }

    const chain = $("tools-chain");
    chain.innerHTML = "";
    if (tools.length === 0) {
      chain.innerHTML = `<span class="muted">No tools invoked</span>`;
    } else {
      tools.forEach((name, idx) => {
        if (idx > 0) {
          const arrow = document.createElement("span");
          arrow.className = "tool-arrow";
          arrow.textContent = "→";
          chain.appendChild(arrow);
        }
        const step = document.createElement("span");
        step.className = "tool-step";
        step.textContent = name;
        chain.appendChild(step);
      });
    }
  }

  function renderBatchResult(data) {
    document.body.classList.add("has-response");
    $("batch-result-card").classList.remove("hidden");
    $("batch-summary-tag").textContent = `${data.succeeded} / ${data.total_tickets} succeeded`;
    $("batch-total-ms").textContent = `${(data.total_latency_ms / 1000).toFixed(2)}s total`;

    const list = $("batch-items");
    list.innerHTML = "";
    for (const item of data.results || []) {
      const card = document.createElement("div");
      card.className = "batch-card";
      if (item.ok && item.result) {
        const r = item.result;
        card.innerHTML = `
          <div class="batch-head">
            <div>
              <strong class="mono">${escapeHtml(item.ticket_id)}</strong>
              <span class="meta-tag">${escapeHtml(r.category)}</span>
              ${r.escalated ? `<span class="meta-tag meta-tag-warm">Routed to ${escapeHtml(r.escalation_team || "")}</span>` : ""}
            </div>
            <span class="mono muted">${(item.latency_ms / 1000).toFixed(2)}s</span>
          </div>
          <div class="batch-reply reply-prose">${renderReplyHtml(r.draft_reply)}</div>
        `;
      } else {
        card.innerHTML = `
          <div class="batch-head">
            <strong class="mono">${escapeHtml(item.ticket_id)}</strong>
            <span class="meta-tag">Failed</span>
          </div>
          <div class="muted">${escapeHtml(item.error ? `${item.error.error}: ${item.error.detail}` : "Error")}</div>
        `;
      }
      list.appendChild(card);
    }
  }

  async function refreshQuota() {
    try {
      const resp = await fetch("/health");
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.daily_quota) updateQuotaDisplay(data.daily_quota);
    } catch {
      // Ignore background refresh errors
    }
  }

  function currentPayload() {
    const body = $("body").value;
    const explicitSubject = $("subject").value.trim();
    return {
      ticket_id: $("ticket-id").value.trim() || null,
      order_id: $("order-id").value.trim() || null,
      customer_email: $("customer-email").value.trim() || null,
      subject: explicitSubject || deriveSubject(body),
      body,
    };
  }

  async function submitSingle(overridePayload, overrideMode) {
    const mode = overrideMode || state.mode;
    const payload = overridePayload || currentPayload();
    const endpoint = mode === "replay" ? "/triage?mode=replay" : "/triage";
    const headers = { "Content-Type": "application/json" };
    const usingByok = mode === "live" && Boolean(state.byokKey);
    if (usingByok) {
      headers["X-LLM-API-Key"] = state.byokKey;
    }

    $("submit-btn").disabled = true;
    startLoading(
      mode === "replay"
        ? "Loading instant demo reply…"
        : "Checking your order records and policy documentation…"
    );

    try {
      const resp = await fetch(endpoint, {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({ error: "invalid_json", detail: "Unexpected server response." }));
      stopLoading();
      populateRawInspector(endpoint, payload, resp.status, data, usingByok);

      if (!resp.ok) {
        if (data.daily_quota) updateQuotaDisplay(data.daily_quota);
        const matchesPreset = state.presets.some((p) => p.payload.ticket_id === payload.ticket_id);
        renderError(resp.status, data, matchesPreset);
        return;
      }

      renderSingleResult(data);
      if (mode === "live") refreshQuota();
    } catch (err) {
      stopLoading();
      renderError(0, { error: "network_error", detail: String(err) }, false);
    } finally {
      $("submit-btn").disabled = false;
    }
  }

  async function submitSampleBatch() {
    setSettingsOpen(false);
    const payload = { tickets: state.batchPreset };
    const headers = { "Content-Type": "application/json" };
    const usingByok = Boolean(state.byokKey);
    if (usingByok) {
      headers["X-LLM-API-Key"] = state.byokKey;
    }

    startLoading(`Triaging ${state.batchPreset.length} sample tickets via /triage/batch…`);
    try {
      const resp = await fetch("/triage/batch", {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({ error: "invalid_json", detail: "Unexpected server response." }));
      stopLoading();
      if (!resp.ok) {
        renderError(resp.status, data, false);
        return;
      }
      renderBatchResult(data);
      refreshQuota();
    } catch (err) {
      stopLoading();
      renderError(0, { error: "network_error", detail: String(err) }, false);
    }
  }

  function wireEvents() {
    $("toggle-context-btn").addEventListener("click", () => {
      const open = $("context-bar").classList.contains("hidden");
      setContextOpen(open);
    });

    $("clear-btn").addEventListener("click", clearComposer);

    $("mode-chip").addEventListener("click", () => {
      setMode(state.mode === "live" ? "replay" : "live");
    });

    $("settings-open-btn").addEventListener("click", () => setSettingsOpen(true));
    $("settings-close-btn").addEventListener("click", () => setSettingsOpen(false));
    $("settings-backdrop").addEventListener("click", (e) => {
      if (e.target === $("settings-backdrop")) setSettingsOpen(false);
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !$("settings-backdrop").classList.contains("hidden")) {
        setSettingsOpen(false);
      }
    });

    $("modal-mode-live").addEventListener("click", () => setMode("live"));
    $("modal-mode-replay").addEventListener("click", () => setMode("replay"));

    $("byok-key-input").addEventListener("input", (e) => {
      state.byokKey = e.target.value.trim();
      updateByokUI();
    });
    $("byok-show-btn").addEventListener("click", () => {
      const inp = $("byok-key-input");
      const hidden = inp.type === "password";
      inp.type = hidden ? "text" : "password";
      $("byok-show-btn").textContent = hidden ? "Hide" : "Show";
    });
    $("byok-clear-btn").addEventListener("click", () => {
      state.byokKey = "";
      $("byok-key-input").value = "";
      updateByokUI();
    });

    const detachPresetIfEdited = () => {
      if (!state.selectedPresetId) return;
      const preset = state.presets.find((p) => p.preset_id === state.selectedPresetId);
      if (!preset) return;
      const p = preset.payload;
      const changed =
        $("body").value !== (p.body || "") ||
        $("subject").value !== (p.subject || "") ||
        $("order-id").value !== (p.order_id || "") ||
        $("customer-email").value !== (p.customer_email || "");
      if (changed) {
        state.selectedPresetId = null;
        $("ticket-id").value = "";
        document.querySelectorAll(".suggestion-pill").forEach((el) => el.classList.remove("active"));
      }
    };

    $("body").addEventListener("input", () => {
      autoResizeTextarea();
      detachPresetIfEdited();
    });
    ["order-id", "customer-email", "subject"].forEach((id) => {
      $(id).addEventListener("input", detachPresetIfEdited);
    });

    $("body").addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        submitSingle();
      }
    });

    $("triage-form").addEventListener("submit", (e) => {
      e.preventDefault();
      submitSingle();
    });

    $("btn-sources").addEventListener("click", () => toggleDrawer("sources"));
    $("btn-trace").addEventListener("click", () => toggleDrawer("trace"));
    $("btn-raw").addEventListener("click", () => toggleDrawer("raw"));

    $("copy-reply-btn").addEventListener("click", async () => {
      if (!state.lastReplyText) return;
      try {
        await navigator.clipboard.writeText(state.lastReplyText);
        $("copy-reply-btn").textContent = "Copied";
        setTimeout(() => {
          $("copy-reply-btn").textContent = "Copy";
        }, 1400);
      } catch {
        $("copy-reply-btn").textContent = "Failed";
      }
    });

    $("copy-curl-btn").addEventListener("click", async () => {
      if (!state.lastCurl) return;
      try {
        await navigator.clipboard.writeText(state.lastCurl);
        $("copy-curl-btn").textContent = "Copied";
        setTimeout(() => {
          $("copy-curl-btn").textContent = "Copy curl";
        }, 1400);
      } catch {
        $("copy-curl-btn").textContent = "Copy failed";
      }
    });

    $("fallback-live-btn").addEventListener("click", () => {
      setMode("live");
      submitSingle(null, "live");
    });
    $("fallback-replay-btn").addEventListener("click", () => {
      setMode("replay");
      submitSingle(null, "replay");
    });
    $("fallback-byok-btn").addEventListener("click", () => {
      setSettingsOpen(true);
      $("byok-key-input").focus();
    });

    $("run-batch-btn").addEventListener("click", submitSampleBatch);
    $("test-422-btn").addEventListener("click", () => {
      setSettingsOpen(false);
      submitSingle({ subject: "   ", body: "" }, "live");
    });
  }

  async function init() {
    wireEvents();
    autoResizeTextarea();
    try {
      const resp = await fetch("/api/presets");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.presets = data.presets || [];
      state.batchPreset = data.batch_preset || [];
      renderSuggestions();
      if (data.runtime) updateRuntime(data.runtime);
    } catch (err) {
      $("status-label").textContent = "Offline";
      renderError(0, { error: "init_failed", detail: `Could not reach TicketPilot API: ${err.message}` }, false);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
