/* VeriCheck — Frontend controller (JWT Auth, News Verification, Evaluation Dashboard) */
(() => {
  "use strict";

  const state = {
    token: null,
    user: null,
    expiresAt: null,
    metrics: null,
    models: [],
    samples: [],
    history: [], // Kept strictly in memory for privacy
    deferredInstallPrompt: null,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showBanner(msg, type = "error") {
    const el = $("globalBanner");
    el.textContent = msg;
    el.className = `banner ${type === "info" ? "info" : ""}`;
    el.classList.remove("hidden");
  }

  function hideBanner() {
    $("globalBanner").classList.add("hidden");
  }

  // ------------------------------------------------------------------
  // JWT Authentication Helpers
  // ------------------------------------------------------------------
  function setSession(payload) {
    state.token = payload.access_token;
    state.user = payload.user;
    state.expiresAt = payload.expires_at;
    try {
      sessionStorage.setItem("vericheck_jwt", JSON.stringify(payload));
    } catch (_) {
      /* ignore storage restrictions */
    }
    updateAuthUI();
  }

  function loadStoredSession() {
    try {
      const raw = sessionStorage.getItem("vericheck_jwt");
      if (!raw) return false;
      const parsed = JSON.parse(raw);
      if (!parsed.access_token || !parsed.expires_at) return false;
      if (new Date(parsed.expires_at).getTime() <= Date.now() + 30_000) return false;
      state.token = parsed.access_token;
      state.user = parsed.user;
      state.expiresAt = parsed.expires_at;
      return true;
    } catch (_) {
      return false;
    }
  }

  function updateAuthUI() {
    const dot = $("authDot");
    const label = $("authLabel");
    if (state.token && state.user) {
      dot.className = "status-dot connected";
      label.textContent = `${state.user.display_name || state.user.username} · JWT`;
      $("authSessionInfo").classList.remove("hidden");
      $("sessionUserDisplay").textContent = state.user.display_name || state.user.username;
      $("sessionRole").textContent = state.user.role || "user";
      const expDate = new Date(state.expiresAt);
      $("sessionExpiry").textContent = Number.isNaN(expDate.getTime())
        ? state.expiresAt
        : expDate.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    } else {
      dot.className = "status-dot error";
      label.textContent = "Sign In (JWT)";
      $("authSessionInfo").classList.add("hidden");
    }
  }

  async function requestGuestToken() {
    const res = await fetch("/api/auth/token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "guest" }),
    });
    if (!res.ok) throw new Error("Unable to initialize guest JWT session.");
    const data = await res.json();
    setSession(data);
    return data;
  }

  async function apiFetch(url, options = {}, retryOn401 = true) {
    if (!state.token) {
      await requestGuestToken();
    }
    const headers = Object.assign(
      { "Content-Type": "application/json" },
      options.headers || {},
      { Authorization: `Bearer ${state.token}` }
    );
    const res = await fetch(url, Object.assign({}, options, { headers }));
    if (res.status === 401 && retryOn401) {
      await requestGuestToken();
      return apiFetch(url, options, false);
    }
    return res;
  }

  // ------------------------------------------------------------------
  // Initial Data Loading
  // ------------------------------------------------------------------
  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      if (!res.ok) return;
      const data = await res.json();
      state.samples = data.samples || [];
      const container = $("samplesContainer");
      if (!state.samples.length) {
        container.innerHTML = `<span class="muted-text small">No sample items available.</span>`;
        return;
      }
      container.innerHTML = state.samples
        .map((sample, idx) => {
          const isFake = sample.true_label === "Fake";
          return `
            <button type="button" class="sample-chip" data-sample-idx="${idx}" title="Source: ${escapeHtml(sample.source)} (Actual: ${escapeHtml(sample.true_label)})">
              <span class="chip-dot ${isFake ? "fake" : "genuine"}"></span>
              <span>${escapeHtml(sample.source.replace(" (CONSTRAINT 2021)", ""))} · ${escapeHtml(sample.true_label)}</span>
            </button>
          `;
        })
        .join("");

      container.querySelectorAll(".sample-chip").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.getAttribute("data-sample-idx"));
          const sample = state.samples[idx];
          if (!sample) return;
          $("newsInput").value = sample.text;
          updateCounters();
          hideBanner();
          $("newsInput").focus();
        });
      });
    } catch (_) {
      $("samplesContainer").innerHTML = `<span class="muted-text small">Could not load samples.</span>`;
    }
  }

  async function loadModelsAndMetrics() {
    try {
      const [modelsRes, metricsRes] = await Promise.all([
        apiFetch("/api/models"),
        apiFetch("/api/metrics"),
      ]);

      if (modelsRes.ok) {
        const mData = await modelsRes.json();
        state.models = mData.models || [];
        const select = $("modelSelect");
        select.innerHTML = `<option value="">Best Model (Auto)</option>`;
        state.models.forEach((m) => {
          const suffix = m.is_best ? " ★ Best" : "";
          const f1 = m.f1_score != null ? ` (F1 ${(m.f1_score * 100).toFixed(1)}%)` : "";
          select.innerHTML += `<option value="${escapeHtml(m.key)}">${escapeHtml(m.name)}${f1}${suffix}</option>`;
        });
      }

      if (metricsRes.ok) {
        state.metrics = await metricsRes.json();
        renderEvaluationDashboard(state.metrics);
      } else {
        const err = await metricsRes.json().catch(() => ({}));
        if (metricsRes.status === 503) {
          showBanner(err.error || "Trained model artifacts are not available yet. Run training first.");
        }
      }
    } catch (err) {
      showBanner(err.message || "Failed to connect to the verification API.");
    }
  }

  // ------------------------------------------------------------------
  // Verify News Flow
  // ------------------------------------------------------------------
  function updateCounters() {
    const val = $("newsInput").value;
    const trimmed = val.trim();
    const words = trimmed ? trimmed.split(/\s+/).length : 0;
    $("charCounter").textContent = `${val.length.toLocaleString()} characters · ${words.toLocaleString()} words`;
  }

  function setBusy(busy, label = "Verify News") {
    $("verifyBtn").disabled = busy;
    $("compareAllBtn").disabled = busy;
    $("verifySpinner").classList.toggle("hidden", !busy);
    $("verifyBtnText").textContent = label;
  }

  async function handleVerify(e) {
    if (e) e.preventDefault();
    hideBanner();
    const text = $("newsInput").value.trim();
    if (text.length < 10) {
      showBanner("Please enter at least 10 characters (a full news headline, social media post, or article excerpt).");
      return;
    }

    const selectedModel = $("modelSelect").value || undefined;
    setBusy(true, "Analyzing…");
    $("compareSection").classList.add("hidden");

    try {
      const res = await apiFetch("/api/verify", {
        method: "POST",
        body: JSON.stringify({ text, model: selectedModel }),
      });
      const data = await res.json();
      if (!res.ok) {
        showBanner(data.error || "Verification failed.");
        return;
      }
      renderVerificationResult(data);
      recordHistory(text, data);
    } catch (err) {
      showBanner(err.message || "Network error while verifying text.");
    } finally {
      setBusy(false, "Verify News");
    }
  }

  async function handleCompareAll() {
    hideBanner();
    const text = $("newsInput").value.trim();
    if (text.length < 10) {
      showBanner("Please enter at least 10 characters before comparing models.");
      return;
    }

    setBusy(true, "Comparing…");
    try {
      const [verifyRes, compareRes] = await Promise.all([
        apiFetch("/api/verify", {
          method: "POST",
          body: JSON.stringify({ text, model: $("modelSelect").value || undefined }),
        }),
        apiFetch("/api/verify/compare", {
          method: "POST",
          body: JSON.stringify({ text }),
        }),
      ]);

      const verifyData = await verifyRes.json();
      const compareData = await compareRes.json();
      if (!verifyRes.ok) {
        showBanner(verifyData.error || "Verification failed.");
        return;
      }
      renderVerificationResult(verifyData);
      if (compareRes.ok) {
        renderComparePanel(compareData);
      }
      recordHistory(text, verifyData);
    } catch (err) {
      showBanner(err.message || "Failed to compare classifiers.");
    } finally {
      setBusy(false, "Verify News");
    }
  }

  function renderVerificationResult(res) {
    $("resultEmpty").classList.add("hidden");
    $("resultContent").classList.remove("hidden");

    const banner = $("verdictBanner");
    const isFake = res.label === "Fake";
    const isUncertain = Boolean(res.low_confidence);

    banner.className = "verdict-banner " + (isUncertain ? "uncertain" : isFake ? "fake" : "genuine");
    $("verdictModelLabel").textContent = `${res.model_used.name}${res.model_used.is_best ? " (Best Model)" : ""}`;
    $("verdictBadge").textContent = res.label.toUpperCase();
    $("lowConfPill").classList.toggle("hidden", !isUncertain);
    $("riskLevelText").textContent = res.risk_level;
    $("confidenceValue").textContent = `${res.confidence.toFixed(1)}%`;

    $("probGenuine").textContent = `${res.probabilities.genuine.toFixed(1)}%`;
    $("probFake").textContent = `${res.probabilities.fake.toFixed(1)}%`;
    $("thresholdHint").textContent = `Reliability threshold: ${res.confidence_threshold}%`;
    $("probFillGenuine").style.width = `${res.probabilities.genuine}%`;
    $("probFillFake").style.width = `${res.probabilities.fake}%`;

    const advisoryBox = $("advisoryBox");
    advisoryBox.className = "advisory-box " + (isUncertain ? "warn" : isFake ? "fake" : "genuine");
    $("advisoryTitle").textContent = isUncertain ? "Action Recommended: " : "Assessment Note: ";
    $("advisoryText").textContent = res.advisory;

    // Top contributing terms
    const signalsContainer = $("signalsContainer");
    const signals = res.top_signals || [];
    if (!signals.length) {
      signalsContainer.innerHTML = `<span class="muted-text small">No strongly weighted vocabulary terms matched this input.</span>`;
    } else {
      const maxImpact = Math.max(...signals.map((s) => s.impact), 0.001);
      signalsContainer.innerHTML = signals
        .map((sig) => {
          const pct = Math.max(8, Math.round((sig.impact / maxImpact) * 100));
          const dirClass = sig.direction === "Fake" ? "fake" : "genuine";
          return `
            <div class="signal-row">
              <span class="signal-term" title="${escapeHtml(sig.term)}">${escapeHtml(sig.term)}</span>
              <div class="signal-track"><div class="signal-fill ${dirClass}" style="width:${pct}%"></div></div>
              <span class="signal-dir ${dirClass}">→ ${escapeHtml(sig.direction)}</span>
            </div>
          `;
        })
        .join("");
    }

    // Style & social media cues
    const cues = res.text_signals || {};
    $("latencyLabel").textContent = `Analyzed in ${res.processing_time_ms} ms · ${res.matched_vocabulary_terms} vocab terms matched`;
    $("styleCuesGrid").innerHTML = `
      <div class="cue-box"><div class="cue-label">ALL-CAPS Ratio</div><div class="cue-val">${((cues.caps_ratio || 0) * 100).toFixed(1)}%</div></div>
      <div class="cue-box"><div class="cue-label">Exclamations</div><div class="cue-val">${cues.exclamation_count ?? 0}</div></div>
      <div class="cue-box"><div class="cue-label">URLs / @ / #</div><div class="cue-val">${cues.url_count ?? 0} / ${cues.mention_count ?? 0} / ${cues.hashtag_count ?? 0}</div></div>
    `;

    const sensational = cues.sensational_phrases || [];
    const sensRow = $("sensationalRow");
    if (sensational.length) {
      sensRow.classList.remove("hidden");
      sensRow.innerHTML = `<strong>Sensationalist cues detected:</strong> ${sensational.map((p) => `<code>${escapeHtml(p)}</code>`).join(", ")}`;
    } else {
      sensRow.classList.add("hidden");
    }

    // Preprocessing details
    const prep = res.preprocessing || {};
    $("prepStats").innerHTML = `
      <span class="stat-pill">Original: ${prep.original_word_count ?? 0} words</span>
      <span class="stat-pill">Retained tokens: ${prep.token_count ?? 0}</span>
      <span class="stat-pill">URLs stripped: ${prep.urls_removed ?? 0}</span>
      <span class="stat-pill">Mentions stripped: ${prep.mentions_removed ?? 0}</span>
      <span class="stat-pill">Hashtags cleaned: ${prep.hashtags_normalized ?? 0}</span>
      <span class="stat-pill">Stop words removed: ${prep.stop_words_removed ?? 0}</span>
    `;
    $("prepCleanedText").textContent = prep.cleaned_text || "(empty)";
    $("disclaimerBox").textContent = res.disclaimer || "";
  }

  function renderComparePanel(data) {
    const section = $("compareSection");
    section.classList.remove("hidden");
    const summary = data.summary || {};
    $("consensusBadge").textContent = `${summary.consensus}: ${summary.genuine_votes} Genuine / ${summary.fake_votes} Fake`;

    $("compareGrid").innerHTML = (data.comparisons || [])
      .map((item) => {
        const cls = item.label === "Fake" ? "fake" : "genuine";
        return `
          <div class="compare-item">
            <div class="compare-item-top">
              <span>${escapeHtml(item.name)}${item.is_best ? ` <span class="mini-badge best">Best</span>` : ""}</span>
              <span class="mini-badge ${cls}">${escapeHtml(item.label)}</span>
            </div>
            <div class="muted-text small">
              Confidence: <strong>${item.confidence.toFixed(1)}%</strong>${item.low_confidence ? " · Low conf." : ""}
              · ${item.processing_time_ms} ms
            </div>
          </div>
        `;
      })
      .join("");
  }

  function recordHistory(text, res) {
    state.history.unshift({
      text,
      snippet: text.length > 110 ? text.slice(0, 110) + "…" : text,
      label: res.label,
      confidence: res.confidence,
      low_confidence: res.low_confidence,
      model: res.model_used.name,
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    });
    if (state.history.length > 8) state.history.pop();
    renderHistory();
  }

  function renderHistory() {
    const card = $("historyCard");
    if (!state.history.length) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");
    const list = $("historyList");
    list.innerHTML = state.history
      .map((item, idx) => {
        const cls = item.label === "Fake" ? "fake" : "genuine";
        return `
          <div class="history-item" data-history-idx="${idx}" title="Click to reload this text">
            <span class="history-text">${escapeHtml(item.snippet)}</span>
            <span class="history-meta">
              <span class="mini-badge ${cls}">${escapeHtml(item.label)} ${item.confidence.toFixed(0)}%</span>
              <span class="muted-text">${escapeHtml(item.time)}</span>
            </span>
          </div>
        `;
      })
      .join("");

    list.querySelectorAll(".history-item").forEach((el) => {
      el.addEventListener("click", () => {
        const idx = Number(el.getAttribute("data-history-idx"));
        const entry = state.history[idx];
        if (!entry) return;
        $("newsInput").value = entry.text;
        updateCounters();
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
  }

  // ------------------------------------------------------------------
  // Evaluation Dashboard Rendering
  // ------------------------------------------------------------------
  function pct(val) {
    return `${(val * 100).toFixed(2)}%`;
  }

  function renderEvaluationDashboard(m) {
    const best = m.models[m.best_model_key];
    $("kpiBestModel").textContent = best ? best.name.replace(" (LinearSVC)", "").replace(" (MultinomialNB)", "") : m.best_model_name;
    $("kpiBestF1").textContent = best ? pct(best.f1_score) : "—";
    $("kpiDatasetSize").textContent = (m.dataset?.total_rows ?? 0).toLocaleString();
    $("kpiVocabSize").textContent = (m.tfidf?.vocabulary_size ?? 0).toLocaleString();

    const trainedDate = m.trained_at ? new Date(m.trained_at) : null;
    $("trainedAtLabel").textContent =
      trainedDate && !Number.isNaN(trainedDate.getTime())
        ? `Trained: ${trainedDate.toLocaleDateString()} ${trainedDate.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`
        : "";

    // Comparison table
    const entries = Object.values(m.models || {}).sort((a, b) => b.f1_score - a.f1_score);
    $("metricsTableBody").innerHTML = entries
      .map((row) => {
        const isBest = row.key === m.best_model_key;
        return `
          <tr class="${isBest ? "best-row" : ""}">
            <td><strong>${escapeHtml(row.name)}</strong>${isBest ? `<span class="best-tag">SELECTED</span>` : ""}</td>
            <td>${pct(row.accuracy)}</td>
            <td>${pct(row.precision)}</td>
            <td>${pct(row.recall)}</td>
            <td><strong>${pct(row.f1_score)}</strong></td>
            <td>${pct(row.roc_auc)}</td>
            <td>${pct(row.cv_f1_mean)} <span class="muted-text">±${(row.cv_f1_std * 100).toFixed(1)}%</span></td>
            <td>${row.train_time_seconds.toFixed(2)}s</td>
          </tr>
        `;
      })
      .join("");

    // Bar chart
    $("metricsChart").innerHTML = entries
      .map((row) => `
        <div class="chart-group">
          <div class="chart-group-title">${escapeHtml(row.name)}</div>
          <div class="chart-bars">
            <div class="cbar-item">
              <div class="cbar-label"><span>Acc</span><span>${(row.accuracy * 100).toFixed(1)}%</span></div>
              <div class="cbar-track"><div class="cbar-fill acc" style="width:${row.accuracy * 100}%"></div></div>
            </div>
            <div class="cbar-item">
              <div class="cbar-label"><span>Prec</span><span>${(row.precision * 100).toFixed(1)}%</span></div>
              <div class="cbar-track"><div class="cbar-fill prec" style="width:${row.precision * 100}%"></div></div>
            </div>
            <div class="cbar-item">
              <div class="cbar-label"><span>Rec</span><span>${(row.recall * 100).toFixed(1)}%</span></div>
              <div class="cbar-track"><div class="cbar-fill rec" style="width:${row.recall * 100}%"></div></div>
            </div>
            <div class="cbar-item">
              <div class="cbar-label"><span>F1</span><span>${(row.f1_score * 100).toFixed(1)}%</span></div>
              <div class="cbar-track"><div class="cbar-fill f1" style="width:${row.f1_score * 100}%"></div></div>
            </div>
          </div>
        </div>
      `)
      .join("");

    // Confusion Matrix dropdown & initial render
    const cmSelect = $("cmModelSelect");
    cmSelect.innerHTML = entries
      .map((row) => `<option value="${escapeHtml(row.key)}" ${row.key === m.best_model_key ? "selected" : ""}>${escapeHtml(row.name)}</option>`)
      .join("");
    cmSelect.onchange = () => renderConfusionMatrix(m.models[cmSelect.value]);
    renderConfusionMatrix(m.models[m.best_model_key]);

    // Dataset composition
    const sources = m.dataset?.sources || [];
    $("datasetBreakdown").innerHTML = sources
      .map((src) => {
        const gPct = (src.genuine / Math.max(src.total, 1)) * 100;
        const fPct = 100 - gPct;
        return `
          <div class="source-item">
            <div class="source-item-top">
              <span>${escapeHtml(src.source)}</span>
              <span>${src.total.toLocaleString()} items</span>
            </div>
            <div class="source-bar">
              <div style="width:${gPct}%; background: var(--genuine);"></div>
              <div style="width:${fPct}%; background: var(--fake);"></div>
            </div>
            <div class="source-meta">Genuine: ${src.genuine.toLocaleString()} · Fake: ${src.fake.toLocaleString()}</div>
          </div>
        `;
      })
      .join("");

    // Per-source generalization (best model)
    const perSource = best?.per_source || {};
    $("perSourceBreakdown").innerHTML = Object.entries(perSource)
      .map(([name, info]) => `
        <div class="source-item">
          <div class="source-item-top">
            <span>${escapeHtml(name)}</span>
            <span>Acc ${(info.accuracy * 100).toFixed(1)}% · F1 ${(info.f1_score * 100).toFixed(1)}%</span>
          </div>
          <div class="cbar-track">
            <div class="cbar-fill acc" style="width:${info.accuracy * 100}%"></div>
          </div>
          <div class="source-meta">Evaluated on ${info.count.toLocaleString()} held-out test items</div>
        </div>
      `)
      .join("");

    // Global terms
    const globalTerms = m.top_global_terms || { fake: [], genuine: [] };
    $("globalFakeTerms").innerHTML = (globalTerms.fake || [])
      .map((t) => `<span class="term-tag fake" title="Weight: +${t.weight}">${escapeHtml(t.term)}</span>`)
      .join("");
    $("globalGenuineTerms").innerHTML = (globalTerms.genuine || [])
      .map((t) => `<span class="term-tag genuine" title="Weight: -${t.weight}">${escapeHtml(t.term)}</span>`)
      .join("");
  }

  function renderConfusionMatrix(modelData) {
    if (!modelData || !modelData.confusion_matrix) return;
    const cm = modelData.confusion_matrix;
    $("confusionMatrixContainer").innerHTML = `
      <div></div>
      <div class="cm-col-head">Predicted Genuine</div>
      <div class="cm-col-head">Predicted Fake</div>

      <div class="cm-row-head">Actual Genuine</div>
      <div class="cm-cell good"><div class="cm-num">${cm.tn.toLocaleString()}</div><div class="cm-sub">True Negative</div></div>
      <div class="cm-cell bad"><div class="cm-num">${cm.fp.toLocaleString()}</div><div class="cm-sub">False Positive</div></div>

      <div class="cm-row-head">Actual Fake</div>
      <div class="cm-cell bad"><div class="cm-num">${cm.fn.toLocaleString()}</div><div class="cm-sub">False Negative</div></div>
      <div class="cm-cell good"><div class="cm-num">${cm.tp.toLocaleString()}</div><div class="cm-sub">True Positive</div></div>
    `;
  }

  // ------------------------------------------------------------------
  // Navigation & Auth Modal Wiring
  // ------------------------------------------------------------------
  function switchTab(target) {
    document.querySelectorAll(".nav-tab, .mob-nav-btn").forEach((b) => {
      const isMatch = b.getAttribute("data-tab") === target;
      b.classList.toggle("active", isMatch);
      if (b.classList.contains("nav-tab")) {
        b.setAttribute("aria-selected", isMatch ? "true" : "false");
      }
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${target}`);
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function bindEvents() {
    // Primary tabs (top bar + mobile bottom bar)
    document.querySelectorAll(".nav-tab, .mob-nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
    });

    // Verify form
    $("verifyForm").addEventListener("submit", handleVerify);
    $("compareAllBtn").addEventListener("click", handleCompareAll);
    $("newsInput").addEventListener("input", updateCounters);
    $("pasteInputBtn").addEventListener("click", async () => {
      try {
        const clip = await navigator.clipboard.readText();
        if (clip) {
          $("newsInput").value = clip;
          updateCounters();
          hideBanner();
        }
      } catch (_) {
        showBanner("Clipboard access was blocked by the browser — please paste with Ctrl+V or long-press.", "info");
      }
    });
    $("clearInputBtn").addEventListener("click", () => {
      $("newsInput").value = "";
      updateCounters();
      hideBanner();
    });

    // Install / PWA App Modal
    $("installAppBtn").addEventListener("click", () => $("installModal").classList.remove("hidden"));
    $("closeInstallModal").addEventListener("click", () => $("installModal").classList.add("hidden"));
    $("installModal").addEventListener("click", (e) => {
      if (e.target === $("installModal")) $("installModal").classList.add("hidden");
    });
    $("triggerPwaInstallBtn").addEventListener("click", async () => {
      if (!state.deferredInstallPrompt) return;
      state.deferredInstallPrompt.prompt();
      await state.deferredInstallPrompt.userChoice;
      state.deferredInstallPrompt = null;
      $("triggerPwaInstallBtn").classList.add("hidden");
      $("installModal").classList.add("hidden");
    });

    window.addEventListener("beforeinstallprompt", (e) => {
      e.preventDefault();
      state.deferredInstallPrompt = e;
      $("triggerPwaInstallBtn").classList.remove("hidden");
      $("installAppLabel").textContent = "Install App";
    });
    window.addEventListener("appinstalled", () => {
      state.deferredInstallPrompt = null;
      $("installAppBtn").classList.add("hidden");
    });
    $("clearHistoryBtn").addEventListener("click", () => {
      state.history = [];
      renderHistory();
    });

    // Auth modal
    $("authStatusBtn").addEventListener("click", () => $("authModal").classList.remove("hidden"));
    $("closeAuthModal").addEventListener("click", () => $("authModal").classList.add("hidden"));
    $("authModal").addEventListener("click", (e) => {
      if (e.target === $("authModal")) $("authModal").classList.add("hidden");
    });

    document.querySelectorAll(".modal-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-auth-tab");
        document.querySelectorAll(".modal-tab").forEach((b) => b.classList.toggle("active", b === btn));
        $("loginForm").classList.toggle("hidden", target !== "login");
        $("registerForm").classList.toggle("hidden", target !== "register");
        $("loginError").classList.add("hidden");
        $("registerError").classList.add("hidden");
      });
    });

    $("loginForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("loginError").classList.add("hidden");
      try {
        const res = await fetch("/api/auth/token", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mode: "login",
            username: $("loginUsername").value.trim(),
            password: $("loginPassword").value,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          $("loginError").textContent = data.error || "Sign in failed.";
          $("loginError").classList.remove("hidden");
          return;
        }
        setSession(data);
        $("authModal").classList.add("hidden");
        showBanner(`Authenticated as ${data.user.display_name} with a signed HS256 JWT.`, "info");
        setTimeout(hideBanner, 3200);
        await loadModelsAndMetrics();
      } catch (err) {
        $("loginError").textContent = err.message || "Network error.";
        $("loginError").classList.remove("hidden");
      }
    });

    $("registerForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("registerError").classList.add("hidden");
      try {
        const res = await fetch("/api/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            display_name: $("regDisplayName").value.trim(),
            username: $("regUsername").value.trim(),
            password: $("regPassword").value,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          $("registerError").textContent = data.error || "Registration failed.";
          $("registerError").classList.remove("hidden");
          return;
        }
        setSession(data);
        $("authModal").classList.add("hidden");
        showBanner(`Account created! Active JWT issued for ${data.user.display_name}.`, "info");
        setTimeout(hideBanner, 3200);
        await loadModelsAndMetrics();
      } catch (err) {
        $("registerError").textContent = err.message || "Network error.";
        $("registerError").classList.remove("hidden");
      }
    });

    $("guestTokenBtn").addEventListener("click", async () => {
      try {
        await requestGuestToken();
        $("authModal").classList.add("hidden");
        await loadModelsAndMetrics();
      } catch (err) {
        showBanner(err.message || "Unable to create guest session.");
      }
    });
  }

  async function loadAppInfo() {
    try {
      const res = await fetch("/api/app-info");
      if (!res.ok) return;
      const info = await res.json();
      if (info.lan_url) {
        $("lanUrlText").textContent = info.lan_url;
        $("lanUrlBox").classList.remove("hidden");
      }
    } catch (_) {
      /* optional info */
    }
  }

  function registerServiceWorker() {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {
        /* ignore if blocked in insecure context */
      });
    }
  }

  function handleIncomingParams() {
    const params = new URLSearchParams(window.location.search);
    const requestedTab = params.get("tab");
    if (requestedTab && ["verify", "evaluation", "architecture"].includes(requestedTab)) {
      switchTab(requestedTab);
    }

    // Support Android Web Share Target (share directly from WhatsApp / X / Chrome)
    const parts = [params.get("title"), params.get("text"), params.get("url")]
      .map((s) => (s || "").trim())
      .filter(Boolean);
    if (parts.length) {
      $("newsInput").value = parts.join(" ");
      updateCounters();
      showBanner("Shared text loaded into VeriCheck — tap Verify News to check it!", "info");
    }

    // Hide Install button when already running inside installed standalone app / desktop window
    const isStandalone =
      window.matchMedia("(display-mode: standalone)").matches ||
      window.navigator.standalone === true;
    if (isStandalone) {
      $("installAppBtn").classList.add("hidden");
    }
  }

  async function init() {
    bindEvents();
    updateCounters();
    registerServiceWorker();
    handleIncomingParams();

    if (!loadStoredSession()) {
      try {
        await requestGuestToken();
      } catch (_) {
        updateAuthUI();
      }
    } else {
      updateAuthUI();
    }

    await Promise.all([loadSamples(), loadModelsAndMetrics(), loadAppInfo()]);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
