// ============================================================================
// URLGuard frontend — scan flow, waveform visualization, dashboard rendering.
// Vanilla JS, no build step: this file is served as-is by FastAPI's StaticFiles.
// ============================================================================

const API = {
  check: "/api/check-url",
  history: "/api/history?limit=12",
  stats: "/api/stats",
};

// ---------------------------------------------------------------------------
// Waveform — idle ambient noise; resolves into a clean/jagged line on scan.
// This is the hero's signature visual: a URL as a signal passed through the
// detector, settling into "clean" (safe) or "noisy" (malicious).
// ---------------------------------------------------------------------------
const canvas = document.getElementById("waveform");
const ctx = canvas.getContext("2d");
let dpr = Math.min(window.devicePixelRatio || 1, 2);
let waveState = "idle"; // idle | scanning | safe | suspicious | malicious
let t = 0;
let resolvedSeed = Math.random() * 1000;

function sizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener("resize", sizeCanvas);

function colorFor(state) {
  const styles = getComputedStyle(document.documentElement);
  if (state === "safe") return styles.getPropertyValue("--safe").trim();
  if (state === "suspicious") return styles.getPropertyValue("--suspicious").trim();
  if (state === "malicious") return styles.getPropertyValue("--malicious").trim();
  return styles.getPropertyValue("--accent").trim();
}

function drawWave() {
  const w = canvas.getBoundingClientRect().width;
  const h = canvas.getBoundingClientRect().height;
  ctx.clearRect(0, 0, w, h);

  const midY = h / 2;
  const color = colorFor(waveState === "scanning" ? "idle" : waveState);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.globalAlpha = waveState === "idle" ? 0.45 : 0.9;

  ctx.beginPath();
  const points = 160;
  for (let i = 0; i <= points; i++) {
    const x = (i / points) * w;
    let y;

    if (waveState === "idle") {
      y = midY + Math.sin(i * 0.25 + t * 0.03) * 6 + Math.sin(i * 0.08 + t * 0.015) * 4;
    } else if (waveState === "scanning") {
      const sweepX = ((t * 8) % (w + 120)) - 60;
      const dist = Math.abs(x - sweepX);
      const localNoise = (Math.sin(i * 1.3 + resolvedSeed) * Math.random()) * (dist < 70 ? (70 - dist) / 70 : 0.15);
      y = midY + Math.sin(i * 0.25 + t * 0.03) * 5 + localNoise * 16;
    } else if (waveState === "safe") {
      y = midY + Math.sin(i * 0.18 + t * 0.02) * 10 * Math.min(1, t / 20);
    } else if (waveState === "suspicious") {
      y = midY + Math.sin(i * 0.3 + t * 0.025) * 12 + Math.sin(i * 1.7 + resolvedSeed) * 6;
    } else { // malicious
      y = midY + Math.sin(i * 0.5 + resolvedSeed + i * 0.3) * 22 * (0.4 + 0.6 * Math.sin(i * 1.9));
    }
    ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.globalAlpha = 1;

  t += 1;
  requestAnimationFrame(drawWave);
}

sizeCanvas();
requestAnimationFrame(drawWave);

// ---------------------------------------------------------------------------
// Scan flow
// ---------------------------------------------------------------------------
const form = document.getElementById("scan-form");
const input = document.getElementById("url-input");
const btn = document.getElementById("scan-btn");
const resultPanel = document.getElementById("result-panel");
const scanError = document.getElementById("scan-error");

const verdictBadge = document.getElementById("verdict-badge");
const verdictLabel = document.getElementById("verdict-label");
const verdictPct = document.getElementById("verdict-pct");
const resultUrl = document.getElementById("result-url");
const resultModel = document.getElementById("result-model");
const resultTime = document.getElementById("result-time");
const resultCache = document.getElementById("result-cache");
const cacheSep = document.getElementById("cache-sep");
const featureList = document.getElementById("feature-list");

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    input.value = chip.dataset.url;
    form.requestSubmit();
  });
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const url = input.value.trim();
  if (!url) return;

  scanError.hidden = true;
  btn.disabled = true;
  btn.classList.add("loading");
  waveState = "scanning";

  const t0 = performance.now();
  try {
    const res = await fetch(API.check, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Request failed (${res.status})`);
    }
    const data = await res.json();
    const elapsed = Math.round(performance.now() - t0);
    renderResult(data, elapsed);
    refreshDashboard();
  } catch (err) {
    waveState = "idle";
    scanError.textContent = `Couldn't scan that URL: ${err.message}`;
    scanError.hidden = false;
  } finally {
    btn.disabled = false;
    btn.classList.remove("loading");
  }
});

function renderResult(data, elapsedMs) {
  resolvedSeed = Math.random() * 1000;
  waveState = data.verdict; // "safe" | "suspicious" | "malicious"
  t = 0;

  resultPanel.hidden = false;
  resultPanel.className = `result-panel state-${data.verdict}`;

  verdictLabel.textContent = data.verdict;
  verdictPct.textContent = `${Math.round(data.confidence)}%`;
  resultUrl.textContent = data.url;
  resultModel.textContent = `model: ${data.model_used}`;
  resultTime.textContent = `${elapsedMs}ms`;

  if (data.from_cache) {
    resultCache.hidden = false;
    cacheSep.hidden = false;
  } else {
    resultCache.hidden = true;
    cacheSep.hidden = true;
  }

  featureList.innerHTML = "";
  data.top_features.forEach((f) => {
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.className = "f-name";
    name.textContent = f.feature;
    const explain = document.createElement("span");
    explain.className = "f-explain";
    explain.textContent = f.explanation;
    li.appendChild(name);
    li.appendChild(explain);
    featureList.appendChild(li);
  });

  resultPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ---------------------------------------------------------------------------
// Dashboard: stats, verdict bar, risk signals, history, model comparison
// ---------------------------------------------------------------------------
function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

function timeAgo(iso) {
  if (!iso) return "—";
  const date = new Date(iso.endsWith("Z") ? iso : iso + "Z");
  const diffSec = Math.round((Date.now() - date.getTime()) / 1000);
  if (diffSec < 5) return "just now";
  if (diffSec < 60) return `${diffSec}s ago`;
  if (diffSec < 3600) return `${Math.round(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.round(diffSec / 3600)}h ago`;
  return `${Math.round(diffSec / 86400)}d ago`;
}

async function refreshDashboard() {
  try {
    const [statsRes, historyRes] = await Promise.all([
      fetch(API.stats),
      fetch(API.history),
    ]);
    const stats = await statsRes.json();
    const history = await historyRes.json();
    renderStats(stats);
    renderHistory(history);
  } catch (err) {
    console.error("Dashboard refresh failed:", err);
  }
}

function renderStats(stats) {
  document.getElementById("stat-total").textContent = stats.total_scans.toLocaleString();
  document.getElementById("stat-rate").textContent = `${stats.cache_hit_rate}%`;
  document.getElementById("stat-model").textContent = stats.selected_model;

  const modelMetrics = stats.model_metrics[stats.selected_model] || {};
  const latency = (modelMetrics.predict_latency_ms || 0) + (modelMetrics.shap_latency_ms || 0);
  document.getElementById("stat-latency").textContent = latency ? `${latency.toFixed(1)}ms` : "—";

  // Verdict breakdown bar
  const { safe = 0, suspicious = 0, malicious = 0 } = stats.by_verdict;
  const total = safe + suspicious + malicious || 1;
  const bar = document.getElementById("verdict-bar");
  bar.innerHTML = `
    <div class="vb-seg safe" style="width:${(safe/total)*100}%"></div>
    <div class="vb-seg suspicious" style="width:${(suspicious/total)*100}%"></div>
    <div class="vb-seg malicious" style="width:${(malicious/total)*100}%"></div>
  `;
  document.getElementById("verdict-legend").innerHTML = `
    <span><span class="legend-dot safe"></span>safe (${safe})</span>
    <span><span class="legend-dot suspicious"></span>suspicious (${suspicious})</span>
    <span><span class="legend-dot malicious"></span>malicious (${malicious})</span>
  `;

  // Top risk signals (global feature importance)
  const riskList = document.getElementById("risk-list");
  riskList.innerHTML = "";
  const maxImp = Math.max(...stats.top_risk_features.map((f) => f[1]), 0.0001);
  stats.top_risk_features.forEach(([name, imp]) => {
    const li = document.createElement("li");
    li.innerHTML = `
      <span class="risk-name">${escapeHtml(name)}</span>
      <span class="risk-bar-track"><span class="risk-bar-fill" style="width:${(imp/maxImp)*100}%"></span></span>
    `;
    riskList.appendChild(li);
  });

  // Model comparison table
  const tbody = document.getElementById("model-table-body");
  tbody.innerHTML = "";
  Object.entries(stats.model_metrics).forEach(([name, m]) => {
    const tr = document.createElement("tr");
    if (name === stats.selected_model) tr.classList.add("selected");
    tr.innerHTML = `
      <td>${escapeHtml(name)}${name === stats.selected_model ? " ●" : ""}</td>
      <td>${(m.accuracy * 100).toFixed(1)}%</td>
      <td>${m.f1}</td>
      <td>${m.roc_auc}</td>
      <td>${m.predict_latency_ms?.toFixed(2) ?? "—"}ms</td>
      <td>${m.shap_latency_ms != null ? m.shap_latency_ms.toFixed(2) + "ms" : "n/a"}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderHistory(rows) {
  const tbody = document.getElementById("history-body");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="4" class="empty-row">No scans yet — run one above.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map((r) => `
    <tr>
      <td class="url-cell" title="${escapeHtml(r.url)}">${escapeHtml(r.url)}</td>
      <td><span class="verdict-chip ${r.verdict}">${r.verdict}</span></td>
      <td>${r.confidence}%</td>
      <td>${timeAgo(r.created_at)}</td>
    </tr>
  `).join("");
}

refreshDashboard();
