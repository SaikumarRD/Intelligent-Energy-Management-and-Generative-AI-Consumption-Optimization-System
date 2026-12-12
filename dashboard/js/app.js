const state = {
  buildings: [],
  activeBuildingId: null,
  hours: 72,
  loadChart: null,
  applianceChart: null,
};

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "API request failed");
  }
  return res.json();
}

function setupNavigation() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("agent-query-input").value = chip.dataset.prompt;
    });
  });
}

async function loadHealth() {
  const pill = document.getElementById("system-status");
  try {
    const h = await api("/api/health");
    pill.textContent = `Online · ${h.readings} readings · ${h.llm_provider}`;
  } catch (e) {
    pill.textContent = "API Offline";
  }
}

async function loadBuildings() {
  const data = await api("/api/buildings");
  state.buildings = data.buildings || [];
  const select = document.getElementById("building-select");
  select.innerHTML = "";

  if (!state.buildings.length) {
    document.getElementById("active-building-title").textContent = "No Buildings Loaded Yet";
    document.getElementById("active-building-meta").textContent =
      "Click 'Run Ingest + ETL + ML' on the sidebar to seed BDG2 data & train the forecaster.";
    return;
  }

  state.buildings.forEach((b) => {
    const opt = document.createElement("option");
    opt.value = b.building_id;
    opt.textContent = `${b.name} (${b.facility_type})`;
    select.appendChild(opt);
  });

  if (!state.activeBuildingId || !state.buildings.some((b) => b.building_id === state.activeBuildingId)) {
    state.activeBuildingId = state.buildings[0].building_id;
  }
  select.value = state.activeBuildingId;
  updateBuildingHeader();
}

function updateBuildingHeader() {
  const b = state.buildings.find((x) => x.building_id === state.activeBuildingId);
  if (!b) return;
  document.getElementById("active-building-title").textContent = b.name;
  document.getElementById("active-building-meta").textContent =
    `ID: ${b.building_id} · Site: ${b.site_id} · ${b.area_sqm.toLocaleString()} m² · Tariff: ${b.tariff_plan_id}`;
}

async function loadOverview() {
  if (!state.activeBuildingId) return;
  const [tel, fc] = await Promise.all([
    api(`/api/telemetry/${encodeURIComponent(state.activeBuildingId)}?hours=${state.hours}`),
    api(`/api/forecasts/${encodeURIComponent(state.activeBuildingId)}`),
  ]);

  document.getElementById("kpi-kwh").textContent = tel.kpis.total_kwh.toLocaleString();
  document.getElementById("kpi-cost").textContent = `$${tel.kpis.total_cost_usd.toLocaleString()}`;
  document.getElementById("kpi-peak").textContent = tel.kpis.peak_kw.toLocaleString();
  document.getElementById("kpi-anomalies").textContent = tel.kpis.anomaly_hours;

  const fcPoints = fc.forecasts || [];
  const totalFc = fcPoints.reduce((acc, p) => acc + p.predicted_kwh, 0);
  document.getElementById("kpi-forecast").textContent = Math.round(totalFc).toLocaleString() + " kWh";
  const mape = fc.model_metrics?.mape_pct;
  document.getElementById("kpi-mape").textContent = mape !== undefined ? `Test MAPE ${mape}%` : "Run ML train";

  renderLoadForecastChart(tel.hourly || [], fcPoints);
  renderApplianceChart(tel.by_appliance || []);
}

function renderLoadForecastChart(hourly, fcPoints) {
  const canvas = document.getElementById("loadForecastChart");
  if (typeof Chart === "undefined") return;

  const actualLabels = hourly.map((r) => r.hour_utc.slice(5, 16).replace("T", " "));
  const fcLabels = fcPoints.map((r) => r.target_timestamp_utc.slice(5, 16).replace("T", " "));
  const labels = [...actualLabels, ...fcLabels];

  const actualSeries = [...hourly.map((r) => r.total_kwh), ...fcPoints.map(() => null)];
  const anomalySeries = [
    ...hourly.map((r) => (r.has_anomaly ? r.total_kwh : null)),
    ...fcPoints.map(() => null),
  ];
  const forecastSeries = [...hourly.map(() => null), ...fcPoints.map((r) => r.predicted_kwh)];
  const upperSeries = [...hourly.map(() => null), ...fcPoints.map((r) => r.upper_ci_kwh)];

  if (state.loadChart) state.loadChart.destroy();
  state.loadChart = new Chart(canvas, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Actual Load (kWh)",
          data: actualSeries,
          borderColor: "#06b6d4",
          backgroundColor: "rgba(6, 182, 212, 0.12)",
          fill: true,
          tension: 0.25,
          pointRadius: 1.5,
        },
        {
          label: "Flagged Anomaly",
          data: anomalySeries,
          borderColor: "#f59e0b",
          backgroundColor: "#f59e0b",
          pointRadius: 5,
          showLine: false,
        },
        {
          label: "24h ML Forecast (kWh)",
          data: forecastSeries,
          borderColor: "#10b981",
          borderDash: [5, 5],
          tension: 0.25,
          pointRadius: 2,
        },
        {
          label: "Forecast Upper 90% CI",
          data: upperSeries,
          borderColor: "rgba(16, 185, 129, 0.3)",
          borderDash: [2, 4],
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1" } } },
      scales: {
        x: { ticks: { color: "#94a3b8", maxTicksLimit: 12 }, grid: { color: "rgba(148,163,184,0.08)" } },
        y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
      },
    },
  });
}

function renderApplianceChart(byApp) {
  const canvas = document.getElementById("applianceChart");
  const tableEl = document.getElementById("appliance-table");
  tableEl.innerHTML = `
    <table>
      <thead><tr><th>Circuit</th><th>kWh</th><th>Cost</th><th>Anom.</th></tr></thead>
      <tbody>
        ${byApp
          .map(
            (a) =>
              `<tr><td>${a.name}</td><td>${a.total_kwh}</td><td>$${a.total_cost_usd}</td><td>${a.anomaly_count}</td></tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  if (typeof Chart === "undefined") return;
  if (state.applianceChart) state.applianceChart.destroy();
  state.applianceChart = new Chart(canvas, {
    type: "doughnut",
    data: {
      labels: byApp.map((a) => a.category),
      datasets: [
        {
          data: byApp.map((a) => a.total_kwh),
          backgroundColor: ["#06b6d4", "#10b981", "#f59e0b", "#6366f1", "#ec4899"],
          borderColor: "#111827",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom", labels: { color: "#cbd5e1" } } },
    },
  });
}

async function runAgentAnalysis() {
  if (!state.activeBuildingId) return;
  const btn = document.getElementById("agent-analyze-btn");
  const query = document.getElementById("agent-query-input").value.trim();
  btn.disabled = true;
  btn.textContent = "Analyzing...";
  try {
    const res = await api("/api/agent/analyze", {
      method: "POST",
      body: JSON.stringify({ building_id: state.activeBuildingId, query }),
    });
    document.getElementById("agent-result-container").classList.remove("hidden");
    document.getElementById("agent-trace-meta").textContent =
      `${res.trace_id} · ${res.provider} · ${res.latency_ms} ms`;
    document.getElementById("agent-diagnosis").textContent = res.diagnosis;
    document.getElementById("agent-root-causes").innerHTML = (res.root_causes || [])
      .map((c) => `<li>${c}</li>`)
      .join("");
    document.getElementById("agent-uncertainty").textContent = `Responsible AI Note: ${res.uncertainty_note}`;
    document.getElementById("agent-citations").innerHTML = (res.retrieved_policies || [])
      .map(
        (c) => `
      <div class="citation-card">
        <div class="citation-meta">
          <strong>${c.chunk_id}</strong>
          <span class="tag">sim ${c.score}</span>
        </div>
        <div class="muted">${c.source_file}</div>
        <p>${c.text}</p>
      </div>`
      )
      .join("");
    await Promise.all([loadRecommendations(), loadLLMOps()]);
  } catch (err) {
    alert("Analysis failed: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze Facility";
  }
}

async function loadRecommendations() {
  const statusFilter = document.getElementById("rec-filter-select").value;
  const [allData, filteredData] = await Promise.all([
    api("/api/recommendations?status=pending"),
    api(`/api/recommendations?status=${encodeURIComponent(statusFilter)}`),
  ]);

  document.getElementById("pending-badge").textContent = (allData.recommendations || []).length;
  const listEl = document.getElementById("hitl-list");
  const recs = filteredData.recommendations || [];

  if (!recs.length) {
    listEl.innerHTML = `<p class="muted">No recommendations in '${statusFilter}' state. Run the AI Energy Analyst to generate proposals.</p>`;
  } else {
    listEl.innerHTML = recs
      .map(
        (r) => `
      <div class="hitl-card">
        <div class="hitl-header">
          <strong>${r.building_id}</strong>
          <span class="pill pill-${r.approval_status}">${r.approval_status}</span>
        </div>
        <p><strong>${r.action_summary}</strong></p>
        <p class="muted">${r.rationale}</p>
        <div class="citation-meta">
          <span>Est. Savings: <strong>${r.estimated_savings_kwh_day} kWh/day ($${r.estimated_cost_savings_usd_day}/day)</strong></span>
          <span>Conf: ${(r.confidence_score * 100).toFixed(0)}%</span>
        </div>
        <div class="citation-meta">
          <span class="pill ${r.guardrail_passed ? "pill-pass" : "pill-block"}">
            ${r.guardrail_passed ? "Guardrails Passed" : "Guardrail Flag"}
          </span>
          <span class="muted">Citations: ${(r.policy_citations || []).join(", ")}</span>
        </div>
        <div class="muted" style="font-size:0.76rem">${r.guardrail_notes}</div>
        ${
          r.approval_status === "pending"
            ? `<div class="hitl-actions">
                 <button class="btn btn-approve" onclick="decideRec('${r.rec_id}', 'approved')">✓ Approve</button>
                 <button class="btn btn-reject" onclick="decideRec('${r.rec_id}', 'rejected')">✕ Reject</button>
               </div>`
            : `<div class="muted" style="font-size:0.78rem">Reviewed by ${r.reviewed_by || "--"}${r.rejection_reason ? " · Reason: " + r.rejection_reason : ""}</div>`
        }
      </div>`
      )
      .join("");
  }

  const audit = filteredData.audit_log || [];
  document.getElementById("audit-log-table").innerHTML = audit.length
    ? `<table>
         <thead><tr><th>Audit #</th><th>Rec ID</th><th>Decision</th><th>Operator</th><th>Reason</th><th>Timestamp (UTC)</th></tr></thead>
         <tbody>${audit
           .map(
             (a) =>
               `<tr><td>${a.audit_id}</td><td>${a.rec_id}</td><td>${a.decision}</td><td>${a.operator_id}</td><td>${a.reason || "-"}</td><td>${a.decided_at_utc}</td></tr>`
           )
           .join("")}</tbody>
       </table>`
    : `<p class="muted">No human approval decisions logged yet.</p>`;
}

window.decideRec = async function (recId, decision) {
  const operatorId = document.getElementById("operator-id-input").value.trim() || "facility_eng_01";
  let reason = null;
  if (decision === "rejected") {
    reason = prompt("Enter reason for rejecting this AI recommendation (required for Responsible AI audit):");
    if (!reason || !reason.trim()) return;
  }
  try {
    await api(`/api/recommendations/${encodeURIComponent(recId)}/decide`, {
      method: "POST",
      body: JSON.stringify({ decision, operator_id: operatorId, reason }),
    });
    await loadRecommendations();
  } catch (err) {
    alert(err.message);
  }
};

async function loadLLMOps() {
  const data = await api("/api/llmops/metrics");
  const t = data.traces || {};
  document.getElementById("llm-runs").textContent = t.total_runs ?? 0;
  document.getElementById("llm-latency").textContent = t.avg_latency_ms ?? 0;
  document.getElementById("llm-guardrail-rate").textContent =
    `${Math.round((t.guardrail_pass_rate ?? 1) * 100)}%`;

  const ev = data.evaluation || {};
  document.getElementById("rag-eval-score").textContent =
    ev.avg_context_recall !== undefined ? `${(ev.avg_context_recall * 100).toFixed(0)}%` : "Run eval";

  const traces = t.recent_traces || [];
  document.getElementById("llmops-traces-table").innerHTML = traces.length
    ? `<table>
         <thead><tr><th>Trace ID</th><th>Building</th><th>Provider</th><th>Prompt Ver</th><th>Latency (ms)</th><th>Citations</th></tr></thead>
         <tbody>${traces
           .map(
             (x) =>
               `<tr><td>${x.trace_id}</td><td>${x.building_id}</td><td>${x.provider}</td><td>${x.prompt_version}</td><td>${x.latency_ms}</td><td>${(x.retrieved_chunks || []).join(", ")}</td></tr>`
           )
           .join("")}</tbody>
       </table>`
    : `<p class="muted">No agent traces recorded yet.</p>`;
}

async function runFullPipeline() {
  const btn = document.getElementById("run-pipeline-btn");
  btn.disabled = true;
  btn.textContent = "Running Pipeline...";
  try {
    await api("/api/pipeline/run", { method: "POST" });
    await refreshAll();
  } catch (err) {
    alert("Pipeline error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "▶ Run Ingest + ETL + ML";
  }
}

async function refreshAll() {
  await loadHealth();
  await loadBuildings();
  await Promise.all([loadOverview(), loadRecommendations(), loadLLMOps()]);
}

document.addEventListener("DOMContentLoaded", async () => {
  setupNavigation();
  document.getElementById("building-select").addEventListener("change", (e) => {
    state.activeBuildingId = e.target.value;
    updateBuildingHeader();
    loadOverview();
  });
  document.getElementById("hours-select").addEventListener("change", (e) => {
    state.hours = Number(e.target.value);
    loadOverview();
  });
  document.getElementById("rec-filter-select").addEventListener("change", loadRecommendations);
  document.getElementById("agent-analyze-btn").addEventListener("click", runAgentAnalysis);
  document.getElementById("run-pipeline-btn").addEventListener("click", runFullPipeline);
  document.getElementById("refresh-btn").addEventListener("click", refreshAll);

  await refreshAll();
});
