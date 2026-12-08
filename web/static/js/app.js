/* Churn DSS — frontend thuần (không build). Số liệu luôn lấy từ API. */
"use strict";

const C = { ink: "#10232A", text: "#33413F", muted: "#4A5558", teal: "#136F6F", pale: "#BFD9D5",
  coral: "#D9654B", gold: "#C9A227", track: "#E3DFD6", line: "#D5D1C8" };
const TIER = { "An toàn": ["An toàn", "safe"], "Cao": ["Rủi ro cao", "high"], "Rất cao": ["Rủi ro rất cao", "very"] };
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const state = { scope: "test", threshold: null, vh: null, shapPos: 0, shapMax: 199, charts: {}, loaded: {} };

// ---------- định dạng số kiểu Việt Nam ----------
const nf = (d = 0, min = d) => new Intl.NumberFormat("vi-VN", { minimumFractionDigits: min, maximumFractionDigits: d });
const num = (x, d = 0) => (x == null || Number.isNaN(x) ? "—" : nf(d).format(x));
const pct = (x, d = 2) => (x == null ? "—" : nf(d).format(x * 100) + "%");
const vnd = (x) => num(x) + " VNĐ";
const million = (x) => nf(3, 0).format(x / 1e6);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch { /* không phải JSON */ }
  if (!res.ok) {
    const d = body && body.detail;
    const msg = Array.isArray(d) ? d.map((e) => `${(e.loc || []).slice(-1)[0] || ""}: ${e.msg}`).join("; ") : d;
    throw new Error(msg || `Lỗi HTTP ${res.status}`);
  }
  return body;
}
const postJSON = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toast.timer); toast.timer = setTimeout(() => t.classList.remove("show"), 2600);
}
const loadingCard = (msg) => `<div class="card loading-card"><span class="spinner"></span>${esc(msg)}</div>`;
const errorCard = (e) => `<div class="error-card" role="alert">${esc(e.message || e)}</div>`;
function busy(btn, on) {
  btn.disabled = on; btn.classList.toggle("loading", on);
  btn.setAttribute("aria-busy", on);
}

// ---------- Chart.js: phong cách chung ----------
const valueLabels = {
  id: "valueLabels",
  afterDatasetsDraw(chart, _a, opts) {
    if (!opts || !opts.format) return;
    const { ctx } = chart; const horiz = chart.options.indexAxis === "y";
    ctx.save(); ctx.font = "600 12px Inter, sans-serif"; ctx.fillStyle = C.ink;
    chart.data.datasets.forEach((ds, i) => {
      const meta = chart.getDatasetMeta(i);
      if (meta.hidden || meta.type !== "bar") return;
      meta.data.forEach((el, j) => {
        const txt = opts.format(ds.data[j], j); if (txt == null) return;
        if (horiz) { ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(txt, Math.max(el.x, el.base) + 6, el.y); }
        else { ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText(txt, el.x, Math.min(el.y, el.base) - 6); }
      });
    });
    ctx.restore();
  },
};
function chartsReady() {
  if (!window.Chart) return false;
  if (!chartsReady.done) {
    Chart.register(valueLabels);
    Object.assign(Chart.defaults, { color: C.muted, maintainAspectRatio: false, responsive: true });
    Chart.defaults.font.family = "Inter, sans-serif"; Chart.defaults.font.size = 12;
    Chart.defaults.plugins.legend.display = false;
    Object.assign(Chart.defaults.plugins.tooltip, { backgroundColor: C.ink, padding: 10, cornerRadius: 10, titleFont: { weight: "700" } });
    chartsReady.done = true;
  }
  return true;
}
function drawChart(id, config) {
  const canvas = document.getElementById(id);
  if (!chartsReady()) { canvas.parentElement.innerHTML = `<p class="muted">Không tải được Chart.js (cần Internet cho CDN).</p>`; return; }
  state.charts[id]?.destroy();
  state.charts[id] = new Chart(canvas, config);
}
const axisClean = (extra = {}) => ({ grid: { display: false }, border: { display: false }, ticks: { color: C.muted }, ...extra });
const axisSoft = (extra = {}) => ({ grid: { color: C.track }, border: { display: false }, ticks: { color: C.muted }, ...extra });

/** Bar bo góc trên, cột cao nhất màu coral, còn lại teal nhạt, nhãn giá trị trên đỉnh. */
function barChart(id, labels, values, fmt, { horizontal = false, tooltip } = {}) {
  const max = Math.max(...values);
  const colors = values.map((v) => (v === max ? C.coral : C.pale));
  drawChart(id, {
    type: "bar",
    data: { labels, datasets: [{ data: values, backgroundColor: colors, hoverBackgroundColor: values.map((v) => (v === max ? "#C4553C" : "#A9CCC7")),
      borderRadius: horizontal ? { topRight: 10, bottomRight: 10 } : { topLeft: 10, topRight: 10 }, borderSkipped: horizontal ? "left" : "bottom",
      maxBarThickness: horizontal ? 26 : 64 }] },
    options: {
      indexAxis: horizontal ? "y" : "x",
      layout: { padding: horizontal ? { right: 64 } : { top: 24 } },
      scales: horizontal ? { x: axisSoft({ display: false }), y: axisClean({ ticks: { color: C.ink, font: { weight: "600" } } }) }
                         : { x: axisClean({ ticks: { color: C.ink, font: { weight: "600" } } }), y: axisSoft({ display: false, beginAtZero: true }) },
      plugins: { valueLabels: { format: (v) => fmt(v) }, tooltip: { callbacks: { label: tooltip || ((c) => fmt(c.raw)) } } },
    },
  });
}

// ---------- Router ----------
const PAGES = ["overview", "predict", "optimize", "scenarios", "shap"];
const INIT = { overview: initOverview, predict: initPredict, optimize: initOptimize, scenarios: initScenarios, shap: initShap };
function route() {
  const page = (location.hash.match(/^#\/(\w+)/) || [])[1];
  const current = PAGES.includes(page) ? page : "overview";
  PAGES.forEach((p) => { $(`#page-${p}`).hidden = p !== current; });
  $$(".nav-links a").forEach((a) => (a.dataset.page === current ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  $(".nav").classList.remove("open"); $(".menu-btn").setAttribute("aria-expanded", "false");
  if (!state.loaded[current]) { state.loaded[current] = true; INIT[current](); }
  document.title = `${$(`#page-${current} h1`).textContent} — Churn DSS`;
  window.scrollTo({ top: 0 });
}

// ---------- Tổng quan ----------
async function initOverview() {
  try {
    const d = await api("/api/overview");
    const k = d.kpi;
    state.threshold = k.threshold; state.vh = k.very_high_cut;
    $("#ov-kpis").innerHTML = `
      <article class="card kpi"><span class="kpi-label">Khách hàng</span><span class="kpi-value">${num(k.customers)}</span>
        <span class="kpi-cap">Dữ liệu gốc; tập Test độc lập ${num(k.test_size)} KH</span></article>
      <article class="card kpi"><span class="kpi-label">Tỷ lệ rời bỏ</span><span class="kpi-value">${pct(k.churn_rate)}</span>
        <div class="bar coral"><i style="--w:${k.churn_rate * 100}%"></i></div><span class="kpi-cap">${num(k.churned)} khách hàng đã rời bỏ</span></article>
      <article class="card kpi"><span class="kpi-label">ROC-AUC</span><span class="kpi-value">${num(k.roc_auc, 4)}</span>
        <div class="bar"><i style="--w:${k.roc_auc * 100}%"></i></div><span class="kpi-cap">RF sigmoid trên Test · Brier ${num(k.brier, 4)}</span></article>
      <article class="card kpi dark"><span class="kpi-label">Ngân sách mặc định</span><span class="kpi-value">${num(k.default_budget_vnd / 1e6)}<small>triệu VNĐ</small></span>
        <span class="kpi-cap">Ngưỡng rủi ro t = <span class="accent">${num(k.threshold, 4)}</span></span></article>`;
    $("#ov-kpis").removeAttribute("aria-busy");
    requestAnimationFrame(() => $$("#ov-kpis .bar > i").forEach((i) => (i.style.width = i.style.getPropertyValue("--w"))));
    const rate = (key, id) => {
      const rows = d.by[key];
      barChart(id, rows.map((r) => r.label), rows.map((r) => r.rate * 100), (v) => nf(1).format(v) + "%",
        { tooltip: (c) => { const r = rows[c.dataIndex]; return [`Tỷ lệ rời bỏ: ${pct(r.rate)}`, `Số KH: ${num(r.count)}`, `Rời bỏ: ${num(r.churned)}`]; } });
    };
    rate("Geography", "ch-geo"); rate("AgeBand", "ch-age"); rate("NumOfProducts", "ch-prod");
    rate("Gender", "ch-gender"); rate("IsActiveMember", "ch-active");
  } catch (e) {
    state.loaded.overview = false;
    $("#ov-kpis").innerHTML = errorCard(e);
  }
}

// ---------- Dự báo ----------
async function ensureThreshold() {
  if (state.threshold == null) {
    const d = await api("/api/overview"); state.threshold = d.kpi.threshold; state.vh = d.kpi.very_high_cut;
  }
  $("#g-t").textContent = num(state.threshold, 4); $("#g-vh").textContent = num(state.vh, 4);
  const pt = (f, r) => { const a = Math.PI * (1 - f); return [100 + r * Math.cos(a), 104 - r * Math.sin(a)]; };
  const [x1, y1] = pt(state.threshold, 72), [x2, y2] = pt(state.threshold, 96);
  Object.entries({ x1, y1, x2, y2 }).forEach(([k, v]) => $("#g-tick").setAttribute(k, v.toFixed(2)));
}

function initPredict() {
  ensureThreshold().catch((e) => ($("#pred-err").textContent = e.message));
  $$("#page-predict [data-mode]").forEach((b) => b.addEventListener("click", () => {
    $$("#page-predict [data-mode]").forEach((x) => x.setAttribute("aria-selected", x === b));
    $("#pred-single").hidden = b.dataset.mode !== "single";
    $("#pred-batch").hidden = b.dataset.mode !== "batch";
  }));
  const form = $("#pred-form");
  form.addEventListener("input", (e) => e.target.removeAttribute("aria-invalid"));
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const err = $("#pred-err"); err.textContent = "";
    const bad = $$("input", form).filter((i) => !i.checkValidity());
    bad.forEach((i) => i.setAttribute("aria-invalid", "true"));
    if (bad.length) { err.textContent = `Kiểm tra lại: ${bad.map((i) => i.name).join(", ")} (ngoài miền hoặc sai kiểu).`; bad[0].focus(); return; }
    const data = Object.fromEntries(new FormData(form));
    ["CreditScore", "Age", "Tenure", "NumOfProducts", "HasCrCard", "IsActiveMember"].forEach((k) => (data[k] = parseInt(data[k], 10)));
    ["Balance", "EstimatedSalary"].forEach((k) => (data[k] = parseFloat(data[k])));
    const btn = $("button[type=submit]", form); busy(btn, true);
    try { showGauge(await postJSON("/api/predict", data)); }
    catch (ex) { err.textContent = `Không thể dự báo: ${ex.message}`; }
    finally { busy(btn, false); }
  });
  $("#batch-file").addEventListener("change", uploadBatch);
}

function showGauge(r) {
  const [label, cls] = TIER[r.tier] || [r.tier, ""];
  const risky = cls !== "safe";
  const val = $("#g-val");
  val.classList.toggle("risk", risky);
  val.setAttribute("stroke-dasharray", `${Math.max(r.probability * 100, 0.5).toFixed(2)} 100`);
  $("#g-pct").textContent = pct(r.probability, 1);
  const pill = $("#g-tier"); pill.className = `pill ${cls}`; pill.textContent = label;
  $("#g-msg").textContent = risky
    ? "Khách hàng thuộc nhóm nguy cơ — nên đưa vào danh sách chăm sóc (Tối ưu ngân sách)."
    : "Khách hàng ở mức an toàn, chưa cần can thiệp ưu tiên.";
}

const csvCell = (v) => { const s = String(v ?? ""); return /[",\n;]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
function downloadCSV(columns, rows, filename) {
  const text = "﻿" + [columns.join(","), ...rows.map((r) => columns.map((c) => csvCell(r[c])).join(","))].join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/csv;charset=utf-8" })); a.download = filename;
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

/** Bảng có phân trang; formatters theo tên cột. */
function renderTable(host, columns, rows, { pageSize = 50, fmt = {}, numeric = [], headers = {} } = {}) {
  let page = 0;
  const pages = Math.max(1, Math.ceil(rows.length / pageSize));
  const draw = () => {
    const slice = rows.slice(page * pageSize, (page + 1) * pageSize);
    host.innerHTML = `<div class="table-wrap"><table><thead><tr>${columns.map((c) => `<th scope="col" class="${numeric.includes(c) ? "num" : ""}">${esc(headers[c] || c)}</th>`).join("")}</tr></thead>
      <tbody>${slice.map((r) => `<tr>${columns.map((c) => `<td class="${numeric.includes(c) ? "num" : ""}">${fmt[c] ? fmt[c](r[c], r) : esc(r[c])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
      <div class="pager"><span>Hiển thị ${num(page * pageSize + 1)}–${num(Math.min((page + 1) * pageSize, rows.length))} / ${num(rows.length)} dòng</span>
      <span class="pager-btns"><button class="btn secondary small" type="button" data-p="-1" ${page === 0 ? "disabled" : ""}>Trước</button>
      <button class="btn secondary small" type="button" data-p="1" ${page >= pages - 1 ? "disabled" : ""}>Sau</button></span></div>`;
    $$("[data-p]", host).forEach((b) => b.addEventListener("click", () => { page += +b.dataset.p; draw(); }));
  };
  draw();
}
const tierPill = (t) => { const [l, c] = TIER[t] || [t, ""]; return `<span class="pill ${c}">${esc(l)}</span>`; };

async function uploadBatch(e) {
  const file = e.target.files[0]; if (!file) return;
  const out = $("#batch-out"); out.innerHTML = loadingCard(`Đang dự báo ${file.name}…`);
  const fd = new FormData(); fd.append("file", file);
  try {
    const d = await api("/api/predict/batch", { method: "POST", body: fd });
    const total = d.rows.length;
    out.innerHTML = `${d.warnings.map((w) => `<div class="warn-card">${esc(w)}</div>`).join("")}
      <div class="kpis" style="margin-top:20px">
        <article class="card kpi"><span class="kpi-label">Tổng số KH</span><span class="kpi-value">${num(total)}</span><span class="kpi-cap">${esc(file.name)}</span></article>
        <article class="card kpi"><span class="kpi-label">Rủi ro rất cao</span><span class="kpi-value">${num(d.counts["Rất cao"])}</span><div class="bar coral"><i style="width:${(d.counts["Rất cao"] / total) * 100}%"></i></div><span class="kpi-cap">P ≥ ${num(d.very_high_cut, 4)}</span></article>
        <article class="card kpi"><span class="kpi-label">Rủi ro cao</span><span class="kpi-value">${num(d.counts["Cao"])}</span><div class="bar coral"><i style="width:${(d.counts["Cao"] / total) * 100}%"></i></div><span class="kpi-cap">${num(d.threshold, 4)} ≤ P &lt; ${num(d.very_high_cut, 4)}</span></article>
        <article class="card kpi"><span class="kpi-label">An toàn</span><span class="kpi-value">${num(d.counts["An toàn"])}</span><div class="bar"><i style="width:${(d.counts["An toàn"] / total) * 100}%"></i></div><span class="kpi-cap">P &lt; ${num(d.threshold, 4)}</span></article>
      </div>
      <div class="card table-card"><div class="card-head"><h2>Kết quả dự báo (sắp theo xác suất giảm dần)</h2>
        <button class="btn secondary small" type="button" id="batch-dl">Tải kết quả CSV</button></div><div id="batch-table"></div></div>`;
    const cols = d.columns;
    renderTable($("#batch-table"), cols, d.rows, {
      numeric: ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary", "Churn_Probability"],
      headers: { Churn_Probability: "Xác suất", Risk_Tier: "Tầng rủi ro" },
      fmt: { Churn_Probability: (v) => pct(v), Risk_Tier: tierPill, Balance: (v) => num(v, 2), EstimatedSalary: (v) => num(v, 2) },
    });
    $("#batch-dl").addEventListener("click", () => downloadCSV(cols, d.rows, "ket_qua_du_bao.csv"));
  } catch (ex) { out.innerHTML = errorCard(`Lỗi xử lý file: ${ex.message}`); }
  finally { e.target.value = ""; }
}

// ---------- Phạm vi dùng chung cho Tối ưu / Kịch bản ----------
function bindScope() {
  $$(".scope-seg button").forEach((b) => {
    b.setAttribute("aria-pressed", b.dataset.scope === state.scope);
    b.onclick = () => { state.scope = b.dataset.scope; $$(".scope-seg button").forEach((x) => x.setAttribute("aria-pressed", x.dataset.scope === state.scope)); };
  });
}

// ---------- Tối ưu ngân sách ----------
function initOptimize() {
  bindScope();
  const form = $("#opt-form");
  form.addEventListener("submit", (e) => { e.preventDefault(); runOptimize(); });
  runOptimize();
}

async function runOptimize() {
  const form = $("#opt-form"); const input = form.budget; const out = $("#opt-out");
  const m = parseFloat(input.value);
  if (!input.checkValidity() || !Number.isFinite(m)) { input.setAttribute("aria-invalid", "true"); out.innerHTML = errorCard("Ngân sách phải là số không âm."); return; }
  input.removeAttribute("aria-invalid");
  const budget = Math.round(m * 1e6), scope = state.scope;
  const btn = $("button[type=submit]", form); busy(btn, true);
  out.innerHTML = loadingCard("HiGHS đang giải bài toán ILP…");
  try {
    const d = await postJSON("/api/optimize", { budget, scope });
    const used = budget ? d.spent / budget : 0;
    const q = `budget=${budget}&scope=${scope}`;
    const acts = d.actions.filter((a) => a.action !== "None");
    out.innerHTML = `
      <div class="status-line">${d.solver.optimal ? `<span class="badge ok">Tối ưu được chứng nhận</span>` : `<span class="badge warn">Nghiệm khả thi — chưa chứng nhận tối ưu</span>`}
        <span class="muted">status = ${d.solver.status} · MIP gap = ${d.solver.mip_gap == null ? "—" : num(d.solver.mip_gap, 6)} · ${num(d.solver.seconds, 2)} giây · ${esc(d.solver.message)}</span></div>
      <div class="kpis" style="margin-top:16px">
        <article class="card kpi dark"><span class="kpi-label">Giá trị kỳ vọng Z</span><span class="kpi-value">${num(d.z, 2)}</span><span class="kpi-cap">Điểm proxy, không phải VNĐ</span></article>
        <article class="card kpi"><span class="kpi-label">Chi phí thực tế</span><span class="kpi-value">${million(d.spent)}<small>triệu</small></span><span class="kpi-cap">${vnd(d.spent)}</span></article>
        <article class="card kpi"><span class="kpi-label">Ngân sách sử dụng</span><span class="kpi-value">${pct(used, 1)}</span><div class="bar"><i style="width:${Math.min(used, 1) * 100}%"></i></div><span class="kpi-cap">Còn dư ${vnd(budget - d.spent)}</span></article>
        <article class="card kpi"><span class="kpi-label">KH được chăm sóc</span><span class="kpi-value">${num(d.treated)}</span><span class="kpi-cap">trên ${num(d.population)} KH trong phạm vi</span></article>
      </div>
      <div class="grid-2">
        <div class="card chart-card"><h2>Số khách hàng theo phương án</h2><div class="chart-box"><canvas id="ch-actions" role="img" aria-label="Số khách hàng theo phương án"></canvas></div></div>
        <div class="card"><h2>Cơ cấu sử dụng ngân sách</h2><div class="alloc-list">
          ${acts.map((a) => `<div class="alloc-row"><b>${a.action}</b><div class="bar"><i style="width:${budget ? (a.cost / budget) * 100 : 0}%"></i></div>
            <span class="amt">${vnd(a.cost)}<br><small class="muted">${num(a.customers)} KH × ${num(a.unit_cost)}${a.capacity ? ` · tối đa ${num(a.capacity)}` : ""}</small></span></div>`).join("")}
          <div class="alloc-row"><b>Còn dư</b><div class="bar coral"><i style="width:${budget ? ((budget - d.spent) / budget) * 100 : 0}%"></i></div><span class="amt">${vnd(budget - d.spent)}</span></div>
          <div class="alloc-total"><span>Ngân sách</span><b>${vnd(budget)}</b></div></div></div>
      </div>
      <div class="card table-card"><div class="card-head"><h2>Danh sách phân bổ (sắp theo giá trị kỳ vọng)</h2>
        <div class="downloads"><a class="btn secondary small" href="/api/optimize/export?${q}&fmt=xlsx">Xuất Excel</a>
        <a class="btn secondary small" href="/api/optimize/export?${q}&fmt=csv">Xuất CSV</a>
        <a class="btn secondary small" href="/api/optimize/export?${q}&fmt=json">Cấu hình JSON</a></div></div><div id="opt-table"></div></div>`;
    barChart("ch-actions", d.actions.map((a) => (a.action === "None" ? "Không chăm sóc" : a.action)), d.actions.map((a) => a.customers), (v) => num(v),
      { tooltip: (c) => { const a = d.actions[c.dataIndex]; return [`Số KH: ${num(a.customers)}`, `Chi phí: ${vnd(a.cost)}`]; } });
    renderTable($("#opt-table"), ["CustomerId", "Geography", "Gender", "Age", "Balance", "Churn_Probability", "Customer_Value_Vi", "Phuong_an", "Chi_phi_VND", "Gia_tri_ky_vong"], d.rows, {
      numeric: ["Age", "Balance", "Churn_Probability", "Customer_Value_Vi", "Chi_phi_VND", "Gia_tri_ky_vong"],
      headers: { Churn_Probability: "Xác suất", Customer_Value_Vi: "V (proxy)", Phuong_an: "Phương án", Chi_phi_VND: "Chi phí (VNĐ)", Gia_tri_ky_vong: "Gain (proxy)" },
      fmt: { Balance: (v) => num(v, 2), Churn_Probability: (v) => pct(v), Customer_Value_Vi: (v) => num(v, 2), Chi_phi_VND: (v) => num(v),
        Gia_tri_ky_vong: (v) => num(v, 3), Phuong_an: (v) => (v === "None" ? `<span class="muted">Không</span>` : `<b>${esc(v)}</b>`) },
    });
  } catch (ex) { out.innerHTML = errorCard(`Lỗi giải ILP: ${ex.message}`); }
  finally { busy(btn, false); }
}

// ---------- So sánh kịch bản ----------
const SCEN_OPTIONS = [0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50];
function initScenarios() {
  bindScope();
  $("#scen-chips").innerHTML = SCEN_OPTIONS.map((b) => `<button type="button" data-b="${b}" aria-pressed="${[10, 20, 30, 40, 50].includes(b)}">${b}</button>`).join("");
  $$("#scen-chips button").forEach((b) => b.addEventListener("click", () => b.setAttribute("aria-pressed", b.getAttribute("aria-pressed") !== "true")));
  $("#scen-form").addEventListener("submit", runScenarios);
}

async function runScenarios(e) {
  e.preventDefault();
  const budgets = $$("#scen-chips button[aria-pressed=true]").map((b) => +b.dataset.b);
  const out = $("#scen-out");
  if (!budgets.length) { out.innerHTML = `<div class="card empty">Hãy chọn ít nhất một mốc ngân sách.</div>`; return; }
  const scope = state.scope; const btn = $("#scen-form button[type=submit]"); busy(btn, true);
  out.innerHTML = loadingCard(`Đang giải ${budgets.length} ILP và mô phỏng 30 lượt Random mỗi mốc…`);
  try {
    const d = await postJSON("/api/scenarios", { budgets, scope });
    const rows = d.rows.map((r) => ({ ...r,
      vsHR: r["Highest Risk Priority"] ? (r["ILP Optimization"] / r["Highest Risk Priority"] - 1) * 100 : null,
      vsRand: r["Random Allocation"] ? (r["ILP Optimization"] / r["Random Allocation"] - 1) * 100 : null }));
    out.innerHTML = `<div class="card chart-card" style="margin-top:20px"><h2>Điểm mục tiêu Z theo ngân sách</h2>
        <div class="chart-box tall"><canvas id="ch-scen" role="img" aria-label="Điểm mục tiêu Z theo ngân sách của 4 chiến lược"></canvas></div>
        <p class="legend"><span class="sw teal"></span>ILP (DSS) <span class="sw gold"></span>Heuristic <span class="sw coral"></span>Highest Risk <span class="sw muted"></span>Random (trung bình 30 seed)</p></div>
      <div class="card table-card"><div class="card-head"><h2>Bảng so sánh</h2>
        <a class="btn secondary small" href="/api/scenarios/export?budgets=${budgets.join(",")}&scope=${scope}">Tải bảng CSV</a></div><div id="scen-table"></div></div>`;
    const x = rows.map((r) => num(r["Ngân sách (triệu VNĐ)"]));
    const line = (label, key, color, extra = {}) => ({ label, data: rows.map((r) => r[key]), borderColor: color, backgroundColor: color,
      borderWidth: 2.5, pointRadius: 4, pointHoverRadius: 6, tension: .25, ...extra });
    drawChart("ch-scen", { type: "line",
      data: { labels: x, datasets: [line("ILP (DSS)", "ILP Optimization", C.teal, { borderWidth: 4, pointRadius: 5 }), line("Heuristic", "Heuristic", C.gold),
        line("Highest Risk", "Highest Risk Priority", C.coral), line("Random", "Random Allocation", "#8A9496", { borderDash: [6, 5] })] },
      options: { interaction: { mode: "index", intersect: false },
        scales: { x: axisClean({ title: { display: true, text: "Ngân sách (triệu VNĐ)", color: C.muted } }), y: axisSoft({ beginAtZero: true, ticks: { callback: (v) => num(v) } }) },
        plugins: { tooltip: { callbacks: { title: (i) => `${i[0].label} triệu VNĐ`, label: (c) => `${c.dataset.label}: ${num(c.raw, 2)}` } } } } });
    const f2 = (v) => num(v, 2), fp = (v) => (v == null ? "—" : (v >= 0 ? "+" : "") + nf(1).format(v) + "%");
    renderTable($("#scen-table"), ["Ngân sách (triệu VNĐ)", "ILP Optimization", "Heuristic", "Highest Risk Priority", "Random Allocation", "vsHR", "vsRand", "Certified_Optimal"], rows, {
      numeric: ["Ngân sách (triệu VNĐ)", "ILP Optimization", "Heuristic", "Highest Risk Priority", "Random Allocation", "vsHR", "vsRand"],
      headers: { vsHR: "ILP vs Highest Risk", vsRand: "ILP vs Random", Certified_Optimal: "Chứng nhận tối ưu" },
      fmt: { "Ngân sách (triệu VNĐ)": (v) => num(v), "ILP Optimization": f2, Heuristic: f2, "Highest Risk Priority": f2, "Random Allocation": f2, vsHR: fp, vsRand: fp,
        Certified_Optimal: (v) => (v ? `<span class="badge ok">Có</span>` : `<span class="badge warn">Chưa</span>`) },
    });
  } catch (ex) { out.innerHTML = errorCard(`Lỗi mô phỏng kịch bản: ${ex.message}`); }
  finally { busy(btn, false); }
}

// ---------- SHAP ----------
function initShap() {
  const go = (p) => { state.shapPos = Math.min(Math.max(p, 0), state.shapMax); $("#shap-pos").value = state.shapPos; loadShap(); };
  $("#shap-prev").addEventListener("click", () => go(state.shapPos - 1));
  $("#shap-next").addEventListener("click", () => go(state.shapPos + 1));
  $("#shap-pos").addEventListener("change", (e) => go(parseInt(e.target.value, 10) || 0));
  loadShap(true);
}

async function loadShap(first = false) {
  try {
    const d = await api(`/api/shap?pos=${state.shapPos}`);
    state.shapMax = d.n - 1; $("#shap-pos").max = state.shapMax;
    if (first) {
      $("#shap-disclaimer").innerHTML = `<b>Giới hạn diễn giải SHAP</b>${esc(d.disclaimer)}`;
      barChart("ch-imp", d.importance.map((r) => r.feature), d.importance.map((r) => r.mean_abs), (v) => num(v, 4), { horizontal: true });
    }
    const c = d.customer; let cum = c.base;
    const labels = ["E[f(x)] (giá trị nền)"], data = [[0, c.base]], colors = [C.ink], text = [num(c.base, 3)];
    c.steps.forEach((s) => { labels.push(s.label); data.push([cum, cum + s.value]); cum += s.value; colors.push(s.value >= 0 ? C.coral : C.teal);
      text.push((s.value >= 0 ? "+" : "−") + num(Math.abs(s.value), 3)); });
    labels.push("f(x) (đầu ra mô hình)"); data.push([0, c.output]); colors.push(C.ink); text.push(num(c.output, 3));
    drawChart("ch-wf", { type: "bar",
      data: { labels, datasets: [{ data, backgroundColor: colors, borderRadius: 6, borderSkipped: false, maxBarThickness: 22 }] },
      options: { indexAxis: "y", layout: { padding: { right: 60 } },
        scales: { x: axisSoft({ min: 0, title: { display: true, text: "Xác suất lớp 1 của RF cơ sở", color: C.muted } }), y: axisClean({ ticks: { color: C.ink, font: { size: 11.5 } } }) },
        plugins: { valueLabels: { format: (_v, j) => text[j] }, tooltip: { callbacks: { label: (ctx) => text[ctx.dataIndex] } } } } });
    const cust = c.customer;
    $("#shap-customer").innerHTML = `<div class="card-head"><h2>Khách hàng #${c.pos} trong mẫu · CustomerId ${esc(cust.CustomerId)}</h2>
      <span class="pill ${cust.Exited ? "high" : "safe"}">Thực tế: ${cust.Exited ? "Đã rời bỏ" : "Không rời bỏ"}</span></div>
      <div class="kv">${Object.entries(cust).filter(([k]) => !["CustomerId", "Exited"].includes(k)).map(([k, v]) =>
        `<div><span>${esc(k)}</span><b>${typeof v === "number" ? num(v, Number.isInteger(v) ? 0 : 2) : esc(v)}</b></div>`).join("")}
        <div><span>Đầu ra RF cơ sở</span><b>${num(c.output, 4)}</b></div></div>`;
  } catch (ex) { $("#shap-customer").innerHTML = errorCard(`Không thể tải SHAP: ${ex.message}`); }
}

// ---------- Khởi động ----------
$(".menu-btn").addEventListener("click", () => {
  const open = $(".nav").classList.toggle("open"); $(".menu-btn").setAttribute("aria-expanded", open);
});
window.addEventListener("hashchange", route);
route();

// Báo máy chủ tab còn mở; launch.pyw tự tắt khi không còn ping ~90 giây.
const ping = () => fetch("/api/ping", { cache: "no-store" }).catch(() => {});
ping(); setInterval(ping, 20000);
$("#shutdown-btn").addEventListener("click", async () => {
  if (!confirm("Tắt máy chủ web Churn DSS? Mở lại bằng shortcut khi cần.")) return;
  try { await api("/api/shutdown", { method: "POST", headers: { "X-Churn-DSS": "1" } }); }
  catch (e) { toast(`Không tắt được: ${e.message}`); return; }
  window.removeEventListener("hashchange", route);
  document.body.innerHTML = `<main><div class="card off-screen"><h1>Đã tắt web</h1>
    <p class="muted">Có thể đóng tab này. Mở lại bằng shortcut “Churn DSS” trên Desktop.</p></div></main>`;
});
