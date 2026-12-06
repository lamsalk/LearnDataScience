/* Loan Risk Studio — front end for the Loan Default Prediction API.
   Plain JavaScript, no build step: FastAPI serves this file from app/static/. */

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const fmt = (n) => Number(n).toLocaleString("en-US");

const FIELDS = [
  "person_age", "person_income", "person_home_ownership", "person_emp_length", "loan_intent",
  "loan_grade", "loan_amnt", "loan_int_rate", "loan_percent_income",
  "cb_person_default_on_file", "cb_person_cred_hist_length",
];
const NUMERIC = new Set(["person_age", "person_income", "person_emp_length", "loan_amnt",
  "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length"]);
const OPTIONAL = new Set(["person_emp_length", "loan_int_rate", "loan_percent_income"]);
const ALLOWED = {
  person_home_ownership: ["RENT", "OWN", "MORTGAGE", "OTHER"],
  loan_intent: ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"],
  loan_grade: ["A", "B", "C", "D", "E", "F", "G"],
  cb_person_default_on_file: ["Y", "N"],
};
const RANGES = {
  person_age: [18, 100], person_income: [0.01, Infinity], person_emp_length: [0, 60],
  loan_amnt: [0.01, Infinity], loan_int_rate: [0.01, 40], loan_percent_income: [0, 5],
  cb_person_cred_hist_length: [0, 60],
};
const LABELS = {
  RENT: "Rent", OWN: "Own", MORTGAGE: "Mortgage", OTHER: "Other", EDUCATION: "Education",
  MEDICAL: "Medical", VENTURE: "Venture", PERSONAL: "Personal",
  DEBTCONSOLIDATION: "Debt consolidation", HOMEIMPROVEMENT: "Home improvement",
};
const PRESETS = {
  low: { person_age: 42, person_income: 95000, person_home_ownership: "MORTGAGE", person_emp_length: 12,
    loan_intent: "EDUCATION", loan_grade: "A", loan_amnt: 8000, loan_int_rate: 7.5,
    cb_person_default_on_file: "N", cb_person_cred_hist_length: 14 },
  high: { person_age: 24, person_income: 32000, person_home_ownership: "RENT", person_emp_length: 1,
    loan_intent: "MEDICAL", loan_grade: "D", loan_amnt: 12000, loan_int_rate: 15.6,
    cb_person_default_on_file: "Y", cb_person_cred_hist_length: 3 },
};

let REF = null;        // historical default rates (reference.json)
let THRESHOLD = 0.155; // replaced by the value from /model-info

async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : {});
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d) => `${d.loc.slice(-1)[0]}: ${d.msg}`).join("; ")
      : data.detail || res.statusText;
    throw new Error(detail);
  }
  return data;
}

/* ---------------- tabs ---------------- */
function showTab(name) {
  $$(".tab[data-tab]").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
  hidePopover();
  if (name === "insights") loadInsights();
  window.scrollTo({ top: 0, behavior: "smooth" });
}
$$(".tab[data-tab]").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
document.addEventListener("click", (e) => {
  const a = e.target.closest("[data-goto]");
  if (a) { e.preventDefault(); showTab(a.dataset.goto); }
});

/* ---------------- status ---------------- */
async function checkHealth() {
  const el = $("#status");
  try {
    const h = await api("/health");
    const info = await api("/model-info");
    THRESHOLD = info.threshold;
    el.className = "status " + (h.model_loaded ? "ok" : "err");
    $(".status-text", el).textContent = h.model_loaded ? `Model ready · AUC ${info.test_roc_auc ?? "–"}` : "Model not loaded";
  } catch (e) {
    el.className = "status err";
    $(".status-text", el).textContent = "API unavailable";
  }
}

/* ---------------- single assessment ---------------- */
const form = $("#loan-form");

function setupSeg(segId, inputName) {
  const seg = $("#" + segId), input = form.elements[inputName];
  seg.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    setSeg(segId, inputName, b.dataset.v); scheduleScore();
  });
  return input;
}
function setSeg(segId, inputName, v) {
  form.elements[inputName].value = v;
  $$("#" + segId + " button").forEach((x) => x.classList.toggle("on", x.dataset.v === v));
}
setupSeg("grade-seg", "loan_grade");
setupSeg("default-seg", "cb_person_default_on_file");

function fillForm(values) {
  for (const [k, v] of Object.entries(values)) {
    if (k === "loan_grade") setSeg("grade-seg", k, v);
    else if (k === "cb_person_default_on_file") setSeg("default-seg", k, v);
    else if (form.elements[k]) form.elements[k].value = v;
  }
  scheduleScore(0);
}
$$("[data-preset]").forEach((b) => b.addEventListener("click", () => fillForm(PRESETS[b.dataset.preset])));

function readForm() {
  const out = {}, errors = [];
  for (const f of FIELDS) {
    if (f === "loan_percent_income") continue;
    const el = form.elements[f];
    let v = el.value.trim();
    el.classList?.remove("invalid");
    if (v === "") {
      if (OPTIONAL.has(f)) { out[f] = null; continue; }
      errors.push(f); el.classList?.add("invalid"); continue;
    }
    if (NUMERIC.has(f)) {
      v = Number(v);
      const [lo, hi] = RANGES[f];
      if (Number.isNaN(v) || v < lo || v > hi) { errors.push(f); el.classList?.add("invalid"); continue; }
    }
    out[f] = v;
  }
  if (!errors.length) out.loan_percent_income = Math.round((out.loan_amnt / out.person_income) * 100) / 100;
  return { data: out, errors };
}

function updateRatio() {
  const a = Number(form.elements.loan_amnt.value), i = Number(form.elements.person_income.value);
  $("#ratio").innerHTML = a > 0 && i > 0
    ? `Loan is <b>${pct(a / i, 0)}</b> of annual income${REF ? ` (typical: ${pct(REF.median_loan_percent_income, 0)})` : ""}`
    : "Loan is <b>–</b> of annual income";
  $("#ratio").appendChild(infoButton("loan_percent_income"));
}

let timer = null, seq = 0;
function scheduleScore(delay = 300) {
  updateRatio();
  clearTimeout(timer);
  timer = setTimeout(score, delay);
}
form.addEventListener("input", () => scheduleScore());

async function score() {
  const { data, errors } = readForm();
  const errBox = $("#form-error");
  if (errors.length) {
    const missing = errors.map((e) => e.replaceAll("_", " ")).join(", ");
    errBox.hidden = false; errBox.textContent = `Check these fields: ${missing}`;
    if (Object.keys(data).length < 3) errBox.hidden = true; // still empty, don't nag
    return;
  }
  errBox.hidden = true;
  const my = ++seq;
  try {
    const r = await api("/predict", data);
    if (my === seq) renderResult(r, data);
  } catch (e) {
    errBox.hidden = false; errBox.textContent = e.message;
  }
}

function riskColor(p) {
  return p < THRESHOLD ? "var(--good)" : p < 0.6 ? "var(--warn)" : "var(--bad)";
}

function renderResult(r, d) {
  const p = r.default_probability;
  $("#prob").textContent = pct(p);
  const fill = $("#g-fill");
  fill.style.strokeDashoffset = 283 * (1 - p);
  fill.style.stroke = riskColor(p);
  $("#g-thr").setAttribute("transform", `rotate(${-90 + 180 * r.threshold_used} 110 115)`);
  const dec = $("#decision");
  const flagged = r.predicted_default;
  dec.className = "decision " + (flagged ? "review" : "approve");
  dec.textContent = flagged ? "Flag for manual review" : "Approve";
  $("#band").textContent = r.risk_band;
  $("#thr").textContent = pct(r.threshold_used);
  $("#explain").innerHTML = flagged
    ? `The estimated default probability of <b>${pct(p)}</b> is above the <b>${pct(r.threshold_used)}</b> review threshold. ` +
      `The threshold is set low on purpose: a missed default is assumed to cost 5× as much as reviewing a good applicant.`
    : `The estimated default probability of <b>${pct(p)}</b> is below the <b>${pct(r.threshold_used)}</b> review threshold, ` +
      `so the model would approve this application.`;
  renderContext(d);
}

function renderContext(d) {
  if (!REF) return;
  const avg = REF.overall_default_rate;
  const rows = [
    ["Loan grade", d.loan_grade, REF.loan_grade[d.loan_grade]],
    ["Home ownership", LABELS[d.person_home_ownership], REF.person_home_ownership[d.person_home_ownership]],
    ["Loan purpose", LABELS[d.loan_intent], REF.loan_intent[d.loan_intent]],
    ["Previous default", d.cb_person_default_on_file === "Y" ? "Yes" : "No", REF.cb_person_default_on_file[d.cb_person_default_on_file]],
  ];
  $("#context").innerHTML = rows.map(([lbl, val, rate]) => `
    <div class="ctx">
      <div class="lbl">${lbl}<b>${val}</b></div>
      <div class="track" title="Historical default rate ${pct(rate)}; dark line = overall average ${pct(avg)}">
        <div class="fill" style="width:${rate * 100}%;background:${rate > avg ? "var(--bad)" : "var(--good)"};opacity:.75"></div>
        <div class="avg" style="left:${avg * 100}%"></div>
      </div>
      <div class="val">${pct(rate, 0)}</div>
    </div>`).join("") +
    `<div class="footnote">Dark line = overall default rate (${pct(avg, 1)}).</div>`;
}

/* ---------------- batch scoring ---------------- */
let batchRows = [], sortKey = null, sortDir = 1;

function parseCSV(text) {
  const rows = []; let row = [], cur = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"' && text[i + 1] === '"') { cur += '"'; i++; }
      else if (c === '"') q = false;
      else cur += c;
    } else if (c === '"') q = true;
    else if (c === ",") { row.push(cur); cur = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(cur); cur = "";
      if (row.some((x) => x !== "")) rows.push(row);
      row = [];
    } else cur += c;
  }
  row.push(cur); if (row.some((x) => x !== "")) rows.push(row);
  const header = rows.shift().map((h) => h.trim());
  return { header, records: rows.map((r) => Object.fromEntries(header.map((h, i) => [h, (r[i] ?? "").trim()]))) };
}

function validateRecord(rec) {
  const out = {}, problems = [];
  for (const f of FIELDS) {
    let v = rec[f];
    if (v === undefined || v === "" || v === null) {
      if (OPTIONAL.has(f)) { out[f] = null; continue; }
      problems.push(`${f} missing`); continue;
    }
    if (NUMERIC.has(f)) {
      v = Number(v);
      const [lo, hi] = RANGES[f];
      if (Number.isNaN(v) || v < lo || v > hi) { problems.push(`${f} out of range`); continue; }
    } else {
      v = String(v).toUpperCase();
      if (!ALLOWED[f].includes(v)) { problems.push(`${f} invalid`); continue; }
    }
    out[f] = v;
  }
  return { payload: out, problems };
}

async function scoreCSV(text) {
  const errBox = $("#batch-error"); errBox.hidden = true;
  let parsed;
  try { parsed = parseCSV(text); } catch { errBox.hidden = false; errBox.textContent = "Could not read the CSV file."; return; }
  const missingCols = FIELDS.filter((f) => !OPTIONAL.has(f) && !parsed.header.includes(f));
  if (missingCols.length) {
    errBox.hidden = false; errBox.textContent = `Missing columns: ${missingCols.join(", ")}`; return;
  }
  if (parsed.records.length > 5000) {
    errBox.hidden = false; errBox.textContent = "Please upload at most 5,000 rows at a time."; return;
  }
  const rows = parsed.records.map((rec, i) => ({
    id: rec.application_id || `Row ${i + 1}`, rec, ...validateRecord(rec),
  }));
  const valid = rows.filter((r) => !r.problems.length);
  try {
    for (let i = 0; i < valid.length; i += 1000) {
      const chunk = valid.slice(i, i + 1000);
      const res = await api("/predict/batch", { applications: chunk.map((r) => r.payload) });
      res.predictions.forEach((p, j) => { chunk[j].pred = p; });
    }
  } catch (e) { errBox.hidden = false; errBox.textContent = e.message; return; }
  batchRows = rows; sortKey = "prob"; sortDir = -1;
  renderBatch();
}

function renderBatch() {
  const scored = batchRows.filter((r) => r.pred);
  const flagged = scored.filter((r) => r.pred.predicted_default);
  const invalid = batchRows.length - scored.length;
  const avgP = scored.reduce((s, r) => s + r.pred.default_probability, 0) / (scored.length || 1);
  $("#batch-summary").hidden = false;
  $("#batch-summary").innerHTML = [
    ["Applications", fmt(batchRows.length), invalid ? `${invalid} could not be scored` : "all scored"],
    ["Approve", fmt(scored.length - flagged.length), pct((scored.length - flagged.length) / (scored.length || 1), 0) + " of scored"],
    ["Flag for review", fmt(flagged.length), pct(flagged.length / (scored.length || 1), 0) + " of scored"],
    ["Average risk", pct(avgP), "mean default probability"],
  ].map(([l, v, s]) => `<div class="kpi"><div class="k-label">${l}</div><div class="k-val">${v}</div><div class="k-sub">${s}</div></div>`).join("");

  const cols = [
    ["id", "ID"], ["prob", "Default prob."], ["decision", "Decision"], ["band", "Risk band"],
    ["loan_grade", "Grade"], ["person_income", "Income"], ["loan_amnt", "Loan"],
    ["loan_intent", "Purpose"], ["person_home_ownership", "Home"],
  ];
  const key = (r, k) => k === "prob" ? (r.pred ? r.pred.default_probability : -1)
    : k === "decision" ? (r.pred ? r.pred.decision : "zz") : k === "band" ? (r.pred?.risk_band ?? "")
    : k === "id" ? r.id : NUMERIC.has(k) ? Number(r.rec[k]) : r.rec[k];
  let rows = [...batchRows];
  if ($("#flag-only").checked) rows = rows.filter((r) => r.pred?.predicted_default);
  rows.sort((a, b) => (key(a, sortKey) > key(b, sortKey) ? 1 : key(a, sortKey) < key(b, sortKey) ? -1 : 0) * sortDir);

  const table = $("#batch-table");
  table.innerHTML = `<thead><tr>${cols.map(([k, l]) =>
    `<th data-k="${k}">${l}${sortKey === k ? (sortDir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead><tbody>` +
    rows.map((r) => {
      const p = r.pred;
      const probCell = p
        ? `<span class="pbar"><i style="width:${p.default_probability * 100}%;background:${riskColor(p.default_probability)}"></i></span>${pct(p.default_probability)}`
        : "–";
      const decCell = p
        ? `<span class="tag ${p.predicted_default ? "review" : "approve"}">${p.predicted_default ? "Review" : "Approve"}</span>`
        : `<span class="tag invalid" title="${r.problems.join("; ")}">Invalid: ${r.problems[0]}</span>`;
      return `<tr class="${p?.predicted_default ? "flagged" : ""}">
        <td>${r.id}</td><td class="num">${probCell}</td><td>${decCell}</td><td>${p ? p.risk_band : "–"}</td>
        <td>${r.rec.loan_grade ?? ""}</td><td class="num">${r.rec.person_income ? fmt(r.rec.person_income) : ""}</td>
        <td class="num">${r.rec.loan_amnt ? fmt(r.rec.loan_amnt) : ""}</td>
        <td>${LABELS[r.rec.loan_intent] ?? r.rec.loan_intent ?? ""}</td><td>${LABELS[r.rec.person_home_ownership] ?? r.rec.person_home_ownership ?? ""}</td>
      </tr>`;
    }).join("") + "</tbody>";
  $$("th", table).forEach((th) => th.addEventListener("click", () => {
    const k = th.dataset.k;
    sortDir = sortKey === k ? -sortDir : (k === "prob" ? -1 : 1); sortKey = k; renderBatch();
  }));
  $("#batch-table-wrap").hidden = false;
  $("#batch-empty").hidden = true;
}

function downloadResults() {
  const header = ["application_id", ...FIELDS, "default_probability", "decision", "risk_band", "threshold_used", "error"];
  const esc = (v) => (v === null || v === undefined ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replaceAll('"', '""')}"` : v);
  const lines = [header.join(",")].concat(batchRows.map((r) => [
    r.id, ...FIELDS.map((f) => r.rec[f]), r.pred?.default_probability, r.pred?.decision,
    r.pred?.risk_band, r.pred?.threshold_used, r.problems.join("; "),
  ].map(esc).join(",")));
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "loan_risk_scores.csv" });
  a.click(); URL.revokeObjectURL(a.href);
}

$("#csv-file").addEventListener("change", async (e) => {
  const f = e.target.files[0]; if (!f) return;
  scoreCSV(await f.text()); e.target.value = "";
});
$("#sample-btn").addEventListener("click", async () => scoreCSV(await (await fetch("/static/sample_applications.csv")).text()));
$("#flag-only").addEventListener("change", renderBatch);
$("#download-btn").addEventListener("click", downloadResults);

/* ---------------- insights ---------------- */
let insights = null, cmMode = "tuned";

async function loadInsights() {
  if (insights) return;
  try { insights = await api("/model-metrics"); } catch (e) {
    $("#insights-kpis").innerHTML = `<div class="error">${e.message}</div>`; return;
  }
  const m = insights, t = m.test_at_threshold, h = m.test_at_0_5;
  $("#insights-kpis").innerHTML = [
    ["Test ROC-AUC", t.roc_auc.toFixed(3), "ranking quality (1.0 = perfect)"],
    ["Defaults caught", pct(t.recall), `recall at threshold ${m.threshold}`],
    ["Precision", pct(t.precision), "of flagged applicants who defaulted"],
    ["Missed defaults", fmt(t.fn), `down from ${fmt(h.fn)} at threshold 0.5`],
  ].map(([l, v, s]) => `<div class="kpi"><div class="k-label">${l}</div><div class="k-val">${v}</div><div class="k-sub">${s}</div></div>`).join("");

  const cv = m.cv_comparison.filter((r) => !r.model.startsWith("Baseline")).sort((a, b) => b.roc_auc_mean - a.roc_auc_mean);
  const lo = 0.5;
  $("#cv-bars").innerHTML = cv.map((r, i) => `
    <div class="bar" title="± ${r.roc_auc_std.toFixed(3)} across folds; PR-AUC ${r.pr_auc_mean.toFixed(3)}">
      <div class="name ${i === 0 ? "hl" : ""}">${r.model}</div>
      <div class="t"><i class="${i === 0 ? "hl" : ""}" style="width:${((r.roc_auc_mean - lo) / (1 - lo)) * 100}%"></i></div>
      <div class="v">${r.roc_auc_mean.toFixed(3)}</div>
    </div>`).join("") + `<div class="footnote">Scale starts at 0.5 (random guessing). The always-"repaid" baseline scores 0.500.</div>`;

  const fi = m.feature_importance, max = Math.max(...fi.map((r) => r.importance_mean));
  $("#fi-bars").innerHTML = fi.map((r, i) => `
    <div class="bar">
      <div class="name ${i < 5 ? "hl" : ""}">${r.feature}</div>
      <div class="t"><i class="${i < 5 ? "hl" : ""}" style="width:${Math.max(0, r.importance_mean / max) * 100}%"></i></div>
      <div class="v">${Math.max(0, r.importance_mean).toFixed(3)}</div>
    </div>`).join("") + `<div class="footnote">Drop in test ROC-AUC when the feature is randomly shuffled.</div>`;

  renderCM();
  const c = m.cost_assumption;
  const cost = (r) => (c.false_negative * r.fn + c.false_positive * r.fp) / (r.tn + r.fp + r.fn + r.tp);
  $("#cost-text").innerHTML = `Approving a borrower who later defaults loses much of the loan, while flagging a good borrower only costs a review or lost interest. ` +
    `Assuming a missed default costs <b>${c.false_negative}×</b> a false alarm, the threshold that minimises expected cost is <b>${m.threshold}</b>.`;
  const box = (title, r, thr, best) => `<div class="box ${best ? "best" : ""}"><h4>${title}</h4>
    <div>Threshold <b>${thr}</b></div><div>Defaults caught <b>${pct(r.recall)}</b></div>
    <div>Missed defaults <b>${fmt(r.fn)}</b></div><div>False alarms <b>${fmt(r.fp)}</b></div>
    <div>Cost / application <b>${cost(r).toFixed(3)}</b></div></div>`;
  $("#cost-compare").innerHTML = box("Default 0.5", h, "0.50", false) + box("Cost-optimal (used)", t, m.threshold, true);
  $("#trained-at").textContent = `Model trained ${new Date(m.trained_at).toLocaleString()} on ${fmt(m.data.train_rows)} loans; evaluated on ${fmt(m.data.test_rows)} held-out loans.`;
}

function renderCM() {
  const r = cmMode === "tuned" ? insights.test_at_threshold : insights.test_at_0_5;
  $("#cm-label").textContent = `test set, threshold ${cmMode === "tuned" ? insights.threshold : "0.50"}`;
  $("#cm").innerHTML = `
    <div></div><div class="h">Predicted: repaid</div><div class="h">Predicted: default</div>
    <div class="h">Actual: repaid</div>
    <div class="c ok"><b>${fmt(r.tn)}</b><span>correctly approved</span></div>
    <div class="c no"><b>${fmt(r.fp)}</b><span>false alarms</span></div>
    <div class="h">Actual: default</div>
    <div class="c no"><b>${fmt(r.fn)}</b><span>missed defaults</span></div>
    <div class="c ok"><b>${fmt(r.tp)}</b><span>defaults caught</span></div>`;
}
$("#cm-seg").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b || !insights) return;
  cmMode = b.dataset.v;
  $$("#cm-seg button").forEach((x) => x.classList.toggle("on", x === b));
  renderCM();
});

/* ---------------- parameter help ---------------- */
const AVG = 0.2187;

function miniBars(p) {
  const max = Math.max(...p.bins.map((b) => b[1]), AVG) * 1.15;
  return `<div class="minibars">
    <div class="avgline" style="bottom:${18 + Math.round((AVG / max) * 46)}px" title="Overall default rate ${pct(AVG)}"></div>
    ${p.bins.map(([name, r]) => `<div class="mb" title="${name}: ${pct(r)} defaulted">
      <em>${pct(r, 0)}</em>
      <i style="height:${Math.round((r / max) * 46)}px;background:${r > AVG ? "#f87171" : "#34d399"}"></i>
      <small>${name}</small></div>`).join("")}
  </div>`;
}

function statusPill(p) {
  return p.computed ? '<span class="pill auto">Auto</span>'
    : p.required ? '<span class="pill req">Required</span>' : '<span class="pill opt-pill">Optional</span>';
}

function infoButton(key) {
  const b = document.createElement("button");
  b.type = "button"; b.className = "info"; b.dataset.help = key; b.textContent = "i";
  b.setAttribute("aria-label", `About ${PARAM_BY_KEY[key].label}`);
  return b;
}

function injectHelp() {
  for (const p of PARAMS) {
    if (p.computed) {
      continue; // the ratio box gets its button in updateRatio()
    }
    const el = form.elements[p.key]; if (!el) continue;
    const label = el.closest("label");
    let head = $(".lt", label);
    if (!head) {
      head = document.createElement("span"); head.className = "lt";
      while (label.firstChild && label.firstChild.nodeType === Node.TEXT_NODE) head.appendChild(label.firstChild);
      label.prepend(head);
    }
    head.appendChild(infoButton(p.key));
    const hint = document.createElement("span");
    hint.className = "field-help"; hint.textContent = `Typical: ${p.typical}`;
    label.appendChild(hint);
  }
}

const pop = () => $("#popover");
function hidePopover() {
  pop().hidden = true;
  $$(".info.open").forEach((b) => b.classList.remove("open"));
}
function showPopover(btn) {
  const p = PARAM_BY_KEY[btn.dataset.help];
  const el = pop();
  if (!el.hidden && btn.classList.contains("open")) { hidePopover(); return; }
  hidePopover();
  el.innerHTML = `<button class="close" aria-label="Close">×</button>
    <h4>${p.label} ${statusPill(p)}</h4>
    <p>${p.what}</p>
    <dl><dt>Accepted</dt><dd>${p.allowed}</dd><dt>Typical</dt><dd>${p.typical}</dd></dl>
    ${miniBars(p)}
    <p>${p.effect}</p>
    ${p.tip ? `<p class="tipline" style="color:var(--warn)">${p.tip}</p>` : ""}
    <p><a href="#" data-goto="guide">Open the full field guide →</a></p>`;
  el.hidden = false; btn.classList.add("open");
  const r = btn.getBoundingClientRect(), w = el.offsetWidth;
  let left = r.left + window.scrollX - 20;
  left = Math.max(12, Math.min(left, window.scrollX + document.documentElement.clientWidth - w - 12));
  el.style.left = left + "px";
  el.style.top = r.bottom + window.scrollY + 8 + "px";
}
document.addEventListener("click", (e) => {
  const b = e.target.closest(".info[data-help]");
  if (b) { e.preventDefault(); showPopover(b); return; }
  if (e.target.closest(".popover .close") || !e.target.closest(".popover")) hidePopover();
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape") hidePopover(); });

function renderGuide() {
  const groups = [...new Set(PARAMS.map((p) => p.group))];
  $("#guide-list").innerHTML = groups.map((g) => `
    <div class="guide-group">${g}</div>
    <div class="guide-grid">${PARAMS.filter((p) => p.group === g).map((p) => `
      <div class="pcard" id="guide-${p.key}">
        <h4>${p.label} ${statusPill(p)}</h4>
        <code>${p.key}</code>
        <p class="what">${p.what}</p>
        <dl>
          <dt>Type</dt><dd>${p.type}</dd>
          <dt>Accepted</dt><dd>${p.allowed}</dd>
          <dt>Typical</dt><dd>${p.typical}</dd>
        </dl>
        ${miniBars(p)}
        <div class="effect"><b>Relation to default:</b> ${p.effect}</div>
        ${p.tip ? `<div class="tipline">${p.tip}</div>` : ""}
      </div>`).join("")}
    </div>`).join("");
}

/* ---------------- start ---------------- */
(async function init() {
  injectHelp();
  renderGuide();
  try { REF = await (await fetch("/static/reference.json")).json(); } catch { REF = null; }
  await checkHealth();
  fillForm(PRESETS.high);
})();
