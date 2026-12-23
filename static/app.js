const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let currentClaim = null;

async function api(path, options = {}) {
  const {timeoutMs = 60000, ...fetchOptions} = options;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let response;
  try {
    response = await fetch(path, {...fetchOptions, signal: controller.signal});
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error("Request timed out. The free server may be waking up or OCR is still busy — wait a few seconds and retry, ideally with fewer or smaller documents.");
    }
    throw new Error("Network error: could not reach the server. It may be restarting after a cold start — wait a few seconds and retry.");
  } finally {
    clearTimeout(timer);
  }
  if (!response.ok) {
    let detail = "";
    try {
      const body = await response.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || "");
    } catch {}
    if (!detail) {
      detail = response.status === 502 || response.status === 503 || response.status === 504
        ? "Server is temporarily unavailable (it may be waking up or restarting). Wait a few seconds and retry; if uploading, try one smaller document first."
        : `Request failed with status ${response.status}${response.statusText ? ` (${response.statusText})` : ""}. Please retry.`;
    }
    throw new Error(detail);
  }
  return response.status === 204 ? null : response.json();
}

function errorMessage(error) {
  const message = error && error.message ? String(error.message).trim() : "";
  return `Error: ${message || "Something went wrong. Please wait a few seconds and retry."}`;
}

async function loadHealth() {
  const health = await api("/api/health");
  $("ocrStatus").textContent = health.ocr.available
    ? `Image OCR: local ${health.ocr.engine === "rapidocr_onnx" ? "RapidOCR (ONNX)" : health.ocr.engine} available`
    : "Image OCR: unavailable here — images are flagged, never faked";
}

async function loadDashboard() {
  const data = await api("/api/dashboard");
  const stats = [
    ["Claim folders", data.total_claims], ["Ready for human", data.ready_for_human_decision],
    ["Needs review", data.needs_human_review], ["Incomplete", data.incomplete],
    ["Avg readiness", `${data.average_readiness}/100`]
  ];
  $("stats").innerHTML = stats.map(([label, value]) => `<div class="stat"><b>${esc(value)}</b><span>${esc(label)}</span></div>`).join("");
  const ev = data.evaluation;
  $("evaluation").innerHTML = ev ? [
    ["Classification", ev.document_classification_accuracy], ["Field extraction", ev.field_extraction_accuracy],
    ["Missing precision", ev.missing_detection.precision], ["Missing recall", ev.missing_detection.recall],
    ["Inconsistency precision", ev.inconsistency_detection.precision], ["Inconsistency recall", ev.inconsistency_detection.recall],
    ["Human-review rate", ev.human_review_rate], ["Avg latency", `${ev.average_latency_ms} ms`],
    ...(ev.ocr && ev.ocr.available ? [["OCR field extraction", ev.ocr.field_extraction_accuracy],
      ["OCR mean confidence", ev.ocr.mean_ocr_confidence]] : [])
  ].map(([label, value]) => `<div class="card"><h3>${typeof value === "number" && value <= 1 ? Math.round(value * 100) + "%" : esc(value)}</h3><p>${esc(label)}</p></div>`).join("")
    : "<p>Run <code>python scripts/evaluate.py</code> to generate metrics.</p>";
}

async function loadSamples() {
  const samples = await api("/api/samples");
  $("sampleGrid").innerHTML = samples.map(s => `<article class="card"><h3>${esc(s.title)}</h3><p>${esc(s.description)}</p>
    <button class="button primary" onclick="analyzeSample('${esc(s.id)}')">Analyze sample</button></article>`).join("");
}

async function analyzeSample(id) {
  setMessage("Analyzing synthetic claim folder… (free server may take a while to wake)");
  try {
    const claim = await api(`/api/samples/${id}/analyze`, {method: "POST", timeoutMs: 180000});
    await refresh();
    renderDetail(claim);
    setMessage("Sample analysis complete.");
  } catch (error) { setMessage(errorMessage(error)); }
}

async function loadClaims() {
  const claims = await api("/api/claims");
  $("claimList").innerHTML = claims.length ? claims.map(c => `<div class="claim-row">
    <div><b>${esc(c.title)}</b><br><small>${esc(c.source)} · ${esc(c.status)}</small></div>
    <span><b>${c.readiness_score}/100</b><br><small>readiness</small></span>
    <span class="badge ${esc(c.risk_level)}">${esc(c.risk_level)} risk</span>
    <span>${c.summary.fail} fail · ${c.summary.needs_review} review</span>
    <button class="small-btn" onclick="openClaim('${c.id}')">Open</button>
    <button class="small-btn" onclick="deleteClaim('${c.id}')">Delete</button></div>`).join("")
    : "<p>No claim folders yet. Analyze a sample above.</p>";
}

async function openClaim(id) { renderDetail(await api(`/api/claims/${id}`)); }
async function deleteClaim(id) {
  if (!confirm("Delete this claim folder and its audit log?")) return;
  await api(`/api/claims/${id}`, {method: "DELETE"});
  $("detail").classList.add("hidden");
  await refresh();
}

function renderDetail(claim) {
  currentClaim = claim;
  const detail = $("detail");
  detail.classList.remove("hidden");
  detail.innerHTML = `
    <div class="section-head"><div><h2>${esc(claim.title)}</h2><p>${esc(claim.summary.ai_decision)}</p></div>
      <div class="actions">
        <a class="small-btn" target="_blank" href="/api/claims/${claim.id}/report.html">HTML report</a>
        <a class="small-btn" href="/api/claims/${claim.id}/report.pdf">PDF</a>
        <a class="small-btn" href="/api/claims/${claim.id}/report.json">JSON</a>
      </div></div>
    <div class="score"><div class="ring" style="--score:${claim.readiness_score}"><span>${claim.readiness_score}</span></div>
      <div><span class="badge ${esc(claim.risk_level)}">${esc(claim.risk_level)} risk</span>
      <p><b>Status:</b> ${esc(claim.status)} · ${claim.summary.pass} pass · ${claim.summary.fail} fail · ${claim.summary.needs_review} needs review<br>
      Analysis latency: ${claim.analysis_latency_ms} ms · Folder fingerprint: ${esc(claim.folder_fingerprint)}</p></div></div>

    <h3>Documents</h3>
    <table><tr><th>File</th><th>Classified type</th><th>Confidence</th><th>Extraction</th><th>Signals</th></tr>
    ${claim.documents.map(d => `<tr><td>${esc(d.filename)}</td><td>${esc(d.doc_type_label)}</td><td>${Math.round(d.classification_confidence*100)}%</td>
      <td>${esc(d.extraction_method)}</td><td><small>${esc(d.classification_signals.join(", "))}</small></td></tr>`).join("")}</table>

    <h3>Extracted fields & evidence</h3>
    <table><tr><th>Field</th><th>Value</th><th>Confidence</th><th>Evidence</th><th>Review</th></tr>
    ${claim.fields.map(f => `<tr><td>${esc(f.label)}</td><td><b>${esc(f.corrected_value || f.display_value)}</b><br><small>${esc(f.status)}</small></td>
      <td>${Math.round(f.confidence*100)}%</td><td>${esc(f.evidence.filename)} p.${f.evidence.page}<br><small>${esc(f.evidence.snippet)}</small></td>
      <td><div class="actions"><button class="small-btn" onclick="approveField('${f.id}')">Approve</button>
      <button class="small-btn" onclick="correctField('${f.id}')">Correct</button></div></td></tr>`).join("")}</table>

    <h3>Verification checklist</h3>
    <table><tr><th>Check</th><th>Status</th><th>Reason</th><th>Action</th></tr>
    ${claim.checks.map(c => `<tr><td><b>${esc(c.title)}</b><br><small>${esc(c.category)} · ${esc(c.severity)}</small></td>
      <td><span class="badge ${esc(c.status)}">${esc(c.status)}</span></td><td>${esc(c.reason)}
      ${c.evidence?.length ? `<br><small>${c.evidence.map(e => `${esc(e.filename)} p.${e.page}: ${esc(e.snippet)}`).join("<br>")}</small>` : ""}</td>
      <td>${c.resolved ? "Resolved" : `<button class="small-btn" onclick="resolveCheck('${c.id}')">Resolve</button>`}</td></tr>`).join("")}</table>

    <h3>Reviewer note</h3>
    <form class="note-form" onsubmit="addNote(event)"><input id="noteInput" placeholder="Add reviewer note" required>
      <button class="button primary">Save note</button></form>
    <ul>${(claim.reviewer_notes || []).map(n => `<li><b>${esc(n.reviewer)}:</b> ${esc(n.note)}</li>`).join("")}</ul>
    <h3>Audit log</h3>
    <ul>${(claim.audit_log || []).map(a => `<li>${esc(a.created_at)} — <b>${esc(a.action)}</b>: ${esc(a.details)}</li>`).join("") || "<li>Open the claim again to load the latest audit log.</li>"}</ul>`;
  detail.scrollIntoView({behavior: "smooth"});
}

async function approveField(fieldId) {
  await api(`/api/claims/${currentClaim.id}/fields/${fieldId}`, {method: "PATCH", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action: "approve", note: "Confirmed in UI"})});
  await openClaim(currentClaim.id); await refresh(false);
}
async function correctField(fieldId) {
  const value = prompt("Enter corrected value:");
  if (!value) return;
  await api(`/api/claims/${currentClaim.id}/fields/${fieldId}`, {method: "PATCH", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action: "correct", corrected_value: value, note: "Corrected in UI"})});
  await openClaim(currentClaim.id); await refresh(false);
}
async function resolveCheck(checkId) {
  const note = prompt("Resolution note:", "Reviewed by human") || "";
  await api(`/api/claims/${currentClaim.id}/checks/${checkId}/resolve`, {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({note})});
  await openClaim(currentClaim.id); await refresh(false);
}
async function addNote(event) {
  event.preventDefault();
  await api(`/api/claims/${currentClaim.id}/notes`, {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({note: $("noteInput").value, reviewer: "Bashir demo reviewer"})});
  await openClaim(currentClaim.id);
}

function setMessage(text) { $("message").textContent = text; }
async function refresh(loadDetail = true) { await Promise.all([loadDashboard(), loadClaims()]); }

$("fileInput").addEventListener("change", e => {
  $("fileSummary").textContent = e.target.files.length ? `${e.target.files.length} file(s) selected` : "No files selected";
});
$("uploadForm").addEventListener("submit", async e => {
  e.preventDefault();
  const files = $("fileInput").files;
  if (!files.length) return setMessage("Choose at least one document.");
  const form = new FormData();
  [...files].forEach(file => form.append("files", file));
  setMessage("Verifying documents… OCR on the free server can take a minute or more for the first document; please keep this tab open.");
  try {
    const claim = await api(`/api/claims/analyze?title=${encodeURIComponent($("titleInput").value)}`, {method: "POST", body: form, timeoutMs: 300000});
    await refresh(); renderDetail(claim); setMessage("Verification complete.");
  } catch (error) { setMessage(errorMessage(error)); }
});
$("refreshBtn").addEventListener("click", refresh);

Promise.all([loadHealth(), loadSamples(), refresh()]).catch(error => setMessage(errorMessage(error)));
