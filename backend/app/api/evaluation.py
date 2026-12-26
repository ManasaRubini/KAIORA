"""Development evaluation dashboard API reading ONLY real model_metadata.json files.

Strict honesty guarantee (Addendum Section 14):
- Never invents evaluation metrics.
- Distinguishes train, val, and test (signer-independent vs clip-level).
- Displays `validated` flag prominently so untested prototypes are not misrepresented.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Blueprint, Response, current_app, jsonify

evaluation_bp = Blueprint("evaluation", __name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_ROOT = PROJECT_ROOT / "ml_pipeline" / "models"


def _summarize_split(split_data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not split_data or split_data.get("skipped"):
        return None
    conf_ok = split_data.get("mean_conf_correct")
    conf_err = split_data.get("mean_conf_incorrect")
    conf_gap = (
        round(float(conf_ok) - float(conf_err), 4)
        if isinstance(conf_ok, (int, float)) and isinstance(conf_err, (int, float))
        else None
    )
    return {
        "num_windows": split_data.get("num_windows"),
        "accuracy": split_data.get("accuracy"),
        "precision_macro": split_data.get("precision_macro"),
        "recall_macro": split_data.get("recall_macro"),
        "f1_macro": split_data.get("f1_macro"),
        "f1_weighted": split_data.get("f1_weighted"),
        "mean_conf_correct": conf_ok,
        "mean_conf_incorrect": conf_err,
        "calibration_gap": conf_gap,
        "inference_latency": split_data.get("inference_latency"),
        "labels": split_data.get("labels"),
        "confusion_matrix": split_data.get("confusion_matrix"),
        "per_class": split_data.get("per_class"),
    }


def load_real_model_reports(models_root: Path) -> list[dict[str, Any]]:
    if not models_root.exists():
        return []
    reports: list[dict[str, Any]] = []
    for meta_file in sorted(models_root.rglob("model_metadata.json")):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        metrics = meta.get("metrics") or {}
        test_key = (
            "test_signer_independent"
            if "test_signer_independent" in metrics
            else "test_clip_level"
        )
        train_sum = _summarize_split(metrics.get("train"))
        val_sum = _summarize_split(metrics.get("val"))
        test_sum = _summarize_split(metrics.get(test_key))
        train_test_gap = (
            round(float(train_sum["accuracy"]) - float(test_sum["accuracy"]), 4)
            if train_sum and test_sum
            and isinstance(train_sum.get("accuracy"), (int, float))
            and isinstance(test_sum.get("accuracy"), (int, float))
            else None
        )
        cfg = meta.get("training_config") or {}
        reports.append(
            {
                "model_id": meta.get("model_id"),
                "model_version": meta.get("model_version"),
                "architecture": meta.get("architecture"),
                "created_at_utc": meta.get("created_at_utc"),
                "dataset_ref": meta.get("dataset_ref"),
                "schema_version": (meta.get("input_spec") or {}).get("schema_version"),
                "input_dim": (meta.get("input_spec") or {}).get("input_dim"),
                "window_size": (meta.get("input_spec") or {}).get("window_size"),
                "vocabulary_size": (meta.get("vocabulary") or {}).get("num_classes"),
                "validated": bool(meta.get("validated", False)),
                "evaluation_mode": metrics.get("evaluation_mode", "unspecified"),
                "mask_face": bool(cfg.get("mask_face", False)),
                "augment": bool(cfg.get("augment", False)),
                "hidden_dim": cfg.get("hidden_dim"),
                "train_test_gap": train_test_gap,
                "train": train_sum,
                "val": val_sum,
                "test": test_sum,
            }
        )
    reports.sort(key=lambda r: r.get("created_at_utc") or "", reverse=True)
    return reports


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Kaiora — Model Evaluation Dashboard</title>
<style>
  :root { --bg:#f4f7f7; --card:#fff; --border:#d5e0df; --text:#102a2c; --muted:#4f6466; --accent:#0f766e; }
  body { margin:0; font-family:"Segoe UI",system-ui,sans-serif; background:var(--bg); color:var(--text); padding:24px; }
  .wrap { max-width:1180px; margin:0 auto; display:flex; flex-direction:column; gap:16px; }
  h1 { margin:0; font-size:22px; }
  .notice { background:#fff7ed; border:1px solid #fdba74; color:#9a3412; padding:10px 14px; border-radius:8px; font-size:13px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; overflow-x:auto; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }
  th { background:#eff6f5; font-weight:700; }
  tr.selectable { cursor:pointer; }
  tr.selectable:hover, tr.selected { background:#e6f4f2; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; background:#e2e8f0; color:#1e293b; }
  .badge-warn { background:#fef3c7; color:#92400e; }
  .badge-ok { background:#dcfce7; color:#166534; }
  .cm-table td, .cm-table th { text-align:center; padding:5px 7px; font-size:11px; }
  .cm-diag { background:#ccf0ea; font-weight:700; }
  .cm-err { background:#fee2e2; color:#991b1b; font-weight:700; }
  .muted { color:var(--muted); font-size:12px; }
</style>
</head>
<body>
<main class="wrap">
  <header>
    <h1>Kaiora — Model Performance Dashboard</h1>
    <p class="muted">Offline development dashboard reading real <code>model_metadata.json</code> files directly from <code>ml_pipeline/models/</code>.</p>
  </header>
  <div class="notice">
    <strong>Honest Research Notice:</strong> Only measured development results are shown. <code>clip_level_unverified_signers</code> is NOT verified signer-independent. This dashboard is not proof of real-world reliability.
  </div>
  <section class="card" aria-label="Model comparison table">
    <table id="models-table">
      <thead>
        <tr>
          <th>Model</th><th>Version</th><th>Classes</th><th>Eval Mode</th>
          <th>Train Acc</th><th>Val Acc</th><th>Test Acc</th><th>Macro F1</th>
          <th>Train–Test Gap</th><th>Conf (Ok / Err)</th><th>CPU Latency</th><th>Status</th>
        </tr>
      </thead>
      <tbody><tr><td colspan="12" class="muted">Loading measured reports...</td></tr></tbody>
    </table>
  </section>
  <section class="card" id="cm-section" hidden>
    <h2 id="cm-title" style="margin:0 0 8px;font-size:16px;">Confusion Matrix</h2>
    <div id="cm-container"></div>
  </section>
</main>
<script>
const pct = (v) => (typeof v === "number" ? (v * 100).toFixed(2) + "%" : "—");
const num = (v) => (typeof v === "number" ? v.toFixed(4) : "—");
function renderCM(report) {
  const sec = document.getElementById("cm-section");
  const cont = document.getElementById("cm-container");
  const t = report.test;
  if (!t || !t.confusion_matrix || !t.labels) { sec.hidden = true; return; }
  document.getElementById("cm-title").textContent =
    `${report.architecture.toUpperCase()} v${report.model_version} — Test Confusion Matrix (${report.evaluation_mode})`;
  let html = '<table class="cm-table"><thead><tr><th>True \\ Pred</th>';
  t.labels.forEach(l => { html += `<th>${l}</th>`; });
  html += '</tr></thead><tbody>';
  t.confusion_matrix.forEach((row, i) => {
    html += `<tr><th>${t.labels[i]}</th>`;
    row.forEach((val, j) => {
      const cls = i === j && val > 0 ? "cm-diag" : (i !== j && val > 0 ? "cm-err" : "");
      html += `<td class="${cls}">${val}</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody></table>';
  cont.innerHTML = html;
  sec.hidden = false;
}
fetch("/api/evaluation/models").then(r => r.json()).then(data => {
  const tbody = document.querySelector("#models-table tbody");
  const models = data.models || [];
  if (!models.length) {
    tbody.innerHTML = '<tr><td colspan="12" class="muted">No trained models found under ml_pipeline/models/.</td></tr>';
    return;
  }
  tbody.innerHTML = "";
  models.forEach((m, idx) => {
    const tr = document.createElement("tr");
    tr.className = "selectable";
    const lat = m.test?.inference_latency;
    const confStr = m.test ? `${num(m.test.mean_conf_correct)} / ${num(m.test.mean_conf_incorrect)}` : "—";
    tr.innerHTML = `
      <td><strong>${(m.architecture || "").toUpperCase()}</strong></td>
      <td>${m.model_version || "—"}</td>
      <td>${m.vocabulary_size ?? "—"}</td>
      <td>${m.evaluation_mode}</td>
      <td>${pct(m.train?.accuracy)}</td>
      <td>${pct(m.val?.accuracy)}</td>
      <td><strong>${pct(m.test?.accuracy)}</strong></td>
      <td>${num(m.test?.f1_macro)}</td>
      <td>${pct(m.train_test_gap)}</td>
      <td>${confStr}</td>
      <td>${lat ? lat.mean_ms + " ms (p95 " + lat.p95_ms + ")" : "—"}</td>
      <td><span class="badge ${m.validated ? "badge-ok" : "badge-warn"}">${m.validated ? "Validated" : "Unvalidated"}</span></td>`;
    tr.onclick = () => {
      document.querySelectorAll("#models-table tbody tr").forEach(el => el.classList.remove("selected"));
      tr.classList.add("selected");
      renderCM(m);
    };
    tbody.appendChild(tr);
    if (idx === 0) { tr.click(); }
  });
}).catch(() => {
  document.querySelector("#models-table tbody").innerHTML =
    '<tr><td colspan="12" class="muted">Failed to load /api/evaluation/models.</td></tr>';
});
</script>
</body>
</html>"""


@evaluation_bp.get("/models")
def get_model_reports():
    """Return measured metrics from all local `model_metadata.json` files."""
    models_root = Path(current_app.config.get("MODELS_ROOT", DEFAULT_MODELS_ROOT))
    reports = load_real_model_reports(models_root)
    return jsonify({"models_count": len(reports), "models": reports}), 200


@evaluation_bp.get("/dashboard")
def render_dashboard():
    """Serve the self-contained offline evaluation dashboard HTML page."""
    return Response(_DASHBOARD_HTML, mimetype="text/html", status=200)
