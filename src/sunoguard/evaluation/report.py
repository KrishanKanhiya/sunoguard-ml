"""Automatic Markdown and HTML evaluation report generator."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_No records._\n"
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines) + "\n"


def _fmt(val: Any, digits: int = 4) -> str:
    if isinstance(val, float):
        return f"{val:.{digits}f}" if val == val else "NaN"
    return str(val)


def generate_report(eval_results: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Render evaluation_report.md and evaluation_report.html from evaluation_results."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "evaluation_report.md"
    html_path = out_dir / "evaluation_report.html"

    overall = eval_results.get("aggregates", {}).get("overall", {})
    per_type = eval_results.get("aggregates", {}).get("per_machine_type", {})

    group_rows = [
        [
            r["machine_type"],
            r["machine_id"],
            r["snr_db"],
            r["n_normal"],
            r["n_abnormal"],
            _fmt(r["roc_auc"]),
            _fmt(r["partial_auc"]),
            _fmt(r["average_precision"]),
            _fmt(r["precision"]),
            _fmt(r["recall"]),
            _fmt(r["f1"]),
            _fmt(r["fpr"]),
            _fmt(r["fnr"]),
        ]
        for r in eval_results.get("per_group_metrics", [])
    ]

    type_rows = [
        [
            m_type,
            _fmt(vals["roc_auc_arith_mean"]),
            _fmt(vals["roc_auc_harm_mean"]),
            _fmt(vals["pauc_arith_mean"]),
            _fmt(vals["pauc_harm_mean"]),
            _fmt(vals["ap_arith_mean"]),
            _fmt(vals["f1_arith_mean"]),
        ]
        for m_type, vals in per_type.items()
    ]

    fp_rows = [
        [
            f["scope"],
            f["parameters"],
            _fmt(f["checkpoint_size_mb"], 3),
            _fmt(f["cpu_latency_10s_median_ms"], 2),
            _fmt(f["cpu_latency_10s_p95_ms"], 2),
        ]
        for f in eval_results.get("footprints", [])
    ]

    phone_rows = [
        [
            p["scope"],
            _fmt(p["auc_clean"]),
            _fmt(p["auc_phone"]),
            _fmt(p["auc_delta"]),
            _fmt(p["fpr_clean"]),
            _fmt(p["fpr_phone"]),
            f"{p['normal_score_drift_pct']}%",
        ]
        for p in eval_results.get("phone_stress", [])
    ]

    cross_snr_rows = [
        [
            c["train_snr_regime"],
            c["test_snr_db"],
            c["scope"],
            _fmt(c["roc_auc"]),
            _fmt(c["partial_auc"]),
            _fmt(c["average_precision"]),
            _fmt(c["f1"]),
        ]
        for c in eval_results.get("cross_snr_study", [])
    ]

    ablation_rows = [
        [
            a["ablation"],
            a["model_type"],
            a["representation"],
            a["augmentation"],
            a["scoring"],
            _fmt(a["mean_roc_auc"]),
            _fmt(a["mean_pauc"]),
        ]
        for a in eval_results.get("ablations", [])
    ]

    plots = eval_results.get("plots", {})
    failure_lines = "\n".join(
        f"- **{f['scope']}** ({f['kind']}): `{f['path']}` | score=`{f['score']:.4f}` "
        f"(threshold=`{f['threshold']:.4f}`) -> `{Path(f['png_path']).name}`"
        for f in eval_results.get("worst_failures", [])
    ) or "_No false positives or false negatives recorded at calibrated threshold._"

    m_type_val = eval_results.get("model_type")
    gran_val = eval_results.get("granularity")
    group_headers = [
        "Type",
        "ID",
        "SNR",
        "N_norm",
        "N_abn",
        "AUC",
        "pAUC",
        "AP",
        "Prec",
        "Rec",
        "F1",
        "FPR",
        "FNR",
    ]
    phone_headers = [
        "Scope",
        "AUC Clean",
        "AUC Phone",
        "AUC Delta",
        "FPR Clean",
        "FPR Phone",
        "Normal Score Drift",
    ]

    md_content = f"""# SunoGuard AI — Evaluation Report

**Model Type:** `{m_type_val}` | **Granularity:** `{gran_val}`

## 1. Overall Summary
- **ROC-AUC (Arithmetic Mean):** {_fmt(overall.get("roc_auc_arith_mean", float("nan")))}
- **ROC-AUC (Harmonic Mean):** {_fmt(overall.get("roc_auc_harm_mean", float("nan")))}
- **pAUC @ FPR<=0.1 (Arithmetic Mean):** {_fmt(overall.get("pauc_arith_mean", float("nan")))}
- **pAUC @ FPR<=0.1 (Harmonic Mean):** {_fmt(overall.get("pauc_harm_mean", float("nan")))}
- **Average Precision (Mean):** {_fmt(overall.get("ap_arith_mean", float("nan")))}
- **F1 at Calibrated Threshold (Mean):** {_fmt(overall.get("f1_arith_mean", float("nan")))}

## 2. Per-Machine-Type Aggregates
{_md_table(
    ["Machine Type", "AUC (Arith)", "AUC (Harm)", "pAUC (Arith)", "pAUC (Harm)", "AP", "F1"],
    type_rows,
)}

## 3. Per-(Machine Type, ID, SNR) Metrics
{_md_table(group_headers, group_rows)}

## 4. Model Size, Parameters & CPU Latency (10s Clip)
{_md_table(
    ["Scope", "Parameters", "Checkpoint (MB)", "CPU Median (ms)", "CPU p95 (ms)"],
    fp_rows,
)}

## 5. Smartphone-Domain Stress Test
{_md_table(phone_headers, phone_rows)}

## 6. Cross-SNR Robustness Study
{_md_table(
    ["Train Regime", "Test SNR", "Scope", "AUC", "pAUC", "AP", "F1"],
    cross_snr_rows,
)}

## 7. Ablations
{_md_table(
    ["Variant", "Model", "Repr", "Aug", "Scoring", "Mean AUC", "Mean pAUC"],
    ablation_rows,
)}

## 8. Diagnostic Figures & Worst-Case Failures
- ROC Curves: `{Path(plots.get("roc_curves", "")).name}`
- Score Histograms: `{Path(plots.get("score_histograms", "")).name}`
- Confusion Matrix: `{Path(plots.get("confusion_matrix", "")).name}`

{failure_lines}

## 9. Limitations & Recommended On-Site Calibration
> **Important Domain Transfer Notice:**
> MIMII is a laboratory/factory-recorded benchmark captured with a fixed 8-channel
> microphone array at 16 kHz with synthetically mixed factory background noise
> (-6, 0, +6 dB SNR). Offline AUC on MIMII does **not** guarantee identical
> zero-shot accuracy on arbitrary smartphone recordings in new rooms.

### Known Limitations
1. **Microphone Frequency Response & AGC:** Smartphone MEMS microphones apply built-in
   high-pass/band-pass shaping, automatic gain control (AGC), and codec compression not
   present in MIMII raw WAVs.
2. **Acoustic Environment Shift:** Distance to the machine, enclosure reverberation, and
   overlapping non-stationary shop noise shift absolute reconstruction error levels.
3. **Unseen Fault Modes:** Unsupervised models detect deviations from learned normal
   acoustics; subtle mechanical wear outside trained bands may yield smaller excursions.

### Recommended On-Site Deployment Protocol
1. **Baseline Capture:** Record **3–5 minutes** of verified healthy operation on the
   target smartphone at the intended mounting/handheld position.
2. **Threshold Re-Calibration (Minimum):** Re-compute `CalibratedThresholds` (95th/99th
   percentile or `mean + n*std`) on the on-site healthy baseline clips.
3. **Lightweight Fine-Tuning (Preferred):** Run short epoch fine-tuning + `FeatureScaler`
   update using the site's known-good baseline before enabling automated Critical alerts.
"""

    md_path.write_text(md_content, encoding="utf-8")

    # Simple self-contained HTML rendering with embedded plot references
    img_tags = ""
    for label, key in (
        ("ROC Curves", "roc_curves"),
        ("Score Histograms", "score_histograms"),
        ("Confusion Matrix", "confusion_matrix"),
    ):
        raw_p = plots.get(key)
        if raw_p and Path(raw_p).exists():
            p_obj = Path(raw_p)
            rel = p_obj.relative_to(out_dir) if p_obj.is_relative_to(out_dir) else p_obj
            img_tags += (
                f"<h3>{html.escape(label)}</h3>"
                f"<img src='{html.escape(rel.as_posix())}' style='max-width:860px;'/>\n"
            )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>SunoGuard AI Evaluation Report</title>
  <style>
    body {{
      font-family: system-ui, -apple-system, sans-serif;
      margin: 2rem auto;
      max-width: 1100px;
      line-height: 1.5;
      color: #1f2937;
    }}
    pre {{ background: #f3f4f6; padding: 1rem; overflow-x: auto; border-radius: 6px; }}
    img {{ border: 1px solid #e5e7eb; border-radius: 6px; margin-bottom: 1.25rem; display: block; }}
  </style>
</head>
<body>
  <h1>SunoGuard AI — Evaluation Report</h1>
  {img_tags}
  <h2>Full Markdown Report</h2>
  <pre>{html.escape(md_content)}</pre>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")
    return md_path, html_path


def load_evaluation_results(path: Path) -> dict[str, Any]:
    """Load saved evaluation_results.json."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
