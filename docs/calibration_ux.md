# On-Site Healthy Calibration & Alert Safety UX Guide

SunoGuard AI separates **model weights** (read-only released ONNX/TorchScript bundles under `artifacts/release/`) from **site-specific acoustic thresholds** stored per machine in PostgreSQL (`machine_calibrations`).

---

## 1. Why On-Site Calibration Is Mandatory
MIMII models were trained on studio-grade 8-channel array audio (`16 kHz`). Real industrial rooms and smartphone MEMS microphones shift log-mel spectra even after `clip_dc` normalization (documented in [docs/api_contract_notes.md](api_contract_notes.md)). Without site calibration, unadjusted clean thresholds can false-alarm continuously on healthy ambient audio.

---

## 2. Step-by-Step Operator Workflow

1. **Register Machine (`POST /v1/machines`)**
   - Creates the machine with `calibration_status = "uncalibrated"`.
   - Safety default (`SUNOGUARD_ALLOW_UNCALIBRATED_ALERTS=false`): `/v1/analyze` still scores audio and records history, **without raising maintenance alerts**, until site calibration completes.

2. **Start Calibration Capture (`POST /v1/machines/{machine_id}/calibration/start`)**
   - Supply device/mounting metadata (`{"phone": "Pixel 7", "distance_m": 0.5}`).
   - Transitions machine to `calibration_status = "calibrating"` and returns the target duration window (`180 s – 300 s`, i.e., **3–5 minutes**).

3. **Upload Verified-Healthy Clips (`POST /v1/machines/{machine_id}/calibration/clips`)**
   - Requires `label="healthy"` (any non-healthy label returns **HTTP 422**).
   - Validates audio length/non-silence/non-corruption and accumulates baseline healthy anomaly scores.
   - Returns `ready_to_finalize: true` once accumulated healthy audio reaches `>= 180 s`.

4. **Finalize Calibration (`POST /v1/machines/{machine_id}/calibration/finalize`)**
   - Fits `CalibratedThresholds.fit(..., method="mean_std", n_std_warning=1.5, n_std_critical=3.0)` strictly on the collected healthy clips.
   - Links `previous_calibration_id` for auditability and sets `calibration_status = "calibrated"`.
   - Future `/v1/analyze` requests load this active overlay, apply debounced alerting (`alert_debounce_count=2` consecutive anomalous clips before raising `Warning`/`Critical` alerts), and suppress duplicate unacknowledged alerts unless severity escalates.

5. **Monitor Drift & Roll Back if Needed**
   - **`GET /v1/machines/{machine_id}/drift`:** Computes rolling mean anomaly score z-score over the last `20` analyses (`drift_detected: true` when `|z| >= 2.0`), recommending re-calibration after bearing maintenance, mic repositioning, or ambient layout changes.
   - **`POST /v1/machines/{machine_id}/calibration/rollback`:** Instantly deactivates a bad overlay and restores the previous calibration (or returns to `uncalibrated` safe mode).
