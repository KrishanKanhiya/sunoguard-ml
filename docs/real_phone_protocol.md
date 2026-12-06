# Real-Smartphone Recording & Validation Protocol

This protocol defines how to capture real smartphone audio clips for on-site calibration and field validation without data leakage, simulator bias, or invalid alerting.

> [!IMPORTANT]
> Simulated `phone_stress.py` results are **not** substitutes for real smartphone validation. Do **not** declare field readiness until real-phone clips captured under this protocol pass `sunoguard evaluate-real`.

---

## 1. Hardware & Acoustic Capture Setup
- **File Format:** Uncompressed **WAV (PCM 16-bit or 24-bit)** at **>= 16 kHz** (prefer `44.1 kHz` or `48 kHz` native phone capture; the SunoGuard pipeline resamples cleanly to `16 kHz` mono channel `0`). Avoid lossy AAC/MP3/M4A if your recorder app supports raw PCM WAV.
- **Distance & Mounting:** Fix the smartphone **`0.3 m – 1.0 m`** from the primary acoustic source (motor housing, bearing race, or impeller intake), outside safety guards and away from direct airflow buffeting (`> 15°` off-axis from exhaust jets to prevent wind clipping).
- **DSP Settings:** Turn **OFF** OS "Voice Isolation", aggressive noise suppression, and Bluetooth hands-free profiles if using an external/unprocessed mic path (e.g., iOS `VoiceMeasurement` / Android `UNPROCESSED` audio source).
- **Clip Length:** Record **`10 s – 30 s`** continuous segments (`>= 0.5 s` hard minimum; `10 s` non-overlapping segments are standard for calibration).

---

## 2. Two Strict Capture Phases (Leak-Free Session Separation)

Every continuous recording run or physical maintenance visit gets a distinct `session_id` (e.g., `2026-12-03_bayA_fan00_cal01`).

1. **Calibration Capture (`split_role = calibration`, `label = normal` ONLY)**
   - Verify with maintenance staff that the machine is operating in a **verified healthy state** at normal load/RPM.
   - Capture **`180 s – 300 s` (3–5 minutes)** total duration across **`>= 10–30`** non-overlapping clips.
   - **Never** include suspected fault, startup/shutdown transient, or abnormal audio in calibration.
2. **Held-Out Evaluation Capture (`split_role = eval`, `label = normal | abnormal`)**
   - Must come from **strictly disjoint `session_id`s** (separate recording run, preferably separate time of day / restart cycle).
   - Never share `session_id` between `calibration` and `eval` rows — `sunoguard ingest-phone` rejects overlapping sessions cleanly.

---

## 3. Metadata CSV Schema (`data/real_phone/metadata_template.csv`)

Required columns:
- `clip_path`: Path to WAV file (relative to CSV or repo root, e.g. `data/real_phone/wavs/cal_001.wav`).
- `machine_type`: One of `fan | slider | valve | pump`.
- `machine_model_id`: Released scope ID (e.g. `id_00`, `id_02`, `id_04`, `id_06`) or target machine identifier.
- `unit_name`: Physical asset identifier (e.g. `plantA_exhaust_fan_01`).
- `session_id`: Disjoint recording session ID (used for leak-free calibration vs eval grouping).
- `split_role`: `calibration` or `eval`.
- `label`: `normal` or `abnormal` (`calibration` rows **must** be `normal`).
- `phone_model`, `distance_m`, `mic_orientation`, `notes`: Hardware provenance metadata.

---

## 4. Running Ingestion & Real-Phone Evaluation

```bash
# 1. Validate audio integrity, enforce session-disjoint calibration/eval grouping, & compute true clip counts
sunoguard ingest-phone --metadata-csv data/real_phone/metadata.csv

# 2. Evaluate clean base thresholds vs 3-5 min calibrated overlay vs simulated phone_stress baseline
sunoguard evaluate-real --manifest artifacts/real_phone/phone_manifest.json
```
