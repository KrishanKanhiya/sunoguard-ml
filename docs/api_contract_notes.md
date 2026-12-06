# SunoGuard AI `v1.0.0` — FastAPI Integration & API Contract Notes

## 1. Release Bundle Location & Loading Contract
- **Exported Root:** `artifacts/release/v1.0.0/models` (or `artifacts/release/v1.0.0`; `resolve_exported_bundle()` recursively locates `model_card.json`).
- **Scope Requirement (`v1.0.0`):** Callers **must** specify both `machine_type` (`"fan"` or `"slider"`) and `machine_id` (`"id_00"`, `"id_02"`, `"id_04"`, or `"id_06"`):
  ```python
  from pathlib import Path
  from sunoguard.inference.predictor import predict

  result = predict(
      audio_path_or_array=uploaded_wav_path,
      machine_type="fan",
      machine_id="id_04",
      exported_dir=Path("artifacts/release/v1.0.0/models"),
      use_onnx=True,
      generate_plots=True,
  )
  ```
- **Fallback Behavior on Unknown / Omitted `machine_id`:** `resolve_exported_bundle()` only falls back to an explicit `per_machine_type` bundle (`granularity == "per_machine_type"` or `scope == machine_type`). Because `v1.0.0` intentionally ships only `clip_dc` `per_machine_id` bundles (Phase 2 `per_machine_type` bundles lacked `clip_dc` and drifted `+1826%` on `fan`), omitting `machine_id` or passing an unknown ID (e.g. `"id_99"`) raises `FileNotFoundError`. FastAPI endpoints should catch `FileNotFoundError` and return **HTTP 404 / 422** listing supported `(machine_type, machine_id)` scopes.

## 2. Runtime Backend & Fresh Idle CPU Latency Benchmark
- **Recommended Backend (`use_onnx=True`):** `DenseAutoencoder` ONNX (`model.onnx`) and TorchScript (`model.ts.pt`) match within `<= 2.03e-06` forward diff and `<= 1.0e-06` clip anomaly score diff across all 8 released scopes (`artifacts/phase3/release_v1_verification.json`). Using `use_onnx=True` avoids TorchScript Python 3.14+ deprecation warnings in `onnxruntime` CPU workers.
- **Measured Fresh Idle CPU-Only End-to-End `predict()` Latency (`CUDA_VISIBLE_DEVICES=""`, `generate_plots=False`, uncached per-call load from `/mnt/c`, `10` warm calls per scope, `artifacts/phase3/release_v1_cpu_latency.json`):**
  - **ONNX Runtime (`use_onnx=True`):** overall warm median **`541.09 ms`**, p95 **`793.67 ms`** (`304.03–686.99 ms` per-scope medians; cold first calls `335.81–739.66 ms`).
  - **TorchScript (`use_onnx=False`):** overall warm median **`631.72 ms`**, p95 **`804.59 ms`** (`404.08–773.53 ms` per-scope medians; cold first calls `414.33–1553.41 ms`).
  - *Measurement Note:* Standalone `predict()` reloads `model.onnx` / `model.ts.pt`, `scaler.json`, and audio from disk on every call. In the FastAPI backend (`../backend/sunoguard_api/`), `ModelRegistry` preloads all `ort.InferenceSession` + TorchScript bundles and `FeatureScaler` objects into memory once during application `lifespan` startup via `load_bundle()` / `predict_with_bundle()`.
- **Measured Warm Preloaded FastAPI `/v1/analyze` Benchmark (`scripts/load_test_api.py`, `reports/api_load_test.json`, `use_onnx=True`, `generate_plots=False`, `n_requests=30`, `concurrency=4`, SQLite async store, real held-out 8-channel MIMII WAV `00000606.wav`):**
  - **Model Inference p50 / p95:** **`58.63 ms`** / **`165.51 ms`** (~`9.2x` faster median than uncached `541.09 ms` idle `predict()`).
  - **End-to-End HTTP + Multipart Decode + DB Persistence p50 / p95:** **`219.62 ms`** / **`318.04 ms`** (**`16.60 req/s`** sustained at `concurrency=4`).

## 3. Input Validation, Return Schema & PostgreSQL Persistence
- **Audio Normalization:** Any sample rate is resampled to `16 kHz`, multi-channel audio selects channel `0`, clips `< 10 s` are edge-padded, and clips `> 10 s` use `10 s` sliding chunks (`hop = 5 s`) aggregated via `max`.
- **Typed Error Mapping:**
  - `CorruptAudioError` / `TooShortAudioError` (`< 0.5 s`) / `SilentAudioError` (`RMS < 1e-4`) -> map to **HTTP 400 / 422**.
- **Output Keys (`dict[str, Any]`):** `machine_type`, `machine_id`, `model_version`, `anomaly_score`, `health_score` (`[0, 100]`), `status` (`"Healthy" | "Warning" | "Critical"`, computed identically via `classify_status()`), `warning_threshold`, `critical_threshold`, `per_frame_errors`, `waveform_path`, `spectrogram_path`, `heatmap_path`, `duration_s`, `n_chunks`, `latency_ms`.
- **Database Mapping (`src/sunoguard/inference/schema.sql`):** Maps directly to `model_versions` (`model_card` JSONB + `warning_threshold` / `critical_threshold`), `recordings`, `analyses` (`anomaly_score`, `health_score`, `status`, `per_frame_errors`, `latency_ms`), and `alerts` (`Warning` / `Critical`).

## 4. Phase 6 On-Site Calibration Overlay Hook (Required for Real Smartphone Mics)
Although `clip_dc` cuts simulated phone score drift `4x–60x`, un-recalibrated clean thresholds still reach `FPR = 1.0000` under domain shift (`+82.57%–+237.05%` residual shift), whereas recalibrating `CalibratedThresholds` on phone-domain `val_normal` clips restores `FPR = 0.0370–0.1089`. Before enabling alerts on a live customer machine:
1. Capture **3–5 minutes** of verified healthy operation on the target smartphone in its fixed mounting/distance position (`>= 20–30` non-overlapping `10 s` segments).
2. Score each segment using the base `v1.0.0` bundle (`feature_config` + `scaler.json` + `model.onnx`) without modifying base weights.
3. Fit site-specific `CalibratedThresholds.fit(healthy_scores, calibration_cfg)` (`mean_std` with `n_std_warning=1.5`, `n_std_critical=3.0`—or explicit percentile target if sufficient sample size) and store the calibrated `(baseline_median, baseline_mean, baseline_std, warning_threshold, critical_threshold)` as an active override record keyed by `(machine_id, device_profile)` in PostgreSQL (`model_versions` or site calibration table), evaluating `score_to_health(anomaly_score, overlay_thresholds, health_cfg)` at request time.

## 5. Bundle Size, Git LFS & Legal Compliance
- **Bundle Size & Distribution (`18 MB` total under `artifacts/release/v1.0.0/`):** `.gitignore` excludes `artifacts/`. Do **not** commit binary `.pt` / `.onnx` files directly into standard git history. Either track release binaries via **Git LFS** (`git lfs track "artifacts/release/**/*.pt" "artifacts/release/**/*.onnx"`) OR host `artifacts/release/v1.0.0/` in object storage (S3/GCS/GitHub Release) verified at deploy time via `sha256sum -c CHECKSUMS.sha256` against `release_manifest.json`.
- **MIMII `CC BY-SA 4.0` License Caveat:** All `v1.0.0` weights were trained on MIMII (`Hitachi, Zenodo record 3384388`), licensed under **CC BY-SA 4.0** (Attribution–ShareAlike). Under ShareAlike terms, distributing the dataset or legally classified "Adapted Material" may require identical `CC BY-SA 4.0` licensing and attribution. **Obtain legal review** before proprietary commercial distribution of MIMII-derived model weights (or retrain on proprietary factory audio in production).
