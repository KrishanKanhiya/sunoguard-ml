# SunoGuard AI `v1.0.0` Model Selection Policy & Decision Record

> **Order of Writing Notice (Rule 2 Compliance):** Section 1 (Selection Criteria & Eligibility Gate) below was authored **before** generating or ranking the Phase 4 candidate inventory (`reports/phase4_candidates.csv`) or finalizing per-machine-type release selections. No candidate was promoted on test metrics.

---

## 1. Selection Criteria & Eligibility Gate (Defined Prior to Ranking)

### 1.1 Hard Technical & Production Readiness Gates (Pass / Fail)
1. **Format & Scoring Parity (`use_onnx=False` and `use_onnx=True`):** Exported bundle must support both TorchScript (`model.ts.pt`) and ONNX (`model.onnx`) without silent scoring-head mismatches (e.g., models requiring auxiliary TorchScript-only embedding heads or external covariance stats that ONNX cannot reproduce identically are disqualified or must fail loudly).
2. **Pre-Inference & Input Contract Parity:** Preprocessing (`load_mono_audio`, `FeatureExtractor` including `clip_norm_mode`, `FeatureScaler`) must produce `|predict() - evaluator| <= 1e-5` on clean WAVs and satisfy unified `classify_status(score, thresholds)` semantics.
3. **Footprint & Latency:** Lightweight checkpoint size (`<= 5 MB` per bundle) and fast idle CPU-only `10 s` scoring latency suitable for single-host FastAPI inference.
4. **Zero Data Leakage & Clean Provenance:** Models must have deterministic SHA-256 dataset manifest provenance (`splits_summary.json`), train-only scaler/threshold calibration, and zero abnormal data used in training, scaler fitting, or threshold fitting.

### 1.2 Quantitative Validation-Normal & Multi-Seed Eligibility Gate (`B2`)
Because MIMII has **no validation-abnormal clips**, candidates must **not** be ranked or chosen by maximizing test-set AUC or test-set F1. Instead, model family and recipe selection proceeds strictly via:
1. **Baseline Retention Criterion:** A Phase 3 modified recipe is only eligible to replace the Phase 1 Baseline (`dense_ae` `per_machine_id`, `clip_norm_mode=none`, `p95/p99`) if:
   - Across multi-seed evaluations (`seeds 42, 43, 44`), its clean performance / validation fit is **not worse than Baseline beyond seed spread**, AND
   - Its phone-domain robustness advantage—specifically **validation-normal score drift %** and **phone-recalibrated validation-normal FPR stability** under both Standard Phone (`300–3400 Hz, RMS 0.1, 15 dB, clip 0.8`) and out-of-distribution Held-Out #2 (`450–2800 Hz, RMS 0.25, 5 dB, clip 0.5`)—is **real beyond seed spread** (zero interval overlap or mechanistically verified).
2. **Granularity & Fallback Architecture Criterion:**
   - Dedicated `per_machine_id` models (`fan/id_00..06`, `slider/id_00..06`) are preferred over `per_machine_type` models when known machine identity avoids mixing distinct machine-unit baseline distributions and reduces phone drift, **provided** an explicit API fallback policy is defined for unseen `machine_id` requests or `machine_id=None`.
   - Any `per_machine_type` fallback bundle included alongside `per_machine_id` bundles must match explicit fallback routing in `resolve_exported_bundle()` so fallback requests never accidentally resolve to an arbitrary specific unit (`id_00`).
3. **Threshold Calibration Criterion:**
   - Warning and critical thresholds must be calibrated strictly on `val_normal` scores (`~5–8%` warning target FPR, `~1–3%` critical target FPR). Small validation splits (`n_val < 60`, e.g., `slider/id_04` and `slider/id_06` with `n_val=53`) and right-skewed score distributions must be explicitly documented as caveats rather than masked behind empirical tail percentiles (`p99`).
4. **Ensemble Exclusion Gate:**
   - Multi-model ensembles (`DenseAE + CNNEmbedding`) are rejected for `v1.0.0` unless they strictly avoid degrading any scope cleanly and add zero ONNX/scoring-path risk or excess phone-drift instability.

---

## 2. Candidate Inventory & Comparison (`B1`, `reports/phase4_candidates.csv`)

Five model families (`40` per-ID evaluation rows) were inventoried directly from generated training `metrics.json` and `evaluation_results.json` artifacts (`seed=42`, MIMII `6 dB` `fan` + `slider`):

| Candidate Family | Granularity | `clip_norm_mode` | Threshold Rule | Clean AUC (Arith) | Fan AUC (Arith) | Slider AUC (Arith) | Clean F1 (Arith) | Std Phone Drift Range | Std Phone AUC Range | Eligible? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense_ae_per_id_p3_final`** | `per_machine_id` | **`clip_dc`** | `mean_std(1.5,3.0)` | **0.9587** | **0.9315** | **0.9858** | **0.8545** | **+82.57% to +237.05%** | **0.6477–0.9542** | **Yes (Selected)** |
| `dense_ae_per_id_p1_baseline` | `per_machine_id` | `none` | `p95/p99` | 0.9555 | 0.9259 | 0.9850 | 0.8494 | +181.69% to +796.39% | 0.5324–0.9997 | Superseded |
| `dense_ae_per_type_p2` | `per_machine_type` | `none` | `p95/p99` | 0.9540 | 0.9141 | 0.9939 | 0.8026 | +260.40% to +1826.31% | 0.5027–0.7203 | Excluded (No `clip_dc`) |
| `cnn_embedding_per_type_p2` | `per_machine_type` | `none` | `p95/p99` | 0.9397 | 0.9154 | 0.9641 | 0.8282 | +2290.58% to +2597.08% | 0.5784–0.6209 | Excluded (ONNX/Drift) |
| `conv_ae_per_id_p2_excluded` | `per_machine_id` | `none` | `p95/p99` | 0.9250 | 0.8796 | 0.9703 | 0.6901 | +105.19% to +385.31% | 0.6023–0.9690 | No (`8.6x` size, worse AUC) |

*Sources:* `reports/phase4_candidates.csv`, `reports/per_machine_id/dense_ae/evaluation_results.json`, `reports/phase3/per_machine_id/dense_ae/evaluation_results.json`, `reports/per_machine_type/{dense_ae,cnn_embedding}/evaluation_results.json`, `reports/per_machine_id/conv_ae/evaluation_results.json`.

---

## 3. B2 Eligibility Gate Verification (Multi-Seed `42, 43, 44`)

Comparing `dense_ae_per_id_p3_final` against `dense_ae_per_id_p1_baseline` across 3 random seeds (`42, 43, 44`) on the 4 key scopes (`artifacts/phase3/multiseed_comparison.json`):

| Scope | Family | Clean AUC `mean±std [min, max]` | Std Phone Drift% `mean±std [min, max]` | Held-Out #2 Drift% `mean±std [min, max]` | Std Phone AUC `mean±std` | Std Recal FPR (`ms15`) | Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `fan/id_00` | Baseline | `0.7952±0.0400 [0.7491, 0.8207]` | `+527.35%±236.17% [268.99, 732.12]` | `+709.97%±557.70% [260.35, 1334.04]` | `0.5363±0.0938` | `0.0825±0.0605` | Clean tied; **drift 4.8x lower (0 overlap)** |
| `fan/id_00` | **Phase 3 Final** | `0.7930±0.0548 [0.7299, 0.8288]` | **`+109.84%±58.21% [70.27, 176.67]`** | **`+85.54%±36.43% [60.27, 127.30]`** | `0.5859±0.0584` | `0.1089±0.0099` | **PASS** |
| `fan/id_04` | Baseline | `0.9150±0.0087 [0.9090, 0.9250]` | `+1629.11%±1595.80% [611.43, 3468.30]` | `+3679.80%±2264.32%` | `0.5764±0.0579` | `0.0769±0.0255` | Clean tied; **drift 15.6x lower + Std AUC > spread** |
| `fan/id_04` | **Phase 3 Final** | `0.9173±0.0071 [0.9116, 0.9253]` | **`+104.23%±14.52% [87.87, 115.60]`** | **`+61.17%±4.34% [56.19, 64.17]`** | **`0.8869±0.0433`** | `0.0609±0.0111` | **PASS** |
| `slider/id_00` | Baseline | `1.0000±0.0000 [1.0000, 1.0000]` | `+738.14%±234.35% [537.46, 995.69]` | `+1579.31%±922.73%` | `0.5902±0.1263` | `0.0903±0.0471` | Clean tied (`1.0`); **drift 4.8x lower + Std/HO2 AUC > spread** |
| `slider/id_00` | **Phase 3 Final** | `1.0000±0.0000 [1.0000, 1.0000]` | **`+154.10%±10.67% [145.37, 165.99]`** | **`+63.55%±7.21%`** | **`0.8136±0.0635`** | `0.1059±0.0215` | **PASS** |
| `slider/id_06` | Baseline | `0.9633±0.0005 [0.9630, 0.9638]` | `+579.88%±403.54% [204.51, 1006.67]` | `+836.55%±563.66%` | `0.8678±0.2193` | `0.0864±0.0701` | Clean tied; **drift 4x–19x lower (0 overlap)** |
| `slider/id_06` | **Phase 3 Final** | `0.9630±0.0000 [0.9630, 0.9630]` | **`+145.92%±12.81% [131.51, 156.02]`** | **`+44.74%±4.14%`** | `0.9190±0.0715` | `0.0988±0.0427` | **PASS** |

*Result:* **Phase 3 Final passes B2.** On all 4 multi-seed scopes, clean performance is within seed spread of Baseline (`<= 0.0022` difference), while normal-score drift improves by `4x–60x` with zero `[min, max]` interval overlap under both Standard and Held-Out #2 degradations.

---

## 4. Machine-Type Decisions, Fallback Audit & Excluded Models (`B3`)

1. **`fan` Selection:** **`dense_ae` `per_machine_id` Phase 3 Final** (`fan/id_00`, `fan/id_02`, `fan/id_04`, `fan/id_06`, `clip_dc` + `mean_std(1.5, 3.0)`). Avoids `per_machine_type`'s `+1826.31%` fan phone drift and `0.5027` random-chance fan phone AUC.
2. **`slider` Selection:** **`dense_ae` `per_machine_id` Phase 3 Final** (`slider/id_00`, `slider/id_02`, `slider/id_04`, `slider/id_06`, `clip_dc` + `mean_std(1.5, 3.0)`). All `4` scopes retain `0.9630–1.0000` clean AUC with `~4–19x` lower phone drift.
3. **API Fallback Audit & Fix (`src/sunoguard/inference/predictor.py`):**
   - *Bug Fixed:* Previously, `resolve_exported_bundle()` matched any `card.get("machine_type") == machine_type` in sorted path order on fallback—which would return `fan/id_00` when given an unknown `machine_id` (e.g. `"id_99"`) or `machine_id=None`, even if a `per_machine_type` bundle existed (or silently mis-calibrate `"id_99"` onto `id_00`).
   - *Decision for `v1.0.0`:* Fixed `resolve_exported_bundle()` to fall back **only** to explicit `per_machine_type` bundles, and **excluded** the stale Phase 2 `per_machine_type` bundle from `v1.0.0` (because it was trained without `clip_dc` and cannot safely normalize or threshold unseen `fan` units). Requests missing `machine_id` or naming an unknown ID fail cleanly with `FileNotFoundError` (`tests/test_export_inference_and_smoke.py::test_resolve_exported_bundle_fallback_and_missing_id`).
4. **`CNNEmbedding` Exclusion & Fail-Loud Fix:** Excluded from `v1.0.0` due to `+2291–2597%` phone-stress drift and reliance on TorchScript-only `embeddings.ts.pt` without an ONNX Mahalanobis path. Added a fail-loud guard in `_score_units_with_bundle()` (`ValueError` when `use_onnx=True`, `FileNotFoundError` if stats/embeddings are missing) covered by `test_cnn_embedding_density_scoring_fails_loudly()`.
5. **Weak & Small-Validation Scopes Disclosed:**
   - `fan/id_00`: Clean AUC `0.8203` (`seed 42`), `0.7930±0.0548` (`seeds 42–44`), recall `0.2678` (`ms15`). Flagged in `model_card.json` `limitations`; offline `DenseAE + CNNEmbedding` improved `fan/id_00` by `+0.015–+0.021` cleanly but was **not** shipped because it degraded `slider/id_04` (`-0.024/-0.039`) and brings `+2291%` CNN phone drift.
   - `slider/id_04` & `slider/id_06`: Validation split size is only **`n_val = 53`** (`val_skew = 3.30` and `3.02`), giving high empirical threshold CI width; flagged directly in both `model_card.json` files.

---

## 5. `v1.0.0` Release Packaging & Independent Verification (`B4`–`B5`)

- **Bundle Path & Contents:** `artifacts/release/v1.0.0/` (`18 MB` total, `33/33` files passing `sha256sum -c CHECKSUMS.sha256`), containing `release_manifest.json`, `CHECKSUMS.sha256`, and `models/{fan,slider}/id_{00,02,04,06}/{model.ts.pt,model.onnx,scaler.json,model_card.json}`.
- **Python Environment Note:** Built and verified in WSL2 Ubuntu Python `3.14.4` (`python3.11` and `python3.12` are not installed on the build host; use `Dockerfile` / `python:3.11-slim` for Python `3.11` production containers).
- **Standalone Release Verification (`artifacts/phase3/release_v1_verification.json` & `release_v1_cpu_latency.json`):**
  - **PyTorch / TorchScript / ONNX Parity:** `max |PT - TS| = 0.0` and `max |PT - ONNX| = 2.03e-06` (`<= 1e-4`) across all `8` scopes.
  - **`predict()` vs. Evaluator Parity (`40` clips/scope = `320` test clips):** `max |predict() - evaluator| <= 1.0e-06`, exact `0.0000` 40-clip AUC delta across all `8` scopes (`0.9525` on `fan/id_00`, `0.9925` on `fan/id_04`, `1.0000` on `fan/id_02,06` & `slider/id_00,02,04,06`), and **`320/320` (`40/40` per scope)** status agreement with `classify_status()`.
  - **Edge Cases & Determinism:** `< 10 s` (`3 s`, `1` chunk), `> 10 s` + `44.1 kHz` stereo (`14 s`, `2` chunks), `SilentAudioError`, `TooShortAudioError`, `CorruptAudioError`, unknown/omitted `machine_id` (`FileNotFoundError`), and exact run-to-run determinism all verified cleanly strictly from `artifacts/release/v1.0.0/models`.
  - **Fresh Idle CPU-Only End-to-End `predict()` Latency (`CUDA_VISIBLE_DEVICES=""`, `generate_plots=False`):**
    - `use_onnx=True`: overall warm median **`541.09 ms`**, p95 **`793.67 ms`** (`cold = 335.81–739.66 ms`).
    - `use_onnx=False`: overall warm median **`631.72 ms`**, p95 **`804.59 ms`** (`cold = 414.33–1553.41 ms`).
    - *(These end-to-end times include uncached disk WAV loading over `/mnt/c`, Librosa/SciPy log-mel extraction, and per-call runtime deserialization; caching `InferenceSession` in FastAPI removes per-call load cost.)*

