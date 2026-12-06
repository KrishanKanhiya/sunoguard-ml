# Phase 3 Summary — Robustness, Thresholding, Multi-Seed & Ensembles (`fan` + `slider`, `6 dB`)

- **Scope & Evidence Honesty:** Evaluated exclusively on MIMII `6 dB` SNR (`fan` and `slider`, `id_00`, `id_02`, `id_04`, `id_06`; no `valve`/`pump`, no `-6 dB`/`0 dB` data). All phone robustness figures reflect **simulated** smartphone degradations (`src/sunoguard/evaluation/phone_stress.py`), not real-device smartphone recordings.
- **Main Seed:** `42` across all 8 scopes; multi-seed (`42`, `43`, `44`) executed on the 4 key scopes (`fan/id_00`, `fan/id_04`, `slider/id_00`, `slider/id_06`). `fan/id_02`, `fan/id_06`, `slider/id_02`, and `slider/id_04` have **seed 42 only**.
- **Baseline Reference:** Phase 1 `dense_ae` (`per_machine_id`, `configs/fan_slider_6db.yaml`, `config_hash=d663ae8f0c29cf7a`, `feature_hash=42f707aab490`, `clip_norm_mode=none`, `calibration.method=percentile` `p95/p99`).
- **Phase 3 Final Recipe:** `dense_ae` (`per_machine_id`, `configs/fan_slider_6db_p3.yaml`, `config_hash=5a2bfe259c6e4a10`, `feature_hash=7b334bc776df`, `clip_norm_mode=clip_dc`, `random_gain_prob=0.0`, `calibration.method=mean_std` `n_std_warning=1.5` / `n_std_critical=3.0`).

## 1. Executive Summary & Checkpoint 1 Eligibility Gate

| Metric (`fan` + `slider` Overall, Seed `42`) | Baseline (`p95`) | Baseline (`mean+1.5std`, sweep) | Phase 3 Final (`p95`, sweep) | Phase 3 Final (`mean+1.5std`, official) | Source |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Overall Clean ROC-AUC (Arith) | 0.9555 | 0.9555 | 0.9587 | 0.9587 | `reports/per_machine_id/dense_ae/evaluation_results.json`, `reports/phase3/per_machine_id/dense_ae/evaluation_results.json` |
| Overall Clean ROC-AUC (Harm) | 0.9517 | 0.9517 | 0.9549 | 0.9549 | `evaluation_results.json` |
| Overall Clean pAUC@0.1 (Arith) | 0.8558 | 0.8558 | 0.8617 | 0.8617 | `evaluation_results.json` |
| Overall Clean AP (Arith) | 0.9752 | 0.9752 | 0.9760 | 0.9760 | `evaluation_results.json` |
| Mean Test F1 across 8 Scopes | 0.8494 | 0.8640 | 0.8363 | 0.8545 | `evaluation_results.json`, `artifacts/phase3/threshold_sweep_8scopes.json` |
| Std Phone Normal-Score Drift Range (8 Scopes) | +181.69% to +796.39% | +181.69% to +796.39% | +82.57% to +237.05% | +82.57% to +237.05% | `evaluation_results.json`, `artifacts/phase3/phase3_8scope_eval.json` |

**Checkpoint 1 Gate Assessment:**
- **Eligibility & Trigger Reconciliation:** Trigger (a) asks whether Phase 3 Final fails to beat Baseline beyond seed spread on clean AUC *and* on drift/recalibrated FPR, whereas Part B (`B2`) requires that Phase 3 Final is *not worse than Baseline beyond seed spread* on clean AUC and its drift/recalibrated-FPR advantage is *real*. On the 4 multi-seed scopes (`seeds 42, 43, 44`), clean AUC is statistically tied within seed spread (no scope is degraded beyond spread, and `slider/id_00` is saturated at `1.0000 +/- 0.0000`), while Standard-Phone and Held-Out-#2 normal-score drift drop massively (`4x–60x` lower, zero `[min, max]` overlap on all 4 multi-seed scopes; see Section 7) and Standard-Phone AUC improves beyond seed spread on `fan/id_04` (`0.5764 -> 0.8869`) and `slider/id_00` (`0.5902 -> 0.8136`). Triggers (b)–(e) are all `False`: `predict()` parity max abs diff is `4.98e-07`, all quality gates pass (`make lint`, `make typecheck`, `23 passed`), and no approval-blocked action remains before Part B.

## 2. Priority A — Status Unification & Regression Verification

- **Root-Cause Bug Fixed:** Previously, `compute_binary_metrics()` / `evaluator.py` decided warnings via `score >= warning_threshold`, whereas `predict()` used `score_to_health()` (`health < 70`), allowing boundary discrepancies if `healthy_min != 70` or floating-point rounding shifted `health` around `70.0`.
- **Implementation (`src/sunoguard/training/scoring.py`, `src/sunoguard/evaluation/metrics.py`, `src/sunoguard/evaluation/evaluator.py`):** Introduced a single shared `classify_status(score, thresholds)` helper returning `"Healthy"` (`score < warning_threshold`), `"Warning"` (`warning_threshold <= score < critical_threshold`), or `"Critical"` (`score >= critical_threshold`). Both `score_to_health()` (used by `predict()`) and `compute_binary_metrics()` / `evaluator.py` now call `classify_status()`. `src/sunoguard/inference/exporter.py` was updated with the accurate piecewise health-mapping description.
- **Regression Test:** `tests/test_scoring_and_calibration.py::test_unified_status_regression_below_warning_threshold` explicitly verifies boundary cases (`score < warning_threshold` vs `>= warning_threshold` / `critical_threshold`, even under non-default `healthy_min`). `make test` (`23 passed`) confirms parity.
- **Impact on Phase 1 & Phase 2 Metrics:** **Zero impact** on Phase 1/2 recall, precision, F1, or FPR (`classify_status(score, t) != "Healthy"` is identically `score >= warning_threshold`, matching what `evaluator.py` already evaluated). Only `predict()` status changed so it can no longer disagree with `score >= warning_threshold`. Per project rules, Phase 1/2 `model_card.json` files were left untouched; the stale `score_to_health_mapping.formula` string in exported cards is updated only when generating the Phase 4 release bundle (`artifacts/release/v1.0.0/`).

## 3. Diagnosis Table (8 Scopes, Seed `42`: Baseline vs. Phase 3 Final)

Separating **recipe effect** (`clip_norm_mode=none` vs `clip_dc` at identical threshold rules) from **threshold effect** (`p95` vs `mean+1.5*std`), and separating **score level shift** (calibration failure: `FPR_phone = 1.0000` at clean thresholds) from **ranking breakdown** (modelling failure under domain shift):

| Scope | Base `p95` AUC / pAUC | Base `p95` Rec / F1 / FPR | Base `ms15` Rec / F1 / FPR | P3 `clip_dc` AUC / pAUC | P3 `rec@5%` / `rec@10%` | P3 `p95` Rec / F1 / FPR | P3 `ms15` Rec / F1 / FPR | Base Std Phone AUC / Drift% | P3 Std Phone AUC / Drift% | P3 Std Recal (`ms15`) FPR / F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fan/id_00` | 0.8207 / 0.6278 | 0.2826 / 0.4389 / 0.0198 | 0.3071 / 0.4664 / 0.0396 | 0.8203 / 0.6008 | 0.2580 / 0.4373 | 0.2776 / 0.4297 / 0.0594 | 0.2678 / 0.4176 / 0.0594 | 0.6372 / +268.99% | 0.6477 / +82.57% | 0.0990 / 0.2804 |
| `fan/id_02` | 0.9823 / 0.9097 | 0.9554 / 0.9635 / 0.0990 | 0.9610 / 0.9664 / 0.0990 | 0.9888 / 0.9418 | 0.9638 / 0.9972 | 0.8635 / 0.9212 / 0.0396 | 0.9359 / 0.9614 / 0.0396 | 0.7022 / +378.29% | 0.9229 / +124.57% | 0.0594 / 0.8188 |
| `fan/id_04` | 0.9110 / 0.6779 | 0.3534 / 0.5179 / 0.0385 | 0.3994 / 0.5639 / 0.0577 | 0.9253 / 0.6923 | 0.3994 / 0.6351 | 0.4109 / 0.5755 / 0.0577 | 0.4167 / 0.5812 / 0.0577 | 0.6385 / +611.43% | 0.8583 / +109.23% | 0.0673 / 0.3678 |
| `fan/id_06` | 0.9895 / 0.9451 | 0.9806 / 0.9779 / 0.0891 | 0.9834 / 0.9780 / 0.0990 | 0.9918 / 0.9568 | 0.9668 / 1.0000 | 1.0000 / 0.9877 / 0.0891 | 1.0000 / 0.9890 / 0.0792 | 0.9986 / +181.69% | 0.8730 / +111.98% | 0.1089 / 0.8339 |
| `slider/id_00` | 1.0000 / 1.0000 | 1.0000 / 0.9958 / 0.0280 | 1.0000 / 0.9889 / 0.0748 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 0.9958 / 0.0280 | 1.0000 / 0.9903 / 0.0654 | 0.5324 / +537.46% | 0.7505 / +165.99% | 0.0935 / 0.2015 |
| `slider/id_02` | 0.9930 / 0.9644 | 0.8689 / 0.9261 / 0.0187 | 0.9738 / 0.9738 / 0.0654 | 0.9847 / 0.9202 | 0.8315 / 0.9925 | 0.7715 / 0.8655 / 0.0280 | 0.9588 / 0.9660 / 0.0654 | 0.7481 / +388.46% | 0.8549 / +141.24% | 0.0841 / 0.8255 |
| `slider/id_04` | 0.9834 / 0.9124 | 1.0000 / 0.9861 / 0.0926 | 1.0000 / 0.9861 / 0.0926 | 0.9955 / 0.9765 | 1.0000 / 1.0000 | 1.0000 / 0.9916 / 0.0556 | 1.0000 / 0.9889 / 0.0741 | 0.9997 / +796.39% | 0.7948 / +237.05% | 0.0370 / 0.2524 |
| `slider/id_06` | 0.9638 / 0.8094 | 1.0000 / 0.9889 / 0.0370 | 1.0000 / 0.9889 / 0.0370 | 0.9630 / 0.8051 | 1.0000 / 1.0000 | 0.8764 / 0.9231 / 0.0370 | 0.9101 / 0.9419 / 0.0370 | 0.9977 / +204.51% | 0.9542 / +156.02% | 0.0741 / 0.8862 |

*Sources:* `reports/per_machine_id/dense_ae/evaluation_results.json`, `artifacts/phase3/phase3_8scope_eval.json`, `artifacts/phase3/threshold_sweep_8scopes.json`, `reports/phase3_summary.csv`. Look closely at the decomposition: switching Baseline from `p95` (`mean F1=0.8494`) to `mean+1.5std` (`mean F1=0.8640`) captures the **threshold effect** on `fan/id_04` (`0.5179 -> 0.5639`) and `slider/id_02` (`0.9261 -> 0.9738`); switching from `none` to `clip_dc` (`Phase 3 Final`) leaves clean AUC unchanged within noise (`0.9555 -> 0.9587`) while slashing phone score-level drift by `4x–60x`. **Score level shift vs. ranking breakdown:** even with `clip_dc`, un-recalibrated clean thresholds trigger `FPR_phone = 1.0000` on Standard Phone (a score-level shift resolved by phone-domain validation recalibration, restoring `FPR=0.0370–0.1089`), whereas `fan/id_00` (`AUC 0.6477`) and `slider/id_00` (`AUC 0.7505`) also suffer ranking compression under severe bandpass/clipping distortion.

## 4. Priority C — Phone-Robustness Options & Validation-Normal Selection Protocol

### 4.1 Option Definitions & Parameter Ranges (Seed `42`)
- **Standard Phone Evaluation Degradation (`configs/fan_slider_6db.yaml`):** Butterworth bandpass `300–3400 Hz`, AGC target RMS `0.1`, additive Gaussian noise `SNR = 15 dB`, hard clip `0.8`.
- **Held-Out #2 Evaluation Degradation (`scratch/p3_phone_followup.sh`):** Out-of-distribution bandpass `450–2800 Hz`, AGC target RMS `0.25`, additive Gaussian noise `SNR = 5 dB`, hard clip `0.5`.
- **`baseline_phase1`:** `clip_norm_mode=none`, default `configs/fan_slider_6db.yaml` augmentation (`gaussian_noise_prob=0.5 [10,30] dB`, `random_gain_prob=0.5 [-6,6] dB`, `mic_lowpass_prob=0.25 [3400,7000] Hz`, `mic_highpass_prob=0.0`).
- **`opt_a_non_telephony_aug` (Option a, non-telephony overlap check):** `clip_norm_mode=none`, `mic_highpass [120,260] Hz (p=0.5)`, `mic_lowpass [3800,6800] Hz (p=0.5)`, `random_gain [-12,12] dB (p=0.75)`, `gaussian_noise [8,25] dB (p=0.6)` — bandpass/clip disjoint from `300–3400 Hz` and `0.8` clip, **but** `[8,25] dB` includes `15 dB` noise.
- **`opt_a_strict_rule2` (Strict Rule-2 Disjoint Augmentation):** `clip_norm_mode=none`, `mic_highpass [100,240] Hz (p=0.5)`, `mic_lowpass [4000,7000] Hz (p=0.5)`, `random_gain [-6,6] dB (p=0.5)`, `gaussian_noise [22,35] dB (p=0.5)` — strictly disjoint from **both** Standard (`300–3400 Hz, 15 dB`) and Held-Out #2 (`450–2800 Hz, 5 dB`).
- **`opt_b_clip_dc` (Option b, Phase 3 Final):** `clip_norm_mode=clip_dc` (subtracts per-clip, per-mel-bin DC mean across time before applying train scaler), `random_gain_prob=0.0`.
- **`opt_c_cmn_band` (Per-Clip CMN):** `clip_norm_mode=cmn_band` (subtracts per-clip mean and divides by per-clip std per mel bin), `random_gain_prob=0.0`.
- **`opt_d_clip_dc_plus_aug` / `opt_e_clip_dc_strict_rule2`:** Combined `clip_dc` + `random_gain_prob=0.0` + `opt_a_non_telephony_aug` or `opt_a_strict_rule2` noise/filter ranges.
- **`opt_mel_300_3400` (Earlier Option c, restricted mel):** `clip_norm_mode=none`, `features.fmin=300.0`, `features.fmax=3400.0`.

> **Selection Protocol & Explicit Disclosures:**
> 1. **Validation-Normal-Only Criteria (`artifacts/studies/phone_options/val_normal_selection.json`):** Candidate ranking used only metrics computable on `val_normal` clips (clean `val_loss`, drift % & val-normal FPR on Standard Phone and Held-Out #2, threshold bootstrap CI width) plus mechanistic reasoning.
> 2. **Non-Comparability of `val_loss` Across Feature Spaces:** `val_loss` is **not directly comparable** across `clip_dc` (`0.097–0.144`), `cmn_band` (`0.247–0.891`), and `opt_mel_300_3400` (`0.297–0.347`) because each normalizes or restricts mel bins differently. Therefore, `opt_b_clip_dc` was chosen because: (a) in the comparable un-normalized log-mel variance scale (`clip_dc` subtracts only clip-level DC offset), its clean `val_loss` matches Baseline within seed noise (`fan/id_00: 0.097295 vs 0.096418`, `fan/id_04: 0.107564 vs 0.107620`, `slider/id_06: 0.144344 vs 0.145045`), and (b) it cuts `val_normal` phone drift dramatically on both Standard (`+84–162%` vs `+193–608%`) and Held-Out #2 (`+37–66%` vs `+232–3347%`) without stripping amplitude/spectral-variance cues needed for `fan`. Low drift alone is insufficient: `cmn_band` achieved near-zero drift (`-2.1%` to `+13.8%`) only by erasing absolute per-bin variance, collapsing `fan` discrimination.
> 3. **Optimism Disclosure:** All `opt_b_clip_dc` test metrics were already computed and visible when the final selection was confirmed, so `opt_b_clip_dc` / Phase 3 Final test numbers carry **selection optimism** even though the decision rests on `val_normal` evidence and multi-seed validation.

### 4.2 All 8 Variants Side-by-Side (4 Key Scopes, Seed `42`, `val_normal_selection.json` & `phone_followup_summary.json`)

| Option | Scope | `val_loss` | Val Std Drift% / FPR | Val HO2 Drift% / FPR | Clean AUC | Std Phone AUC | Std FPR@Clean | Std Drift% | Std Recal FPR / F1 | HO2 AUC | HO2 Drift% | HO2 Recal FPR / F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_phase1` | `fan/id_00` | 0.096418 | 261.82% / 1.0000 | 258.78% / 1.0000 | 0.8207 | 0.6372 | 1.0000 | 268.99% | 0.1089 / 0.2547 | 0.6823 | 260.35% | 0.0297 / 0.1938 |
| `baseline_phase1` | `fan/id_04` | 0.107620 | 607.80% / 1.0000 | 3347.45% / 1.0000 | 0.9110 | 0.6385 | 1.0000 | 611.43% | 0.0481 / 0.3270 | 0.6731 | 3413.41% | 0.0673 / 0.4829 |
| `baseline_phase1` | `slider/id_00` | 0.112220 | 522.28% / 1.0000 | 976.82% / 1.0000 | 1.0000 | 0.5324 | 1.0000 | 537.46% | 0.0841 / 0.0055 | 0.6479 | 997.56% | 0.0561 / 0.5520 |
| `baseline_phase1` | `slider/id_06` | 0.145045 | 193.09% / 1.0000 | 231.61% / 1.0000 | 0.9638 | 0.9977 | 1.0000 | 204.51% | 0.0556 / 0.9778 | 0.8897 | 251.13% | 0.1111 / 0.8554 |
| `opt_a_non_telephony_aug` | `fan/id_00` | 0.113879 | 1277.33% / 1.0000 | 1797.87% / 1.0000 | 0.7070 | 0.6286 | 1.0000 | 1299.37% | 0.0396 / 0.2585 | 0.5217 | 1825.70% | 0.0099 / 0.0385 |
| `opt_a_non_telephony_aug` | `fan/id_04` | 0.112335 | 340.42% / 1.0000 | 195.78% / 1.0000 | 0.8975 | 0.5618 | 1.0000 | 344.43% | 0.0385 / 0.2617 | 0.7396 | 193.29% | 0.0192 / 0.0609 |
| `opt_a_non_telephony_aug` | `slider/id_00` | 0.120207 | 178.34% / 1.0000 | 93.92% / 1.0000 | 1.0000 | 0.8360 | 1.0000 | 189.54% | 0.0748 / 0.8315 | 0.6196 | 102.83% | 0.0654 / 0.1385 |
| `opt_a_non_telephony_aug` | `slider/id_06` | 0.152026 | 80.91% / 1.0000 | 52.10% / 0.6038 | 0.9630 | 0.8772 | 1.0000 | 97.49% | 0.0926 / 0.0619 | 0.7549 | 64.11% | 0.1667 / 0.1333 |
| `opt_b_clip_dc` | `fan/id_00` | 0.097295 | 84.15% / 1.0000 | 59.83% / 1.0000 | 0.8203 | 0.6477 | 1.0000 | 82.57% | 0.0495 / 0.1930 | 0.6438 | 60.27% | 0.0594 / 0.1726 |
| `opt_b_clip_dc` | `fan/id_04` | 0.107564 | 109.47% / 1.0000 | 65.63% / 1.0000 | 0.9253 | 0.8583 | 1.0000 | 109.23% | 0.0481 / 0.1273 | 0.6609 | 64.17% | 0.0192 / 0.3010 |
| `opt_b_clip_dc` | `slider/id_00` | 0.116948 | 162.31% / 1.0000 | 57.93% / 0.3458 | 1.0000 | 0.7505 | 1.0000 | 165.99% | 0.0280 / 0.0056 | 0.7342 | 57.54% | 0.0467 / 0.0000 |
| `opt_b_clip_dc` | `slider/id_06` | 0.144344 | 146.08% / 1.0000 | 37.25% / 0.0755 | 0.9630 | 0.9542 | 1.0000 | 156.02% | 0.0741 / 0.7763 | 0.8860 | 41.97% | 0.0556 / 0.3423 |
| `opt_c_cmn_band` | `fan/id_00` | 0.846873 | 0.38% / 0.0693 | -1.41% / 0.0297 | 0.5339 | 0.5701 | 0.0891 | 0.11% | 0.0693 / 0.1477 | 0.5455 | -1.40% | 0.0990 / 0.1987 |
| `opt_c_cmn_band` | `fan/id_04` | 0.890635 | -1.27% / 0.0388 | -2.97% / 0.0291 | 0.4963 | 0.5049 | 0.0288 | -2.11% | 0.0385 / 0.0499 | 0.5201 | -3.98% | 0.0385 / 0.0552 |
| `opt_c_cmn_band` | `slider/id_00` | 0.626708 | -0.34% / 0.0374 | 1.24% / 0.0280 | 1.0000 | 0.9979 | 0.0748 | 0.17% | 0.1028 / 0.9848 | 0.9733 | 1.19% | 0.0748 / 0.9861 |
| `opt_c_cmn_band` | `slider/id_06` | 0.247061 | 13.25% / 0.0566 | 1.71% / 0.0189 | 0.9698 | 0.9698 | 0.0370 | 13.82% | 0.0370 / 0.9036 | 0.9101 | 3.23% | 0.0370 / 0.6212 |
| `opt_d_clip_dc_plus_aug` | `fan/id_00` | 0.118163 | 223.32% / 1.0000 | 151.31% / 1.0000 | 0.6788 | 0.5005 | 1.0000 | 222.39% | 0.0693 / 0.2458 | 0.4443 | 145.97% | 0.0297 / 0.1321 |
| `opt_d_clip_dc_plus_aug` | `fan/id_04` | 0.113964 | 86.81% / 1.0000 | 35.79% / 1.0000 | 0.8815 | 0.6771 | 1.0000 | 85.90% | 0.0192 / 0.0609 | 0.7021 | 35.77% | 0.0577 / 0.4675 |
| `opt_d_clip_dc_plus_aug` | `slider/id_00` | 0.120138 | 138.80% / 1.0000 | 67.30% / 0.5047 | 1.0000 | 0.8116 | 1.0000 | 154.96% | 0.0654 / 0.1850 | 0.7128 | 70.95% | 0.0467 / 0.2084 |
| `opt_d_clip_dc_plus_aug` | `slider/id_06` | 0.147131 | 89.72% / 1.0000 | 25.18% / 0.0943 | 0.9630 | 0.9709 | 1.0000 | 100.47% | 0.1111 / 0.9674 | 0.8023 | 31.37% | 0.0926 / 0.0619 |
| `opt_a_strict_rule2` | `fan/id_00` | 0.100805 | 276.68% / 1.0000 | 352.33% / 1.0000 | 0.7826 | 0.7100 | 1.0000 | 282.15% | 0.0396 / 0.1445 | 0.5805 | 357.92% | 0.0990 / 0.1830 |
| `opt_a_strict_rule2` | `fan/id_04` | 0.109089 | 248.20% / 1.0000 | 1307.00% / 1.0000 | 0.9118 | 0.7458 | 1.0000 | 249.78% | 0.0385 / 0.0606 | 0.2154 | 1347.08% | 0.0962 / 0.0753 |
| `opt_a_strict_rule2` | `slider/id_00` | 0.115235 | 231.36% / 1.0000 | 191.66% / 1.0000 | 1.0000 | 0.7780 | 1.0000 | 237.95% | 0.1308 / 0.6643 | 0.8786 | 198.64% | 0.0935 / 0.7881 |
| `opt_a_strict_rule2` | `slider/id_06` | 0.147306 | 302.60% / 1.0000 | 337.19% / 1.0000 | 0.9630 | 0.9515 | 1.0000 | 307.58% | 0.0556 / 0.8571 | 0.9538 | 344.41% | 0.0556 / 0.9112 |
| `opt_e_clip_dc_strict_rule2` | `fan/id_00` | 0.110438 | 116.13% / 1.0000 | 114.95% / 1.0000 | 0.7903 | 0.6808 | 1.0000 | 117.66% | 0.0891 / 0.1834 | 0.5778 | 114.31% | 0.0396 / 0.0475 |
| `opt_e_clip_dc_strict_rule2` | `fan/id_04` | 0.111056 | 86.01% / 1.0000 | 52.58% / 1.0000 | 0.9001 | 0.8847 | 1.0000 | 86.21% | 0.0288 / 0.7641 | 0.7819 | 52.09% | 0.0192 / 0.1959 |
| `opt_e_clip_dc_strict_rule2` | `slider/id_00` | 0.118205 | 86.23% / 0.7009 | 56.32% / 0.4206 | 1.0000 | 0.9079 | 0.7196 | 94.19% | 0.1028 / 0.7868 | 0.6686 | 58.81% | 0.0935 / 0.0163 |
| `opt_e_clip_dc_strict_rule2` | `slider/id_06` | 0.151891 | 85.38% / 1.0000 | 22.72% / 0.0755 | 0.9630 | 0.8298 | 1.0000 | 103.75% | 0.1296 / 0.0606 | 0.7601 | 31.72% | 0.1296 / 0.0206 |
| `opt_mel_300_3400` | `fan/id_00` | 0.336946 | 92.73% / 1.0000 | 85.51% / 1.0000 | 0.8242 | 0.6133 | 1.0000 | 96.99% | 0.0891 / 0.2881 | 0.5172 | 89.01% | 0.0594 / 0.0565 |
| `opt_mel_300_3400` | `fan/id_04` | 0.341661 | 545.88% / 1.0000 | 434.61% / 1.0000 | 0.9526 | 0.5401 | 1.0000 | 561.32% | 0.0577 / 0.4872 | 0.5120 | 444.01% | 0.0192 / 0.4716 |
| `opt_mel_300_3400` | `slider/id_00` | 0.347105 | 972.06% / 1.0000 | 2157.70% / 1.0000 | 0.9997 | 0.7862 | 1.0000 | 990.70% | 0.0935 / 0.5272 | 0.5058 | 2197.49% | 0.0654 / 0.0431 |
| `opt_mel_300_3400` | `slider/id_06` | 0.296743 | 56.54% / 0.9434 | 79.28% / 1.0000 | 0.9559 | 0.8115 | 0.8889 | 62.44% | 0.0556 / 0.0426 | 0.7672 | 87.92% | 0.1296 / 0.0800 |

### 4.3 Why `opt_a_strict_rule2` Inverted on `fan/id_04` Held-Out #2 (`AUC = 0.2154`) & Loudness-Cue Hypothesis

- **Root Cause of `fan/id_04` Inversion (`0.2154 < 0.50`):** Without DC removal (`clip_norm_mode=none`), `phone_stress.py` applies per-clip AGC (`gain = target_rms / rms`). On clean `fan/id_04` test clips, abnormal recordings are louder than normal (`mean RMS 0.00633 vs 0.00531`). When Held-Out #2 scales all clips up to `target_rms = 0.25`, normal clips receive a larger positive gain (`~+33 dB`), amplifying background noise and shifting log-mel energy higher for normal clips (`opt_a_strict_rule2` Held-Out #2 mean score `1.8765` normal vs `1.4773` abnormal) than for abnormal clips, inverting the score ordering.
- **Hypothesis — Clean-Audio Loudness Reliance (`artifacts/phase3/loudness_cue_analysis.json`):** *Hypothesis:* Un-normalized log-mel autoencoders (`clip_norm_mode=none`) partially rely on clip-level overall loudness as an anomaly proxy whenever normal and abnormal RMS differ systematically, and `clip_dc` removes mean log-mel loudness shifts across time while preserving spectral shape.

| Scope | Clean Normal RMS | Clean Abnormal RMS | RMS-Only AUC (Louder Abn) | RMS-Only Sym AUC | Baseline Pearson / Spearman `(RMS, Score)` | Phase 3 `clip_dc` Pearson / Spearman `(RMS, Score)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fan/id_00` | 0.00490 | 0.00661 | 0.6927 | 0.6927 | +0.3692 / +0.3566 | +0.4359 / +0.4333 |
| `fan/id_02` | 0.00574 | 0.00516 | 0.3302 | 0.6698 | -0.8312 / -0.7392 | -0.8550 / -0.7268 |
| `fan/id_04` | 0.00531 | 0.00633 | 0.9396 | 0.9396 | +0.5038 / +0.5878 | +0.5252 / +0.5600 |
| `fan/id_06` | 0.00564 | 0.00484 | 0.2936 | 0.7064 | -0.5870 / -0.5828 | -0.5247 / -0.4639 |
| `slider/id_00` | 0.00375 | 0.00904 | 1.0000 | 1.0000 | +0.7745 / +0.4055 | +0.8048 / +0.4853 |
| `slider/id_02` | 0.00537 | 0.00594 | 0.6638 | 0.6638 | +0.6944 / +0.6589 | +0.7298 / +0.6655 |
| `slider/id_04` | 0.00543 | 0.00604 | 0.8427 | 0.8427 | +0.3842 / +0.2583 | +0.3665 / +0.2203 |
| `slider/id_06` | 0.00534 | 0.00584 | 0.6804 | 0.6804 | +0.3980 / +0.4872 | +0.3473 / +0.3891 |

*Interpretation:* On `slider/id_00`, RMS alone achieves **`1.0000` AUC** (`abnormal` is `2.4x` louder than `normal`), and on `fan/id_04`, RMS alone reaches **`0.9396` AUC** — confirming our hypothesis that MIMII `6 dB` test splits contain strong clip-level loudness differences (`0.66–1.00` symmetric RMS AUC), explaining why AGC-heavy stress degradations disrupt clean score rankings.

## 5. Priority D — Undertraining Check (`50 -> 100` Epochs, Seed `42`)

| Scope | Base Epochs / `best_val` | 100-Epoch Ran (`best_ep`) / `best_val` | 100-Ep Clean AUC / F1 | Base Std Phone AUC | 100-Ep Std Phone AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `slider/id_00` | 50 / 0.112220 | 65 (`57`) / 0.112814 | 1.0000 / 0.9958 | 0.5324 | 0.4821 |
| `slider/id_02` | 50 / 0.111511 | 61 (`53`) / 0.110506 | 0.9922 / 0.9498 | 0.7481 | 0.7303 |
| `slider/id_04` | 50 / 0.119342 | 48 (`40`) / 0.120838 | 0.9835 / 0.9916 | 0.9997 | 0.5145 |

*Source:* `artifacts/studies/undertraining/undertraining_summary.json`. Extending `epochs` from `50 -> 100` (`patience=8`) gave no meaningful `val_loss` or clean AUC improvement (`slider/id_00: 0.112220 -> 0.112814`, `slider/id_02: 0.111511 -> 0.110506`, `slider/id_04: 0.119342 -> 0.120838`), while `slider/id_04` single-run Standard Phone AUC swung violently from **`0.9997` down to `0.5145`** despite virtually identical clean AUC (`0.9834 -> 0.9835`). This directly demonstrates that **single-run stress AUC is unstable**, making multi-seed evaluation mandatory before claiming any phone-AUC gain.

## 6. Multi-Seed Verification (`seeds 42, 43, 44`, `artifacts/phase3/multiseed_comparison.json`)

Reported strictly on the 4 key scopes; no stress-AUC change is called an improvement unless mean separation exceeds seed spread (`min/max` interval and `mean +/- std`).

| Scope | Family (`seeds 42,43,44`) | Clean AUC `mean±std [min, max]` | Clean F1 (`p95`) | Clean F1 (`ms15`) | Std Phone AUC `mean±std [min, max]` | Std Drift% `mean±std [min, max]` | Std Recal FPR (`ms15`) | Held-Out #2 AUC `mean±std [min, max]` | Held-Out #2 Drift% `mean±std [min, max]` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fan/id_00` | `baseline` | 0.7952±0.0400 [0.7491, 0.8207] | 0.4218±0.1023 | 0.4371±0.1032 | 0.5363±0.0938 [0.4519, 0.6372] | +527.35%±236.17% [268.99%, 732.12%] | 0.0825±0.0605 | 0.6059±0.0699 [0.5452, 0.6823] | +709.97%±557.70% [260.35%, 1334.04%] |
| `fan/id_00` | `phase3_final` | 0.7930±0.0548 [0.7299, 0.8288] | 0.3408±0.1099 | 0.3989±0.0464 | 0.5859±0.0584 [0.5317, 0.6477] | +109.84%±58.21% [70.27%, 176.67%] | 0.1089±0.0099 | 0.5825±0.0554 [0.5361, 0.6438] | +85.54%±36.43% [60.27%, 127.30%] |
| `fan/id_04` | `baseline` | 0.9150±0.0087 [0.9090, 0.9250] | 0.5285±0.0174 | 0.5818±0.0158 | 0.5764±0.0579 [0.5240, 0.6385] | +1629.11%±1595.80% [611.43%, 3468.30%] | 0.0769±0.0255 | 0.6105±0.0689 [0.5366, 0.6731] | +3679.80%±2264.32% [1560.46%, 6065.53%] |
| `fan/id_04` | `phase3_final` | 0.9173±0.0071 [0.9116, 0.9253] | 0.5452±0.0278 | 0.5624±0.0173 | 0.8869±0.0433 [0.8583, 0.9368] | +104.23%±14.52% [87.87%, 115.60%] | 0.0609±0.0111 | 0.6870±0.1341 [0.5678, 0.8322] | +61.17%±4.34% [56.19%, 64.17%] |
| `slider/id_00` | `baseline` | 1.0000±0.0000 [1.0000, 1.0000] | 0.9958±0.0000 | 0.9907±0.0021 | 0.5902±0.1263 [0.5032, 0.7351] | +738.14%±234.35% [537.46%, 995.69%] | 0.0903±0.0471 | 0.4162±0.2014 [0.2825, 0.6479] | +1579.31%±922.73% [997.56%, 2643.24%] |
| `slider/id_00` | `phase3_final` | 1.0000±0.0000 [1.0000, 1.0000] | 0.9967±0.0016 | 0.9903±0.0042 | 0.8136±0.0635 [0.7505, 0.8775] | +154.10%±10.67% [145.37%, 165.99%] | 0.1059±0.0215 | 0.7800±0.0627 [0.7342, 0.8514] | +63.55%±7.21% [57.54%, 71.55%] |
| `slider/id_06` | `baseline` | 0.9633±0.0005 [0.9630, 0.9638] | 0.9151±0.0781 | 0.9335±0.0601 | 0.8678±0.2193 [0.6146, 0.9977] | +579.88%±403.54% [204.51%, 1006.67%] | 0.0864±0.0701 | 0.9245±0.0389 [0.8897, 0.9665] | +836.55%±563.66% [251.13%, 1375.58%] |
| `slider/id_06` | `phase3_final` | 0.9630±0.0000 [0.9630, 0.9630] | 0.9053±0.0309 | 0.9419±0.0062 | 0.9190±0.0715 [0.8367, 0.9661] | +145.92%±12.81% [131.51%, 156.02%] | 0.0988±0.0427 | 0.8382±0.0429 [0.8032, 0.8860] | +44.74%±4.14% [41.97%, 49.50%] |

*Multi-seed Conclusions:* (1) **Clean AUC:** tied well within seed spread across all 4 scopes (`fan/id_00`: `0.7952±0.0400` vs `0.7930±0.0548`; `fan/id_04`: `0.9150±0.0087` vs `0.9173±0.0071`; `slider/id_00`: `1.0000±0.0000` both; `slider/id_06`: `0.9633±0.0005` vs `0.9630±0.0000`). (2) **Normal-Score Drift %:** Phase 3 Final reduces drift with zero `[min, max]` interval overlap across all 4 scopes on both Standard Phone and Held-Out #2 (e.g., `slider/id_00` Held-Out #2 `+1579.31%±922.73%` -> `+63.55%±7.21%`; `fan/id_00` Standard `+527.35%±236.17%` -> `+109.84%±58.21%`). (3) **Stress AUC beyond seed spread:** Phase 3 Final beats Baseline beyond seed spread on `fan/id_04` Standard (`0.8869±0.0433` vs `0.5764±0.0579`, zero overlap) and `slider/id_00` Standard (`0.8136±0.0635` vs `0.5902±0.1263`, zero overlap) & Held-Out #2 (`0.7800±0.0627` vs `0.4162±0.2014`, zero overlap); `fan/id_00` and `slider/id_06` stress-AUC intervals overlap and are **not** claimed as ranking improvements.

## 7. Priority B — Threshold Calibration Study (`artifacts/phase3/threshold_sweep_8scopes.json`)

- **How `n_std_warning=1.5` and `n_std_critical=3.0` Were Chosen:** Chosen strictly on `val_normal` clips by matching the `~5–8%` warning validation FPR (`mean+1.5std`: `4.9%–8.4%` val FPR) and `~1–3%` critical validation FPR (`mean+3.0std`: `0.0%–3.8%` val FPR) implied by `p95`/`p99`, **without looking at test recall, F1, or AUC**.
- **Skewness & Small-`n` Warning (`n_val=53`):** Validation-normal top-10% MSE scores are strongly right-skewed (`val_skew = 0.64 to 3.68`). Notice that `mean+k*std` only *appears* to produce narrower 95% bootstrap CIs (`13%–40%` width on `mean+1.5std` vs `23%–74%` on `p95` at `n_val=53`) because a Gaussian parametric formula ignores extreme right-tail order-statistic variance. Empirical `p99` at `n=53–107` depends on 1–2 clips and collapses recall (`slider/id_06` `p99` recall `0.0000`). Both `slider/id_04` and `slider/id_06` (`n_val=53`) have insufficient validation sample size for reliable empirical tail percentiles (`p95` CI width `51.1%` and `74.4%`).

### Full 8-Scope × 9-Rule Comparison (Phase 3 Final & Baseline)

| Family | Scope (`n_val`, `skew`) | Rule | Threshold | 95% Val Bootstrap CI (Width%) | Val FPR | Test FPR | Test Recall | Test F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `phase3_final` | `fan/id_00` (`101`, `2.98`) | `p90` | 0.135957 | [0.126058, 0.143652] (12.9%) | 0.1089 | 0.0990 | 0.3931 | 0.5546 |
| `phase3_final` | `fan/id_00` (`101`, `2.98`) | `p95` | 0.143652 | [0.134853, 0.171637] (25.6%) | 0.0594 | 0.0594 | 0.2776 | 0.4297 |
| `phase3_final` | `fan/id_00` (`101`, `2.98`) | `p99` | 0.189911 | [0.143652, 0.227579] (44.2%) | 0.0198 | 0.0198 | 0.0909 | 0.1659 |
| `phase3_final` | `fan/id_00` (`101`, `2.98`) | `mean+1.5std` | 0.144669 | [0.130685, 0.159156] (19.7%) | 0.0495 | 0.0594 | 0.2678 | 0.4176 |
| `phase3_final` | `fan/id_00` (`101`, `2.98`) | `mean+2.0std` | 0.154318 | [0.136721, 0.172257] (23.0%) | 0.0495 | 0.0297 | 0.1843 | 0.3093 |
| `phase3_final` | `fan/id_00` (`101`, `2.98`) | `mean+2.5std` | 0.163966 | [0.142643, 0.185439] (26.1%) | 0.0297 | 0.0198 | 0.1523 | 0.2633 |
| `phase3_final` | `fan/id_00` (`101`, `2.98`) | `mean+3.0std` | 0.173614 | [0.148662, 0.198807] (28.9%) | 0.0198 | 0.0198 | 0.1278 | 0.2256 |
| `phase3_final` | `fan/id_00` (`101`, `2.98`) | `log_mean+1.5std` | 0.141365 | [0.129981, 0.153811] (16.9%) | 0.0693 | 0.0792 | 0.3071 | 0.4630 |
| `phase3_final` | `fan/id_00` (`101`, `2.98`) | `median+2.0mad` | 0.129515 | [0.120199, 0.136044] (12.2%) | 0.1386 | 0.1485 | 0.5061 | 0.6561 |
| `phase3_final` | `fan/id_02` (`102`, `0.89`) | `p90` | 0.176539 | [0.172752, 0.181849] (5.2%) | 0.1078 | 0.0792 | 0.9749 | 0.9763 |
| `phase3_final` | `fan/id_02` (`102`, `0.89`) | `p95` | 0.181886 | [0.176470, 0.189509] (7.2%) | 0.0588 | 0.0396 | 0.8635 | 0.9212 |
| `phase3_final` | `fan/id_02` (`102`, `0.89`) | `p99` | 0.190569 | [0.181916, 0.190814] (4.7%) | 0.0196 | 0.0198 | 0.7047 | 0.8241 |
| `phase3_final` | `fan/id_02` (`102`, `0.89`) | `mean+1.5std` | 0.178766 | [0.175565, 0.181580] (3.4%) | 0.0686 | 0.0396 | 0.9359 | 0.9614 |
| `phase3_final` | `fan/id_02` (`102`, `0.89`) | `mean+2.0std` | 0.182782 | [0.179042, 0.186101] (3.9%) | 0.0392 | 0.0297 | 0.8440 | 0.9113 |
| `phase3_final` | `fan/id_02` (`102`, `0.89`) | `mean+2.5std` | 0.186799 | [0.182288, 0.190715] (4.5%) | 0.0392 | 0.0198 | 0.7744 | 0.8701 |
| `phase3_final` | `fan/id_02` (`102`, `0.89`) | `mean+3.0std` | 0.190815 | [0.185680, 0.195347] (5.1%) | 0.0000 | 0.0099 | 0.6936 | 0.8177 |
| `phase3_final` | `fan/id_02` (`102`, `0.89`) | `log_mean+1.5std` | 0.178772 | [0.175657, 0.181545] (3.3%) | 0.0686 | 0.0396 | 0.9359 | 0.9614 |
| `phase3_final` | `fan/id_02` (`102`, `0.89`) | `median+2.0mad` | 0.180873 | [0.177907, 0.184599] (3.7%) | 0.0686 | 0.0396 | 0.8830 | 0.9324 |
| `phase3_final` | `fan/id_04` (`103`, `3.68`) | `p90` | 0.139374 | [0.132487, 0.153693] (15.2%) | 0.1068 | 0.1250 | 0.7529 | 0.8411 |
| `phase3_final` | `fan/id_04` (`103`, `3.68`) | `p95` | 0.154362 | [0.138375, 0.190866] (34.0%) | 0.0583 | 0.0577 | 0.4109 | 0.5755 |
| `phase3_final` | `fan/id_04` (`103`, `3.68`) | `p99` | 0.201864 | [0.154897, 0.230497] (37.5%) | 0.0194 | 0.0000 | 0.2011 | 0.3349 |
| `phase3_final` | `fan/id_04` (`103`, `3.68`) | `mean+1.5std` | 0.153509 | [0.139024, 0.165988] (17.6%) | 0.0583 | 0.0577 | 0.4167 | 0.5812 |
| `phase3_final` | `fan/id_04` (`103`, `3.68`) | `mean+2.0std` | 0.162064 | [0.143818, 0.177722] (20.9%) | 0.0485 | 0.0385 | 0.3477 | 0.5116 |
| `phase3_final` | `fan/id_04` (`103`, `3.68`) | `mean+2.5std` | 0.170620 | [0.148537, 0.189539] (24.0%) | 0.0388 | 0.0192 | 0.3305 | 0.4946 |
| `phase3_final` | `fan/id_04` (`103`, `3.68`) | `mean+3.0std` | 0.179175 | [0.153234, 0.201275] (26.8%) | 0.0291 | 0.0096 | 0.3247 | 0.4892 |
| `phase3_final` | `fan/id_04` (`103`, `3.68`) | `log_mean+1.5std` | 0.150033 | [0.138307, 0.161204] (15.3%) | 0.0583 | 0.0673 | 0.4770 | 0.6372 |
| `phase3_final` | `fan/id_04` (`103`, `3.68`) | `median+2.0mad` | 0.133721 | [0.129547, 0.139667] (7.6%) | 0.1553 | 0.1827 | 0.9483 | 0.9469 |
| `phase3_final` | `fan/id_06` (`102`, `3.07`) | `p90` | 0.128966 | [0.124374, 0.134519] (7.9%) | 0.1078 | 0.1188 | 1.0000 | 0.9837 |
| `phase3_final` | `fan/id_06` (`102`, `3.07`) | `p95` | 0.134558 | [0.128062, 0.159044] (23.0%) | 0.0588 | 0.0891 | 1.0000 | 0.9877 |
| `phase3_final` | `fan/id_06` (`102`, `3.07`) | `p99` | 0.182007 | [0.134589, 0.188155] (29.4%) | 0.0196 | 0.0000 | 0.6427 | 0.7825 |
| `phase3_final` | `fan/id_06` (`102`, `3.07`) | `mean+1.5std` | 0.136357 | [0.127133, 0.145783] (13.7%) | 0.0490 | 0.0792 | 1.0000 | 0.9890 |
| `phase3_final` | `fan/id_06` (`102`, `3.07`) | `mean+2.0std` | 0.143136 | [0.131356, 0.154886] (16.4%) | 0.0294 | 0.0693 | 0.9917 | 0.9862 |
| `phase3_final` | `fan/id_06` (`102`, `3.07`) | `mean+2.5std` | 0.149915 | [0.135558, 0.163995] (19.0%) | 0.0294 | 0.0396 | 0.9474 | 0.9675 |
| `phase3_final` | `fan/id_06` (`102`, `3.07`) | `mean+3.0std` | 0.156695 | [0.139761, 0.173173] (21.3%) | 0.0294 | 0.0297 | 0.8975 | 0.9419 |
| `phase3_final` | `fan/id_06` (`102`, `3.07`) | `log_mean+1.5std` | 0.134441 | [0.126755, 0.143002] (12.1%) | 0.0588 | 0.0891 | 1.0000 | 0.9877 |
| `phase3_final` | `fan/id_06` (`102`, `3.07`) | `median+2.0mad` | 0.125244 | [0.119759, 0.131016] (9.0%) | 0.1373 | 0.1287 | 1.0000 | 0.9823 |
| `phase3_final` | `slider/id_00` (`107`, `1.54`) | `p90` | 0.188705 | [0.174110, 0.218445] (23.5%) | 0.1028 | 0.1028 | 1.0000 | 0.9848 |
| `phase3_final` | `slider/id_00` (`107`, `1.54`) | `p95` | 0.219147 | [0.186579, 0.247099] (27.6%) | 0.0561 | 0.0280 | 1.0000 | 0.9958 |
| `phase3_final` | `slider/id_00` (`107`, `1.54`) | `p99` | 0.254889 | [0.219717, 0.258492] (15.2%) | 0.0187 | 0.0000 | 1.0000 | 1.0000 |
| `phase3_final` | `slider/id_00` (`107`, `1.54`) | `mean+1.5std` | 0.194052 | [0.178768, 0.209832] (16.0%) | 0.0841 | 0.0654 | 1.0000 | 0.9903 |
| `phase3_final` | `slider/id_00` (`107`, `1.54`) | `mean+2.0std` | 0.210732 | [0.192006, 0.229534] (17.8%) | 0.0748 | 0.0280 | 1.0000 | 0.9958 |
| `phase3_final` | `slider/id_00` (`107`, `1.54`) | `mean+2.5std` | 0.227411 | [0.205581, 0.249337] (19.2%) | 0.0374 | 0.0280 | 1.0000 | 0.9958 |
| `phase3_final` | `slider/id_00` (`107`, `1.54`) | `mean+3.0std` | 0.244091 | [0.218876, 0.269124] (20.6%) | 0.0280 | 0.0093 | 1.0000 | 0.9986 |
| `phase3_final` | `slider/id_00` (`107`, `1.54`) | `log_mean+1.5std` | 0.191768 | [0.176877, 0.207756] (16.1%) | 0.0841 | 0.0748 | 1.0000 | 0.9889 |
| `phase3_final` | `slider/id_00` (`107`, `1.54`) | `median+2.0mad` | 0.180411 | [0.166895, 0.205361] (21.3%) | 0.1308 | 0.1215 | 1.0000 | 0.9821 |
| `phase3_final` | `slider/id_02` (`107`, `1.83`) | `p90` | 0.177462 | [0.160746, 0.208391] (26.8%) | 0.1028 | 0.0841 | 0.9925 | 0.9797 |
| `phase3_final` | `slider/id_02` (`107`, `1.83`) | `p95` | 0.212438 | [0.176689, 0.230505] (25.3%) | 0.0561 | 0.0280 | 0.7715 | 0.8655 |
| `phase3_final` | `slider/id_02` (`107`, `1.83`) | `p99` | 0.244639 | [0.215653, 0.248753] (13.5%) | 0.0187 | 0.0093 | 0.6929 | 0.8168 |
| `phase3_final` | `slider/id_02` (`107`, `1.83`) | `mean+1.5std` | 0.184581 | [0.168422, 0.198324] (16.2%) | 0.0748 | 0.0654 | 0.9588 | 0.9660 |
| `phase3_final` | `slider/id_02` (`107`, `1.83`) | `mean+2.0std` | 0.199454 | [0.179789, 0.215960] (18.1%) | 0.0654 | 0.0654 | 0.8727 | 0.9191 |
| `phase3_final` | `slider/id_02` (`107`, `1.83`) | `mean+2.5std` | 0.214327 | [0.191120, 0.233660] (19.8%) | 0.0561 | 0.0187 | 0.7678 | 0.8650 |
| `phase3_final` | `slider/id_02` (`107`, `1.83`) | `mean+3.0std` | 0.229200 | [0.202325, 0.251272] (21.4%) | 0.0280 | 0.0093 | 0.7191 | 0.8348 |
| `phase3_final` | `slider/id_02` (`107`, `1.83`) | `log_mean+1.5std` | 0.181644 | [0.166610, 0.195571] (15.9%) | 0.0748 | 0.0748 | 0.9775 | 0.9739 |
| `phase3_final` | `slider/id_02` (`107`, `1.83`) | `median+2.0mad` | 0.171401 | [0.156344, 0.180354] (14.0%) | 0.1402 | 0.1121 | 0.9925 | 0.9743 |
| `phase3_final` | `slider/id_04` (`53`, `3.30`) | `p90` | 0.172384 | [0.159917, 0.226839] (38.8%) | 0.1132 | 0.1852 | 1.0000 | 0.9727 |
| `phase3_final` | `slider/id_04` (`53`, `3.30`) | `p95` | 0.211923 | [0.165753, 0.274054] (51.1%) | 0.0566 | 0.0556 | 1.0000 | 0.9916 |
| `phase3_final` | `slider/id_04` (`53`, `3.30`) | `p99` | 0.281500 | [0.198819, 0.329896] (46.6%) | 0.0189 | 0.0185 | 0.8371 | 0.9085 |
| `phase3_final` | `slider/id_04` (`53`, `3.30`) | `mean+1.5std` | 0.200787 | [0.168230, 0.235723] (33.6%) | 0.0755 | 0.0741 | 1.0000 | 0.9889 |
| `phase3_final` | `slider/id_04` (`53`, `3.30`) | `mean+2.0std` | 0.217875 | [0.176795, 0.260660] (38.5%) | 0.0566 | 0.0556 | 1.0000 | 0.9916 |
| `phase3_final` | `slider/id_04` (`53`, `3.30`) | `mean+2.5std` | 0.234964 | [0.185250, 0.285537] (42.7%) | 0.0377 | 0.0370 | 1.0000 | 0.9944 |
| `phase3_final` | `slider/id_04` (`53`, `3.30`) | `mean+3.0std` | 0.252052 | [0.193557, 0.311015] (46.6%) | 0.0189 | 0.0370 | 1.0000 | 0.9944 |
| `phase3_final` | `slider/id_04` (`53`, `3.30`) | `log_mean+1.5std` | 0.192305 | [0.167026, 0.224478] (29.9%) | 0.0755 | 0.1111 | 1.0000 | 0.9834 |
| `phase3_final` | `slider/id_04` (`53`, `3.30`) | `median+2.0mad` | 0.171018 | [0.153918, 0.189514] (20.8%) | 0.1132 | 0.1852 | 1.0000 | 0.9727 |
| `phase3_final` | `slider/id_06` (`53`, `3.02`) | `p90` | 0.230273 | [0.204019, 0.298300] (40.9%) | 0.1132 | 0.0370 | 1.0000 | 0.9889 |
| `phase3_final` | `slider/id_06` (`53`, `3.02`) | `p95` | 0.276273 | [0.213255, 0.418706] (74.4%) | 0.0566 | 0.0370 | 0.8764 | 0.9231 |
| `phase3_final` | `slider/id_06` (`53`, `3.02`) | `p99` | 0.421558 | [0.248100, 0.440100] (45.5%) | 0.0189 | 0.0185 | 0.0000 | 0.0000 |
| `phase3_final` | `slider/id_06` (`53`, `3.02`) | `mean+1.5std` | 0.270632 | [0.212105, 0.320353] (40.0%) | 0.0566 | 0.0370 | 0.9101 | 0.9419 |
| `phase3_final` | `slider/id_06` (`53`, `3.02`) | `mean+2.0std` | 0.298725 | [0.225196, 0.359568] (45.0%) | 0.0566 | 0.0370 | 0.3371 | 0.4959 |
| `phase3_final` | `slider/id_06` (`53`, `3.02`) | `mean+2.5std` | 0.326818 | [0.238181, 0.398959] (49.2%) | 0.0377 | 0.0370 | 0.0000 | 0.0000 |
| `phase3_final` | `slider/id_06` (`53`, `3.02`) | `mean+3.0std` | 0.354911 | [0.251249, 0.438255] (52.7%) | 0.0377 | 0.0185 | 0.0000 | 0.0000 |
| `phase3_final` | `slider/id_06` (`53`, `3.02`) | `log_mean+1.5std` | 0.254604 | [0.210951, 0.302861] (36.1%) | 0.0566 | 0.0370 | 0.9888 | 0.9832 |
| `phase3_final` | `slider/id_06` (`53`, `3.02`) | `median+2.0mad` | 0.202154 | [0.187694, 0.232032] (21.9%) | 0.2264 | 0.1667 | 1.0000 | 0.9519 |
| `baseline` | `fan/id_00` (`101`, `3.05`) | `p90` | 0.130299 | [0.123772, 0.143612] (15.2%) | 0.1089 | 0.0990 | 0.4767 | 0.6350 |
| `baseline` | `fan/id_00` (`101`, `3.05`) | `p95` | 0.143612 | [0.129567, 0.164585] (24.4%) | 0.0594 | 0.0198 | 0.2826 | 0.4389 |
| `baseline` | `fan/id_00` (`101`, `3.05`) | `p99` | 0.175864 | [0.143612, 0.221307] (44.2%) | 0.0198 | 0.0198 | 0.1081 | 0.1943 |
| `baseline` | `fan/id_00` (`101`, `3.05`) | `mean+1.5std` | 0.140952 | [0.128616, 0.153665] (17.8%) | 0.0693 | 0.0396 | 0.3071 | 0.4664 |
| `baseline` | `fan/id_00` (`101`, `3.05`) | `mean+2.0std` | 0.149822 | [0.134375, 0.165892] (21.0%) | 0.0495 | 0.0198 | 0.2260 | 0.3673 |
| `baseline` | `fan/id_00` (`101`, `3.05`) | `mean+2.5std` | 0.158692 | [0.140034, 0.177991] (23.9%) | 0.0297 | 0.0198 | 0.1769 | 0.2994 |
| `baseline` | `fan/id_00` (`101`, `3.05`) | `mean+3.0std` | 0.167562 | [0.145801, 0.189959] (26.4%) | 0.0198 | 0.0198 | 0.1376 | 0.2409 |
| `baseline` | `fan/id_00` (`101`, `3.05`) | `log_mean+1.5std` | 0.138054 | [0.127870, 0.149054] (15.3%) | 0.0693 | 0.0693 | 0.3563 | 0.5188 |
| `baseline` | `fan/id_00` (`101`, `3.05`) | `median+2.0mad` | 0.129138 | [0.120364, 0.137723] (13.4%) | 0.1188 | 0.1287 | 0.4963 | 0.6495 |
| `baseline` | `fan/id_02` (`102`, `0.64`) | `p90` | 0.180585 | [0.178245, 0.181913] (2.0%) | 0.1078 | 0.1089 | 0.9721 | 0.9708 |
| `baseline` | `fan/id_02` (`102`, `0.64`) | `p95` | 0.181917 | [0.180605, 0.185814] (2.9%) | 0.0588 | 0.0990 | 0.9554 | 0.9635 |
| `baseline` | `fan/id_02` (`102`, `0.64`) | `p99` | 0.192906 | [0.181917, 0.193567] (6.0%) | 0.0196 | 0.0198 | 0.7354 | 0.8448 |
| `baseline` | `fan/id_02` (`102`, `0.64`) | `mean+1.5std` | 0.181507 | [0.179046, 0.183978] (2.7%) | 0.0882 | 0.0990 | 0.9610 | 0.9664 |
| `baseline` | `fan/id_02` (`102`, `0.64`) | `mean+2.0std` | 0.185326 | [0.182402, 0.188231] (3.1%) | 0.0294 | 0.0495 | 0.8830 | 0.9310 |
| `baseline` | `fan/id_02` (`102`, `0.64`) | `mean+2.5std` | 0.189145 | [0.185707, 0.192521] (3.6%) | 0.0196 | 0.0396 | 0.8162 | 0.8933 |
| `baseline` | `fan/id_02` (`102`, `0.64`) | `mean+3.0std` | 0.192965 | [0.188976, 0.196812] (4.1%) | 0.0196 | 0.0198 | 0.7354 | 0.8448 |
| `baseline` | `fan/id_02` (`102`, `0.64`) | `log_mean+1.5std` | 0.181577 | [0.179142, 0.184036] (2.7%) | 0.0882 | 0.0990 | 0.9610 | 0.9664 |
| `baseline` | `fan/id_02` (`102`, `0.64`) | `median+2.0mad` | 0.184056 | [0.180797, 0.190381] (5.2%) | 0.0392 | 0.0594 | 0.9025 | 0.9405 |
| `baseline` | `fan/id_04` (`103`, `3.35`) | `p90` | 0.140561 | [0.132096, 0.156329] (17.2%) | 0.1068 | 0.1250 | 0.6753 | 0.7886 |
| `baseline` | `fan/id_04` (`103`, `3.35`) | `p95` | 0.158234 | [0.139957, 0.183541] (27.5%) | 0.0583 | 0.0385 | 0.3534 | 0.5179 |
| `baseline` | `fan/id_04` (`103`, `3.35`) | `p99` | 0.204693 | [0.159233, 0.214015] (26.8%) | 0.0194 | 0.0000 | 0.1264 | 0.2245 |
| `baseline` | `fan/id_04` (`103`, `3.35`) | `mean+1.5std` | 0.151942 | [0.140114, 0.163133] (15.2%) | 0.0583 | 0.0577 | 0.3994 | 0.5639 |
| `baseline` | `fan/id_04` (`103`, `3.35`) | `mean+2.0std` | 0.159942 | [0.144773, 0.173816] (18.2%) | 0.0485 | 0.0385 | 0.3477 | 0.5116 |
| `baseline` | `fan/id_04` (`103`, `3.35`) | `mean+2.5std` | 0.167942 | [0.149517, 0.184531] (20.8%) | 0.0388 | 0.0192 | 0.2586 | 0.4091 |
| `baseline` | `fan/id_04` (`103`, `3.35`) | `mean+3.0std` | 0.175941 | [0.154266, 0.195166] (23.2%) | 0.0291 | 0.0096 | 0.2126 | 0.3499 |
| `baseline` | `fan/id_04` (`103`, `3.35`) | `log_mean+1.5std` | 0.149174 | [0.139180, 0.159360] (13.5%) | 0.0583 | 0.0673 | 0.4454 | 0.6078 |
| `baseline` | `fan/id_04` (`103`, `3.35`) | `median+2.0mad` | 0.137301 | [0.131345, 0.143318] (8.7%) | 0.1165 | 0.1538 | 0.7816 | 0.8553 |
| `baseline` | `fan/id_06` (`102`, `2.65`) | `p90` | 0.130508 | [0.126227, 0.139068] (9.8%) | 0.1078 | 0.1287 | 1.0000 | 0.9823 |
| `baseline` | `fan/id_06` (`102`, `2.65`) | `p95` | 0.139251 | [0.129059, 0.161981] (23.6%) | 0.0588 | 0.0891 | 0.9806 | 0.9779 |
| `baseline` | `fan/id_06` (`102`, `2.65`) | `p99` | 0.180503 | [0.139397, 0.192387] (29.4%) | 0.0196 | 0.0000 | 0.7618 | 0.8648 |
| `baseline` | `fan/id_06` (`102`, `2.65`) | `mean+1.5std` | 0.138869 | [0.129102, 0.147214] (13.0%) | 0.0588 | 0.0990 | 0.9834 | 0.9780 |
| `baseline` | `fan/id_06` (`102`, `2.65`) | `mean+2.0std` | 0.146080 | [0.133946, 0.156439] (15.4%) | 0.0392 | 0.0594 | 0.9335 | 0.9574 |
| `baseline` | `fan/id_06` (`102`, `2.65`) | `mean+2.5std` | 0.153290 | [0.138765, 0.165731] (17.6%) | 0.0294 | 0.0495 | 0.8781 | 0.9283 |
| `baseline` | `fan/id_06` (`102`, `2.65`) | `mean+3.0std` | 0.160501 | [0.143618, 0.174961] (19.5%) | 0.0294 | 0.0198 | 0.8421 | 0.9115 |
| `baseline` | `fan/id_06` (`102`, `2.65`) | `log_mean+1.5std` | 0.137191 | [0.129084, 0.144774] (11.4%) | 0.0588 | 0.0990 | 0.9889 | 0.9808 |
| `baseline` | `fan/id_06` (`102`, `2.65`) | `median+2.0mad` | 0.134357 | [0.126881, 0.140681] (10.3%) | 0.0784 | 0.1089 | 1.0000 | 0.9850 |
| `baseline` | `slider/id_00` (`107`, `1.67`) | `p90` | 0.181325 | [0.164879, 0.204820] (22.0%) | 0.1028 | 0.0841 | 1.0000 | 0.9875 |
| `baseline` | `slider/id_00` (`107`, `1.67`) | `p95` | 0.211027 | [0.180067, 0.233081] (25.1%) | 0.0561 | 0.0280 | 1.0000 | 0.9958 |
| `baseline` | `slider/id_00` (`107`, `1.67`) | `p99` | 0.248317 | [0.215806, 0.255230] (15.9%) | 0.0187 | 0.0000 | 1.0000 | 1.0000 |
| `baseline` | `slider/id_00` (`107`, `1.67`) | `mean+1.5std` | 0.186083 | [0.169785, 0.200560] (16.5%) | 0.0841 | 0.0748 | 1.0000 | 0.9889 |
| `baseline` | `slider/id_00` (`107`, `1.67`) | `mean+2.0std` | 0.201827 | [0.181892, 0.219483] (18.6%) | 0.0561 | 0.0374 | 1.0000 | 0.9944 |
| `baseline` | `slider/id_00` (`107`, `1.67`) | `mean+2.5std` | 0.217570 | [0.193867, 0.238418] (20.5%) | 0.0374 | 0.0280 | 1.0000 | 0.9958 |
| `baseline` | `slider/id_00` (`107`, `1.67`) | `mean+3.0std` | 0.233314 | [0.205853, 0.256999] (21.9%) | 0.0187 | 0.0187 | 1.0000 | 0.9972 |
| `baseline` | `slider/id_00` (`107`, `1.67`) | `log_mean+1.5std` | 0.183508 | [0.168341, 0.198962] (16.7%) | 0.0841 | 0.0748 | 1.0000 | 0.9889 |
| `baseline` | `slider/id_00` (`107`, `1.67`) | `median+2.0mad` | 0.170060 | [0.160114, 0.190732] (18.0%) | 0.1308 | 0.1308 | 1.0000 | 0.9807 |
| `baseline` | `slider/id_02` (`107`, `1.66`) | `p90` | 0.170619 | [0.155510, 0.199609] (25.8%) | 0.1028 | 0.1028 | 0.9925 | 0.9761 |
| `baseline` | `slider/id_02` (`107`, `1.66`) | `p95` | 0.203369 | [0.170335, 0.219814] (24.3%) | 0.0561 | 0.0187 | 0.8689 | 0.9261 |
| `baseline` | `slider/id_02` (`107`, `1.66`) | `p99` | 0.224386 | [0.207110, 0.249291] (18.8%) | 0.0187 | 0.0093 | 0.7491 | 0.8547 |
| `baseline` | `slider/id_02` (`107`, `1.66`) | `mean+1.5std` | 0.179635 | [0.166134, 0.192019] (14.4%) | 0.0841 | 0.0654 | 0.9738 | 0.9738 |
| `baseline` | `slider/id_02` (`107`, `1.66`) | `mean+2.0std` | 0.193838 | [0.177386, 0.208554] (16.1%) | 0.0654 | 0.0280 | 0.9213 | 0.9535 |
| `baseline` | `slider/id_02` (`107`, `1.66`) | `mean+2.5std` | 0.208040 | [0.188357, 0.225283] (17.7%) | 0.0467 | 0.0093 | 0.8427 | 0.9128 |
| `baseline` | `slider/id_02` (`107`, `1.66`) | `mean+3.0std` | 0.222243 | [0.199819, 0.242115] (19.0%) | 0.0187 | 0.0093 | 0.7603 | 0.8620 |
| `baseline` | `slider/id_02` (`107`, `1.66`) | `log_mean+1.5std` | 0.177538 | [0.164980, 0.189631] (13.9%) | 0.0935 | 0.0748 | 0.9738 | 0.9720 |
| `baseline` | `slider/id_02` (`107`, `1.66`) | `median+2.0mad` | 0.172288 | [0.154426, 0.186261] (18.5%) | 0.0935 | 0.0935 | 0.9925 | 0.9779 |
| `baseline` | `slider/id_04` (`53`, `2.70`) | `p90` | 0.176779 | [0.161881, 0.227167] (36.9%) | 0.1132 | 0.1852 | 1.0000 | 0.9727 |
| `baseline` | `slider/id_04` (`53`, `2.70`) | `p95` | 0.202517 | [0.170652, 0.262060] (45.1%) | 0.0566 | 0.0926 | 1.0000 | 0.9861 |
| `baseline` | `slider/id_04` (`53`, `2.70`) | `p99` | 0.266974 | [0.183592, 0.298918] (43.2%) | 0.0189 | 0.0370 | 1.0000 | 0.9944 |
| `baseline` | `slider/id_04` (`53`, `2.70`) | `mean+1.5std` | 0.196568 | [0.168461, 0.223545] (28.0%) | 0.0566 | 0.0926 | 1.0000 | 0.9861 |
| `baseline` | `slider/id_04` (`53`, `2.70`) | `mean+2.0std` | 0.212211 | [0.176962, 0.245777] (32.4%) | 0.0566 | 0.0926 | 1.0000 | 0.9861 |
| `baseline` | `slider/id_04` (`53`, `2.70`) | `mean+2.5std` | 0.227854 | [0.185489, 0.267589] (36.0%) | 0.0377 | 0.0556 | 1.0000 | 0.9916 |
| `baseline` | `slider/id_04` (`53`, `2.70`) | `mean+3.0std` | 0.243497 | [0.194012, 0.289407] (39.2%) | 0.0189 | 0.0370 | 1.0000 | 0.9944 |
| `baseline` | `slider/id_04` (`53`, `2.70`) | `log_mean+1.5std` | 0.190957 | [0.168323, 0.216621] (25.3%) | 0.0566 | 0.1111 | 1.0000 | 0.9834 |
| `baseline` | `slider/id_04` (`53`, `2.70`) | `median+2.0mad` | 0.176869 | [0.156076, 0.198375] (23.9%) | 0.0943 | 0.1852 | 1.0000 | 0.9727 |
| `baseline` | `slider/id_06` (`53`, `2.85`) | `p90` | 0.233931 | [0.199470, 0.298812] (42.5%) | 0.1132 | 0.0370 | 1.0000 | 0.9889 |
| `baseline` | `slider/id_06` (`53`, `2.85`) | `p95` | 0.266068 | [0.225947, 0.405528] (67.5%) | 0.0566 | 0.0370 | 1.0000 | 0.9889 |
| `baseline` | `slider/id_06` (`53`, `2.85`) | `p99` | 0.406596 | [0.243870, 0.413532] (41.7%) | 0.0189 | 0.0000 | 0.0000 | 0.0000 |
| `baseline` | `slider/id_06` (`53`, `2.85`) | `mean+1.5std` | 0.266914 | [0.215211, 0.309920] (35.5%) | 0.0566 | 0.0370 | 1.0000 | 0.9889 |
| `baseline` | `slider/id_06` (`53`, `2.85`) | `mean+2.0std` | 0.293341 | [0.228014, 0.346562] (40.4%) | 0.0566 | 0.0370 | 0.7865 | 0.8696 |
| `baseline` | `slider/id_06` (`53`, `2.85`) | `mean+2.5std` | 0.319767 | [0.241329, 0.382432] (44.1%) | 0.0377 | 0.0370 | 0.2135 | 0.3455 |
| `baseline` | `slider/id_06` (`53`, `2.85`) | `mean+3.0std` | 0.346193 | [0.254533, 0.419198] (47.6%) | 0.0377 | 0.0185 | 0.0000 | 0.0000 |
| `baseline` | `slider/id_06` (`53`, `2.85`) | `log_mean+1.5std` | 0.253718 | [0.212710, 0.296517] (33.0%) | 0.0566 | 0.0370 | 1.0000 | 0.9889 |
| `baseline` | `slider/id_06` (`53`, `2.85`) | `median+2.0mad` | 0.209183 | [0.191391, 0.242372] (24.4%) | 0.1887 | 0.1296 | 1.0000 | 0.9622 |

## 8. Priority E — Offline Ensemble Check (`artifacts/phase3/offline_ensemble_p3.json`)

Combined calibrated AE (`Baseline` / `Phase 3 Final`) with `CNNEmbedding (per_machine_type)` via z-score fusion (`0.5/0.5` and `0.7/0.3`):

| AE Family | Scope | Weights `(w_ae, w_cnn)` | AE AUC | CNN AUC | Ens AUC | `delta_auc_vs_ae` | Ens pAUC | Ens F1 (`p95`) | Ens Rec / FPR (`p95`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `fan/id_00` | (0.5, 0.5) | 0.8207 | 0.7912 | 0.8288 | +0.0081 | 0.6909 | 0.4945 | 0.3292 / 0.0099 |
| `baseline` | `fan/id_00` | (0.7, 0.3) | 0.8207 | 0.7912 | 0.8357 | +0.0149 | 0.6933 | 0.5208 | 0.3538 / 0.0198 |
| `phase3_final` | `fan/id_00` | (0.5, 0.5) | 0.8203 | 0.7912 | 0.8355 | +0.0152 | 0.6938 | 0.4255 | 0.2703 / 0.0000 |
| `phase3_final` | `fan/id_00` | (0.7, 0.3) | 0.8203 | 0.7912 | 0.8411 | +0.0208 | 0.6864 | 0.4487 | 0.2899 / 0.0099 |
| `baseline` | `fan/id_02` | (0.5, 0.5) | 0.9823 | 0.9951 | 0.9948 | +0.0125 | 0.9729 | 0.9876 | 0.9944 / 0.0693 |
| `baseline` | `fan/id_02` | (0.7, 0.3) | 0.9823 | 0.9951 | 0.9923 | +0.0100 | 0.9598 | 0.9862 | 0.9944 / 0.0792 |
| `phase3_final` | `fan/id_02` | (0.5, 0.5) | 0.9888 | 0.9951 | 0.9949 | +0.0061 | 0.9729 | 0.9903 | 0.9972 / 0.0594 |
| `phase3_final` | `fan/id_02` | (0.7, 0.3) | 0.9888 | 0.9951 | 0.9933 | +0.0045 | 0.9645 | 0.9832 | 0.9805 / 0.0495 |
| `baseline` | `fan/id_04` | (0.5, 0.5) | 0.9110 | 0.9376 | 0.9560 | +0.0450 | 0.7986 | 0.8640 | 0.7759 / 0.0673 |
| `baseline` | `fan/id_04` | (0.7, 0.3) | 0.9110 | 0.9376 | 0.9521 | +0.0411 | 0.7905 | 0.7451 | 0.6006 / 0.0385 |
| `phase3_final` | `fan/id_04` | (0.5, 0.5) | 0.9253 | 0.9376 | 0.9643 | +0.0390 | 0.8197 | 0.8292 | 0.7184 / 0.0481 |
| `phase3_final` | `fan/id_04` | (0.7, 0.3) | 0.9253 | 0.9376 | 0.9636 | +0.0383 | 0.8223 | 0.7518 | 0.6092 / 0.0385 |
| `baseline` | `fan/id_06` | (0.5, 0.5) | 0.9895 | 0.9856 | 0.9957 | +0.0062 | 0.9777 | 0.9877 | 0.9972 / 0.0792 |
| `baseline` | `fan/id_06` | (0.7, 0.3) | 0.9895 | 0.9856 | 0.9951 | +0.0056 | 0.9744 | 0.9877 | 1.0000 / 0.0891 |
| `phase3_final` | `fan/id_06` | (0.5, 0.5) | 0.9918 | 0.9856 | 0.9969 | +0.0051 | 0.9841 | 0.9890 | 0.9972 / 0.0693 |
| `phase3_final` | `fan/id_06` | (0.7, 0.3) | 0.9918 | 0.9856 | 0.9967 | +0.0049 | 0.9825 | 0.9877 | 1.0000 / 0.0891 |
| `baseline` | `slider/id_00` | (0.5, 0.5) | 1.0000 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9972 | 1.0000 / 0.0187 |
| `baseline` | `slider/id_00` | (0.7, 0.3) | 1.0000 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9958 | 1.0000 / 0.0280 |
| `phase3_final` | `slider/id_00` | (0.5, 0.5) | 1.0000 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9958 | 1.0000 / 0.0280 |
| `phase3_final` | `slider/id_00` | (0.7, 0.3) | 1.0000 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9930 | 1.0000 / 0.0467 |
| `baseline` | `slider/id_02` | (0.5, 0.5) | 0.9930 | 0.9991 | 0.9997 | +0.0067 | 0.9984 | 0.9907 | 1.0000 / 0.0467 |
| `baseline` | `slider/id_02` | (0.7, 0.3) | 0.9930 | 0.9991 | 0.9993 | +0.0063 | 0.9964 | 0.9907 | 0.9963 / 0.0374 |
| `phase3_final` | `slider/id_02` | (0.5, 0.5) | 0.9847 | 0.9991 | 0.9969 | +0.0123 | 0.9838 | 0.9907 | 1.0000 / 0.0467 |
| `phase3_final` | `slider/id_02` | (0.7, 0.3) | 0.9847 | 0.9991 | 0.9964 | +0.0117 | 0.9808 | 0.9888 | 0.9925 / 0.0374 |
| `baseline` | `slider/id_04` | (0.5, 0.5) | 0.9834 | 0.9015 | 0.9552 | -0.0282 | 0.8403 | 0.8882 | 0.8258 / 0.1111 |
| `baseline` | `slider/id_04` | (0.7, 0.3) | 0.9834 | 0.9015 | 0.9668 | -0.0165 | 0.8571 | 0.9302 | 0.8989 / 0.1111 |
| `phase3_final` | `slider/id_04` | (0.5, 0.5) | 0.9955 | 0.9015 | 0.9568 | -0.0387 | 0.8464 | 0.9048 | 0.8539 / 0.1111 |
| `phase3_final` | `slider/id_04` | (0.7, 0.3) | 0.9955 | 0.9015 | 0.9719 | -0.0237 | 0.8788 | 0.9456 | 0.9270 / 0.1111 |
| `baseline` | `slider/id_06` | (0.5, 0.5) | 0.9638 | 0.9164 | 0.9830 | +0.0192 | 0.9107 | 0.9663 | 0.9663 / 0.0556 |
| `baseline` | `slider/id_06` | (0.7, 0.3) | 0.9638 | 0.9164 | 0.9838 | +0.0200 | 0.9146 | 0.9718 | 0.9663 / 0.0370 |
| `phase3_final` | `slider/id_06` | (0.5, 0.5) | 0.9630 | 0.9164 | 0.9791 | +0.0161 | 0.8911 | 0.9371 | 0.9213 / 0.0741 |
| `phase3_final` | `slider/id_06` | (0.7, 0.3) | 0.9630 | 0.9164 | 0.9766 | +0.0136 | 0.8768 | 0.9718 | 0.9663 / 0.0370 |

- **Release Recommendation: NO for `v1.0.0`.** Although the clean ensemble improves `fan/id_00` (`+0.0152 / +0.0208` AUC, F1 `0.4487`), `fan/id_02` (`+0.0061`), `fan/id_04` (`+0.0390`), and `slider/id_06` (`+0.0161`), it **degrades `slider/id_04` (`-0.0237 / -0.0387`)**, adds inference complexity, couples cleanly separated per-ID models to a `per_machine_type` `CNNEmbedding` model that suffers `+2291%–+2597%` phone-stress drift, and relies on TorchScript-only `embeddings.ts.pt` (unsupported cleanly in ONNX `predict()`). Leave as an experimental offline option.

## 9. `predict()` Parity Verification (`artifacts/phase3/predict_vs_evaluator_parity.json`)

- Verified across **`16` held-out clips** (`1` normal + `1` abnormal per scope across all `8` Phase 3 Final scopes): `max |predict() - evaluator| = 4.98e-07` (`< 1e-6`), and `predict()` status matched `classify_status()` on `16/16` clips (`clip_norm_mode="clip_dc"` identical across training, evaluation, and inference).
- **Note on `evaluation_results.json` CPU Latency:** Latencies recorded in `evaluation_results.json` (`8.85–114.43 ms`) occurred during multi-step runs and are **not** cited as clean standalone latency benchmarks (standalone fresh idle CPU latency is measured in Phase 4 `B5`).

## 10. What Did NOT Work, Remaining Risks & Next Commands

- **What Did NOT Work (All Tested):**
  1. **`opt_c_cmn_band` (per-clip CMN):** Achieved near-zero phone drift (`-3.98%` to `+13.82%`), **but collapsed `fan` anomaly ranking** (`fan/id_00` `0.5339`, `fan/id_04` `0.4963`) by normalizing away constant-energy spectral deviations.
  2. **`opt_mel_300_3400` (restricted `300–3400 Hz` mel bins):** Severe phone drift (`+561%` on `fan/id_04`, `+991%` Standard / `+2197%` HO2 on `slider/id_00`) and poor stress AUC (`0.5058–0.7862`).
  3. **`opt_a_non_telephony_aug` / `opt_a_strict_rule2` / `opt_d` / `opt_e`:** Training-time augmentations alone failed to stabilize `fan/id_00` (`val_loss` worsened `0.097 -> 0.114`) and `opt_a_strict_rule2` inverted `fan/id_04` on Held-Out #2 (`AUC = 0.2154`) due to AGC interaction.
  4. **Training `50 -> 100` epochs (Priority D):** Zero consistent `val_loss`/AUC improvement while triggering extreme single-run stress volatility (`slider/id_04`: `0.9997 -> 0.5145`).
  5. **`p99` & `median+2.0mad` threshold rules:** `p99` collapses recall (`0.0000` on `slider/id_06`) and has unstable tail CIs at `n_val=53`; `median+2mad` raises validation/test FPR (`0.11–0.23`).
  6. **`CNNEmbedding` ensemble in `v1.0.0`:** Hurt `slider/id_04` (`-0.0387`), high phone drift, ONNX softmax mismatch.
- **Remaining Risks:**
  1. **`fan/id_00` remains hard:** Clean AUC saturates around `~0.82` (`seed 42: 0.8203`, multi-seed `0.7930±0.0548`); low recall (`0.2678`) at ~5% FPR means anomaly separation on `fan/id_00` is a fundamental feature/model limit here.
  2. **Clean threshold on live smartphone input still needs on-site calibration:** `clip_dc` cuts drift dramatically (`4x–60x`), yet residual drift (`+83%–+237%`) still triggers `FPR=1.0000` unless calibrated on target-mic normal clips (`recal_fpr = 0.037–0.109` after val-normal recalibration).
  3. **Small validation sets (`slider/id_04`, `slider/id_06`, `n_val=53`):** High threshold CI uncertainty (`~34–74%`).
  4. **Zero real smartphone audio / zero cross-SNR (`-6 dB`, `0 dB`) / zero `valve` or `pump` validation:** Only simulated degradations on `6 dB` `fan` and `slider` exist.
- **Exact Command to Download `-6 dB` & `0 dB` `fan` + `slider` Data for Future Cross-SNR Study:**
```bash
python -m sunoguard.cli download --config configs/fan_slider_6db_p3.yaml --machine-type fan --machine-type slider --snr=-6 --snr=0
```
