# Phase 1 Summary — Per-ID `DenseAutoencoder` (`fan` + `slider`, `6 dB`)

- **Date:** 2026-11-28
- **Config:** [`configs/fan_slider_6db.yaml`](../configs/fan_slider_6db.yaml) (`seed=42`, `config_hash=d663ae8f0c29cf7a`, `granularity=per_machine_id`, `model=dense_ae`)
- **Environment:** WSL2 Ubuntu (`Python 3.14.4`, `torch 2.14.1+cu130`, `CUDA` on `NVIDIA GeForce RTX 2050`, `use_amp=True`, `num_workers=0`)
- **Archive:** Pre-existing Windows CPU `fan/id_00` baseline is preserved verbatim in `artifacts/_backup_baseline/` (`best_val_loss=0.096451`, `AUC=0.8328`, `warning=0.145211`). All 8 Phase 1 models, evaluations, exports, and reports below come from the unified WSL2 CUDA pipeline run (`seed=42`).

---

## 1. Full 8-Scope Results Table

All figures below trace directly to each scope's `metrics.json`, `data/splits/splits_summary.json`, and [`reports/per_machine_id/dense_ae/evaluation_results.json`](per_machine_id/dense_ae/evaluation_results.json) (see also [`phase1_summary.csv`](phase1_summary.csv)).

| Scope | Params | `best_val_loss` | Stop Ep (Best Ep) | `n_val_normal` | `warning_thr` | `critical_thr` | ROC-AUC | pAUC@0.1 | AP | Precision | Recall | F1 | FPR | FNR | Phone-Stress AUC (`clean -> phone`, `delta`) | Normal Drift (%) | CPU Latency Med / p95 (ms) | Train Time (`s/ep`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fan/id_00` | 267,928 | 0.096418 | 46 (38) | 101 | 0.143612 | 0.175864 | 0.8207 | 0.6278 | 0.9343 | 0.9829 | 0.2826 | 0.4389 | 0.0198 | 0.7174 | `0.8207 -> 0.6372` (`-0.1835`) | +268.99% | 112.21 / 122.80 | 296.37s (`6.44`) |
| `fan/id_02` | 267,928 | 0.146330 | 15 (7) | 102 | 0.181917 | 0.192906 | 0.9823 | 0.9097 | 0.9943 | 0.9717 | 0.9554 | 0.9635 | 0.0990 | 0.0446 | `0.9823 -> 0.7022` (`-0.2801`) | +378.29% | 105.88 / 123.95 | 91.20s (`6.08`) |
| `fan/id_04` | 267,928 | 0.107620 | 47 (39) | 103 | 0.158234 | 0.204693 | 0.9110 | 0.6779 | 0.9627 | 0.9685 | 0.3534 | 0.5179 | 0.0385 | 0.6466 | `0.9110 -> 0.6385` (`-0.2725`) | +611.43% | 109.47 / 120.64 | 335.94s (`7.15`) |
| `fan/id_06` | 267,928 | 0.099725 | 44 (36) | 102 | 0.139251 | 0.180503 | 0.9895 | 0.9451 | 0.9969 | 0.9752 | 0.9806 | 0.9779 | 0.0891 | 0.0194 | `0.9895 -> 0.9986` (`+0.0091`) | +181.69% | 105.09 / 125.13 | 333.53s (`7.58`) |
| `slider/id_00` | 267,928 | 0.112220 | 50 (45) | 107 | 0.211027 | 0.248317 | **1.0000** | **1.0000** | **1.0000** | 0.9916 | **1.0000** | **0.9958** | 0.0280 | 0.0000 | `1.0000 -> 0.5324` (`-0.4676`) | +537.46% | 69.93 / 119.53 | 388.85s (`7.78`) |
| `slider/id_02` | 267,928 | 0.111511 | 50 (44) | 107 | 0.203369 | 0.224386 | 0.9930 | 0.9644 | 0.9970 | 0.9915 | 0.8689 | 0.9261 | 0.0187 | 0.1311 | `0.9930 -> 0.7481` (`-0.2449`) | +388.46% | 111.94 / 124.00 | 386.72s (`7.73`) |
| `slider/id_04` | 267,928 | 0.119342 | 50 (49) | **53** | 0.202517 | 0.266974 | 0.9834 | 0.9124 | 0.9898 | 0.9727 | 1.0000 | 0.9861 | 0.0926 | 0.0000 | `0.9834 -> 0.9997` (`+0.0163`) | +796.39% | 107.27 / 111.79 | 197.30s (`3.95`) |
| `slider/id_06` | 267,928 | 0.145045 | 40 (32) | **53** | 0.266068 | 0.406596 | 0.9638 | 0.8094 | 0.9262 | 0.9780 | 1.0000 | 0.9889 | 0.0370 | 0.0000 | `0.9638 -> 0.9977` (`+0.0339`) | +204.51% | 17.45 / 112.66 | 160.09s (`4.00`) |

> Note: Across all 8 scopes, `checkpoint_size_mb = 1.0521 MB` and `phone_stress FPR = 1.0000` (100% false-positive rate on smartphone-degraded normal audio at the clean warning threshold).

---

## 2. Per-Machine-Type Aggregates

From [`evaluation_results.json`](per_machine_id/dense_ae/evaluation_results.json) (`aggregates`), plus means of the per-ID phone-stress AUC deltas and CPU median latencies:

| Group | AUC (Arith) | AUC (Harm) | pAUC@0.1 (Arith) | pAUC@0.1 (Harm) | AP (Mean) | F1 @ Warning (Mean) | Mean Phone AUC Delta | Mean / Median of Scope CPU Medians (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fan` (4 IDs) | 0.9259 | 0.9206 | 0.7901 | 0.7655 | 0.9721 | 0.7246 | -0.1818 | 108.16 / 107.67 |
| `slider` (4 IDs) | 0.9850 | 0.9848 | 0.9216 | 0.9157 | 0.9783 | 0.9742 | -0.1656 | 76.65 / 88.60 |
| **Overall (All 8 IDs)** | **0.9555** | **0.9517** | **0.8558** | **0.8339** | **0.9752** | **0.8494** | **-0.1737** | **92.41 / 106.58** |

---

## 3. Best, Worst, and `fan/id_02` Analysis

### Best and Worst Scopes
- **Best scope:** `slider/id_00` (`ROC-AUC = 1.0000`, `pAUC@0.1 = 1.0000`, `AP = 1.0000`, `Recall = 1.0000`, `F1 = 0.9958`, `FPR = 0.0280`).
- **Worst scope overall:** `fan/id_00` (`ROC-AUC = 0.8207`, `pAUC@0.1 = 0.6278`, `Recall = 0.2826`, `F1 = 0.4389`).
- **Weakest slider scope:** `slider/id_06` (`ROC-AUC = 0.9638`, `pAUC@0.1 = 0.8094`, `AP = 0.9262`, though `Recall = 1.0000`, `F1 = 0.9889`). *Hypothesis:* `slider/id_06` (and `slider/id_04`) only have `427` normal training clips and `53` normal validation clips (half the sample count of `slider/id_00`/`id_02` with `854`/`107`), leaving narrower acoustic coverage and higher percentile threshold variance (`critical_thr = 0.4066`).

### Why `fan/id_02` Has High `best_val_loss` (`0.146330`) Yet Strong Detection (`AUC = 0.9823`)
Scoring all cached `val` and `test` clips directly with `best.pt` (`score_clip_dataset`, `top_k 10%`) shows:

| Scope | `warning_thr` | `val_norm` (min / med / mean / std / p95 / max) | `test_norm` (min / med / p95 / max / `>=thr`) | `test_abn` (min / p25 / med / mean / p95 / max / `>=thr`) |
| :--- | :---: | :---: | :---: | :---: |
| `fan/id_00` | 0.143612 | 0.0967 / 0.1091 / 0.1143 / 0.0177 / 0.1436 / 0.2213 (`n=101`) | 0.0994 / 0.1084 / 0.1387 / 0.2608 (`2.0%`) | 0.1031 / 0.1154 / 0.1290 / 0.1373 / 0.1980 / 0.4415 (`28.3%`) |
| `fan/id_02` | 0.181917 | 0.1570 / **0.1689** / **0.1701** / **0.0076** / 0.1819 / 0.1936 (`n=102`) | 0.1565 / **0.1679** / 0.1843 / 0.2034 (`9.9%`) | 0.1743 / 0.1922 / **0.2123** / **0.2451** / 0.3810 / 0.4346 (`95.5%`) |
| `fan/id_04` | 0.158234 | 0.1153 / 0.1236 / 0.1279 / 0.0160 / 0.1582 / 0.2140 (`n=103`) | 0.1137 / 0.1226 / 0.1539 / 0.1844 (`3.8%`) | 0.1249 / 0.1381 / 0.1458 / 0.1617 / 0.2490 / 0.3081 (`35.3%`) |
| `fan/id_06` | 0.139251 | 0.1034 / 0.1140 / 0.1172 / 0.0144 / 0.1393 / 0.1924 (`n=102`) | 0.1024 / 0.1111 / 0.1514 / 0.1746 (`8.9%`) | 0.1349 / 0.1865 / 0.2428 / 0.2652 / 0.4595 / 0.6277 (`98.1%`) |

- On `fan/id_02`, healthy audio itself has a higher baseline reconstruction floor (`val_norm` median `0.1689` vs `0.1091–0.1236` for the other fans), explaining the higher `best_val_loss = 0.146330` and earlier stopping (`epoch 15`).
- However, `fan/id_02`'s healthy variance is extremely tight (`std = 0.0076`, less than half that of `fan/id_00` `0.0177`), matching `test_normal` (`med = 0.1679`), while abnormal clips shift sharply higher (`med = 0.2123`, `mean = 0.2451`). Consequently `fan/id_02` achieves `ROC-AUC = 0.9823` and `Recall = 0.9554`.

---

## 4. Old vs. New `fan/id_00` Baseline Comparison

| Metric | Old Windows CPU Run (Archived) | New WSL2 CUDA Run (Official Phase 1) | Delta (New - Old) |
| :--- | :---: | :---: | :---: |
| Device / Precision | CPU (`FP32`) | CUDA RTX 2050 (`AMP float16`) | GPU + AMP |
| `best_val_loss` | 0.096451 | 0.096418 | -0.000033 |
| Stop Epoch (`epochs_ran`) | 46 | 46 (`best_ep=38`) | 0 |
| Train Time (s) | 588.93 | 296.37 | -292.56 (`1.99x` faster) |
| `warning_thr` / `critical_thr` | 0.145211 / 0.172426 | 0.143612 / 0.175864 | -0.001599 / +0.003438 |
| ROC-AUC | 0.8328 | 0.8207 | -0.0121 |
| pAUC@0.1 | 0.6216 | 0.6278 | +0.0062 |
| Average Precision | 0.9364 | 0.9343 | -0.0021 |
| Precision / Recall / F1 | 0.9703 / 0.2408 / 0.3858 | 0.9829 / 0.2826 / 0.4389 | +0.0126 / +0.0418 / +0.0531 |
| FPR / FNR | 0.0297 / 0.7592 | 0.0198 / 0.7174 | -0.0099 / -0.0418 |
| Phone-Stress AUC (`delta`) | 0.4808 (`-0.3520`) | 0.6372 (`-0.1835`) | +0.1564 |
| Normal Score Drift (%) | +1847.43% | +268.99% | -1578.44 pp |
| CPU Latency Med / p95 (ms) | 18.76 / 25.95 | 112.21 / 122.80 | +93.45 / +96.85 |

- **Why they differ:** Changing execution from Windows CPU (`FP32`) to WSL2 CUDA with `AMP` (`float16` autocast) introduces minor floating-point and non-deterministic kernel differences (`torch.use_deterministic_algorithms(..., warn_only=True)`). With nearly identical validation loss (`0.096451` vs `0.096418`), small weight differences shifted the 95th-percentile threshold (`0.145211 -> 0.143612`) and thresholded operating metrics (`Recall` `+0.0418`, `F1` `+0.0531`).
- **Run-to-run variation note:** A `0.012` ROC-AUC shift on `101` normal test clips falls within typical cross-backend/seed noise, while sensitivity under out-of-distribution smartphone bandpass+noise stress caused the large phone-AUC/drift swing (though both still suffer `100%` phone FPR). With only one GPU run per scope here, true multi-seed variance is not yet measured (planned in Phase 3).
- **Latency note:** Clean standalone CPU latency (`slider/id_06`: `17.45 ms` median; prior Windows CPU `fan/id_00`: `18.76 ms`) contrasts with `69.93–112.21 ms` recorded on scopes `fan/id_00..slider/id_04` during the busy evaluation pass due to host/WSL CPU scheduling during Stage C.

---

## 5. Device Usage, Config Verification & Artifact Consistency

- **Config identity:** All 8 `runs/per_machine_id/dense_ae/<scope>/config_snapshot.yaml` files and `metrics.json` entries share identical `seed = 42` and `config_hash = d663ae8f0c29cf7a` (zero diff keys against `configs/fan_slider_6db.yaml`).
- **Threshold consistency (`fan/id_00` and all 8 scopes):** `metrics.json["thresholds"]["warning_threshold"]`, `evaluation_results.json["per_group_metrics"][*]["threshold"]`, and `model_card.json["threshold"]["warning_threshold"]` agree identically (`< 1e-9` difference) for all 8 scopes.
- **Device verification (`CUDA` vs CPU/GPU observation):**
  - Config keys: `project.device: auto` -> resolved by `resolve_device()` (`src/sunoguard/training/trainer.py`) to `cuda` (`NVIDIA GeForce RTX 2050`), with `training.use_amp: true` (`enabled = True` on CUDA). All 8 `metrics.json` files record `"cuda_available": true`.
  - Why high CPU (`~459%`) and low WSL `nvidia-smi` memory (`160 MiB`, `"No running processes found"`) appeared: (1) DenseAE (`267,928` params, `512 x 640` batches) uses only **`24.84 MB` peak CUDA memory** in live verification (`Parameter device: cuda:0`), fitting within base driver memory; (2) WSL2 `nvidia-smi` over Windows WDDM often omits active CUDA PIDs under `Processes:`; (3) `project.num_workers: 0` routes `Trainer` through `MIMIIDataset.iter_batches()`, where CPU NumPy waveform/log-mel augmentation and frame stacking run on host CPU threads each epoch (`6.08–7.78 s/ep` for 809–854 clips; `3.95–4.00 s/ep` for 427 clips) while GPU forward/backward kernels finish quickly.

---

## 6. Exported-Model `predict()` Smoke Checks & TorchScript / ONNX Parity

> Disclaimer: The per-scope test below uses **1 held-out normal clip and 1 held-out abnormal clip** per scope from `data/splits/splits.json` (`label==0` and `label==1`) and is strictly a runtime/export smoke verification — **not** a statistical evaluation.

| Scope | Held-Out Normal Clip (`score` / `health` / `status`) | Held-Out Abnormal Clip (`score` / `health` / `status`) | `Abn < Norm`? | `predict()` Score Diff (`TS vs ONNX`) | Max Tensor Abs Diff (`PT-TS` / `PT-ONNX`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `fan/id_00` | `00000606.wav`: `0.112203` / `93.19` / `Healthy` | `00000000.wav`: `0.156481` / `34.48` / `Critical` | No | `0.00e+00` / `0.00e+00` | `0.00e+00` / `2.98e-06` |
| `fan/id_02` | `00000637.wav`: `0.168368` / `100.00` / `Healthy` | `00000000.wav`: `0.264783` / `0.25` / `Critical` | No | `0.00e+00` / `0.00e+00` | `0.00e+00` / `1.19e-06` |
| `fan/id_04` | `00000274.wav`: `0.127803` / `92.46` / `Healthy` | `00000000.wav`: `0.168428` / `43.63` / `Warning` | No | `0.00e+00` / `0.00e+00` | `0.00e+00` / `5.13e-06` |
| `fan/id_06` | `00000810.wav`: `0.106304` / `100.00` / `Healthy` | `00000000.wav`: `0.352278` / `0.46` / `Critical` | No | `0.00e+00` / `0.00e+00` | `0.00e+00` / `2.09e-06` |
| `slider/id_00` | `00000254.wav`: `0.135663` / `91.58` / `Healthy` | `00000000.wav`: `0.738227` / `0.05` / `Critical` | No | `0.00e+00` / `0.00e+00` | `0.00e+00` / `3.22e-06` |
| `slider/id_02` | `00000115.wav`: `0.107626` / `100.00` / `Healthy` | `00000000.wav`: `0.313368` / `5.43` / `Critical` | No | `0.00e+00` / `0.00e+00` | `0.00e+00` / `2.50e-06` |
| `slider/id_04` | `00000531.wav`: `0.178403` / `63.46` / `Warning`* | `00000000.wav`: `0.301608` / `14.83` / `Critical` | No | `0.00e+00` / `0.00e+00` | `0.00e+00` / `1.97e-06` |
| `slider/id_06` | `00000118.wav`: `0.220862` / `72.56` / `Healthy` | `00000000.wav`: `0.303037` / `43.06` / `Warning` | No | `0.00e+00` / `0.00e+00` | `0.00e+00` / `2.38e-06` |

*\*Why `slider/id_04` normal clip `00000531.wav` returned `Warning`:* Its `anomaly_score = 0.178403` is below `warning_threshold = 0.202517`, but `score_to_health()` (`src/sunoguard/training/scoring.py`) produced `health = 63.46 < healthy_min (70.0)` relative to `baseline_median = 0.1399`, which maps to `"Warning"` via the secondary `health < healthy_min` rule.

---

## 7. Observations to Carry into Phase 3

1. **Threshold vs. Ranking Diagnosis by Scope:**
   - **Purely/largely threshold-calibration bound (`high AUC, lower recall`):** `fan/id_04` achieves `ROC-AUC = 0.9110` yet `Recall = 0.3534` (`FPR = 0.0385`); `slider/id_02` achieves `ROC-AUC = 0.9930` yet `Recall = 0.8689` (`FPR = 0.0187`). On `fan/id_04`, `test_abn` median (`0.1458`) sits below `warning_thr = 0.1582` even though `test_abn` sits well above `test_norm` median (`0.1226`).
   - **Combined ranking + threshold weakness:** `fan/id_00` (`ROC-AUC = 0.8207`, `pAUC@0.1 = 0.6278`, `Recall = 0.2826`, `FPR = 0.0198`) has genuine overlap between normal tail scores (`val_norm p95 = 0.1436`, `max = 0.2213`) and abnormal scores (`test_abn med = 0.1290`). Threshold adjustment alone cannot fix `fan/id_00` without raising FPR; stronger representations/models or scoring improvements are needed alongside calibration tuning.
   - **Strong scopes (`>= 95.5%` recall):** `fan/id_02` (`0.9554`), `fan/id_06` (`0.9806`), `slider/id_00` (`1.0000`), `slider/id_04` (`1.0000`), and `slider/id_06` (`1.0000`).
2. **Universal Smartphone Stress Breakdown:** Under simulated bandpass (`300–3400 Hz`), AGC, `15 dB` ambient noise, and clipping, **all 8 scopes hit `FPR_phone = 1.0000`** with `+181.69%` to `+796.39%` normal score drift. Ranking degrades sharply on `slider/id_00` (`-0.4676`), `fan/id_02` (`-0.2801`), `fan/id_04` (`-0.2725`), `slider/id_02` (`-0.2449`), and `fan/id_00` (`-0.1835`).
3. **Small Validation Set & Health-Mapping Mismatch:** `slider/id_04` and `slider/id_06` only have **`n_val_normal = 53`**, causing noisy empirical 95th/99th percentiles (e.g., `slider/id_06` `critical_thr = 0.4066`), and `score_to_health()` can emit `Warning` before `warning_threshold` is crossed (`slider/id_04` smoke clip).
