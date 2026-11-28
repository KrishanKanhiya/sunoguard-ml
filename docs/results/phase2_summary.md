# Phase 2 Summary — Cross-Architecture Comparison (`fan` + `slider`, `6 dB`)

- **Date:** 2026-11-28
- **Seed:** `42` across all Phase 1 and Phase 2 experiments
- **Models Compared:**
  1. `dense_ae` (`per_machine_id`, Phase 1 reference): [`configs/fan_slider_6db.yaml`](../configs/fan_slider_6db.yaml) (`config_hash=d663ae8f0c29cf7a`)
  2. `dense_ae` (`per_machine_type`): [`configs/experiments/fan_slider_dense_ae_per_type.yaml`](../configs/experiments/fan_slider_dense_ae_per_type.yaml) (`config_hash=c6329d986d0051b6`)
  3. `conv_ae` (`per_machine_id`): [`configs/experiments/fan_slider_conv_ae.yaml`](../configs/experiments/fan_slider_conv_ae.yaml) (`config_hash=93f242ce2517e2a0`)
  4. `cnn_embedding` (`per_machine_type`, `mahalanobis`): [`configs/experiments/fan_slider_cnn_embedding.yaml`](../configs/experiments/fan_slider_cnn_embedding.yaml) (`config_hash=a4ed9ae3a7e7995f`)
- **Valid Scopes:** Per-ID (`fan/id_00`, `fan/id_02`, `fan/id_04`, `fan/id_06`, `slider/id_00`, `slider/id_02`, `slider/id_04`, `slider/id_06`); Per-Type (`fan`, `slider`). No training was re-run in this verification phase; Phase 1 summaries and prior `README.md` are backed up in `artifacts/_backup_phase1/`.

---

## 1. Step 2 Training Facts (All 20 Runs)

All training executed under Python `3.14.4` with `project.device: auto` (`cuda_available: true`), `training.use_amp: true` (`CUDA + AMP`). Peak training VRAM was **not recorded** in `metrics.json` or `logs/phase2_*.log`.

| Model (`granularity`) | Scope | Device / AMP | Batch / Max Ep | Best Ep / Stop Ep | Epoch Cap Hit? | `best_val_loss` | Sec / Ep | Train Time | Params | Ckpt Size (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_ae` (`per_machine_id`) | `fan/id_00` | `cuda` / On | 512 / 50 | 38 / 46 | No | 0.096418 | 6.44s | 296.37s | 267,928 | 1.0521 |
| `dense_ae` (`per_machine_id`) | `fan/id_02` | `cuda` / On | 512 / 50 | 7 / 15 | No | 0.146330 | 6.08s | 91.20s | 267,928 | 1.0521 |
| `dense_ae` (`per_machine_id`) | `fan/id_04` | `cuda` / On | 512 / 50 | 39 / 47 | No | 0.107620 | 7.15s | 335.94s | 267,928 | 1.0521 |
| `dense_ae` (`per_machine_id`) | `fan/id_06` | `cuda` / On | 512 / 50 | 36 / 44 | No | 0.099725 | 7.58s | 333.53s | 267,928 | 1.0521 |
| `dense_ae` (`per_machine_id`) | `slider/id_00` | `cuda` / On | 512 / 50 | 45 / 50 | **Yes** | 0.112220 | 7.78s | 388.85s | 267,928 | 1.0521 |
| `dense_ae` (`per_machine_id`) | `slider/id_02` | `cuda` / On | 512 / 50 | 44 / 50 | **Yes** | 0.111511 | 7.73s | 386.72s | 267,928 | 1.0521 |
| `dense_ae` (`per_machine_id`) | `slider/id_04` | `cuda` / On | 512 / 50 | 49 / 50 | **Yes** | 0.119342 | 3.95s | 197.30s | 267,928 | 1.0521 |
| `dense_ae` (`per_machine_id`) | `slider/id_06` | `cuda` / On | 512 / 50 | 32 / 40 | No | 0.145045 | 4.00s | 160.09s | 267,928 | 1.0521 |
| `dense_ae` (`per_machine_type`) | `fan` | `cuda` / On | 128 / 100 | 28 / 36 | No | 0.101122 | 98.08s | 3531.01s | 267,928 | 1.0521 |
| `dense_ae` (`per_machine_type`) | `slider` | `cuda` / On | 128 / 100 | 50 / 58 | No | 0.117394 | 63.71s | 3695.06s | 267,928 | 1.0521 |
| `conv_ae` (`per_machine_id`) | `fan/id_00` | `cuda` / On | 64 / 80 | 30 / 38 | No | 0.099266 | 2.45s | 93.01s | 2,299,137 | 8.7878 |
| `conv_ae` (`per_machine_id`) | `fan/id_02` | `cuda` / On | 64 / 80 | 38 / 46 | No | 0.143664 | 2.36s | 108.43s | 2,299,137 | 8.7878 |
| `conv_ae` (`per_machine_id`) | `fan/id_04` | `cuda` / On | 64 / 80 | 21 / 29 | No | 0.113298 | 2.42s | 70.15s | 2,299,137 | 8.7878 |
| `conv_ae` (`per_machine_id`) | `fan/id_06` | `cuda` / On | 64 / 80 | 38 / 46 | No | 0.100738 | 2.36s | 108.68s | 2,299,137 | 8.7878 |
| `conv_ae` (`per_machine_id`) | `slider/id_00` | `cuda` / On | 64 / 80 | 77 / 80 | **Yes** | 0.121643 | 2.47s | 197.85s | 2,299,137 | 8.7878 |
| `conv_ae` (`per_machine_id`) | `slider/id_02` | `cuda` / On | 64 / 80 | 79 / 80 | **Yes** | 0.123830 | 2.49s | 199.08s | 2,299,137 | 8.7878 |
| `conv_ae` (`per_machine_id`) | `slider/id_04` | `cuda` / On | 64 / 80 | 76 / 80 | **Yes** | 0.135345 | 1.28s | 102.65s | 2,299,137 | 8.7878 |
| `conv_ae` (`per_machine_id`) | `slider/id_06` | `cuda` / On | 64 / 80 | 32 / 40 | No | 0.158758 | 1.31s | 52.36s | 2,299,137 | 8.7878 |
| `cnn_embedding` (`per_machine_type`) | `fan` | `cuda` / On | 64 / 60 | 8 / 16 | No | 0.000002 | 15.68s | 250.83s | 421,988 | 1.8192 |
| `cnn_embedding` (`per_machine_type`) | `slider` | `cuda` / On | 64 / 60 | 20 / 28 | No | 0.000012 | 11.35s | 317.83s | 421,988 | 1.8152 |

---

## 2. Step 3 Artifact Checklist & Consistency

Every model family and scope has `20/20` complete training runs, exports (`model.ts.pt`, `model.onnx`, `scaler.json`, `model_card.json`), and evaluation reports (`evaluation_results.json`, `.md`, `.html`, PNGs), with `seed = 42`, zero `config_snapshot.yaml` diffs, identical within-family `config_hash`, and identical `warning_threshold` (`< 1e-7`) across `metrics.json`, `evaluation_results.json`, and `model_card.json`:

| Family | `granularity` | Scopes | Run Files | Report Files (PNGs) | Export Files | Hash (`seed=42`) | Threshold Agree |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_ae` | `per_machine_id` | 8/8 | 8/8 ✅ | ✅ (`16` PNGs) | 8/8 (`ts`, `onnx`, `scaler`, `card`) | `d663ae8f0c29cf7a` | ✅ (8/8) |
| `dense_ae` | `per_machine_type` | 2/2 | 2/2 ✅ | ✅ (`7` PNGs) | 2/2 (`ts`, `onnx`, `scaler`, `card`) | `c6329d986d0051b6` | ✅ (2/2) |
| `conv_ae` | `per_machine_id` | 8/8 | 8/8 ✅ | ✅ (`17` PNGs) | 8/8 (`ts`, `onnx`, `scaler`, `card`) | `93f242ce2517e2a0` | ✅ (8/8) |
| `cnn_embedding` | `per_machine_type` | 2/2 | 2/2 ✅ | ✅ (`7` PNGs) | 2/2 (`ts`, `onnx`, `scaler`, `card`, **`embeddings.ts.pt`**, **`cnn_density_stats.npz`**) | `a4ed9ae3a7e7995f` | ✅ (2/2) |

### What `CNNEmbeddingModel` Does and Does Not Export
From [`src/sunoguard/inference/exporter.py`](../src/sunoguard/inference/exporter.py) and [`src/sunoguard/inference/predictor.py`](../src/sunoguard/inference/predictor.py):
- `model.ts.pt` and `model.onnx` trace/export `CNNEmbeddingModel.forward(x)` -> **proxy classifier logits** `(B, 4)` for `id_00..id_06`, **NOT** Mahalanobis or GMM density scoring heads.
- Separately, `exporter.py` saves `embeddings.ts.pt` (TorchScript `extract_embedding(x)`, `(B, 128)`) and `cnn_density_stats.npz` (`class_means`, `precision`). (`cnn_gmm_stats.npz` is not generated because `scoring_method=mahalanobis`.)
- At runtime in `_score_units_with_bundle()`, when `scoring_method == "mahalanobis"` and `embeddings.ts.pt` + `cnn_density_stats.npz` exist, `predict()` loads `embeddings.ts.pt` (even if `use_onnx=True`!) and evaluates Mahalanobis distance in NumPy. If `embeddings.ts.pt` were removed in a strict ONNX-only runtime, `predict()` would silently fall back to `-max(softmax(logits))` from `model.onnx`, whose range (`[-1, 0]`) would not match calibrated Mahalanobis thresholds (`494.18` / `419.60`).

---

## 3. Step 4 Exported-Model Smoke Checks & Parity (`Python 3.14.4`)

> **Smoke-check caveat:** Each scope was checked on **1 held-out normal clip and 1 held-out abnormal clip** from `data/splits/splits.json`; this is a runtime/export check, **not** statistical evaluation.

| Family (`granularity`) | Scope | Normal Clip (`score` / `health` / `status`) | Abnormal Clip (`score` / `health` / `status`) | Flag `Abn < Norm`? | `PT-TS` Tensor Diff | `PT-ONNX` Tensor Diff | `predict()` TS vs ONNX Diff |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `dense_ae` (`per_type`) | `fan` | `00000349.wav`: `0.1247` / `78.89` / `Healthy` | `00000000.wav`: `0.1472` / `40.71` / `Warning` | No | `0.00e+00` | `2.38e-06` | `0.00e+00` |
| `dense_ae` (`per_type`) | `slider` | `00000239.wav`: `0.1395` / `100.00` / `Healthy` | `00000000.wav`: `0.6055` / `0.10` / `Critical` | No | `0.00e+00` | `6.38e-06` | `0.00e+00` |
| `conv_ae` (`per_id`) | `fan/id_00` | `00000606.wav`: `0.1059` / `89.83` / `Healthy` | `00000000.wav`: `0.1054` / `91.09` / `Healthy` | **YES** | `0.00e+00` | `1.91e-06` | `0.00e+00` |
| `conv_ae` (`per_id`) | `fan/id_02` | `00000637.wav`: `0.1476` / `100.00` / `Healthy` | `00000000.wav`: `0.1797` / `1.40` / `Critical` | No | `0.00e+00` | `1.55e-06` | `0.00e+00` |
| `conv_ae` (`per_id`) | `fan/id_04` | `00000274.wav`: `0.1189` / `97.15` / `Healthy` | `00000000.wav`: `0.1368` / `64.93` / `Warning` | No | `0.00e+00` | `1.67e-06` | `0.00e+00` |
| `conv_ae` (`per_id`) | `fan/id_06` | `00000810.wav`: `0.0997` / `100.00` / `Healthy` | `00000000.wav`: `0.1908` / `5.81` / `Critical` | No | `0.00e+00` | `2.15e-06` | `0.00e+00` |
| `conv_ae` (`per_id`) | `slider/id_00` | `00000254.wav`: `0.1517` / `55.57` / `Warning`* | `00000000.wav`: `0.6585` / `0.00` / `Critical` | No | `0.00e+00` | `2.38e-06` | `0.00e+00` |
| `conv_ae` (`per_id`) | `slider/id_02` | `00000115.wav`: `0.1116` / `100.00` / `Healthy` | `00000000.wav`: `0.3007` / `6.37` / `Critical` | No | `0.00e+00` | `2.38e-06` | `0.00e+00` |
| `conv_ae` (`per_id`) | `slider/id_04` | `00000531.wav`: `0.1467` / `91.18` / `Healthy` | `00000000.wav`: `0.2064` / `40.66` / `Warning` | No | `0.00e+00` | `1.91e-06` | `0.00e+00` |
| `conv_ae` (`per_id`) | `slider/id_06` | `00000118.wav`: `0.1772` / `82.65` / `Healthy` | `00000000.wav`: `0.2148` / `52.55` / `Warning` | No | `0.00e+00` | `1.55e-06` | `0.00e+00` |
| `cnn_embedding` (`per_type`) | `fan` | `00000349.wav`: `266.77` / `79.71` / `Healthy` | `00000000.wav`: `457.05` / `57.00` / `Warning` | No | `0.00e+00` | `1.91e-06` | `0.00e+00` |
| `cnn_embedding` (`per_type`) | `slider` | `00000239.wav`: `164.57` / `100.00` / `Healthy` | `00000000.wav`: `6575.82` / `0.00` / `Critical` | No | `0.00e+00` | `3.81e-06` | `0.00e+00` |

- **ConvAE `TracerWarning` & Python 3.14:** `conv_ae.py:103` (`if out.shape[-2:] != x.shape[-2:]:`) evaluates `False` for `(128, 64)` patches, so TorchScript & ONNX agree tightly with PyTorch on standard 10s inputs (`PT-TS = 0.00e+00`, `PT-ONNX <= 2.38e-06`). However, the traced graph hardcodes that branch.
- **CNNEmbedding Score Scale, Health & Proxy Loss:** `CNNEmbedding` exports `mahalanobis` (`warning`: `494.18` fan, `419.60` slider; `critical`: `989.16` fan, `754.04` slider; raw `PT-TS` embedding diff `0.00e+00`, unit score diff `0.00e+00`). `score_to_health()` normalizes each model's raw score relative to its own `baseline_median` and `critical_threshold`, so health scores sit on `[0, 100]` even though raw Mahalanobis distances (`10^2–10^3`) are not comparable to AE MSE (`~0.1–0.7`). Proxy `val_loss` near zero (`0.000002`, `0.000012`) measures only normal ID discrimination (`id_00..06`), **not** anomaly detection performance — anomaly quality must be judged strictly by held-out AUC/pAUC/AP.
- *\*`conv_ae` `slider/id_00` normal clip (`0.1517 < warning_thr=0.1742`) returned `Warning` due to `health=55.57 < healthy_min=70.0`.*

---

## 4. Step 5 Aggregates, Winners & Cross-Model Comparison

Full 32-row metrics across all models and test groups are saved in [`phase2_summary.csv`](phase2_summary.csv) (`model, granularity, run_scope, eval_scope, params, size_mb, roc_auc, pauc_0_1, ap, precision, recall, f1, fpr, fnr, warning_thr, phone_stress, eval_cpu_lat, train_time_s, epochs_ran, device`).

### 4.1 Per-Machine-Type & Overall Aggregates (Native Evaluation Groupings)

| Model (`granularity`) | Group | AUC (Arith) | AUC (Harm) | pAUC@0.1 (Arith) | pAUC@0.1 (Harm) | AP (Mean) | F1 @ Warn (Mean) | Mean Phone AUC Delta (Drift %) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_ae` (`per_machine_id`) | `fan` (4 IDs) | **0.9259** | **0.9206** | 0.7901 | 0.7655 | 0.9721 | 0.7246 | `-0.1818` (+360.1%) |
| `dense_ae` (`per_machine_type`) | `fan` | 0.9141 | 0.9051 | 0.7687 | 0.7427 | 0.9667 | 0.6446 | `-0.4181` (+1826.3%) |
| `conv_ae` (`per_machine_id`) | `fan` (4 IDs) | 0.8796 | 0.8619 | 0.7222 | 0.6916 | 0.9508 | 0.6541 | `-0.1652` (+206.6%) |
| `cnn_embedding` (`per_machine_type`) | `fan` | 0.9154 | 0.9018 | **0.8292** | **0.8055** | **0.9742** | **0.7534** | `-0.3303` (+2597.1%) |
| `dense_ae` (`per_machine_id`) | `slider` (4 IDs) | 0.9850 | 0.9848 | 0.9216 | 0.9157 | 0.9783 | **0.9742** | `-0.1656` (+481.7%) |
| `dense_ae` (`per_machine_type`) | `slider` | **0.9939** | **0.9939** | **0.9680** | **0.9665** | **0.9876** | 0.9606 | `-0.2708` (+260.4%) |
| `conv_ae` (`per_machine_id`) | `slider` (4 IDs) | 0.9703 | 0.9694 | 0.8834 | 0.8620 | 0.9693 | 0.7261 | `-0.1151` (+258.9%) |
| `cnn_embedding` (`per_machine_type`) | `slider` | 0.9641 | 0.9628 | 0.8662 | 0.8464 | 0.9771 | 0.9029 | `-0.3629` (+2290.6%) |
| `dense_ae` (`per_machine_id`) | **Overall** | **0.9555** | **0.9517** | 0.8558 | 0.8339 | 0.9752 | **0.8494** | `-0.1737` (+420.9%) |
| `dense_ae` (`per_machine_type`) | **Overall** | 0.9540 | 0.9474 | **0.8684** | **0.8399** | **0.9772** | 0.8026 | `-0.3445` (+1043.4%) |
| `conv_ae` (`per_machine_id`) | **Overall** | 0.9250 | 0.9125 | 0.8028 | 0.7675 | 0.9600 | 0.6901 | `-0.1402` (+232.7%) |
| `cnn_embedding` (`per_machine_type`) | **Overall** | 0.9397 | 0.9313 | 0.8477 | 0.8254 | 0.9756 | 0.8282 | `-0.3466` (+2443.8%) |

### 4.2 Per-Scope Winners (Native Reports vs. Exact Apples-to-Apples `per_machine_id` Test Sets)

Because `per_machine_type` models are natively evaluated on `per_machine_type` test splits (`92–114` normal clips/ID vs `53–107` in `per_machine_id`), all `per_machine_type` models were also re-scored on the exact `per_machine_id` test shards (in-RAM re-normalized to each `per_machine_type` scaler):

| Scope | `dense_ae` (`per_id`) AUC / pAUC | `conv_ae` (`per_id`) AUC / pAUC | `dense_ae` (`per_type`) Native vs `per_id`-Set AUC / pAUC | `cnn_embedding` (`per_type`) Native vs `per_id`-Set AUC / pAUC | Best AUC (Native / `per_id`-Set) | Best pAUC (Native / `per_id`-Set) |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `fan/id_00` | **0.8207** / 0.6278 | 0.6865 / 0.5358 | 0.7690 / 0.5633 (`0.8152 / 0.5920`) | 0.7372 / **0.6363** (`0.7912 / 0.6466`) | `dense_ae (id)` / `dense_ae (id)` | `cnn_emb` / `cnn_emb` |
| `fan/id_02` | 0.9823 / 0.9097 | 0.9860 / 0.9263 | 0.9780 / 0.8849 (`0.9920 / 0.9579`) | **0.9898** / **0.9503** (`0.9951 / 0.9768`) | `cnn_emb` / `cnn_emb` | `cnn_emb` / `cnn_emb` |
| `fan/id_04` | 0.9110 / 0.6779 | 0.8882 / 0.6352 | 0.9309 / 0.7376 (`0.9027 / 0.6867`) | **0.9423** / **0.7672** (`0.9377 / 0.7480`) | `cnn_emb` / `cnn_emb` | `cnn_emb` / `cnn_emb` |
| `fan/id_06` | 0.9895 / 0.9451 | 0.9577 / 0.7916 | 0.9783 / 0.8892 (`0.9744 / 0.8714`) | **0.9924** / **0.9629** (`0.9856 / 0.9346`) | `cnn_emb` / `dense_ae (id)` | `cnn_emb` / `dense_ae (id)` |
| `slider/id_00` | **1.0000** / **1.0000** | **1.0000** / **1.0000** | 0.9998 / 0.9988 (`1.0000 / 1.0000`) | **1.0000** / **1.0000** (`1.0000 / 1.0000`) | Tie (`1.0000`) | Tie (`1.0000`) |
| `slider/id_02` | 0.9930 / 0.9644 | 0.9482 / 0.8658 | 0.9937 / 0.9669 (`0.9919 / 0.9589`) | **0.9988** / **0.9938** (`0.9991 / 0.9950`) | `cnn_emb` / `cnn_emb` | `cnn_emb` / `cnn_emb` |
| `slider/id_04` | 0.9834 / 0.9124 | 0.9981 / 0.9901 | **1.0000** / **1.0000** (`1.0000 / 1.0000`) | 0.9286 / 0.7470 (`0.9017 / 0.7952`) | `dense_ae (type)` / `dense_ae (type)` | `dense_ae (type)` / `dense_ae (type)` |
| `slider/id_06` | 0.9638 / **0.8094** | 0.9349 / 0.6778 | **0.9822** / **0.9064** (`0.9634 / 0.8073`) | 0.9288 / 0.7240 (`0.9164 / 0.6726`) | `dense_ae (type)` / `dense_ae (id)` | `dense_ae (type)` / `dense_ae (id)` |

### 4.3 Fair-Comparison Notes & Observations
1. **Fair-Comparison Caveats:**
   - **Batch size & epoch cap differ:** `dense_ae` (`per_machine_type`) used `batch_size=128`, `epochs=100` (`3531s + 3695s`), whereas `dense_ae` (`per_machine_id`) used `512`, `50` (`91–389s/ID`). Thus granularity differences are confounded with optimizer step counts (`~4x` more steps/epoch at `batch_size=128`) and LR schedule duration.
   - **Test-set normal partitions differ natively:** `per_machine_id` splits sample 10% normal test clips independently per ID (`101–107`, `54` on `slider/id_04,06`), whereas `per_machine_type` partitions 10% globally across all IDs (`92–114`, `51–60` on `slider/id_04,06`). Re-scoring on the exact `per_machine_id` test sets reveals e.g. that `slider/id_06` (`dense_ae/per_type`) is `0.9822` on its native test set vs `0.9634` on the `per_id` test set (virtually identical to `dense_ae/per_id` `0.9638`).
   - **Single-seed noise:** Shifts of `~0.01–0.02` AUC on `~54–107` normal clips (e.g., `fan/id_06` `0.9895` vs `0.9924`, `fan/id_00` `0.8207` vs `0.8152`) are within expected single-seed variation; large gaps like `conv_ae fan/id_00` (`0.6865` vs `0.8207`), `fan/id_04 cnn_embedding pAUC` (`0.7672` vs `0.6779`, recall `0.5546` vs `0.3534`), and `cnn_embedding` drops on `slider/id_04` (`-0.08–0.10` pAUC/AUC) are materially significant.
2. **Evidence-Based Architecture Findings:**
   - **`fan` vs `slider` strengths:** `CNNEmbedding` is strongest on `fan/id_02`, `fan/id_04`, `fan/id_06`, and `slider/id_02`, lifting `fan/id_04` recall from `0.3534` (`dense_ae/per_id`) to **`0.5546`** (`F1: 0.5179 -> 0.7070`). Conversely, `DenseAE` wins strongly on `slider/id_04` & `slider/id_06` (`F1: 0.9861/0.9889` vs `0.8143/0.8125` for `CNNEmbedding`). *Hypothesis:* With `427` normal training clips on `slider/id_04` & `id_06` (half of `id_00`/`id_02`'s `854`), the `per_machine_type` 4-class proxy classifier fits looser decision boundaries around the minority IDs.
   - **Weak scopes (`fan/id_00`):** None of the Phase 2 models fixed `fan/id_00` recall (`dense_ae/per_id` `0.2826`, `dense_ae/per_type` `0.2703`, `cnn_embedding` `0.2310`, `conv_ae` `0.1351`), confirming genuine overlap between normal and abnormal sounds in `fan/id_00`.
   - **Universal phone-stress collapse:** **100% of models and scopes hit `FPR_phone = 1.0000`**, and `per_machine_type` models experience **4–10x worse normal score drift** (`+1826%` `dense_ae`, `+2291–2597%` `cnn_embedding`) and larger AUC drops (`-0.33` to `-0.42`).

---

## 5. Step 6 Idle CPU Latency Pass

Measured in one idle consecutive pass (`benchmark_cpu_latency_ms`, `n_warmup=5`, `n_runs=15`, no concurrent training/eval processes) on synthetic 10s audio:

| Family (`granularity`) | Representative Scope | Idle CPU Median (ms / 10s) | Idle CPU p95 (ms / 10s) | Note vs Stage C Report Latencies |
| :--- | :--- | :---: | :---: | :--- |
| `dense_ae` (`per_machine_id`) | `fan/id_00` | **111.53** | 127.48 | Stage C showed `17.45–112.21 ms` across scopes |
| `dense_ae` (`per_machine_type`) | `fan` | **104.88** | 118.34 | Stage C showed `7.97 / 32.66 ms` (noisy outlier under short eval loops) |
| `conv_ae` (`per_machine_id`) | `fan/id_00` | **118.51** | 131.53 | Matches Stage C `121.92 ms` |
| `cnn_embedding` (`per_machine_type`) | `fan` | **115.21** | 131.41 | Matches Stage C `126.99 ms` |

Across all 4 architectures under WSL2 CPU execution, end-to-end 10s latency is tightly clustered (`105–119 ms` median) because log-mel extraction dominates inference time (~100 ms), leaving only a ~7–14 ms difference between `DenseAE`, `CNNEmbedding`, and `ConvAE`.

---

## 6. Step 7 Notes to Carry into Phase 3

1. **Every place deciding `status` or `"Warning"`:**
   - `src/sunoguard/evaluation/metrics.py:69`: `y_pred = (y_score_arr >= threshold)` (`threshold = warning_threshold` calibrated at val 95th percentile). Evaluates threshold-crossing ONLY.
   - `src/sunoguard/evaluation/evaluator.py:202,207`: uses `scores[i] >= thresholds.warning_threshold` for FP/FN failure plots.
   - `src/sunoguard/training/scoring.py:111-116` (`score_to_health()`, called by `predict()`): sets `Critical` if `anomaly_score >= critical_threshold OR health < warning_min (40.0)`, and sets `Warning` if `anomaly_score >= warning_threshold OR health < healthy_min (70.0)`. Because `health` depends exponentially on `(score - median) / (crit - median)`, a clip with `anomaly_score < warning_threshold` can be labeled `Warning` whenever `health < 70.0` (observed on Phase 1 `dense_ae` `slider/id_04` and Phase 2 `conv_ae` `slider/id_00`).
   - `src/sunoguard/inference/schema.sql:62,79`: enforces DB `CHECK (status IN ('Healthy', 'Warning', 'Critical'))` and `severity IN ('Warning', 'Critical')` storing outputs produced by `predict()`.
2. **What `RankEnsemble` (`src/sunoguard/models/ensemble.py`) needs to run:**
   - Config schema (`ModelConfig.ensemble`, `type="ensemble"`) and `RankEnsemble(val_scores_ae, val_scores_cnn, ae_weight, cnn_weight)` already exist, **but**: `build_model()` (`src/sunoguard/models/__init__.py:43`) raises `ValueError` for `"ensemble"`, `Trainer` (`trainer.py`) cannot train/load dual-branch `(frames + patches)` models, `evaluator.py` does not evaluate ensembles or fit ECDF strictly on `val_normal` across two checkpoints/scalers, and `exporter.py`/`predictor.py` lack dual-model bundle export/inference (`frames` + `patches` features in one call). Must fit ECDF strictly on `val_normal` scores in Phase 3+.
3. **Training, Recall & Tracing Risks:**
   - **Epoch caps hit:** `dense_ae/per_id` (`slider/id_00, id_02, id_04` at `50`) and `conv_ae` (`slider/id_00, id_02, id_04` at `80`).
   - **Weakest scopes & recall pattern (threshold vs ranking):**
     - `fan/id_00`: low across all models (`AUC <= 0.8207`, `Recall 0.1351–0.2826`) -> **ranking + threshold problem**.
     - `fan/id_04` (`dense_ae/per_id`: `AUC 0.9110`, `Recall 0.3534`; `cnn_embedding`: `AUC 0.9423`, `Recall 0.5546`) -> **primarily threshold-calibration problem** (high AUC, tight FPR `3.8–5.9%`).
     - `conv_ae slider/id_06`: **`AUC 0.9349` yet `Recall 0.0449` (`F1 0.0842`)** -> severe **threshold miscalibration** on `n_val=53`.
   - **Python 3.14 TorchScript risk:** All exports emitted `FutureWarning: torch.jit.trace is not supported in Python 3.14+`, and `conv_ae.py:103` emitted `TracerWarning`. Re-verify or re-export under Python `3.11`/`3.12` (matching `Dockerfile`/`pyproject.toml`) before the Phase 4 release bundle.
