# SunoGuard AI — Unsupervised Machine-Sound Health Monitoring ML Pipeline

Production-grade **PyTorch** + **Librosa** ML backend pipeline for unsupervised machine-sound anomaly detection, trained exclusively on normal operating audio and exported for FastAPI backend consumption.

- **Target Stack:** Python 3.11+ (tested on 3.14), PyTorch, Librosa (+ NumPy/SciPy Slaney mel fallback), Pydantic v2, Typer, MLflow (SQLite store), TorchScript, ONNX, Matplotlib, PostgreSQL DDL.
- **Scope:** Stage A (dataset acquisition & preprocessing), Stage B (unsupervised model training & threshold calibration), Stage C (evaluation, robustness/stress studies & Markdown/HTML/PNG reporting), plus the thin exported-model `predict()` inference contract and PostgreSQL schema DDL.

---

## Project Progress Snapshot (Updated: 2026-11-28)

| Workstream | Status | Verified Result |
| :--- | :--- | :--- |
| Dataset download and integrity validation | Completed | 9,644 valid MIMII WAV clips for `fan` and `slider` at `6 dB`; 0 invalid and 0 unmatched files |
| Manifest and leak-free split creation | Completed | Dataset manifest, split files, and `per_machine_id` / `per_machine_type` scopes are generated |
| Feature extraction and train-only scaling | Completed | 128-bin log-mel cache and `FeatureScaler` artifacts exist for all 8 machine-ID scopes and both machine-type scopes |
| Baseline DenseAE training | Completed | Official Phase 1 GPU `fan/id_00` trained 46 epochs (`best_val_loss=0.096418`); original CPU baseline (`0.096451`) archived in `artifacts/_backup_baseline/` |
| Baseline threshold calibration | Completed | Official `fan/id_00` warning `0.143612`, critical `0.175864` (`n=101` val normal); archived CPU baseline `0.145211` / `0.172426` |
| Baseline evaluation and stress testing | Completed | `fan/id_00`: ROC-AUC `0.8207`, pAUC `0.6278`, AP `0.9343`, phone AUC `0.6372` (archived CPU: AUC `0.8328`, phone `0.4808`) |
| Baseline export and inference validation | Completed | TorchScript, ONNX, scaler, and model card exported for all 8 Phase 1 scopes; `predict()` + parity verified |
| Automated quality checks | Completed | `ruff`, strict `mypy`, and 21 pytest tests pass |
| Remaining model experiments | Completed | Phase 1 (`dense_ae` `per_machine_id`, [phase1_summary.md](reports/phase1_summary.md)) and Phase 2 (`dense_ae` `per_machine_type`, `conv_ae`, `cnn_embedding`, [phase2_summary.md](reports/phase2_summary.md)) complete |
| Cross-SNR and full four-machine studies | Pending | Not yet run for the complete MIMII scope |

### Verified Artifact Locations

- Raw manifest and validation report: `data/manifests/`
- Leakage-safe split data: `data/splits/`
- Train-only scaler artifacts: `artifacts/scalers/`
- Phase 1 & Phase 2 summaries: [reports/phase1_summary.md](reports/phase1_summary.md) ([CSV](reports/phase1_summary.csv)), [reports/phase2_summary.md](reports/phase2_summary.md) ([CSV](reports/phase2_summary.csv))
- Training checkpoints & metrics: `artifacts/runs/{per_machine_id,per_machine_type}/{dense_ae,conv_ae,cnn_embedding}/`
- Exported deployment bundles: `artifacts/exported/{per_machine_id,per_machine_type}/{dense_ae,conv_ae,cnn_embedding}/`
- Evaluation reports and diagnostic plots: `reports/{per_machine_id,per_machine_type}/{dense_ae,conv_ae,cnn_embedding}/`
- Archived Windows CPU `fan/id_00` baseline: `artifacts/_backup_baseline/`
- PostgreSQL deployment schema: `src/sunoguard/inference/schema.sql`

---

## Dataset & License Attribution

This pipeline is built for the **MIMII Dataset** (*Malfunctioning Industrial Machine Investigation and Inspection*, Hitachi, Ltd.):

- **Zenodo Record:** `3384388` ([https://zenodo.org/records/3384388](https://zenodo.org/records/3384388))
- **License:** **CC BY-SA 4.0** (Creative Commons Attribution-ShareAlike 4.0 International)
- **Citation:** H. Purohit, R. Tanabe, T. Ichige, T. Endo, K. Nikaido, K. Suefusa, and Y. Kawaguchi, *"MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection,"* DCASE 2019 Workshop.
- **Standard MIMII Layout:** `{snr}_dB_{machine}/{machine}/id_XX/{normal|abnormal}/NNNNNNNN.wav` (`10 s`, `16 kHz`, `8-channel` WAVs).
- **Zero Hardcoded Counts:** Exact clip counts are scanned from disk by `build-manifest` and recorded in `data/manifests/manifest_issues.json` and `data/splits/splits_summary.json`.

---

## Repository Structure

```text
sunoguard-ml/
├── configs/
│   ├── base.yaml                                  # Full 4-machine MIMII config
│   ├── cpu_smoke.yaml                             # Fast synthetic smoke-test config
│   ├── fan_slider_6db.yaml                        # Active config for fan + slider (6 dB)
│   └── experiments/
│       ├── conv_ae.yaml                           # ConvAutoencoder template
│       ├── cnn_embedding.yaml                     # CNNEmbedding template
│       ├── fan_slider_dense_ae_per_type.yaml      # Secondary per_machine_type DenseAE
│       ├── fan_slider_conv_ae.yaml                # ConvAutoencoder for fan + slider (6 dB)
│       └── fan_slider_cnn_embedding.yaml          # CNNEmbedding for fan + slider (6 dB)
├── data/
│   ├── raw/                                       # Downloaded MIMII audio folders
│   ├── manifests/                                 # manifest.parquet, manifest.csv, manifest_issues.json
│   ├── splits/                                    # splits.json, splits_summary.json
│   └── cache/                                     # Config-hashed normalized log-mel .npz shards
├── src/sunoguard/
│   ├── config.py                                  # Pydantic v2 schema, base_config inheritance, config hash
│   ├── cli.py                                     # Typer CLI (download, build-manifest, make-splits, extract-features, train, evaluate, export, report)
│   ├── data/
│   │   ├── downloader.py                          # Zenodo 3384388 downloader (Range resume, MD5/size check, --data-root)
│   │   ├── manifest.py                            # WAV scanner, integrity validator, Parquet/CSV/issues writer
│   │   ├── splits.py                              # Hash-grouped leak-free splitter + zero-overlap assertions
│   │   ├── augmentations.py                       # Train-only waveform & log-mel augmentations + SpecAugment
│   │   └── dataset.py                             # MIMIIDataset (lazy slicing + chunked iter_batches) & DataLoader
│   ├── features/
│   │   └── extractor.py                           # Single-source-of-truth audio loader, log10-mel, train-only FeatureScaler, framing/patching, .npz cache
│   ├── models/
│   │   ├── base.py                                # BaseAnomalyModel interface (fit/score/save/load)
│   │   ├── dense_ae.py                            # DCASE DenseAutoencoder (640 -> 128x4 -> 8 -> 128x4 -> 640)
│   │   ├── conv_ae.py                             # Symmetric 2D ConvAutoencoder on 128x64 patches
│   │   ├── cnn_embedding.py                       # Self-supervised normal proxy CNN + Mahalanobis / GMM / neg-max-softmax
│   │   └── ensemble.py                            # Weighted ECDF RankEnsemble (AE + CNN)
│   ├── training/
│   │   ├── scoring.py                             # top-k% vs mean aggregation, ThresholdCalibrator, 0-100 health mapping
│   │   └── trainer.py                             # Trainer (AdamW, scheduler, grad clip, AMP, early stop, MLflow SQLite + JSON)
│   ├── evaluation/
│   │   ├── metrics.py                             # ROC-AUC, pAUC@0.1, AP, P/R/F1/FPR/FNR, arithmetic & harmonic mean
│   │   ├── phone_stress.py                        # Simulated smartphone degradations (bandpass, AGC, noise, clipping)
│   │   ├── studies.py                             # Cross-SNR robustness & ablation runners
│   │   ├── evaluator.py                           # Full Stage C evaluator + CPU latency benchmark + failure exports
│   │   └── report.py                              # Markdown + HTML automatic evaluation report generator
│   ├── inference/
│   │   ├── exporter.py                            # TorchScript (.ts.pt), ONNX (.onnx), scaler.json, model_card.json
│   │   ├── predictor.py                           # predict(audio_path_or_array, machine_type, ...) + chunking + typed errors
│   │   └── schema.sql                             # PostgreSQL DDL (machines, model_versions, recordings, analyses, alerts)
│   ├── viz/
│   │   ├── plots.py                               # Headless PNG exporters: waveform, log-mel, error heatmap
│   │   └── eval_plots.py                          # Headless PNG exporters: ROC curves, score histograms, confusion matrix
│   └── utils/
│       ├── logging.py                             # Structured JSON & console logging
│       └── repro.py                               # Global seeding, SHA-256 hashing, git & package metadata
├── scripts/
│   ├── wsl_setup.sh                               # WSL2 Ubuntu venv + CUDA PyTorch setup
│   ├── run_fan_slider_training.ps1                # PowerShell train->evaluate->export->report runner
│   └── run_fan_slider_training.sh                 # Bash/WSL/Docker train->evaluate->export->report runner
├── tests/                                         # 21 pytest unit, leakage, parity, roundtrip & <60s smoke tests
├── artifacts/                                     # Scalers, checkpoints, MLflow SQLite DB, exported bundles
├── reports/                                       # Generated MD/HTML evaluation reports, PNGs, sample predictions
├── Dockerfile                                     # Python 3.11-slim CPU container
├── Dockerfile.cuda                                # NVIDIA CUDA 12.4 + Python 3.11 container
├── Makefile                                       # lint, typecheck, test, smoke, pipeline, fan-slider targets
└── pyproject.toml                                 # Dependencies & ruff/black/mypy/pytest configuration
```

---

## What Has Been Completed So Far

### 1. Full Stage A Preprocessing on Downloaded `fan` + `slider` (`6 dB`) Dataset
- **Manifest Built (`build-manifest`):**
  - Scanned `data/raw/6_dB_fan` and `data/raw/6_dB_slider`: **`9,644` valid WAV clips** (`0` invalid, `0` unmatched layout).
  - Manifest SHA-256: `9836d79e5fa9c4dc213c858cd4bdde1680a0aee3d3ce850bb551ebae7720aa44`.
- **Leak-Free Splits Generated (`make-splits`, seed `42`):**

| Scope (`6 dB`) | Train (Normal) | Val (Normal) | Test (Normal) | Test (Abnormal) |
| :--- | :---: | :---: | :---: | :---: |
| `fan/id_00` | 809 | 101 | 101 | 407 |
| `fan/id_02` | 813 | 102 | 101 | 359 |
| `fan/id_04` | 826 | 103 | 104 | 348 |
| `fan/id_06` | 812 | 102 | 101 | 361 |
| `slider/id_00` | 854 | 107 | 107 | 356 |
| `slider/id_02` | 854 | 107 | 107 | 267 |
| `slider/id_04` | 427 | 53 | 54 | 178 |
| `slider/id_06` | 427 | 53 | 54 | 89 |
| **`fan` (per_machine_type)** | **3,260** | **408** | **407** | **1,475** |
| **`slider` (per_machine_type)** | **2,563** | **320** | **321** | **890** |

- **Feature Extraction & Train-Only Scaling (`extract-features`):**
  - Fit train-only global mean/std `FeatureScaler` artifacts and cached normalized `(N, 128, 313)` log-mel `.npz` shards for **all 8 `per_machine_id` scopes** and **both `per_machine_type` scopes** (`fan`, `slider`).

### 2. Phase 1 `DenseAutoencoder` (`per_machine_id`) Complete & Reference Baseline (`fan/id_00`)
- Trained `DenseAutoencoder` (`267,928` params, `1.052 MB`) across all 8 `fan` and `slider` (`6 dB`) scopes in WSL2 CUDA (`AMP float16`, `seed=42`); overall arithmetic mean `ROC-AUC = 0.9555` (`fan: 0.9259`, `slider: 0.9850`; full details in [reports/phase1_summary.md](reports/phase1_summary.md)).
- **`fan/id_00` official CUDA run:** early-stopped at epoch 46 (`296.37s`, `best_val_loss = 0.096418`), calibrated thresholds (`n = 101`): `warning = 0.143612`, `critical = 0.175864`:
  - **ROC-AUC:** `0.8207` | **pAUC (`FPR <= 0.1`):** `0.6278` | **Average Precision:** `0.9343`
  - **At Warning Threshold:** Precision `0.9829`, Recall `0.2826`, F1 `0.4389`, FPR `0.0198`, FNR `0.7174`
  - **CPU Latency (10s clip):** `112.21 ms` median (`122.80 ms` p95) under evaluation host load (`17.45 ms` clean median observed on `slider/id_06`)
  - **Smartphone Stress Test:** AUC `0.8207 -> 0.6372` (`-0.1835`), normal score drift `+268.99%`, `FPR_phone = 1.0000`
  - *(Original Windows CPU `fan/id_00` baseline is archived in `artifacts/_backup_baseline/`: `best_val_loss = 0.096451`, `588.93s`, `AUC = 0.8328`, `pAUC = 0.6216`, `Recall = 0.2408`, `F1 = 0.3858`, `18.76 ms` median CPU latency, phone AUC `0.4808`.)*
- Exported TorchScript (`model.ts.pt`), ONNX (`model.onnx`), `scaler.json`, and `model_card.json` for all 8 scopes under `artifacts/exported/per_machine_id/dense_ae/`, with `PT-TS` diff `0.00e+00` and `PT-ONNX` diff `<= 5.13e-06`.
- Verified live `predict()` smoke checks on held-out `fan/id_00` WAVs:
  - Normal clip (`00000606.wav`): `anomaly_score = 0.112203`, `health_score = 93.19`, `status = "Healthy"`
  - Abnormal clip (`00000000.wav`): `anomaly_score = 0.156481`, `health_score = 34.48`, `status = "Critical"`

### 3. Code Quality & Automated Tests Verified
- `ruff check src tests`: passed (`0` errors).
- `mypy src tests`: passed (`Success: no issues found in 48 source files`).
- `pytest tests -v`: **`21 passed`** (including `test_end_to_end_pipeline_smoke`, leakage assertions, feature/scaler determinism, train-inference parity, save/load roundtrips, and typed rejection checks).

### 4. Phase 0–2 GPU Pipeline Complete (`dense_ae`, `conv_ae`, `cnn_embedding`)
- **Phase 0 Verified ([reports/phase0_environment.md](reports/phase0_environment.md)):** WSL2 Ubuntu 26.04.1 LTS with `~/.venvs/sunoguard` (`Python 3.14.4`, `torch 2.14.1+cu130`, `CUDA 13.0`, `NVIDIA GeForce RTX 2050` 4 GB VRAM, `AMP fp16` verified; `make lint`, `make typecheck`, `make test` `21 passed`, `make smoke` `1 passed in 13.44s`).
- **Phase 1 Complete ([reports/phase1_summary.md](reports/phase1_summary.md)):** `DenseAutoencoder` (`per_machine_id`, `seed=42`) trained, evaluated, exported, and verified across all 8 `fan` + `slider` (`6 dB`) scopes (`id_00`, `id_02`, `id_04`, `id_06` for both `fan` and `slider`).
- **Phase 2 Complete ([reports/phase2_summary.md](reports/phase2_summary.md)):** `dense_ae` (`per_machine_type`), `conv_ae` (`per_machine_id`), and `cnn_embedding` (`per_machine_type`, Mahalanobis) trained, evaluated, exported, and verified with `seed=42`. Phase 3 (threshold & phone-robustness improvements, ablations, multi-seed) is next.

---

## Setup & Exact Run Commands

### 1. Environment Setup

**Option A — WSL2 Ubuntu with NVIDIA CUDA GPU (recommended on Windows 11):**
```bash
bash scripts/wsl_setup.sh
source ~/.venvs/sunoguard/bin/activate
```

**Option B — Standard Python 3.11+ venv:**
```bash
cd sunoguard-ml
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**Option C — Docker (CPU or CUDA):**
```bash
docker build -t sunoguard-ml:cpu -f Dockerfile .
docker build -t sunoguard-ml:cuda -f Dockerfile.cuda .
```

### 2. Offline Verification (No Dataset Required)
```bash
make test       # Full pytest suite
make smoke      # <60s synthetic end-to-end smoke test
make lint       # ruff check
make typecheck  # mypy strict typecheck
```

### 3. Preprocessing & Training on `fan` + `slider` (`6 dB`)
```bash
# Stage A (already completed for your downloaded data/raw/)
make fan-slider-prep

# Stage B + C: Train -> Evaluate -> Export -> Report
bash scripts/run_fan_slider_training.sh configs/fan_slider_6db.yaml 42
bash scripts/run_fan_slider_training.sh configs/experiments/fan_slider_dense_ae_per_type.yaml 42
bash scripts/run_fan_slider_training.sh configs/experiments/fan_slider_conv_ae.yaml 42
bash scripts/run_fan_slider_training.sh configs/experiments/fan_slider_cnn_embedding.yaml 42
```

### 4. Full 4-Machine MIMII Pipeline (`valve`, `pump`, `fan`, `slider`)
```bash
sunoguard download --config configs/base.yaml --machine-type valve --snr 0
# Or if already downloaded locally:
# sunoguard download --config configs/base.yaml --data-root /path/to/mimii --skip-download

sunoguard build-manifest --config configs/base.yaml --seed 42
sunoguard make-splits --config configs/base.yaml --seed 42
sunoguard extract-features --config configs/base.yaml --seed 42
sunoguard train --config configs/base.yaml --seed 42
sunoguard evaluate --config configs/base.yaml --seed 42
sunoguard export --config configs/base.yaml --seed 42
sunoguard report --config configs/base.yaml --seed 42
```

---

## Expected Outputs

| Stage | Command | Key Artifacts Created |
| :--- | :--- | :--- |
| Manifest | `build-manifest` | `data/manifests/manifest.parquet`, `manifest.csv`, `manifest_issues.json` |
| Splits | `make-splits` | `data/splits/splits.json`, `splits_summary.json` |
| Features | `extract-features` | `artifacts/scalers/<granularity>/*.json`, `data/cache/*_<hash>.npz` |
| Training | `train` | `artifacts/runs/<granularity>/<model>/<scope>/{best.pt,last.pt,metrics.json,config_snapshot.yaml}`, `artifacts/mlruns.db` |
| Evaluation | `evaluate` | `reports/<granularity>/<model>/{evaluation_results.json,assets/*.png}` |
| Export | `export` | `artifacts/exported/<granularity>/<model>/<scope>/{model.ts.pt,model.onnx,scaler.json,model_card.json}` |
| Report | `report` | `reports/<granularity>/<model>/{evaluation_report.md,evaluation_report.html}` |

---

## Inference Contract (FastAPI Integration)

```python
from pathlib import Path
from sunoguard.inference import predict

result = predict(
    audio_path_or_array=Path("upload.wav"),
    machine_type="fan",
    machine_id="id_00",  # optional; falls back to machine_type scope if omitted
    exported_dir=Path("artifacts/exported"),
    output_dir=Path("reports/predictions"),
)
```

- Handles arbitrary sample rates (resamples to `16 kHz`), multi-channel audio (selects channel `0`), clips `< 10 s` (pads), and clips `> 10 s` (sliding `10 s` chunks aggregated via `max`).
- Rejects corrupt, silent, or `< 0.5 s` audio with typed exceptions (`CorruptAudioError`, `SilentAudioError`, `TooShortAudioError`).
- PostgreSQL table DDL (`machines`, `model_versions`, `recordings`, `analyses`, `alerts`) is defined in [`src/sunoguard/inference/schema.sql`](src/sunoguard/inference/schema.sql).

---

## Results Table

> Metrics come strictly from `reports/<granularity>/<model>/evaluation_report.md`. See [reports/phase1_summary.md](reports/phase1_summary.md) and [reports/phase2_summary.md](reports/phase2_summary.md) for per-scope breakdowns, per-ID scoring of per-type models, and consistent idle CPU latency (`104.9–118.5 ms`).

| Scope (`6 dB`) | Model | Granularity | AUC (Arith) | AUC (Harm) | pAUC@0.1 | F1 @ Threshold | Phone Stress AUC Delta | CPU Latency (ms / 10s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fan/id_00` | `dense_ae` | `per_machine_id` | 0.8207 | 0.8207 | 0.6278 | 0.4389 | -0.1835 | 112.21 (111.53 idle) |
| `fan` (all 4 IDs) | `dense_ae` | `per_machine_id` | 0.9259 | 0.9206 | 0.7901 | 0.7246 | -0.1818 | 108.16 |
| `slider` (all 4 IDs) | `dense_ae` | `per_machine_id` | 0.9850 | 0.9848 | 0.9216 | 0.9742 | -0.1656 | 76.65 |
| `fan` + `slider` | `dense_ae` | `per_machine_type` | 0.9540 | 0.9474 | 0.8684 | 0.8026 | -0.3445 | 20.32 (104.88 idle) |
| `fan` + `slider` | `conv_ae` | `per_machine_id` | 0.9250 | 0.9125 | 0.8028 | 0.6901 | -0.1402 | 106.24 (118.51 idle) |
| `fan` + `slider` | `cnn_embedding` | `per_machine_type` | 0.9397 | 0.9313 | 0.8477 | 0.8282 | -0.3466 | 103.99 (115.21 idle) |

---

## Known Limitations & Production On-Site Calibration

1. **Lab/Factory Array vs. Smartphone Microphone:** MIMII was recorded with a fixed 8-channel microphone array (`16 kHz`) and synthetically mixed factory noise. Real smartphone MEMS microphones introduce band-limiting, AGC pumping, and codec compression (all 8 Phase 1 scopes suffered `FPR_phone = 1.0000` with `+181.69%` to `+796.39%` normal score drift; archived CPU `fan/id_00` AUC dropped `0.8328 -> 0.4808`, while official CUDA `fan/id_00` dropped `0.8207 -> 0.6372`).
2. **Acoustic Environment Shift:** Room reverberation, distance, and background machinery change baseline reconstruction error levels.
3. **Mandatory On-Site Calibration Protocol:** Before enabling `Warning` / `Critical` alerts on a live site machine:
   - Record **3–5 minutes** of verified healthy operation with the target phone at the deployment position.
   - Re-calibrate `CalibratedThresholds` (`percentile` or `mean + n*std`) on that local healthy baseline, and optionally fine-tune the model and `FeatureScaler`.
