# SunoGuard AI — Unsupervised Machine-Sound Health Monitoring Platform

Production-grade **PyTorch** + **Librosa** ML pipeline, **FastAPI + PostgreSQL** API (`../backend/`), and **React + TypeScript** monitoring UI (`../frontend/`) for unsupervised machine-sound anomaly detection, trained exclusively on normal operating audio.

- **Target Stack:**
  - **ML (`sunoguard-ml/`):** Python 3.11+ (tested on 3.14), PyTorch, Librosa (+ NumPy/SciPy Slaney mel fallback), Pydantic v2, Typer, MLflow (SQLite store), TorchScript, ONNX, Matplotlib, PostgreSQL DDL.
  - **Backend (`../backend/`):** FastAPI, async SQLAlchemy 2.0, Alembic (`0001`/`0002`), preloaded ONNX inference, API-key security, Prometheus `/metrics`, Docker Compose.
  - **Frontend (`../frontend/`):** React 19, TypeScript, Vite, Tailwind CSS, Framer Motion, WaveSurfer.js, Recharts, OpenAPI-generated types, Vitest + MSW, Playwright E2E, Nginx reverse proxy.
- **Scope:** Stage A (dataset acquisition & preprocessing), Stage B (unsupervised model training & threshold calibration), Stage C (evaluation, robustness/stress studies & Markdown/HTML/PNG reporting), `v1.0.0` release bundle, FastAPI + PostgreSQL service, and full-stack Industrial Acoustic Intelligence web UI.

---

## Project Progress Snapshot (Updated: 2026-12-04)

| Workstream | Status | Verified Result |
| :--- | :--- | :--- |
| Dataset download and integrity validation | Completed | 9,644 valid MIMII WAV clips for `fan` and `slider` at `6 dB`; 0 invalid and 0 unmatched files |
| Manifest and leak-free split creation | Completed | Dataset manifest, split files, and `per_machine_id` / `per_machine_type` scopes are generated |
| Feature extraction and train-only scaling | Completed | 128-bin log-mel cache and `FeatureScaler` artifacts exist for all 8 machine-ID scopes and both machine-type scopes |
| Phase 0 GPU environment setup | Completed | WSL2 Ubuntu (`CUDA 13.0`, RTX 2050 4 GB VRAM, AMP FP16) verified ([phase0_environment.md](reports/phase0_environment.md)) |
| Phase 1 DenseAE baseline (`per_machine_id`) | Completed | All 8 `fan` + `slider` scopes trained (`AUC_arith=0.9555`, `F1=0.8494`; [phase1_summary.md](docs/results/phase1_summary.md); old CPU `fan/id_00` in `artifacts/_backup_baseline/`) |
| Automated quality checks | Completed | `ruff` (`0` errors), strict `mypy` (`53` ML + `24` API files), `35` pytest tests, OpenAPI contract check, frontend `tsc --noEmit`, `12/12` Vitest/MSW, `vite build`, and Playwright real-clip E2E pass |
| Phase 2 multi-architecture comparison | Completed | `dense_ae` (`per_machine_type`), `conv_ae` (`per_machine_id`), and `cnn_embedding` (`per_machine_type`) complete ([phase2_summary.md](docs/results/phase2_summary.md)) |
| Phase 3 robustness, thresholding & multi-seed | Completed | Unified `classify_status()`, `clip_dc` + `mean_std(1.5, 3.0)` (`AUC_arith=0.9587`, `F1=0.8545`), `4x–60x` phone drift reduction verified across seeds `42–44` ([phase3_summary.md](docs/results/phase3_summary.md)) |
| Phase 4 release packaging (`v1.0.0`) | Completed | Selected 8 `dense_ae` `per_machine_id` Phase 3 Final bundles packaged in `artifacts/release/v1.0.0/` (`18 MB`, `33/33` SHA-256 verified, [model_selection.md](docs/model_selection.md)) |
| Phase 5 FastAPI + PostgreSQL backend | Completed | Preloaded ONNX FastAPI service (`../backend/sunoguard_api/`), Alembic migrations (`0001`/`0002`), debounced alerts, on-site calibration + rollback, `../backend/Dockerfile.api` & `docker-compose.yml`, warm p50 **`58.63 ms`** infer / **`219.62 ms`** E2E on real held-out `fan/id_00` WAV ([reports/api_load_test.json](reports/api_load_test.json)); live Docker/Postgres daemon not available on host |
| Phase 6 on-site calibration & real-phone validation | Completed (Tooling & Study); Field Capture Awaits User | Added [real_phone_protocol.md](docs/real_phone_protocol.md), [calibration_ux.md](docs/calibration_ux.md), [metadata_template.csv](data/real_phone/metadata_template.csv), `sunoguard ingest-phone` & `sunoguard evaluate-real` (synthetic tests pass); completed `fan/id_00` & `fan/id_04` study ([phase6_weak_scope_study.md](docs/results/phase6_weak_scope_study.md)); awaiting user WAV captures for field metrics |
| Phase 7 expansion, CI/CD & hardening | Completed (Prep & Tooling); Cloud/Data Downloads Gated | Added `.github/workflows/{ci,release}.yml`, `.pre-commit-config.yaml`, `scripts/build_release.py`, `scripts/estimate_zenodo_sizes.py`, `configs/fan_slider_6db_p3_per_type.yaml`, `configs/phase7_valve_pump_cross_snr.yaml`, `/metrics` + `/drift`, [deployment.md](docs/deployment.md), and [runbook.md](docs/runbook.md); `14.57–82.96 GB` Zenodo `valve`/`pump` downloads await user approval |
| Full-stack web frontend integration (`../frontend/`) | Completed | Connected end-to-end via Vite/Nginx `/api` reverse proxy (zero API keys in browser JS), OpenAPI codegen (`generated.ts`), all 17 routes wired, Vitest + MSW (`12/12`), Playwright real-clip E2E (`1 passed`), see [frontend_integration.md](docs/frontend_integration.md) & [../frontend/README.md](../frontend/README.md) |

### Verified Artifact Locations

- Raw manifest and validation report: `data/manifests/`
- Leakage-safe split data: `data/splits/`
- Train-only scaler artifacts: `artifacts/scalers/`
- Phase 1, 2 & 3 summaries: [phase1_summary.md](docs/results/phase1_summary.md) ([CSV](reports/phase1_summary.csv)), [phase2_summary.md](docs/results/phase2_summary.md) ([CSV](reports/phase2_summary.csv)), [phase3_summary.md](docs/results/phase3_summary.md) ([CSV](docs/results/phase3_summary.csv))
- Training checkpoints & metrics: `artifacts/runs/{per_machine_id,per_machine_type}/{dense_ae,conv_ae,cnn_embedding}/` (Phase 3 under `artifacts/phase3/runs/`)
- Exported deployment bundles: `artifacts/exported/` & `artifacts/phase3/exported/`
- Production release bundle (`v1.0.0`): `artifacts/release/v1.0.0/` (`release_manifest.json`, `CHECKSUMS.sha256`, `models/{fan,slider}/id_{00,02,04,06}/`)
- Phase 3 ablation & multi-seed studies: `artifacts/studies/` (`phone_options/`, `multiseed/`, `undertraining/`), `artifacts/phase3/` (`loudness_cue_analysis.json`, `offline_ensemble_p3.json`, `release_v1_verification.json`, `release_v1_cpu_latency.json`)
- Architecture, integration & ops docs: [docs/frontend_integration.md](docs/frontend_integration.md), [docs/frontend_integration_plan.md](docs/frontend_integration_plan.md), [docs/model_selection.md](docs/model_selection.md), [docs/api_contract_notes.md](docs/api_contract_notes.md), [docs/deployment.md](docs/deployment.md), [docs/runbook.md](docs/runbook.md), [CHANGELOG.md](CHANGELOG.md), `reports/phase4_candidates.csv`
- Backend API & Web Frontend: [`../backend/`](../backend/README.md) (`sunoguard_api/`, `openapi.json`, Alembic, Docker Compose) & [`../frontend/`](../frontend/README.md) (`src/`, Vitest/MSW, Playwright, `Dockerfile`)
- Evaluation reports, API load & Zenodo sizing JSONs: `reports/` (`api_load_test.json`, `zenodo_download_sizes.json`, `phase3/`)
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
Final project/
├── backend/                                           # FastAPI + SQLAlchemy + Alembic + Docker Compose service
│   ├── sunoguard_api/                                 # Routers (/v1/analyze, /machines, /calibration, /alerts, /metrics)
│   ├── openapi.json                                   # Canonical OpenAPI schema synced with frontend codegen
│   └── Dockerfile.api, docker-compose.yml, alembic.ini, pyproject.toml, README.md
├── frontend/                                          # React + TypeScript + Vite ("Industrial Acoustic Intelligence")
│   ├── src/                                           # Generated OpenAPI types, API client, AppShell & all 17 routes
│   ├── e2e/                                           # Playwright real-clip E2E suite (held-out fan/id_00)
│   └── package.json, vite.config.ts, Dockerfile, nginx.conf.template, vitest.config.ts, README.md
└── sunoguard-ml/
    ├── .github/workflows/                             # ci.yml (Python + OpenAPI contract + frontend checks), release.yml
    ├── .pre-commit-config.yaml
    ├── configs/
    │   ├── base.yaml                                  # Full 4-machine MIMII config
    │   ├── cpu_smoke.yaml                             # Fast synthetic smoke-test config
    │   ├── fan_slider_6db.yaml                        # Phase 1 Baseline config for fan + slider (6 dB)
    │   ├── fan_slider_6db_p3.yaml                     # Official Phase 3 / v1.0.0 config (clip_dc, mean_std 1.5/3.0)
    │   ├── fan_slider_6db_p3_per_type.yaml            # Phase 7 per-type config for unknown/new machine fallback
    │   ├── phase7_valve_pump_cross_snr.yaml           # Cross-SNR (-6/0/6 dB) valve + pump prep config
    │   └── experiments/
    │       ├── conv_ae.yaml                           # ConvAutoencoder template
    │       ├── cnn_embedding.yaml                     # CNNEmbedding template
    │       ├── fan_slider_dense_ae_per_type.yaml      # Secondary per_machine_type DenseAE
    │       ├── fan_slider_conv_ae.yaml                # ConvAutoencoder for fan + slider (6 dB)
    │       ├── fan_slider_cnn_embedding.yaml          # CNNEmbedding for fan + slider (6 dB)
    │       └── fan_slider_dense_ae_epoch100_study.yaml # Phase 3 50->100 epoch undertraining study
    ├── data/
    │   ├── raw/                                       # Downloaded MIMII audio folders
    │   ├── real_phone/                                # Real-phone capture metadata_template.csv
    │   ├── manifests/                                 # manifest.parquet, manifest.csv, manifest_issues.json
    │   ├── splits/                                    # splits.json, splits_summary.json
    │   └── cache/                                     # Config-hashed normalized log-mel .npz shards
    ├── docs/
    │   ├── api_contract_notes.md                      # v1.0.0 FastAPI contract, latency benchmark & fallback behavior
    │   ├── calibration_ux.md                          # 3-5 min field calibration & rollback workflow specification
    │   ├── deployment.md                              # Production Docker/Postgres deployment guide
    │   ├── frontend_integration.md                    # Frontend->Proxy->API->Postgres architecture & troubleshooting
    │   ├── frontend_integration_plan.md               # Step 0 screen map & OpenAPI integration plan
    │   ├── model_selection.md                         # Phase 4 validation-only selection criteria & v1.0.0 decisions
    │   ├── phase5_7_plan.md                           # Architecture & rollout plan for Phases 5-7
    │   ├── real_phone_protocol.md                     # Smartphone field-capture & validation protocol
    │   ├── runbook.md                                 # Incident response & drift monitoring runbook
    │   └── results/                                   # Phase 1, 2, 3, and 6 summary docs & CSVs
    ├── src/sunoguard/
    │   ├── config.py                                  # Pydantic v2 schema, base_config inheritance, config hash
    │   ├── cli.py                                     # Typer CLI (download, build-manifest, make-splits, extract-features, train, evaluate, export, report, ingest-phone, evaluate-real)
    │   ├── data/
    │   │   ├── downloader.py                          # Zenodo 3384388 downloader (Range resume, MD5/size check, --data-root)
    │   │   ├── manifest.py                            # WAV scanner, integrity validator, Parquet/CSV/issues writer
    │   │   ├── phone_ingest.py                        # Real smartphone WAV + CSV metadata validator (`ingest-phone`)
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
    │   │   ├── scoring.py                             # top-k% vs mean aggregation, classify_status(), ThresholdCalibrator, 0-100 health mapping
    │   │   └── trainer.py                             # Trainer (AdamW, scheduler, grad clip, AMP, early stop, MLflow SQLite + JSON)
    │   ├── evaluation/
    │   │   ├── metrics.py                             # ROC-AUC, pAUC@0.1, AP, P/R/F1/FPR/FNR, arithmetic & harmonic mean
    │   │   ├── phone_stress.py                        # Simulated smartphone degradations (bandpass, AGC, noise, clipping)
    │   │   ├── real_phone.py                          # Held-out real-phone benchmark + calibration slice evaluator (`evaluate-real`)
    │   │   ├── studies.py                             # Cross-SNR robustness & ablation runners
    │   │   ├── evaluator.py                           # Full Stage C evaluator + CPU latency benchmark + failure exports
    │   │   └── report.py                              # Markdown + HTML automatic evaluation report generator
    │   ├── inference/
    │   │   ├── exporter.py                            # TorchScript (.ts.pt), ONNX (.onnx), scaler.json, model_card.json
    │   │   ├── predictor.py                           # PreloadedBundle, load_bundle(), predict(), predict_with_bundle(), typed errors
    │   │   └── schema.sql                             # PostgreSQL DDL (machines, model_versions, recordings, analyses, alerts)
    │   ├── viz/
    │   │   ├── plots.py                               # Headless PNG exporters: waveform, log-mel, error heatmap
    │   │   └── eval_plots.py                          # Headless PNG exporters: ROC curves, score histograms, confusion matrix
    │   └── utils/
    │       ├── logging.py                             # Structured JSON & console logging
    │       └── repro.py                               # Global seeding, SHA-256 hashing, git & package metadata
    ├── scripts/
    │   ├── build_release.py                           # Versioned release packager + SHA-256 generator (protects v1.0.0)
    │   ├── check_all_8scopes_mean_vs_topk.py          # Phase 6 scoring aggregation comparison across all 8 scopes
    │   ├── check_openapi_contract.py                  # Verifies backend/openapi.json matches frontend generated.ts
    │   ├── estimate_zenodo_sizes.py                   # Zenodo archive & local disk-footprint estimator
    │   ├── export_openapi.py                          # Exports canonical backend/openapi.json from FastAPI app
    │   ├── load_test_api.py                           # Concurrent FastAPI load & real-WAV latency benchmark
    │   ├── phase6_weak_scope_study.py                 # Weak-scope (fan/id_00, fan/id_04) ConvAE + pooling investigation
    │   ├── wsl_setup.sh                               # WSL2 Ubuntu venv + CUDA PyTorch setup
    │   ├── run_fan_slider_training.ps1                # PowerShell train->evaluate->export->report runner
    │   └── run_fan_slider_training.sh                 # Bash/WSL/Docker train->evaluate->export->report runner
    ├── tests/                                         # 35 pytest unit, leakage, parity, API, Phase 6/7 & <60s smoke tests
    ├── artifacts/                                     # Scalers, checkpoints, Phase 3 studies, exported bundles & release/v1.0.0/
    ├── reports/                                       # Generated MD/HTML evaluation reports, PNGs, load-test & phase summaries
    ├── CHANGELOG.md                                   # v1.0.0 + Phase 5-7 + Frontend integration changelog
    ├── Dockerfile                                     # Python 3.11-slim CPU container
    ├── Dockerfile.cuda                                # NVIDIA CUDA 12.4 + Python 3.11 container
    ├── Makefile                                       # lint, typecheck, test, smoke, api-dev, api-test, compose-up, frontend-*, gen-api, contract-check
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
  - Fit train-only global mean/std `FeatureScaler` artifacts and cached normalized `(N, 128, 313)` `frames` `.npz` shards for **all 8 `per_machine_id` scopes** and **both `per_machine_type` scopes** (`fan`, `slider`), plus Phase 2 `patches` shards in `data/cache/` and Phase 3 `clip_dc` shards under `artifacts/phase3/cache/`.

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
- `ruff check src tests scripts ../backend/sunoguard_api`: passed (`0` errors).
- `mypy src tests` & `cd ../backend && mypy sunoguard_api`: passed (`Success: no issues found in 53 source files` and `24` backend files).
- `pytest tests`: **`35 passed`** (covering end-to-end smoke, leakage assertions, feature/scaler determinism, train-inference parity, `classify_status` boundary regression, FastAPI + SQLAlchemy/Alembic + CORS/auth/calibration/alert/drift integration tests, Phase 6 phone ingest/eval, Phase 7 fallback/release packager, save/load roundtrips, and typed rejection checks).
- `python scripts/check_openapi_contract.py`: passed (`backend/openapi.json` matches `frontend/src/services/api/generated.ts`).
- Frontend (`../frontend/`): `npm run typecheck`, `npm test` (`12/12` Vitest + MSW passed), `npm run build` (`2543` modules), and Playwright real-clip E2E (`1 passed` on held-out `fan/id_00` WAVs) all passed.

### 4. Phase 0–4 GPU Pipeline & `v1.0.0` Release Complete
- **Phase 0 Verified ([reports/phase0_environment.md](reports/phase0_environment.md)):** WSL2 Ubuntu 26.04.1 LTS with `~/.venvs/sunoguard` (`Python 3.14.4`, `torch 2.14.1+cu130`, `CUDA 13.0`, `NVIDIA GeForce RTX 2050` 4 GB VRAM, `AMP fp16` verified).
- **Phase 1 Complete ([docs/results/phase1_summary.md](docs/results/phase1_summary.md)):** `DenseAutoencoder` Baseline (`per_machine_id`, `seed=42`, `clip_norm_mode=none`, `p95/p99`) across all 8 `fan` + `slider` (`6 dB`) scopes (`AUC_arith=0.9555`, `F1=0.8494`).
- **Phase 2 Complete ([docs/results/phase2_summary.md](docs/results/phase2_summary.md)):** `dense_ae` (`per_machine_type`, `0.9540`), `conv_ae` (`per_machine_id`, `0.9250`), and `cnn_embedding` (`per_machine_type`, Mahalanobis `0.9397`).
- **Phase 3 Complete ([docs/results/phase3_summary.md](docs/results/phase3_summary.md)):** Unified `classify_status()`, selected `clip_norm_mode=clip_dc` (`random_gain_prob=0.0`) + `mean_std(1.5, 3.0)` (`AUC_arith=0.9587`, `F1=0.8545`), cutting simulated phone drift `4x–60x` across seeds `42–44`.
- **Phase 4 Release `v1.0.0` Complete ([docs/model_selection.md](docs/model_selection.md), [CHANGELOG.md](CHANGELOG.md)):** Exported, checksummed (`33/33`), and verified all 8 `Phase 3 Final` bundles under `artifacts/release/v1.0.0/`.

### 5. Phases 5–7 Backend, Phone Tooling & Web Platform Complete
- **Phase 5 FastAPI + PostgreSQL Backend (`../backend/`):** Preloaded `v1.0.0` ONNX inference (`PreloadedBundle` / `predict_with_bundle`), Alembic migrations (`0001`/`0002`), debounced Warning/Critical alerts, 3–5 min healthy on-site calibration + rollback + rolling drift check, Prometheus `/metrics`, and Docker Compose (`58.63 ms` warm infer p50 / `219.62 ms` E2E p50 / `16.60 rps` on held-out `fan/id_00` WAV in [reports/api_load_test.json](reports/api_load_test.json)).
- **Phase 6 Phone Tooling & Weak-Scope Study ([docs/results/phase6_weak_scope_study.md](docs/results/phase6_weak_scope_study.md)):** Delivered `sunoguard ingest-phone` + `sunoguard evaluate-real` protocol & CLI tooling and isolated `mean` vs `top_k(10%)` aggregation behavior on `fan` vs `slider` (`v1.0.0` kept immutable pending `v1.1.0` multi-seed approval).
- **Phase 7 Hardening & CI/CD:** Added GitHub Actions CI/Release workflows (including `frontend-and-openapi-contract`), pre-commit hooks, guarded release packager (`scripts/build_release.py`), Zenodo footprint estimator (`scripts/estimate_zenodo_sizes.py`), per-type fallback config (`configs/fan_slider_6db_p3_per_type.yaml`), and cross-SNR config (`configs/phase7_valve_pump_cross_snr.yaml`).
- **Full-Stack Web Frontend (`../frontend/`, [docs/frontend_integration.md](docs/frontend_integration.md)):** Connected end-to-end via Vite/Nginx `/api` reverse proxy (server-side `X-API-Key` injection, zero secrets in `dist/`), OpenAPI-generated TypeScript types, strict client-side `.wav`/size/`>= 0.5s` checks, `WaveSurfer.js` + STFT + FFT acoustic lab, calibration wizard, optimistic alerts, and printable assessment reports.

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
bash scripts/run_fan_slider_training.sh configs/fan_slider_6db_p3.yaml 42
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

### 5. Running the Full-Stack Platform (FastAPI Backend + Web Frontend)
```bash
# 1. Regenerate / verify OpenAPI contract parity between backend & frontend
make gen-api
make contract-check

# 2. Local backend + Vite dev proxy (in separate terminals; X-API-Key injected by proxy)
make api-test
make api-dev        # FastAPI on http://127.0.0.1:8000
make frontend-dev   # Vite SPA + /api proxy on http://127.0.0.1:5173

# 3. Frontend verification & Playwright real-clip E2E
make frontend-test  # Vitest unit & MSW integration suite
make frontend-build # TypeScript check + production dist/ bundle
make frontend-e2e   # Playwright end-to-end test

# 4. Docker Compose full stack (Postgres + FastAPI + Nginx Frontend Proxy on :3000)
make compose-up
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
    machine_id="id_00",  # required in v1.0.0; unknown/None raises FileNotFoundError
    exported_dir=Path("artifacts/release/v1.0.0/models"),
    output_dir=Path("reports/predictions"),
    use_onnx=True,
)
```

- Handles arbitrary sample rates (resamples to `16 kHz`), multi-channel audio (selects channel `0`), clips `< 10 s` (pads), and clips `> 10 s` (sliding `10 s` chunks aggregated via `max`).
- Rejects corrupt, silent, or `< 0.5 s` audio with typed exceptions (`CorruptAudioError`, `SilentAudioError`, `TooShortAudioError`).
- PostgreSQL table DDL (`machines`, `model_versions`, `recordings`, `analyses`, `alerts`) is defined in [`src/sunoguard/inference/schema.sql`](src/sunoguard/inference/schema.sql).

---

## Results Table

> Metrics come strictly from `reports/<granularity>/<model>/evaluation_report.md` and `reports/phase3/per_machine_id/dense_ae/evaluation_results.json`. For the `v1.0.0` release end-to-end `predict()` idle CPU latency (`541.09 ms` ONNX / `631.72 ms` TorchScript, including WAV disk read + mel extraction + per-call load), see **Released Models (`v1.0.0`)** below; the column on the right shows the Stage C evaluator's per-clip forward-pass median latency (`ms / 10s`).

| Scope (`6 dB`) | Model | Granularity | AUC (Arith) | AUC (Harm) | pAUC@0.1 | F1 @ Threshold | Phone Stress AUC Delta | Eval CPU Latency (ms / 10s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fan/id_00` (Phase 1 Baseline) | `dense_ae` | `per_machine_id` | 0.8207 | 0.8207 | 0.6278 | 0.4389 | -0.1835 | 112.21 (111.53 idle) |
| `fan` (all 4 IDs, Phase 1 Baseline) | `dense_ae` | `per_machine_id` | 0.9259 | 0.9206 | 0.7901 | 0.7246 | -0.1818 | 108.16 |
| `slider` (all 4 IDs, Phase 1 Baseline) | `dense_ae` | `per_machine_id` | 0.9850 | 0.9848 | 0.9216 | 0.9742 | -0.1656 | 76.65 |
| **`fan` (all 4 IDs, Phase 3 Final `clip_dc`)** | `dense_ae` | `per_machine_id` | **0.9315** | **0.9260** | **0.7979** | **0.7373** | **-0.1061** | 81.81 |
| **`slider` (all 4 IDs, Phase 3 Final `clip_dc`)** | `dense_ae` | `per_machine_id` | **0.9858** | **0.9856** | **0.9254** | **0.9718** | **-0.1472** | 74.79 |
| **`fan` + `slider` (`v1.0.0` Selected)** | `dense_ae` | `per_machine_id` | **0.9587** | **0.9549** | **0.8617** | **0.8545** | **-0.1266** | 78.30 |
| `fan` + `slider` | `dense_ae` | `per_machine_type` | 0.9540 | 0.9474 | 0.8684 | 0.8026 | -0.3445 | 20.32 (104.88 idle) |
| `fan` + `slider` | `conv_ae` | `per_machine_id` | 0.9250 | 0.9125 | 0.8028 | 0.6901 | -0.1402 | 106.24 (118.51 idle) |
| `fan` + `slider` | `cnn_embedding` | `per_machine_type` | 0.9397 | 0.9313 | 0.8477 | 0.8282 | -0.3466 | 103.99 (115.21 idle) |

---

## Released Models (`v1.0.0`)

- **Manifest & Checksums:** [`artifacts/release/v1.0.0/release_manifest.json`](artifacts/release/v1.0.0/release_manifest.json) | [`artifacts/release/v1.0.0/CHECKSUMS.sha256`](artifacts/release/v1.0.0/CHECKSUMS.sha256) (`18 MB` total, `33/33` SHA-256 verified)
- **Selected Model Family:** `DenseAutoencoder` (`per_machine_id`, `configs/fan_slider_6db_p3.yaml`, `config_hash=5a2bfe259c6e4a10`, `feature_hash=7b334bc776df`, `clip_norm_mode=clip_dc`, `random_gain_prob=0.0`, `mean_std(1.5, 3.0)`, `seed=42`)
- **Released Scopes (`artifacts/release/v1.0.0/models/<machine_type>/<machine_id>/`):**

| Scope (`6 dB`) | Clean AUC | Clean pAUC | Clean F1 (`ms15`) | Warn / Crit Thresholds | Std Phone AUC / Drift% | `val_normal` (`n_val`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fan/id_00` | 0.8203 | 0.6008 | 0.4176 | 0.144669 / 0.173614 | 0.6477 / +82.57% | 101 *(weak clean AUC)* |
| `fan/id_02` | 0.9888 | 0.9418 | 0.9614 | 0.178766 / 0.190798 | 0.9229 / +124.57% | 102 |
| `fan/id_04` | 0.9253 | 0.6923 | 0.5812 | 0.153509 / 0.179175 | 0.8583 / +109.23% | 103 |
| `fan/id_06` | 0.9918 | 0.9568 | 0.9890 | 0.136357 / 0.156695 | 0.8730 / +111.98% | 102 |
| `slider/id_00` | 1.0000 | 1.0000 | 0.9903 | 0.194052 / 0.244091 | 0.7505 / +165.99% | 107 |
| `slider/id_02` | 0.9847 | 0.9202 | 0.9660 | 0.184581 / 0.229200 | 0.8549 / +141.24% | 107 |
| `slider/id_04` | 0.9955 | 0.9765 | 0.9889 | 0.200787 / 0.252052 | 0.7948 / +237.05% | 53 *(small `n_val`)* |
| `slider/id_06` | 0.9630 | 0.8051 | 0.9419 | 0.270632 / 0.354911 | 0.9542 / +156.02% | 53 *(small `n_val`)* |

- **Idle CPU End-to-End `predict()` Latency (`CUDA_VISIBLE_DEVICES=""`, `generate_plots=False`):** **`541.09 ms`** warm median (`793.67 ms` p95) with `use_onnx=True`; **`631.72 ms`** warm median (`804.59 ms` p95) with `use_onnx=False` (`artifacts/phase3/release_v1_cpu_latency.json`).
- **Verify Release Checksums & Run Smoke Tests:**
```bash
(cd artifacts/release/v1.0.0 && sha256sum -c CHECKSUMS.sha256)
make lint && make typecheck && make test && make smoke
```
- **API & Selection Documentation:** See [docs/model_selection.md](docs/model_selection.md), [docs/api_contract_notes.md](docs/api_contract_notes.md), and [CHANGELOG.md](CHANGELOG.md).

---

## Known Limitations & Production On-Site Calibration

1. **MIMII `6 dB` `fan`/`slider` + Simulated Phone Only:** Only `6 dB` `fan` and `slider` were downloaded and evaluated (`no valve`, `no pump`, `no -6/0 dB`, `no real smartphone audio`). While `clip_dc` cuts simulated normal-score drift `4x–60x` (`+82.57%–+237.05%` vs `+181.69%–+796.39%`), clean thresholds still trigger `FPR_phone = 1.0000` without phone-domain calibration (`0.0370–0.1089` after validation-normal recalibration).
2. **Exact `machine_id` Required in `v1.0.0`:** Legacy Phase 2 `per_machine_type` models lacked `clip_dc` and drifted `+1826%` on `fan`, so `v1.0.0` ships `per_machine_id` models only (`unknown` or `None` `machine_id` raises `FileNotFoundError`).
3. **Weak & Small-Validation Scopes:** `fan/id_00` clean AUC saturates around `~0.82` (`0.7930±0.0548` across seeds `42–44`), and `slider/id_04` / `slider/id_06` only have `n_val = 53` clips.
4. **Acoustic Environment Shift & Mandatory On-Site Calibration:** Room reverberation, mic placement, and MEMS compression shift baseline error levels. Before enabling alerts on a live machine:
   - Record **3–5 minutes** of verified healthy operation with the target phone at the deployment position.
   - Re-calibrate `CalibratedThresholds` on that healthy baseline via the FastAPI calibration overlay workflow documented in [docs/api_contract_notes.md](docs/api_contract_notes.md).
