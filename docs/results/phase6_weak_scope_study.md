# Phase 6 Weak-Scope Remediation Study (`fan/id_00` & `fan/id_04`)

Controlled experiments conducted on existing MIMII `6 dB` data (`data/splits/splits.json`, `seed=42`) without modifying immutable release `artifacts/release/v1.0.0/`.

---

## 1. `ConvAutoencoder` + `clip_dc` (`per_machine_id`, `seed=42`)

Trained `ConvAutoencoder` (`patches`, `64x32`, `channels=[32, 64, 128]`, `bottleneck_dim=64`, `clip_dc`, `mean_std(1.5, 3.0)`) on `fan/id_00` and `fan/id_04` in isolated study directory `artifacts/studies/phase6_weak_scope/` (`reports/phase6_weak_scope_study.json`, `artifacts/studies/phase6_weak_scope/reports/per_machine_id/conv_ae/evaluation_results.json`):

| Scope | Candidate | Clean ROC-AUC | Clean pAUC@0.1 | Clean F1 | Recall | FPR | Phone AUC | Checkpoint Size |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fan/id_00` | `v1.0.0` `dense_ae` (`top_k 10%`) | **0.8203** | **0.6008** | **0.4176** | **0.2678** | 0.0594 | **0.6477** | ~1.5 MB |
| `fan/id_00` | `conv_ae` + `clip_dc` | 0.6896 | 0.5375 | 0.2203 | 0.1253 | **0.0495** | 0.6371 | 8.79 MB |
| `fan/id_04` | `v1.0.0` `dense_ae` (`top_k 10%`) | **0.9253** | **0.6923** | **0.5812** | **0.4167** | **0.0577** | **0.8583** | ~1.5 MB |
| `fan/id_04` | `conv_ae` + `clip_dc` | 0.8929 | 0.6209 | 0.5084 | 0.3477 | 0.0673 | 0.8099 | 8.79 MB |

**Verdict (Negative Result):** Adding `clip_dc` to `ConvAutoencoder` does **not** recover `fan/id_00` or `fan/id_04`; it underperforms `v1.0.0` `DenseAutoencoder` cleanly and in simulated phone stress while costing `~5.8x` parameter/disk footprint. Rejected for `v1.1.0`.

---

## 2. Clip Aggregation Study (`top_k(10%)` vs `mean` across all frames)

Evaluated on the exact existing `v1.0.0` (`seed=42`, `clip_dc`, `mean_std(1.5, 3.0)`) checkpoints across all 8 scopes (`reports/phase6_mean_vs_topk_all8.json`):

| Scope | `val_cv` (`top_k` -> `mean`) | Clean AUC (`top_k` -> `mean`) | Clean pAUC (`top_k` -> `mean`) | Clean F1 (`top_k` -> `mean`) | Clean FPR (`top_k` -> `mean`) | Phone AUC (`top_k` -> `mean`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fan/id_00` | `0.1667` -> **`0.1018`** | `0.8203` -> **`0.8759`** | `0.6008` -> **`0.7287`** | `0.4176` -> **`0.5848`** | `0.0594` -> **`0.0198`** | `0.6477` -> **`0.6710`** |
| `fan/id_02` | `0.0482` -> **`0.0401`** | `0.9888` -> **`0.9971`** | `0.9418` -> **`0.9848`** | `0.9614` -> **`0.9972`** | `0.0396` -> **`0.0198`** | — |
| `fan/id_04` | `0.1338` -> **`0.0762`** | `0.9253` -> **`0.9784`** | `0.6923` -> **`0.8863`** | `0.5812` -> **`0.8754`** | `0.0577` -> **`0.0385`** | `0.8583` -> **`0.9355`** |
| `fan/id_06` | `0.1169` -> **`0.0916`** | `0.9918` -> **`0.9977`** | `0.9568` -> **`0.9877`** | `0.9890` -> **`0.9931`** | `0.0792` -> **`0.0495`** | — |
| `slider/id_00` | `0.2316` -> `0.1820` | `1.0000` -> `1.0000` | `1.0000` -> `1.0000` | **`0.9903`** -> `0.9875` | **`0.0654`** -> `0.0841` | **`0.7505`** -> `0.7273` |
| `slider/id_02` | `0.2125` -> `0.1592` | **`0.9847`** -> `0.9692` | **`0.9202`** -> `0.8739` | **`0.9660`** -> `0.8934` | **`0.0654`** -> `0.0748` | — |
| `slider/id_04` | `0.2286` -> `0.1215` | **`0.9955`** -> `0.9872` | **`0.9765`** -> `0.9326` | **`0.9889`** -> `0.9753` | **`0.0741`** -> `0.1667` | — |
| `slider/id_06` | `0.3015` -> `0.1697` | **`0.9630`** -> `0.9555` | **`0.8051`** -> `0.7691` | **`0.9419`** -> `0.6212` | `0.0370` -> `0.0370` | **`0.9542`** -> `0.6852` |

### Decision on `v1.0.0` vs `v1.1.0`
- **Physical Interpretation:** Fans exhibit mostly stationary broadband/tonal faults where `top_k(10%)` amplifies rare background acoustic spikes inside `val_normal` (`val_cv` `0.13–0.17`), inflating thresholds; averaging all frames (`mean`) cuts validation coefficient of variation (`val_cv`) by `~40%` and improves every single fan unit cleanly (`+0.0556` AUC / `+0.1672` F1 on `fan/id_00`, `+0.0531` AUC / `+0.2942` F1 on `fan/id_04`) **without retraining**. Conversely, `slider` defects contain localized impact transients, so switching `slider` to `mean` degrades `slider/id_02` and `slider/id_06` (F1 `0.9419 -> 0.6212`, Phone AUC `0.9542 -> 0.6852`).
- **Release Decision:** **`v1.0.0` remains immutable and active.** Promoting machine-specific `scoring.aggregation="mean"` exclusively for `fan` is deferred as a candidate for `v1.1.0` alongside real-phone validation and multi-seed (`42–44`) re-verification on rebuilt per-seed models (never tuning on the test set cleanly).
