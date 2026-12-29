# Pipeline v1 — Preliminary Results Summary (`n = 4` events)

> **Scope & honesty note:** Working end-to-end pipeline with **preliminary validation** on `n = 4` hand-fed events (Dec 8, 9, 14, and 15, 2026). GLCM, fps/Δ sweeps, the leave-one-event-out classifier, and the 24 h soak test are intentionally deferred.

## 1. Clip Triage Manifest (`results/pipeline_v1/manifest.csv`)

| `event_id` | Duration | Source FPS / Res | Baseline | Recorded `feed_time_s` | Verified `feed_time_s` | Water ROI (`x,y,w,h`) | Decision |
| --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| `feeding_20261208_150000` | `1200.2 s` | `30 fps` / `640×480` | `502 s` | `502` (`08:22`) | **`502` (`08:22`)** | `80,175,420,295` | `keep` |
| `feeding_20261209_150000` | `1200.2 s` | `30 fps` / `640×480` | `507 s` | `537` (`08:57`) | **`507` (`08:27`)** | `175,195,385,275` | `keep` |
| `cam_20261214_142122` | `900.1 s` | `30 fps` / `640×480` | `444 s` | `444` (`07:24`) | **`444` (`07:24`)** | `170,180,415,290` | `keep` |
| `cam_20261215_144930` | `900.1 s` | `30 fps` / `640×480` | `439 s` | `439` (`07:19`) | **`439` (`07:19`)** | `165,165,420,305` | `keep` |

- All signals extracted uniformly at **`2 fps`** directly from `footage/feeding/*.mp4` (median `glare_frac = 0.000`, median `valid_frac = 1.000` on every clip; `2,401` rows for 20-min clips, `1,801` rows for 15-min clips).
- Sparse snapshots in `frames/` were **not** used because they mix `30 s` baseline gaps with `2 s` feeding gaps.
- **30 s timestamp discrepancy caught on Dec 9:** `make_feeding_frames.py` listed `08:57` (`537 s`), which hit the decaying tail (`fit_r2 = 0.077`, `LOW_CONFIDENCE`). Frame inspection (`roi_preview/check_1209_507s.jpg`) verified the hand and cup pouring pellets at **`08:27` (`507 s`)**.

## 2. End-to-End Results (`fused_near`, sham-tuned CUSUM)

CUSUM `(k, h)` was selected strictly on **pre-feed sham windows** (`12` non-overlapping `120 s` windows from `[30 s, feed_time - 30 s)` across all 4 clips — never on feeding windows). Selected: **`k = 2.0, h = 20.0`** (**`1 / 12` sham false alarms = `8.3%`**).

| `event_id` | CUSUM onset | Fit onset | Smoothed peak (t, z) | Fit peak z | Decay `τ_d` | 50% recovery | `R²` | Confidence / Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `feeding_20261208_150000` | `1.5 s` | `0.34 s` | `7.0 s` (`15.9`) | `14.6` | `44.6 s` | `34.0 s` | `0.864` | `OK` |
| `feeding_20261209_150000` | `1.5 s` | `-0.04 s` | `2.5 s` (`18.0`) | `12.4` | `25.6 s` | `20.2 s` | `0.585` | `OK` (double throw) |
| `cam_20261214_142122` | `1.0 s` | `-5.00 s` | `2.5 s` (`20.7`) | `12.1` | `25.8 s` | `53.1 s` | `0.704` | `LOW_CONFIDENCE` (`time_const_at_bound`, 3 throws) |
| `cam_20261215_144930` | `2.5 s` | `-5.00 s` | `38.0 s` (`7.8`) | `7.3` | `27.8 s` | `56.9 s` | `0.788` | `LOW_CONFIDENCE` (`time_const_at_bound`, ~55 s plateau) |

- **Detection:** `4 / 4` events triggered CUSUM cleanly within **`1.0–2.5 s`** of pellet drop (median `1.5 s`).
- **Model limitation flagged honestly:** Dec 14 (3 distinct hand-throws at `~2 s, 22 s, 44 s`) and Dec 15 (sustained ~55 s plateau) violate the single-impulse double-exponential assumption, pushing `τ_r` to its upper bound (`60 s`) and `t0` to `-5 s` — correctly triggering `LOW_CONFIDENCE` even though `R²` is `0.70–0.79`.

## 3. Human Ground-Truth Validation (Step 3)

- **Status:** `[PENDING]` — two independent annotators assigned; `results/pipeline_v1/human_annotations_template.csv` now has all `8` rows (`4 events × 2 annotators`).
- Inter-annotator onset MAE / bias: `[PENDING]`
- Inter-annotator peak MAE / bias: `[PENDING]`
- Automatic vs human consensus onset MAE: `[PENDING]`

Run `python evaluate_human_ablation.py` once all rows are filled.

## 4. Real Autocorrelation & Synthetic AR(1) Validation (Step 4)

Measured on the 4 real `fused_near` traces (`real_ar1_estimates.csv`):
- **Pre-feed baseline `φ₁`:** `0.731–0.946` (Dec 8 `0.888`, Dec 9 `0.946`, Dec 14 `0.737`, Dec 15 `0.731`).
- **Post-feed fit-residual `φ₁`:** **`0.533–0.837`** (Dec 8 `0.630`, Dec 9 `0.679`, Dec 14 `0.837`, Dec 15 `0.533`) — closely matched by our simulated `φ ∈ [0.5, 0.8]` regime!

Synthetic AR(1) recovery (`200` trials/condition, `dt = 0.5 s`, `10 s` moving-block bootstrap; `synthetic_validation.csv` & `.png`):
- **`φ = 0.0`:** `|rel bias| < 0.42%` all params | naive i.i.d. 95% CI = `92.5–97.0%` | block bootstrap = `88.0–92.0%`
- **`φ = 0.5`:** naive i.i.d. 95% CI = **`71.0–79.0%`** | block bootstrap = **`85.5–91.5%`**
- **`φ = 0.8`:** naive i.i.d. 95% CI = **`52.0–59.5%`** | block bootstrap = **`79.0–87.0%`**
- Even at `φ = 0.8`, `peak_z` (`-0.14%`), `decay_tau` (`-1.15%`), `time_to_peak_s` (`+2.05%`), and `onset t0` (`-0.17 s`) stay nearly unbiased, while `A` (`+12.2%`) and `rise_tau` (`+32.7%`) drift due to `A`–`τ_r` collinearity — directly matching the `time_const_at_bound` behavior seen on real multi-throw clips.

## 5. Signal-Channel Ablation Preview (Step 5)

Across all `n = 4` events (`12` sham windows, all achieving `1 / 12` sham false alarms except where noted in `cusum_sham_tuning.csv`):

| Channel | Sham-tuned `(k, h)` | Onset range (median) | Mean fit `R²` | Mean RMSE | Human MAE |
| --- | --- | --- | ---: | ---: | --- |
| `diff_near` | `(2.0, 30.0)` | `1.5–2.5 s` (`1.5 s`) | `0.727` | `3.02` | `[PENDING]` |
| `flow_near` | `(2.0, 25.0)` | `7.0–14.5 s` (`8.25 s`) | `0.530` | `1.35` | `[PENDING]` |
| **`fused_near`** | **`(2.0, 20.0)`** | **`1.0–2.5 s` (`1.5 s`)** | **`0.735`** | **`2.08`** | **`[PENDING]`** |

`fused_near` achieves the **lowest sham-tuned threshold (`h = 20` vs `30` / `25`)**, **best mean `R²` (`0.735`)**, and **fast consistent onset (`1.0–2.5 s`)** across all 4 events — while `flow_near` alone lags by `~7–13 s`.

## 6. Demo Dashboard (Step 6)

- Launch locally: `streamlit run demo_dashboard.py`

## 7. Raspberry Pi 2–4 h Reliability Test (Step 7)

- **Status:** `[PENDING]`
- Ready command on Pi:
  `python pi_reliability_logger.py --video <video_path> --duration-s 7200 --out results/pi_soak_2h`

## Known Limitations
- Small sample size (`n = 4` events, preliminary).
- Slow baseline persistence (`φ₁ = 0.73–0.95`) produces `1 / 12` (`8.3%`) sham false alarms even at `k = 2.0, h = 20.0`.
- Single double-exponential assumes one impulse; multi-throw hand feeding (Dec 9, Dec 14) and sustained plateaus (Dec 15) reduce parameter identifiability on `t0` and `τ_r` (though CUSUM onset remains sharp at `1.0–2.5 s`).
