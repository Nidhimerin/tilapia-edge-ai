#!/usr/bin/env python3
"""
demo_dashboard.py - Step 6 preliminary feeding-response demo dashboard.

Shows:
  - Clean single-drop event (feeding_20261208_150000) side-by-side with the
    messier double-throw event (feeding_20261209_150000 + logged 30 s mismatch)
  - Channel ablation (diff_near vs flow_near vs fused_near) & sham-tuned CUSUM
  - Real measured AR(1) autocorrelation + synthetic AR(1) CI coverage chart
  - Auto-updating human validation panel (populates once CSV is filled)

Usage:
    streamlit run demo_dashboard.py
"""
from pathlib import Path
import json
import pandas as pd
import streamlit as st

BASE = Path("results/pipeline_v1")
PLOTS = BASE / "plots"
PREVIEW = BASE / "roi_preview"

st.set_page_config(page_title="Tilapia Feeding-Response Demo (v1)", layout="wide")

st.title("Tilapia Feeding-Response Pipeline — Preliminary Demo (n = 4)")
st.warning(
    "**Preliminary status:** `n = 4` hand-fed events (Dec 8, 9, 14, and 15, 2026). "
    "CUSUM `(k, h)` tuned strictly on pre-feed sham windows (`12 × 120 s`), never on event windows. "
    "Human ground-truth labels (Step 3) and Pi 2–4 h soak test (Step 7) are currently **PENDING**."
)


def read_csv_safe(path: Path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


manifest = read_csv_safe(BASE / "manifest.csv")
primary = read_csv_safe(BASE / "results_primary_fused_near.csv")
ablation = read_csv_safe(BASE / "ablation_results_all_signals.csv")
ar1_real = read_csv_safe(BASE / "real_ar1_estimates.csv")
synth = read_csv_safe(BASE / "synthetic_validation.csv")
ann = read_csv_safe(BASE / "human_annotations_template.csv")

# ---------------- Overview metrics ----------------
st.subheader("1. Side-by-Side Events: Clean vs Edge Case")
channel = st.radio(
    "Signal channel shown in event plots",
    ["fused_near", "diff_near", "flow_near"],
    horizontal=True,
    index=0,
)

c1, c2 = st.columns(2)
cases = [
    (
        c1,
        "feeding_20261208_150000",
        "Clean case — single hand-drop (`08:22` = `502 s`)",
        "Textbook sharp onset (`1.5 s`) and smooth single-exponential recovery (`R² = 0.864`, `OK`).",
    ),
    (
        c2,
        "cam_20261214_142122",
        "Edge case — 3 hand-throws (`07:24` = `444 s`, `LOW_CONFIDENCE`)",
        "CUSUM nails onset (`1.0 s`), but 3 distinct throws (`~2, 22, 44 s`) push `τ_r` to its bound (`60 s`), "
        "honestly flagging `LOW_CONFIDENCE` despite `R² = 0.704`.",
    ),
]

for col, eid, heading, note in cases:
    with col:
        st.markdown(f"**{heading}**")
        img_path = PLOTS / f"{eid}_{channel}_event.png"
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)
        else:
            st.info(f"Missing plot: {img_path}")
        if ablation is not None:
            row = ablation[(ablation["event_id"] == eid) & (ablation["signal"] == channel)]
            if not row.empty:
                r = row.iloc[0]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("CUSUM onset", f"{r['cusum_onset_s']} s" if pd.notna(r["cusum_onset_s"]) else "none")
                m2.metric("Fit peak z", f"{r['fit_peak_z']:.1f}" if pd.notna(r["fit_peak_z"]) else "n/a")
                m3.metric("Fit R²", f"{r['fit_r2']:.3f}" if pd.notna(r["fit_r2"]) else "n/a")
                m4.metric("Confidence", str(r["confidence"]))
        st.caption(note)

with st.expander("Browse all 4 events (plots + full 15–20 min timelines)"):
    all_eids = manifest["event_id"].tolist() if manifest is not None else []
    sel_eid = st.selectbox("Select event", all_eids) if all_eids else None
    if sel_eid:
        e1, e2 = st.columns(2)
        with e1:
            p = PLOTS / f"{sel_eid}_{channel}_event.png"
            if p.exists():
                st.image(str(p), use_container_width=True)
        with e2:
            pt = PLOTS / f"{sel_eid}_full_timeline.png"
            if pt.exists():
                st.image(str(pt), use_container_width=True)

with st.expander("ROI overlays and Dec 9 08:27 timestamp verification frame"):
    t1, t2 = st.columns(2)
    with t1:
        st.image(str(PREVIEW / "feeding_20261208_150000_overlay_feed10.jpg"), caption="Dec 8 pure-water ROI (green) & central ROI (orange)", use_container_width=True)
        st.image(str(PREVIEW / "cam_20261214_142122_overlay_feed.jpg"), caption="Dec 14 pure-water ROI (green) & central ROI (orange)", use_container_width=True)
    with t2:
        st.image(str(PREVIEW / "check_1209_507s.jpg"), caption="Dec 9 t=507 s (08:27): hand + cup pouring pellets", use_container_width=True)
        st.image(str(PREVIEW / "cam_20261215_144930_overlay_feed.jpg"), caption="Dec 15 pure-water ROI (green) & central ROI (orange)", use_container_width=True)

# ---------------- Manifest & primary table ----------------
st.subheader("2. Clip Manifest & Primary Results (`fused_near`)")
if manifest is not None:
    st.markdown(f"**Clip triage manifest (`n = {len(manifest)}` kept):**")
    st.dataframe(manifest, use_container_width=True, hide_index=True)
if primary is not None:
    cols = [
        "event_id", "cusum_k", "cusum_h", "sham_false_alarms", "sham_windows_tested",
        "cusum_onset_s", "fit_onset_s", "mf_peak_time_s", "mf_peak_z", "fit_peak_z",
        "fit_rise_tau_s", "fit_decay_tau_s", "fit_recovery_half_s", "fit_r2", "confidence", "flags",
    ]
    cols = [c for c in cols if c in primary.columns]
    st.markdown("**Primary results table:**")
    st.dataframe(primary[cols], use_container_width=True, hide_index=True)

# ---------------- Ablation ----------------
st.subheader("3. Signal-Channel Ablation Preview (Step 5)")
if ablation is not None:
    sub = ablation[ablation["signal"].isin(["diff_near", "flow_near", "fused_near"])].copy()
    acols = [
        "event_id", "signal", "cusum_k", "cusum_h", "sham_false_alarms",
        "cusum_onset_s", "fit_onset_s", "fit_peak_z", "fit_r2", "fit_rmse", "confidence",
    ]
    st.dataframe(sub[acols], use_container_width=True, hide_index=True)
    st.caption(
        "`fused_near` achieves the lowest sham-tuned threshold (`h = 20` vs `30` diff / `25` flow at `1/12` sham FAR), "
        "best mean `R²` (`0.735`), and fast consistent onset (`1.0–2.5 s`) across all 4 clips, whereas `flow_near` lags `7.0–14.5 s`."
    )

# ---------------- AR(1) real + synthetic ----------------
st.subheader("4. Real Autocorrelation & Synthetic AR(1) Validation (Step 4)")
s1, s2 = st.columns([1.25, 1.0])
with s1:
    synth_img = BASE / "synthetic_validation.png"
    if synth_img.exists():
        st.image(str(synth_img), use_container_width=True)
with s2:
    if ar1_real is not None:
        st.markdown("**Measured lag-1 autocorrelation (`φ₁`) in Dec 8–9 data:**")
        st.dataframe(ar1_real, use_container_width=True, hide_index=True)
        st.caption(
            "Real `fused_near` fit residuals have `φ₁ = 0.53–0.84` (closely matched by simulated `[0.5, 0.8]`), "
            "where naive i.i.d. 95% Wald CIs collapse to `52–79%` coverage while 10 s moving-block bootstrap recovers `79–92%`."
        )
    if synth is not None:
        with st.expander("Full synthetic validation table"):
            st.dataframe(synth.round(3), use_container_width=True, hide_index=True)

# ---------------- Human validation (Step 3) ----------------
st.subheader("5. Human Ground-Truth Validation (Step 3)")
if ann is None:
    st.info("Annotation file not found yet.")
else:
    tmp = ann.copy()
    for kind in ("onset", "peak"):
        a = pd.to_numeric(tmp[f"human_{kind}_abs_s"], errors="coerce")
        r = pd.to_numeric(tmp[f"human_{kind}_rel_s"], errors="coerce")
        tmp[f"human_{kind}_rel_s"] = r.fillna(a - pd.to_numeric(tmp["feed_time_s"], errors="coerce"))
    filled = tmp.dropna(subset=["human_onset_rel_s"])
    if filled.empty:
        st.info(
            "**PENDING:** Waiting for 2 independent annotators to fill "
            "`results/pipeline_v1/human_annotations_template.csv`. "
            "This panel updates automatically once saved."
        )
    else:
        st.success(f"Loaded {len(filled)} human annotation row(s).")
        piv = filled.pivot(index="event_id", columns="annotator", values="human_onset_rel_s").dropna()
        if {"annotator_1", "annotator_2"}.issubset(piv.columns) and not piv.empty:
            diff = piv["annotator_1"] - piv["annotator_2"]
            st.metric("Inter-annotator onset MAD", f"{diff.abs().mean():.2f} s")
            st.dataframe(piv.assign(abs_diff_s=diff.abs()), use_container_width=True)
        cons = filled.groupby("event_id", as_index=False)["human_onset_rel_s"].mean().rename(
            columns={"human_onset_rel_s": "human_onset_mean_s"}
        )
        if ablation is not None:
            m = ablation[ablation["signal"].isin(["diff_near", "flow_near", "fused_near"])].merge(cons, on="event_id")
            if not m.empty:
                m["cusum_ae_s"] = (m["cusum_onset_s"] - m["human_onset_mean_s"]).abs()
                m["fit_ae_s"] = (m["fit_onset_s"] - m["human_onset_mean_s"]).abs()
                st.dataframe(
                    m.groupby("signal", as_index=False)[["cusum_ae_s", "fit_ae_s"]].mean().round(2),
                    use_container_width=True,
                    hide_index=True,
                )

# ---------------- Pi status (Step 7) ----------------
st.subheader("6. Raspberry Pi Reliability Test (Step 7)")
st.info(
    "**PENDING:** Run `python pi_reliability_logger.py --video <path> --duration-s 7200` on the Pi "
    "for a 2-hour soak test logging CPU, RAM, temperature, throttle flags, and per-stage latency."
)
