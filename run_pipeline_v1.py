#!/usr/bin/env python3
"""
run_pipeline_v1.py - Clean end-to-end feeding-response pipeline:
  extracted 2 fps signal CSV -> median/MAD z-score -> sham-tuned CUSUM onset
  -> double-exponential fit -> single results table + per-event plots
  + human annotation template + signal-channel ablation table.

Skips block bootstrap, GLCM, and classifier (kept lean for preliminary validation).
CUSUM (k, h) is selected strictly on pre-feed sham windows, never on the event window.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from double_exp_fit import double_exp, fit_curve, trapezoid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT_DIR = Path("results/pipeline_v1")
SIGNALS_DIR = OUT_DIR / "signals"
PLOTS_DIR = OUT_DIR / "plots"
GUARD_S = 30.0          # exclude first 30 s and last 30 s before feed from baseline/sham
SHAM_LEN_S = 120.0      # sham window length for false-alarm check
POST_WINDOW_S = 180.0   # post-feed window shown/fitted
PRE_WINDOW_S = 20.0     # pre-feed context kept for plotting/fitting
CUSUM_K_GRID = [0.5, 0.75, 1.0, 1.5, 2.0]
CUSUM_H_GRID = [4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0]


def parse_xywh(s: str):
    x, y, w, h = [int(v.strip()) for v in str(s).split(",")]
    return x, y, w, h


def robust_zscore(values: np.ndarray, base_mask: np.ndarray):
    base = values[base_mask & np.isfinite(values)]
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med)))
    sigma_mad = float(1.4826 * mad)
    if sigma_mad <= 1e-12:
        raise ValueError("Baseline MAD is zero; cannot standardize.")
    return (values - med) / sigma_mad, med, sigma_mad


def cusum_trace(z: np.ndarray, k: float):
    """One-sided positive tabular CUSUM reset at NaN."""
    s = np.zeros(len(z), dtype=float)
    acc = 0.0
    for i, val in enumerate(z):
        if np.isfinite(val):
            acc = max(0.0, acc + val - k)
        else:
            acc = 0.0
        s[i] = acc
    return s


def first_cusum_crossing(t: np.ndarray, z: np.ndarray, k: float, h: float):
    s = cusum_trace(z, k)
    hits = np.flatnonzero(s >= h)
    if len(hits) == 0:
        return None, s
    return float(t[hits[0]]), s


def fit_double_exp(t: np.ndarray, z: np.ndarray, post_window: float):
    valid = np.isfinite(t) & np.isfinite(z)
    tv, zv = t[valid], z[valid]
    if len(tv) < 15:
        return None, {"fit_ok": False, "fit_error": "too few valid samples"}

    post = tv >= 0
    peak_init = float(np.nanmax(zv[post])) if post.any() else float(np.nanmax(zv))
    p0 = [max(peak_init, 1.0), 2.0, 4.0, 25.0]
    bounds = ([0.0, -5.0, 0.5, 1.0], [200.0, min(60.0, post_window), 60.0, 400.0])
    try:
        p, _ = fit_curve(tv, zv, p0=p0, bounds=bounds)
        pred = double_exp(tv, *p)
        resid = zv - pred
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        ss_tot = float(np.sum((zv - np.mean(zv)) ** 2))
        r2 = float(1.0 - np.sum(resid ** 2) / ss_tot) if ss_tot > 1e-12 else float("nan")

        grid = np.linspace(float(p[1]), post_window, 2000)
        yg = double_exp(grid, *p)
        ip = int(np.argmax(yg))
        peak_z = float(yg[ip])
        t_peak = float(grid[ip])
        half_val = 0.5 * peak_z

        # Half-max recovery (first time after peak where curve <= half_val)
        after_peak = grid[ip:]
        ya = yg[ip:]
        rec_half_idx = np.flatnonzero(ya <= half_val)
        t_rec_half = float(after_peak[rec_half_idx[0]]) if len(rec_half_idx) else None

        # Return to baseline threshold z <= 2.0 after peak
        rec_2sd_idx = np.flatnonzero(ya <= 2.0)
        t_rec_2sd = float(after_peak[rec_2sd_idx[0]]) if len(rec_2sd_idx) else None

        bound_hit = (p[2] > 0.9 * bounds[1][2]) or (p[3] > 0.9 * bounds[1][3])
        return p, {
            "fit_ok": True,
            "fit_A": float(p[0]),
            "fit_onset_s": float(p[1]),
            "fit_rise_tau_s": float(p[2]),
            "fit_decay_tau_s": float(p[3]),
            "fit_peak_z": peak_z,
            "fit_time_to_peak_s": t_peak,
            "fit_recovery_half_s": t_rec_half,
            "fit_recovery_z2_s": t_rec_2sd,
            "fit_area_zs": trapezoid(yg, grid),
            "fit_rmse": rmse,
            "fit_r2": r2,
            "fit_bound_warning": bool(bound_hit),
        }
    except Exception as exc:
        return None, {"fit_ok": False, "fit_error": str(exc)}


def tune_cusum_on_sham(clip_data: list[dict], signal_col: str):
    """Pick smallest h (for each k, then prefer k=0.5 if tied) with 0 sham false alarms."""
    sham_windows = []
    for cd in clip_data:
        df = cd["df"]
        t = df["time_s"].to_numpy(dtype=float)
        z = df[f"{signal_col}_z"].to_numpy(dtype=float)
        base_end = cd["feed_time_s"] - GUARD_S
        start = GUARD_S
        while start + SHAM_LEN_S <= base_end:
            mask = (t >= start) & (t < start + SHAM_LEN_S)
            if mask.sum() >= 30:
                sham_windows.append((cd["event_id"], start, start + SHAM_LEN_S, t[mask], z[mask]))
            start += SHAM_LEN_S

    tuning_rows = []
    chosen = None
    for k in CUSUM_K_GRID:
        for h in CUSUM_H_GRID:
            fa = 0
            for _, _, _, tw, zw in sham_windows:
                cross, _ = first_cusum_crossing(tw, zw, k, h)
                if cross is not None:
                    fa += 1
            far = fa / len(sham_windows) if sham_windows else float("nan")
            row = {
                "signal": signal_col,
                "k": k,
                "h": h,
                "sham_windows_tested": len(sham_windows),
                "sham_false_alarms": fa,
                "sham_far": far,
            }
            tuning_rows.append(row)
            if chosen is None and fa == 0:
                chosen = row

    if chosen is None and tuning_rows:
        # fallback: lowest FAR, then smallest h
        chosen = min(tuning_rows, key=lambda r: (r["sham_far"], r["h"], r["k"]))
    return chosen, tuning_rows, sham_windows


def plot_event(cd: dict, signal_col: str, k: float, h: float, res: dict, fit_p, out_path: Path):
    df = cd["df"]
    feed_s = cd["feed_time_s"]
    t_abs = df["time_s"].to_numpy(dtype=float)
    z_all = df[f"{signal_col}_z"].to_numpy(dtype=float)

    mask = (t_abs >= feed_s - PRE_WINDOW_S) & (t_abs <= feed_s + POST_WINDOW_S)
    t = t_abs[mask] - feed_s
    z = z_all[mask]
    # Run CUSUM starting from feed_s (t >= 0) so pre-feed jitter doesn't carry over
    post_mask = t >= 0
    tp, zp = t[post_mask], z[post_mask]
    _, s_post = first_cusum_crossing(tp, zp, k, h)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1.0]})

    # Smooth curve solely for visual clarity
    zs = pd.Series(z).rolling(5, center=True, min_periods=1).mean().to_numpy()
    ax1.plot(t, z, ".", color="#5c7fa3", ms=3.5, alpha=0.55, label="z (raw, 2 fps)")
    ax1.plot(t, zs, color="#1f4e79", lw=1.4, label="z (5-sample / 2.5 s mean)")

    if fit_p is not None:
        grid = np.linspace(max(-PRE_WINDOW_S, float(fit_p[1])), POST_WINDOW_S, 1500)
        yg = double_exp(grid, *fit_p)
        ax1.plot(grid, yg, color="#d62728", lw=2.0, label="Double-exp fit")

    ax1.axvline(0, color="#222222", ls="--", lw=1.2, label="Feed drop (t = 0)")
    ax1.axhline(2.0, color="#888888", ls=":", lw=1.0, label="z = 2")

    # Mark CUSUM onset
    if res["cusum_onset_s"] is not None:
        ax1.axvline(res["cusum_onset_s"], color="#2ca02c", ls="-.", lw=1.6,
                    label=f"CUSUM onset ({res['cusum_onset_s']:.1f} s)")

    # Mark Peak (fitted if available, else raw smoothed)
    if res.get("fit_ok"):
        pk_t, pk_z = res["fit_time_to_peak_s"], res["fit_peak_z"]
        ax1.scatter([pk_t], [pk_z], color="#d62728", zorder=5, s=55,
                    label=f"Fit peak ({pk_t:.1f} s, z={pk_z:.1f})")
        if res.get("fit_recovery_half_s") is not None:
            rt = res["fit_recovery_half_s"]
            ax1.scatter([rt], [0.5 * pk_z], color="#9467bd", marker="D", zorder=5, s=50,
                        label=f"50% recovery ({rt:.1f} s)")
        if res.get("fit_recovery_z2_s") is not None:
            rt2 = res["fit_recovery_z2_s"]
            ax1.axvline(rt2, color="#8c564b", ls=":", lw=1.4,
                        label=f"Return to z=2 ({rt2:.1f} s)")
    else:
        ax1.scatter([res["mf_peak_time_s"]], [res["mf_peak_z"]], color="#ff7f0e", zorder=5, s=55,
                    label=f"Peak (smoothed, {res['mf_peak_time_s']:.1f} s)")

    shake_note = f"shake_frac={res['win_shake_frac']:.2f}, valid_frac={res['win_valid_frac']:.2f}"
    ax1.set_title(
        f"{cd['event_id']} — {signal_col}  [{shake_note} | {res['confidence']}]",
        fontsize=11,
    )
    ax1.set_ylabel("Baseline MAD z-score")
    ax1.legend(loc="upper right", fontsize=8, ncol=2)
    ax1.grid(alpha=0.25)

    # Bottom panel: CUSUM statistic
    ax2.plot(tp, s_post, color="#2ca02c", lw=1.5, label=f"CUSUM S_t (k={k:g})")
    ax2.axhline(h, color="#d62728", ls="--", lw=1.2, label=f"Threshold h={h:g} (sham-tuned)")
    if res["cusum_onset_s"] is not None:
        ax2.axvline(res["cusum_onset_s"], color="#2ca02c", ls="-.", lw=1.4)
    ax2.axvline(0, color="#222222", ls="--", lw=1.2)
    ax2.set_xlabel("Time since feed drop (s)")
    ax2.set_ylabel("CUSUM S_t")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_full_timeline(cd: dict, signal_col: str, out_path: Path):
    df = cd["df"]
    t = df["time_s"].to_numpy(dtype=float)
    z = df[f"{signal_col}_z"].to_numpy(dtype=float)
    feed_s = cd["feed_time_s"]
    feed_end = cd["feed_end_s"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True,
                                   gridspec_kw={"height_ratios": [2.0, 1.0]})
    ax1.plot(t, z, lw=0.75, color="#1f4e79", label=f"{signal_col} MAD z-score")
    ax1.axvspan(GUARD_S, feed_s - GUARD_S, color="#2ca02c", alpha=0.08, label="Baseline / sham region")
    ax1.axvspan(feed_s, feed_end, color="#d62728", alpha=0.14, label="Feed window")
    ax1.axvline(feed_s, color="#d62728", ls="--", lw=1.2)
    ax1.axhline(2.0, color="#888888", ls=":", lw=1.0)
    ax1.set_ylabel("MAD z-score")
    ax1.set_title(f"{cd['event_id']} — full 20 min timeline ({signal_col})")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.plot(t, df["global_shift"], lw=0.75, color="#ff7f0e", label="global_shift (px)")
    ax2.plot(t, df["glare_frac"] * 10.0, lw=0.75, color="#9467bd", alpha=0.8, label="glare_frac × 10")
    ax2.axvline(feed_s, color="#d62728", ls="--", lw=1.2)
    ax2.set_xlabel("Video time (s)")
    ax2.set_ylabel("QC signals")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(OUT_DIR / "manifest.csv")
    kept = manifest[manifest["keep_drop"] == "keep"].copy()
    if kept.empty:
        raise SystemExit("No kept clips in manifest.csv")

    clip_data = []
    for _, row in kept.iterrows():
        eid = row["event_id"]
        sig_path = SIGNALS_DIR / f"{eid}_signal.csv"
        df = pd.read_csv(sig_path)

        # Compute whole-water weighted signals too (area of near vs away)
        _, _, rw, rh = parse_xywh(row["roi_water_xywh"])
        _, _, nw, nh = parse_xywh(row["roi_central_xywh"])
        near_frac = (nw * nh) / (rw * rh)
        away_frac = 1.0 - near_frac
        df["diff_whole"] = near_frac * df["diff_near"] + away_frac * df["diff_away"]
        df["flow_whole"] = near_frac * df["flow_near"] + away_frac * df["flow_away"]

        t = df["time_s"].to_numpy(dtype=float)
        feed_s = float(row["feed_time_s"])
        feed_end = float(row["feed_end_s"])
        base_mask = (t >= GUARD_S) & (t < feed_s - GUARD_S)

        # Shake threshold from baseline global_shift (median + 5 * MAD)
        gs_base = df.loc[base_mask, "global_shift"].dropna().to_numpy(dtype=float)
        gs_med = float(np.median(gs_base))
        gs_mad = float(1.4826 * np.median(np.abs(gs_base - gs_med)))
        shake_thr = max(0.5, gs_med + 5.0 * gs_mad)
        df["shake_flag"] = df["global_shift"] > shake_thr

        stats = {}
        for col in ("diff_near", "flow_near", "diff_whole", "flow_whole"):
            z, med, smad = robust_zscore(df[col].to_numpy(dtype=float), base_mask)
            df[f"{col}_z"] = z
            stats[col] = (med, smad)

        # Fused near signal: average of diff_near_z and flow_near_z, re-standardized on baseline
        fused_raw = 0.5 * (df["diff_near_z"].to_numpy(dtype=float) + df["flow_near_z"].to_numpy(dtype=float))
        fz, fmed, fsmad = robust_zscore(fused_raw, base_mask)
        df["fused_near_z"] = fz
        stats["fused_near"] = (fmed, fsmad)

        # Fused whole signal
        fused_w_raw = 0.5 * (df["diff_whole_z"].to_numpy(dtype=float) + df["flow_whole_z"].to_numpy(dtype=float))
        fwz, fwmed, fwsmad = robust_zscore(fused_w_raw, base_mask)
        df["fused_whole_z"] = fwz
        stats["fused_whole"] = (fwmed, fwsmad)

        df.to_csv(SIGNALS_DIR / f"{eid}_with_zscores.csv", index=False)

        clip_data.append({
            "event_id": eid,
            "video_path": row["video_path"],
            "feed_time_s": feed_s,
            "feed_end_s": feed_end,
            "baseline_len_s": float(row["baseline_length_s"]),
            "shake_thr_px": shake_thr,
            "df": df,
            "stats": stats,
        })

    # Tune CUSUM strictly on pre-feed sham windows for each signal channel
    all_results = []
    all_tuning = []
    primary_signal = "fused_near"

    for signal_col in ("diff_near", "flow_near", "fused_near", "diff_whole", "flow_whole", "fused_whole"):
        chosen, tuning_rows, _ = tune_cusum_on_sham(clip_data, signal_col)
        all_tuning.extend(tuning_rows)
        k, h = chosen["k"], chosen["h"]

        for cd in clip_data:
            df = cd["df"]
            feed_s = cd["feed_time_s"]
            t_abs = df["time_s"].to_numpy(dtype=float)
            z_all = df[f"{signal_col}_z"].to_numpy(dtype=float)
            win_mask = (t_abs >= feed_s) & (t_abs <= feed_s + POST_WINDOW_S)
            fit_mask = (t_abs >= feed_s - PRE_WINDOW_S) & (t_abs <= feed_s + POST_WINDOW_S)

            tp = t_abs[win_mask] - feed_s
            zp = z_all[win_mask]
            tf = t_abs[fit_mask] - feed_s
            zf = z_all[fit_mask]

            cusum_onset_s, _ = first_cusum_crossing(tp, zp, k, h)

            # Simple model-free metrics on smoothed post-feed trace
            zp_s = pd.Series(zp).rolling(5, center=True, min_periods=1).mean().to_numpy()
            ip = int(np.nanargmax(zp_s))
            mf_peak_z = float(zp_s[ip])
            mf_peak_t = float(tp[ip])

            # Double-exponential fit
            fit_p, fit_info = fit_double_exp(tf, zf, POST_WINDOW_S)

            # Quality metrics in the post-feed window
            shake_frac = float(df.loc[win_mask, "shake_flag"].mean())
            valid_frac = float(np.isfinite(zp).mean())
            glare_med = float(df.loc[win_mask, "glare_frac"].median())

            # Honest preliminary confidence flag
            reasons = []
            if shake_frac > 0.25:
                reasons.append("high_shake")
            if valid_frac < 0.80:
                reasons.append("low_valid_frac")
            if glare_med > 0.15:
                reasons.append("high_glare")
            if cusum_onset_s is None:
                reasons.append("no_cusum_crossing")
            if not fit_info.get("fit_ok"):
                reasons.append("fit_failed")
            elif fit_info.get("fit_r2", 0.0) < 0.30:
                reasons.append("low_fit_r2")
            elif fit_info.get("fit_bound_warning"):
                reasons.append("time_const_at_bound")

            confidence = "OK" if not reasons else "LOW_CONFIDENCE"
            med, smad = cd["stats"][signal_col]

            rec = {
                "event_id": cd["event_id"],
                "signal": signal_col,
                "feed_time_s": feed_s,
                "baseline_median": round(med, 6),
                "baseline_mad_sigma": round(smad, 6),
                "cusum_k": k,
                "cusum_h": h,
                "sham_windows_tested": chosen["sham_windows_tested"],
                "sham_false_alarms": chosen["sham_false_alarms"],
                "cusum_onset_s": None if cusum_onset_s is None else round(cusum_onset_s, 2),
                "mf_peak_time_s": round(mf_peak_t, 2),
                "mf_peak_z": round(mf_peak_z, 3),
                "win_shake_frac": round(shake_frac, 3),
                "win_valid_frac": round(valid_frac, 3),
                "win_glare_med": round(glare_med, 4),
                "confidence": confidence,
                "flags": ";".join(reasons) if reasons else "none",
            }
            rec.update({
                kk: (round(vv, 3) if isinstance(vv, float) else vv)
                for kk, vv in fit_info.items()
            })
            all_results.append(rec)

            # Generate per-event plots for the primary channel + diff_near/flow_near
            if signal_col in ("fused_near", "diff_near", "flow_near"):
                plot_event(
                    cd, signal_col, k, h, rec, fit_p,
                    PLOTS_DIR / f"{cd['event_id']}_{signal_col}_event.png",
                )

    # Full 20-min timeline plots for primary signal
    for cd in clip_data:
        plot_full_timeline(cd, primary_signal, PLOTS_DIR / f"{cd['event_id']}_full_timeline.png")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(OUT_DIR / "ablation_results_all_signals.csv", index=False)

    primary_df = results_df[results_df["signal"] == primary_signal].copy()
    primary_df.to_csv(OUT_DIR / "results_primary_fused_near.csv", index=False)

    pd.DataFrame(all_tuning).to_csv(OUT_DIR / "cusum_sham_tuning.csv", index=False)

    # Step 3 human annotation template (preserve any existing filled rows)
    ann_path = OUT_DIR / "human_annotations_template.csv"
    existing = pd.read_csv(ann_path) if ann_path.exists() else pd.DataFrame()
    existing_keys = set()
    if not existing.empty and {"event_id", "annotator"}.issubset(existing.columns):
        existing_keys = set(zip(existing["event_id"], existing["annotator"]))
    ann_rows = []
    for cd in clip_data:
        for annotator in ("annotator_1", "annotator_2"):
            if (cd["event_id"], annotator) in existing_keys:
                continue
            ann_rows.append({
                "event_id": cd["event_id"],
                "video_path": cd["video_path"],
                "feed_time_s": cd["feed_time_s"],
                "annotator": annotator,
                "human_onset_abs_s": "",
                "human_onset_rel_s": "",
                "human_peak_abs_s": "",
                "human_peak_rel_s": "",
                "confidence": "",
                "notes": "Watch video from feed_time_s - 10s to +120s independently before viewing pipeline plots.",
            })
    combined_ann = pd.concat([existing, pd.DataFrame(ann_rows)], ignore_index=True) if ann_rows else existing
    combined_ann.to_csv(ann_path, index=False)

    # Summary JSON
    summary = {
        "n_clips_total": int(len(manifest)),
        "n_clips_kept": int(len(kept)),
        "n_clips_dropped": int(len(manifest) - len(kept)),
        "status": f"preliminary (n={len(kept)} events; human labels and Pi reliability test pending)",
        "baseline_guard_s": GUARD_S,
        "sham_window_s": SHAM_LEN_S,
        "post_window_s": POST_WINDOW_S,
        "primary_signal": primary_signal,
        "primary_results": primary_df.to_dict(orient="records"),
    }
    (OUT_DIR / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== PRIMARY RESULTS (fused_near, n={len(kept)} preliminary) ===")
    cols = ["event_id", "cusum_k", "cusum_h", "sham_false_alarms", "sham_windows_tested",
            "cusum_onset_s", "mf_peak_time_s", "mf_peak_z", "fit_onset_s", "fit_peak_z",
            "fit_rise_tau_s", "fit_decay_tau_s", "fit_recovery_half_s", "fit_r2", "confidence", "flags"]
    print(primary_df[cols].to_string(index=False))

    print("\n=== SIGNAL-CHANNEL COMPARISON (Step 5 ablation preview, no human labels yet) ===")
    acols = ["event_id", "signal", "cusum_k", "cusum_h", "cusum_onset_s", "fit_onset_s",
             "fit_peak_z", "fit_r2", "fit_rmse", "confidence"]
    print(results_df[results_df["signal"].isin(["diff_near", "flow_near", "fused_near"])][acols].to_string(index=False))


if __name__ == "__main__":
    main()
