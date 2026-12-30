#!/usr/bin/env python3
"""
evaluate_human_ablation.py - Compute Step 3 (human agreement & auto-vs-human MAE)
and Step 5 (signal-channel ablation against human labels) once
results/pipeline_v1/human_annotations_template.csv is filled in.
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path("results/pipeline_v1")
ANN_PATH = OUT_DIR / "human_annotations_template.csv"
RES_PATH = OUT_DIR / "ablation_results_all_signals.csv"


def main():
    ann = pd.read_csv(ANN_PATH)
    # Fill relative onset/peak if user only entered absolute times
    for kind in ("onset", "peak"):
        abs_col = f"human_{kind}_abs_s"
        rel_col = f"human_{kind}_rel_s"
        abs_vals = pd.to_numeric(ann[abs_col], errors="coerce")
        rel_vals = pd.to_numeric(ann[rel_col], errors="coerce")
        ann[rel_col] = rel_vals.fillna(abs_vals - pd.to_numeric(ann["feed_time_s"], errors="coerce"))

    valid = ann.dropna(subset=["human_onset_rel_s"])
    if valid.empty:
        print(f"No human onset labels filled in yet in {ANN_PATH}.")
        print("Fill human_onset_rel_s (or human_onset_abs_s) and human_peak_rel_s for annotator_1 and annotator_2, then re-run.")
        return

    # Inter-annotator agreement
    piv_on = valid.pivot(index="event_id", columns="annotator", values="human_onset_rel_s").dropna()
    if {"annotator_1", "annotator_2"}.issubset(piv_on.columns) and not piv_on.empty:
        diff_on = piv_on["annotator_1"] - piv_on["annotator_2"]
        print(f"\n=== INTER-ANNOTATOR AGREEMENT (onset, n={len(piv_on)}) ===")
        print(f"Mean abs diff: {diff_on.abs().mean():.2f} s | Signed bias (A1-A2): {diff_on.mean():.2f} s | Max |diff|: {diff_on.abs().max():.2f} s")
        print(piv_on.assign(abs_diff_s=diff_on.abs()).to_string())

    piv_pk = ann.dropna(subset=["human_peak_rel_s"]).pivot(index="event_id", columns="annotator", values="human_peak_rel_s").dropna()
    if {"annotator_1", "annotator_2"}.issubset(piv_pk.columns) and not piv_pk.empty:
        diff_pk = piv_pk["annotator_1"] - piv_pk["annotator_2"]
        print(f"\n=== INTER-ANNOTATOR AGREEMENT (peak, n={len(piv_pk)}) ===")
        print(f"Mean abs diff: {diff_pk.abs().mean():.2f} s | Signed bias (A1-A2): {diff_pk.mean():.2f} s | Max |diff|: {diff_pk.abs().max():.2f} s")

    # Consensus human onset/peak (mean across available annotators)
    cons = valid.groupby("event_id", as_index=False).agg(
        human_onset_mean_s=("human_onset_rel_s", "mean"),
        human_peak_mean_s=("human_peak_rel_s", "mean"),
        n_annotators=("annotator", "nunique"),
    )
    res = pd.read_csv(RES_PATH)
    merged = res.merge(cons, on="event_id", how="inner")
    merged["onset_err_cusum_s"] = merged["cusum_onset_s"] - merged["human_onset_mean_s"]
    merged["onset_ae_cusum_s"] = merged["onset_err_cusum_s"].abs()
    merged["onset_ae_fit_s"] = (merged["fit_onset_s"] - merged["human_onset_mean_s"]).abs()
    merged["peak_ae_fit_s"] = (merged["fit_time_to_peak_s"] - merged["human_peak_mean_s"]).abs()

    ablation = merged.groupby("signal", as_index=False).agg(
        n_events=("event_id", "nunique"),
        cusum_detected=("cusum_onset_s", lambda s: int(s.notna().sum())),
        cusum_onset_mae_s=("onset_ae_cusum_s", "mean"),
        fit_onset_mae_s=("onset_ae_fit_s", "mean"),
        fit_peak_mae_s=("peak_ae_fit_s", "mean"),
        mean_fit_r2=("fit_r2", "mean"),
    ).sort_values("cusum_onset_mae_s")

    out_csv = OUT_DIR / "ablation_vs_human.csv"
    ablation.to_csv(out_csv, index=False)
    print(f"\n=== ABLATION VS HUMAN CONSENSUS (saved to {out_csv}) ===")
    print(ablation.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
