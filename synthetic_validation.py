#!/usr/bin/env python3
"""
synthetic_validation.py - Step 4 synthetic validation (needs no new data).

Generates double-exponential feeding-response signals contaminated with AR(1) noise
at 2 fps (dt = 0.5 s) across multiple autocorrelation levels phi in {0.0, 0.5, 0.8}.
Reports:
  - Parameter-recovery bias and RMSE for A, t0 (onset), tr (rise tau), td (decay tau),
    peak_z, and time_to_peak_s.
  - 95% CI coverage: naive i.i.d. curve_fit covariance CIs vs moving-block bootstrap CIs.

Outputs:
  results/pipeline_v1/synthetic_validation.csv
  results/pipeline_v1/synthetic_validation.json
  results/pipeline_v1/synthetic_validation.png
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from double_exp_fit import double_exp as model, fit_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT_DIR = Path("results/pipeline_v1")

# Ground-truth kinetics inspired by realistic overhead tilapia feeding responses
TRUE_PARAMS = {
    "A": 12.0,
    "t0": 4.0,
    "tr": 5.0,
    "td": 35.0,
}
NOISE_SD = 1.0          # stationary marginal SD of the AR(1) z-score noise
DT = 0.5                # 2 fps sampling
T_MIN, T_MAX = -20.0, 180.0
PHI_LIST = [0.0, 0.5, 0.8]
N_TRIALS = 200          # per phi level
N_BOOT = 120            # moving-block bootstrap resamples per trial
BLOCK_S = 10.0          # block length (s) for block bootstrap
SEED = 42


def derived(p, grid):
    A, t0, tr, td = p
    y = model(grid, *p)
    ip = int(np.argmax(y))
    return {
        "A": float(A),
        "t0": float(t0),
        "tr": float(tr),
        "td": float(td),
        "peak_z": float(y[ip]),
        "time_to_peak_s": float(grid[ip]),
    }


def ar1_noise(rng, n, phi, sigma):
    if phi == 0.0:
        return rng.normal(0.0, sigma, size=n)
    innov_sd = sigma * np.sqrt(1.0 - phi ** 2)
    e = np.empty(n, dtype=float)
    e[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        e[i] = phi * e[i - 1] + rng.normal(0.0, innov_sd)
    return e


def run_condition(phi: float, rng: np.random.Generator):
    t = np.arange(T_MIN, T_MAX + 1e-9, DT)
    grid = np.linspace(0.0, T_MAX, 2000)
    p_true = np.array([TRUE_PARAMS["A"], TRUE_PARAMS["t0"], TRUE_PARAMS["tr"], TRUE_PARAMS["td"]], dtype=float)
    y_true = model(t, *p_true)
    d_true = derived(p_true, grid)

    bounds = ([0.0, -5.0, 0.5, 1.0], [100.0, 40.0, 60.0, 250.0])
    keys = ["A", "t0", "tr", "td", "peak_z", "time_to_peak_s"]
    ests = {k: [] for k in keys}
    cov_iid = {k: [] for k in ["A", "t0", "tr", "td"]}
    cov_boot = {k: [] for k in keys}
    boot_ok_counts = []
    fit_ok = 0

    bl = max(1, int(round(BLOCK_S / DT)))
    nb = int(np.ceil(len(t) / bl))

    for _ in range(N_TRIALS):
        y = y_true + ar1_noise(rng, len(t), phi, NOISE_SD)
        p0 = [max(float(np.max(y)), 2.0), 3.0, 4.0, 30.0]
        try:
            p, pcov = fit_curve(t, y, p0=p0, bounds=bounds)
        except Exception:
            continue
        fit_ok += 1
        d_est = derived(p, grid)
        for k in keys:
            ests[k].append(d_est[k])

        # Naive i.i.d. Wald 95% CI from curve_fit pcov
        perr = np.sqrt(np.clip(np.diag(pcov), 0.0, np.inf))
        for idx, k in enumerate(["A", "t0", "tr", "td"]):
            if np.isfinite(perr[idx]):
                lo, hi = p[idx] - 1.96 * perr[idx], p[idx] + 1.96 * perr[idx]
                cov_iid[k].append(float(lo <= d_true[k] <= hi))

        # Moving-block bootstrap 95% CI
        pred = model(t, *p)
        resid = y - pred
        # Re-center residuals so bootstrap stays unbiased
        resid = resid - np.mean(resid)
        b_samples = []
        for _ in range(N_BOOT):
            starts = rng.integers(0, max(1, len(resid) - bl + 1), size=nb)
            r_b = np.concatenate([resid[s:s + bl] for s in starts])[:len(resid)]
            try:
                pb, _ = fit_curve(t, pred + r_b, p0=p, bounds=bounds, max_iter=35, fast_init=True)
                b_samples.append(derived(pb, grid))
            except Exception:
                pass
        boot_ok_counts.append(len(b_samples))
        if len(b_samples) >= 30:
            for k in keys:
                vals = [b[k] for b in b_samples]
                lo, hi = np.percentile(vals, [2.5, 97.5])
                cov_boot[k].append(float(lo <= d_true[k] <= hi))

    rows = []
    for k in keys:
        arr = np.array(ests[k], dtype=float)
        tv = d_true[k]
        bias = float(np.mean(arr - tv))
        rmse = float(np.sqrt(np.mean((arr - tv) ** 2)))
        rows.append({
            "phi": phi,
            "param": k,
            "true_value": tv,
            "mean_est": float(np.mean(arr)),
            "bias": bias,
            "rel_bias_pct": float(100.0 * bias / tv) if tv != 0 else float("nan"),
            "rmse": rmse,
            "ci95_cov_iid": float(np.mean(cov_iid[k])) if k in cov_iid and cov_iid[k] else float("nan"),
            "ci95_cov_blockboot": float(np.mean(cov_boot[k])) if cov_boot[k] else float("nan"),
            "n_fit_ok": fit_ok,
            "n_trials": N_TRIALS,
            "median_boot_ok": float(np.median(boot_ok_counts)) if boot_ok_counts else 0.0,
        })
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    all_rows = []
    for phi in PHI_LIST:
        print(f"Running synthetic AR(1) validation for phi={phi} ({N_TRIALS} trials x {N_BOOT} boot)...")
        all_rows.extend(run_condition(phi, rng))

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "synthetic_validation.csv", index=False)

    meta = {
        "true_params": TRUE_PARAMS,
        "noise_sd": NOISE_SD,
        "dt_s": DT,
        "t_range_s": [T_MIN, T_MAX],
        "phi_list": PHI_LIST,
        "n_trials_per_phi": N_TRIALS,
        "n_boot_per_trial": N_BOOT,
        "block_s": BLOCK_S,
        "seed": SEED,
        "results": all_rows,
    }
    (OUT_DIR / "synthetic_validation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Summary plot: CI coverage + relative bias
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    params_ci = ["A", "t0", "tr", "td"]
    x = np.arange(len(params_ci))
    w = 0.25

    for idx, phi in enumerate(PHI_LIST):
        sub = df[(df["phi"] == phi) & (df["param"].isin(params_ci))].set_index("param").loc[params_ci]
        ax1.bar(x + (idx - 1) * w, sub["ci95_cov_iid"] * 100, w, alpha=0.5, label=f"i.i.d. φ={phi}")
    ax1.axhline(95.0, color="k", ls="--", lw=1.2, label="Nominal 95%")
    ax1.set_xticks(x)
    ax1.set_xticklabels(params_ci)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("95% CI coverage (%)")
    ax1.set_title("Naive i.i.d. Wald CI coverage under AR(1)")
    ax1.legend(fontsize=7.5, ncol=2)
    ax1.grid(axis="y", alpha=0.25)

    for idx, phi in enumerate(PHI_LIST):
        sub = df[(df["phi"] == phi) & (df["param"].isin(params_ci))].set_index("param").loc[params_ci]
        ax2.bar(x + (idx - 1) * w, sub["ci95_cov_blockboot"] * 100, w, alpha=0.8, label=f"Block boot φ={phi}")
    ax2.axhline(95.0, color="k", ls="--", lw=1.2, label="Nominal 95%")
    ax2.set_xticks(x)
    ax2.set_xticklabels(params_ci)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("95% CI coverage (%)")
    ax2.set_title(f"Moving-block bootstrap ({BLOCK_S:g} s blocks)")
    ax2.legend(fontsize=7.5, ncol=2)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Synthetic AR(1) Validation ({N_TRIALS} trials/condition, noise SD={NOISE_SD})", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "synthetic_validation.png", dpi=150)
    plt.close(fig)

    print("\n=== SYNTHETIC AR(1) VALIDATION SUMMARY ===")
    show_cols = ["phi", "param", "true_value", "mean_est", "bias", "rel_bias_pct", "rmse",
                 "ci95_cov_iid", "ci95_cov_blockboot", "n_fit_ok"]
    print(df[show_cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
