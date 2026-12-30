import argparse, os, json, numpy as np, pandas as pd, cv2

# ---- FIXED A PRIORI (not tuned on results) ----
SHAKE_MAD_K = 6; SHAKE_PAD_S = 1.0
MIN_BASELINE_VALID_S = 60; MIN_WIN_ROWS = 10; MAX_NAN_INVALID = 0.5
MAX_SHAKE_FRAC = 0.25; MIN_VALID_FRAC = 0.70; MAX_NAN_FRAC = 0.20
MAX_BASELINE_CV = 0.75; MIN_SHARP_RATIO = 0.5; PEAK_Z_DETECT = 3.0

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("--clip", required=True)
ap.add_argument("--feed", type=float, required=True)
ap.add_argument("--time-col", default="t"); ap.add_argument("--signal-col", default="diff_near")
ap.add_argument("--shift-col", default="global_shift")
ap.add_argument("--base-end", type=float); ap.add_argument("--win-end", type=float)
ap.add_argument("--mad-scale", type=float, default=1.0, help="use 1.4826 if threshold != 0.087 on pi_feeding_test")
ap.add_argument("--video"); ap.add_argument("--roi", default="180,250,1000,400")
ap.add_argument("--sharp-ref", type=float, help="reference ROI Laplacian variance (from pi_feeding_test)")
a = ap.parse_args()

df = pd.read_csv(a.csv)
t = df[a.time_col].to_numpy(float); sig = df[a.signal_col].to_numpy(float); sh = df[a.shift_col].to_numpy(float)
dt = np.nanmedian(np.diff(t)); base_end = a.base_end if a.base_end is not None else a.feed - 70
win_end = a.win_end if a.win_end is not None else a.feed + 70
base = t < base_end; win = (t >= a.feed) & (t < win_end)

shb = sh[base & ~np.isnan(sh)]
mad = np.median(np.abs(shb - np.median(shb))) * a.mad_scale if len(shb) else np.nan
thr = np.median(shb) + SHAKE_MAD_K * mad if len(shb) else np.nan
flag = np.nan_to_num(sh, nan=np.inf) > thr
pad = int(np.ceil(SHAKE_PAD_S / dt)); flag = np.convolve(flag, np.ones(2*pad+1), "same") > 0
valid = ~np.isnan(sig) & ~flag

m = {"clip": a.clip, "feed_s": a.feed, "shake_thr": round(float(thr), 4)}
m["baseline_valid_s"] = round(float(valid[base].sum() * dt), 1)
m["n_win_rows"] = int(win.sum())
m["shake_frac_win"] = round(float(flag[win].mean()), 3) if win.any() else np.nan
m["valid_frac_win"] = round(float(valid[win].mean()), 3) if win.any() else np.nan
m["nan_frac_win"] = round(float(np.isnan(sig[win]).mean()), 3) if win.any() else np.nan
bv = sig[base & valid]
sd = bv.std(ddof=1) if len(bv) > 2 else np.nan; mu = bv.mean() if len(bv) else np.nan
m["baseline_cv"] = round(float(sd / abs(mu)), 3) if mu else np.nan

peak_z = peak_t = np.nan; peak_in_shake = False
if win.any() and sd and not np.isnan(sd):
    z = (sig - mu) / sd; zw = np.where(win & ~np.isnan(z), z, -np.inf)
    if np.isfinite(zw.max()):
        k = int(np.argmax(zw)); peak_z, peak_t, peak_in_shake = float(z[k]), float(t[k] - a.feed), bool(flag[k])
m.update(peak_z=round(peak_z, 2), peak_t_rel_s=round(peak_t, 1) if peak_t == peak_t else np.nan, peak_in_shake=peak_in_shake)

sharp = sharp_ratio = np.nan
if a.video:
    x1, y1, x2, y2 = map(int, a.roi.split(",")); cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 10; vals = []
    for s in np.arange(a.feed, win_end, 5.0):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s * fps)); ok, f = cap.read()
        if ok: vals.append(cv2.Laplacian(cv2.cvtColor(f[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    if vals: sharp = float(np.median(vals))
    if a.sharp_ref and vals: sharp_ratio = sharp / a.sharp_ref
m["sharpness"] = round(sharp, 2) if sharp == sharp else np.nan
m["sharp_ratio"] = round(sharp_ratio, 3) if sharp_ratio == sharp_ratio else np.nan

invalid, low = [], []
if m["baseline_valid_s"] < MIN_BASELINE_VALID_S: invalid.append("baseline too short")
if m["n_win_rows"] < MIN_WIN_ROWS: invalid.append("window too short")
if m["nan_frac_win"] == m["nan_frac_win"] and m["nan_frac_win"] > MAX_NAN_INVALID: invalid.append("mostly NaN")
if not invalid:
    if m["shake_frac_win"] > MAX_SHAKE_FRAC: low.append("shake")
    if m["valid_frac_win"] < MIN_VALID_FRAC: low.append("valid fraction")
    if m["nan_frac_win"] > MAX_NAN_FRAC: low.append("NaN fraction")
    if m["baseline_cv"] == m["baseline_cv"] and m["baseline_cv"] > MAX_BASELINE_CV: low.append("noisy baseline")
    if peak_in_shake: low.append("peak in shake span")
    if sharp_ratio == sharp_ratio and sharp_ratio < MIN_SHARP_RATIO: low.append("blur")
m["verdict"] = "INVALID" if invalid else ("LOW_CONFIDENCE" if low else "OK")
m["reasons"] = ";".join(invalid or low)
m["response_detected"] = bool(peak_z == peak_z and peak_z >= PEAK_Z_DETECT)

os.makedirs("results/fixed", exist_ok=True); out = "results/fixed/gate_results.csv"
pd.DataFrame([m]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
print(json.dumps(m, indent=1, default=str))