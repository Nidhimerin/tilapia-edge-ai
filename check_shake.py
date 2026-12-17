import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
csv, feed, thr = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
d = pd.read_csv(csv); t = d["time_s"].to_numpy(float); sh = d["global_shift"].to_numpy(float)
fl = np.nan_to_num(sh, nan=np.inf) > thr
m = (t >= feed - 20) & (t <= feed + 70)
print("baseline median shift:", round(float(np.nanmedian(sh[t < 600])), 4), " threshold:", thr)
print("max shift in window:", round(float(np.nanmax(sh[m])), 4))
ts = t[m & fl]; print("flagged times:", ts.min() if len(ts) else None, "to", ts.max() if len(ts) else None, "n =", len(ts))
fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
a.plot(t[m], sh[m]); a.axhline(thr, color="k", ls="--"); a.axvline(feed, color="g"); a.set_ylabel("global_shift")
b.plot(t[m], d["diff_near"].to_numpy(float)[m]); b.axvline(feed, color="g"); b.set_ylabel("diff_near"); b.set_xlabel("time (s)")
fig.savefig("results/fixed/check_shake_" + csv.split("\\")[-1].replace(".csv", ".png"), dpi=100)