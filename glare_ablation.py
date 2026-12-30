import argparse, os, csv, numpy as np, cv2
ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("--feed", type=float, required=True)
ap.add_argument("--near", default="180,260,300,390")
ap.add_argument("--base-end", type=float); ap.add_argument("--win-end", type=float)
a = ap.parse_args()
MODES = {"none": None, "fixed245": ("abs", 245), "pct99": ("pct", 99), "pct97": ("pct", 97), "pct95": ("pct", 95)}
x1, y1, x2, y2 = map(int, a.near.split(","))
base_end = a.base_end if a.base_end is not None else a.feed - 70
win_end = a.win_end if a.win_end is not None else a.feed + 70

def gmask(g, spec):
    if spec is None: return np.zeros(g.shape, bool)
    thr = spec[1] if spec[0] == "abs" else np.percentile(g, spec[1])
    return cv2.dilate((g >= thr).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 10; step = max(1, round(fps / 2))
i = 0; prev = None; T = []; V = {m: [] for m in MODES}; F = {m: [] for m in MODES}
while cap.grab():
    if i % step == 0:
        ok, f = cap.retrieve()
        if ok:
            g = cv2.cvtColor(f[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY); gb = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
            if prev is not None:
                d = np.abs(gb - prev[1]); T.append(i / fps)
                for m, spec in MODES.items():
                    valid = ~(gmask(g, spec) | gmask(prev[0], spec))
                    V[m].append(d[valid].mean() if valid.sum() >= 50 else np.nan); F[m].append(1 - valid.mean())
            prev = (g, gb)
    i += 1
T = np.array(T); base = T < base_end; win = (T >= a.feed) & (T < win_end)
os.makedirs("results/fixed", exist_ok=True)
stem = os.path.splitext(os.path.basename(a.video))[0]
Z = {}
print(f"{'mode':9s} masked_base base_SD  peak_z peak_t_rel corr_vs_none")
for m in MODES:
    v = np.array(V[m]); b = v[base & ~np.isnan(v)]; mu, sd = b.mean(), b.std(ddof=1); Z[m] = (v - mu) / sd
    zw = np.where(win & ~np.isnan(Z[m]), Z[m], -np.inf); k = int(np.argmax(zw))
    ok = win & ~np.isnan(Z[m]) & ~np.isnan(Z["none"])
    c = np.corrcoef(Z[m][ok], Z["none"][ok])[0, 1]
    print(f"{m:9s} {np.mean(np.array(F[m])[base]):10.3f} {sd:8.3f} {Z[m][k]:7.2f} {T[k]-a.feed:10.1f} {c:13.3f}")
with open(f"results/fixed/glare_ablation_{stem}.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["t"] + [f"raw_{m}" for m in MODES] + [f"z_{m}" for m in MODES])
    for j, tt in enumerate(T): w.writerow([tt] + [V[m][j] for m in MODES] + [Z[m][j] for m in MODES])
print("wrote results/fixed/glare_ablation_%s.csv" % stem)
