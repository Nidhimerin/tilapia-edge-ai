import sys, os, cv2, numpy as np
v, feed = sys.argv[1], float(sys.argv[2])
cap = cv2.VideoCapture(v); fps = cap.get(cv2.CAP_PROP_FPS) or 10
tiles = []
for o in [-6, -4, -2, 0, 2, 4, 6, 8]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0, feed + o) * fps))
    ok, f = cap.read()
    f = cv2.resize(f, (640, 360)) if ok else np.zeros((360, 640, 3), np.uint8)
    cv2.putText(f, f"{o:+d}s (t={feed+o:.1f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    tiles.append(f)
sheet = np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, 8, 2)])
os.makedirs("results/fixed", exist_ok=True)
out = f"results/fixed/feedcheck_{os.path.splitext(os.path.basename(v))[0]}.jpg"
cv2.imwrite(out, sheet); print("wrote", out)