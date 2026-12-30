import os, csv, cv2
# file, cohort, feed_time_s, n_fish, verified, notes  (edit after viewing the contact sheets)
ROWS = [
 ("pi_feeding_test.mp4","pi_68","670;680",68,"data-supported","compound event; 10 fps 1280x720"),
 ("new_feeding.mp4","pi_68","721;731",68,"no","feed time by eye"),
 ("blurry_feeding.mp4","pi_68","624",68,"no","blurry; time from Malavika"),
  ("feeding_test_video.mp4","phone_8","",8,"n/a","LOW feeding response; 47.83 s full recording; analysis copy"),
 ("video_20261020_163103.mp4","phone_8","",8,"n/a","DUPLICATE: 24.53 s trim of feeding_test_video.mp4; excluded from analysis"),
]
with open("manifest.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["file","cohort","duration_s","feed_time_s","n_fish","verified","notes"])
    for f, c, ft, n, ver, note in ROWS:
        d = ""
        if os.path.exists(f):
            cap = cv2.VideoCapture(f); fps = cap.get(cv2.CAP_PROP_FPS) or 10
            d = round(cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps, 2)
        w.writerow([f, c, d, ft, n, ver, note])
print("wrote manifest.csv")