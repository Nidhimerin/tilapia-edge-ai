#!/usr/bin/env python3
"""
pi_reliability_logger.py - Step 7 Raspberry Pi 2-4 hour reliability & latency logger.

Loops over a video (or synthetic 640x480 frame if --video is omitted) at the
target --sample-fps (default 2.0), running the exact pixel-motion pipeline stages:
  1. decode
  2. preprocess (crop + grayscale + 0.5x resize)
  3. flow_diff (Farneback optical flow + global-motion removal + frame-diff)
  4. zscore_cusum (running baseline stats + one-sided positive CUSUM)

Logs per-iteration timings and system health (CPU%, RAM MB/%, CPU temp C,
Pi throttle hex flags) to CSV, and writes a JSON summary at completion.
Uses only stdlib + numpy + opencv (no psutil required).

Examples:
    # 2-hour Pi soak test:
    python pi_reliability_logger.py --video /home/piadmin/tank/feeding.mp4 --duration-s 7200 --out results/pi_soak_2h

    # Quick 10-second smoke test on laptop/Pi:
    python pi_reliability_logger.py --duration-s 10 --out results/pi_soak_smoke
"""
import argparse
import csv
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


PI_FLAGS = {
    0: "under_voltage_now",
    1: "freq_capped_now",
    2: "throttled_now",
    3: "soft_temp_limit_now",
    16: "under_voltage_occurred",
    17: "freq_capped_occurred",
    18: "throttled_occurred",
    19: "soft_temp_limit_occurred",
}


def read_cpu_temp_c():
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    if not p.exists():
        return float("nan")
    try:
        return int(p.read_text().strip()) / 1000.0
    except Exception:
        return float("nan")


def read_throttled_hex():
    try:
        out = subprocess.check_output(
            ["vcgencmd", "get_throttled"], stderr=subprocess.DEVNULL, text=True, timeout=2
        ).strip()
        if "=" in out:
            return out.split("=", 1)[1].strip()
        return out
    except Exception:
        return "n/a"


def decode_throttle(hexstr):
    if hexstr in ("n/a", "", None):
        return "n/a"
    try:
        val = int(str(hexstr), 16)
    except ValueError:
        return "unreadable"
    flags = [name for bit, name in PI_FLAGS.items() if val & (1 << bit)]
    return ";".join(flags) if flags else "none"


def read_ram_mb():
    """Return (used_mb, pct) from /proc/meminfo on Linux, else (nan, nan)."""
    p = Path("/proc/meminfo")
    if not p.exists():
        return float("nan"), float("nan")
    try:
        info = {}
        for line in p.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1])
        total_kb = info.get("MemTotal", 0)
        avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
        if total_kb <= 0:
            return float("nan"), float("nan")
        used_kb = total_kb - avail_kb
        return used_kb / 1024.0, 100.0 * used_kb / total_kb
    except Exception:
        return float("nan"), float("nan")


def read_proc_stat():
    p = Path("/proc/stat")
    if not p.exists():
        return None
    try:
        parts = p.read_text().splitlines()[0].split()
        vals = [int(v) for v in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return sum(vals), idle
    except Exception:
        return None


def parse_box(s):
    x, y, w, h = [int(v.strip()) for v in s.split(",")]
    return x, y, w, h


def summarize_col(vals):
    arr = np.array([v for v in vals if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return None
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def main():
    ap = argparse.ArgumentParser(description="Raspberry Pi reliability & per-stage latency logger.")
    ap.add_argument("--video", default=None, help="Optional video path to loop; uses synthetic frame if omitted")
    ap.add_argument("--roi", default="80,175,420,295", help="Water ROI X,Y,W,H")
    ap.add_argument("--sample-fps", type=float, default=2.0, help="Target processing rate (Hz)")
    ap.add_argument("--duration-s", type=float, default=7200.0, help="Run duration in seconds (default 7200 = 2 h)")
    ap.add_argument("--cusum-k", type=float, default=2.0)
    ap.add_argument("--cusum-h", type=float, default=10.0)
    ap.add_argument("--out", default="results/pi_soak_2h", help="Output prefix (creates .csv and .json)")
    args = ap.parse_args()

    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(str(out_prefix) + ".csv")
    json_path = Path(str(out_prefix) + ".json")

    rx, ry, rw, rh = parse_box(args.roi)
    cap = None
    step_frames = 1
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {args.video}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step_frames = max(1, int(round(fps / args.sample_fps)))

    target_period = 1.0 / args.sample_fps
    small_w = max(1, int(round(rw * 0.5)))
    small_h = max(1, int(round(rh * 0.5)))
    prev_gray = None
    cusum_s = 0.0
    rng = np.random.default_rng(0)

    # Small rolling buffer for placeholder online median/MAD
    buf = np.zeros(120, dtype=float)
    buf_idx = 0
    buf_count = 0

    cols = [
        "timestamp_utc", "elapsed_s", "iter", "decode_ms", "preprocess_ms",
        "flow_diff_ms", "zscore_cusum_ms", "total_ms", "overrun",
        "cpu_pct", "ram_used_mb", "ram_pct", "cpu_temp_c", "throttled_hex",
        "diff_val", "flow_val", "cusum_s",
    ]
    rows_stats = {k: [] for k in ["decode_ms", "preprocess_ms", "flow_diff_ms", "zscore_cusum_ms", "total_ms", "cpu_pct", "ram_pct", "cpu_temp_c"]}
    overruns = 0
    throttle_seen = set()
    prev_cpu = read_proc_stat()
    last_health_t = -999.0
    cached_temp, cached_throt, cached_ram_mb, cached_ram_pct, cached_cpu = (
        float("nan"), "n/a", float("nan"), float("nan"), float("nan")
    )

    t_start = time.monotonic()
    it = 0
    print(f"Starting reliability logger: target {args.sample_fps} Hz, duration {args.duration_s} s -> {csv_path}")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        try:
            while True:
                loop_t0 = time.monotonic()
                elapsed = loop_t0 - t_start
                if elapsed >= args.duration_s:
                    break

                # Stage 1: decode
                t0 = time.perf_counter()
                if cap is not None:
                    ok = True
                    frame = None
                    for _ in range(step_frames):
                        ok, frame = cap.read()
                        if not ok:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = cap.read()
                            break
                    if frame is None:
                        continue
                else:
                    frame = rng.integers(60, 180, size=(480, 640, 3), dtype=np.uint8)
                decode_ms = (time.perf_counter() - t0) * 1000.0

                # Stage 2: preprocess
                t1 = time.perf_counter()
                h_f, w_f = frame.shape[:2]
                crop = frame[min(ry, h_f - 1):min(ry + rh, h_f), min(rx, w_f - 1):min(rx + rw, w_f)]
                gray_full = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray_full, (small_w, small_h), interpolation=cv2.INTER_AREA)
                preprocess_ms = (time.perf_counter() - t1) * 1000.0

                # Stage 3: Farneback optical flow + aligned frame-diff
                t2 = time.perf_counter()
                diff_val = float("nan")
                flow_val = float("nan")
                if prev_gray is not None:
                    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                    gx = float(np.median(flow[..., 0]))
                    gy = float(np.median(flow[..., 1]))
                    mag = np.sqrt((flow[..., 0] - gx) ** 2 + (flow[..., 1] - gy) ** 2)
                    M = np.float32([[1, 0, gx], [0, 1, gy]])
                    prev_aligned = cv2.warpAffine(prev_gray, M, (gray.shape[1], gray.shape[0]), borderMode=cv2.BORDER_REPLICATE)
                    diff = cv2.absdiff(gray, prev_aligned).astype(np.float32)
                    diff_val = float(np.mean(diff > 20))
                    flow_val = float(np.mean(mag))
                prev_gray = gray
                flow_diff_ms = (time.perf_counter() - t2) * 1000.0

                # Stage 4: rolling MAD z-score + CUSUM
                t3 = time.perf_counter()
                if np.isfinite(diff_val) and np.isfinite(flow_val):
                    sig = 0.5 * (diff_val + flow_val)
                    if buf_count >= 10:
                        hist = buf[:buf_count]
                        med = float(np.median(hist))
                        smad = max(1e-6, 1.4826 * float(np.median(np.abs(hist - med))))
                        z = (sig - med) / smad
                        cusum_s = max(0.0, cusum_s + z - args.cusum_k)
                    buf[buf_idx] = sig
                    buf_idx = (buf_idx + 1) % len(buf)
                    buf_count = min(len(buf), buf_count + 1)
                zscore_cusum_ms = (time.perf_counter() - t3) * 1000.0

                total_ms = decode_ms + preprocess_ms + flow_diff_ms + zscore_cusum_ms
                overrun = int(total_ms > target_period * 1000.0)
                overruns += overrun

                # Health poll every 5 s (low overhead)
                if elapsed - last_health_t >= 5.0:
                    cached_temp = read_cpu_temp_c()
                    cached_throt = read_throttled_hex()
                    cached_ram_mb, cached_ram_pct = read_ram_mb()
                    cur_cpu = read_proc_stat()
                    if cur_cpu and prev_cpu:
                        dtot = cur_cpu[0] - prev_cpu[0]
                        didle = cur_cpu[1] - prev_cpu[1]
                        cached_cpu = 100.0 * (1.0 - didle / dtot) if dtot > 0 else float("nan")
                    prev_cpu = cur_cpu
                    last_health_t = elapsed
                    if cached_throt not in ("n/a", "0x0", "0"):
                        throttle_seen.add(f"{cached_throt} ({decode_throttle(cached_throt)})")

                rec = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "elapsed_s": round(elapsed, 2),
                    "iter": it,
                    "decode_ms": round(decode_ms, 3),
                    "preprocess_ms": round(preprocess_ms, 3),
                    "flow_diff_ms": round(flow_diff_ms, 3),
                    "zscore_cusum_ms": round(zscore_cusum_ms, 3),
                    "total_ms": round(total_ms, 3),
                    "overrun": overrun,
                    "cpu_pct": round(cached_cpu, 1) if np.isfinite(cached_cpu) else "",
                    "ram_used_mb": round(cached_ram_mb, 1) if np.isfinite(cached_ram_mb) else "",
                    "ram_pct": round(cached_ram_pct, 1) if np.isfinite(cached_ram_pct) else "",
                    "cpu_temp_c": round(cached_temp, 2) if np.isfinite(cached_temp) else "",
                    "throttled_hex": cached_throt,
                    "diff_val": round(diff_val, 5) if np.isfinite(diff_val) else "",
                    "flow_val": round(flow_val, 5) if np.isfinite(flow_val) else "",
                    "cusum_s": round(cusum_s, 3),
                }
                w.writerow(rec)
                if it % 20 == 0:
                    fh.flush()

                for k in ["decode_ms", "preprocess_ms", "flow_diff_ms", "zscore_cusum_ms", "total_ms"]:
                    rows_stats[k].append(rec[k])
                for k in ["cpu_pct", "ram_pct", "cpu_temp_c"]:
                    if rec[k] != "":
                        rows_stats[k].append(float(rec[k]))

                it += 1
                sleep_s = target_period - (time.monotonic() - loop_t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        except KeyboardInterrupt:
            print("\nInterrupted early; writing summary for completed iterations.")
    if cap is not None:
        cap.release()

    summary = {
        "video": args.video or "synthetic_480p",
        "roi_xywh": args.roi,
        "target_fps": args.sample_fps,
        "target_period_ms": round(target_period * 1000.0, 2),
        "actual_duration_s": round(time.monotonic() - t_start, 2),
        "iterations": it,
        "overruns": overruns,
        "overrun_frac": round(overruns / it, 4) if it else None,
        "throttle_events_seen": sorted(throttle_seen),
        "stats": {k: summarize_col(v) for k, v in rows_stats.items()},
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {csv_path} and {json_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
