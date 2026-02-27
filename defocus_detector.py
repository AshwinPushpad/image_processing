"""
Defocus Blur Detection — Live Camera
=====================================
Implements two classical sharpness metrics:

  1. VARIANCE OF LAPLACIAN (VoL)
     Convolve image with Laplacian kernel, measure variance of response.
     Sharp image → high variance (edges excite 2nd derivative strongly).
     Blurred image → low variance (edges are smoothed away).

  2. TENENGRAD (TEN)
     Sum of squared Sobel gradient magnitudes above a gradient threshold.
     Sharp image → strong, numerous edges → high score.
     Blurred image → weak gradients → low score.

Both metrics are computed per tile (grid) AND globally.
A rolling history plot is drawn live for each metric.

Usage
-----
    python defocus_detector.py                   # webcam 0
    python defocus_detector.py --source 1
    python defocus_detector.py --source rtsp://…
    python defocus_detector.py --vol_thresh 80 --ten_thresh 200

Keys: Q = quit | S = snapshot | C = recalibrate thresholds from current frame
"""

import cv2
import numpy as np
import argparse
import datetime
import time
import sys
from collections import deque

# ─────────────────────────────────────────────
# PARAMETERS
# ─────────────────────────────────────────────
TILE_ROWS       = 4
TILE_COLS       = 6
HISTORY_LEN     = 150          # frames kept in rolling plot
VOL_BLUR_THRESH = 80.0         # below → blur (VoL)
TEN_BLUR_THRESH = 150.0        # below → blur (Tenengrad)
TEN_GRAD_THRESH = 10.0         # Sobel magnitude threshold inside Tenengrad
ALARM_FRAMES    = 15           # consecutive blurry frames before alert
DISPLAY_SCALE   = 1.0

# colours
C_SHARP = (50,  210,  50)
C_BLUR  = (0,   0,   220)
C_WARN  = (0,   165, 255)
C_TEXT  = (255, 255, 255)
C_DARK  = (20,  20,  20)
C_VOL   = (80,  200, 255)   # cyan  for VoL plot
C_TEN   = (255, 160,  50)   # amber for Tenengrad plot


# ─────────────────────────────────────────────
# METRIC FUNCTIONS
# ─────────────────────────────────────────────

def variance_of_laplacian(gray):
    """
    Convolve grayscale patch with the discrete Laplacian kernel:

        | 0  1  0 |
        | 1 -4  1 |
        | 0  1  0 |

    Return variance of the response map.
    High variance = sharp edges present.
    Low variance  = image is blurred / uniform.
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F)   # apply Laplacian operator
    return lap.var()                         # variance of response


def tenengrad(gray, grad_thresh=TEN_GRAD_THRESH):
    """
    Compute Sobel gradients in x and y, then sum squared magnitudes
    for pixels whose gradient magnitude exceeds grad_thresh:

        TEN = Σ [ Gx(x)² + Gy(x)² ]   for all x where |G(x)| > T

    High score = many strong edges → sharp.
    Low score  = few/weak edges    → blurred.

    Normalised by pixel count so tile size doesn't bias the comparison.
    """


    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)  # Sobel filter in X direction
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)  # Sobel filter in Y direction
    tengrd = np.sqrt(sobel_x ** 2 + sobel_y ** 2)  # Compute gradient magnitude
    print(sobel_x, sobel_y)
    # return np.mean(tengrd)  # Return mean gradient magnitude as focus score

    mask   = np.sqrt(tengrd) > grad_thresh
    # sum of squared magnitudes over threshold pixels, normalised
    n_px   = mask.sum()
    if n_px == 0:
        return 0.0
    return float(tengrd[mask].sum()) / n_px


# ─────────────────────────────────────────────
# TILE ANALYSIS
# ─────────────────────────────────────────────

def analyse_tiles(gray, tile_rows, tile_cols, vol_thresh, ten_thresh, grad_thresh):
    """
    Split image into grid, compute VoL and Tenengrad per tile.
    Returns:
        vol_map  (tile_rows × tile_cols)  float
        ten_map  (tile_rows × tile_cols)  float
        vol_blur (tile_rows × tile_cols)  bool  — True = blurry tile
        ten_blur (tile_rows × tile_cols)  bool
        th, tw   tile pixel height / width
    """
    H, W    = gray.shape
    th, tw  = H // tile_rows, W // tile_cols

    vol_map  = np.zeros((tile_rows, tile_cols))
    ten_map  = np.zeros((tile_rows, tile_cols))

    for r in range(tile_rows):
        for c in range(tile_cols):
            tile = gray[r*th:(r+1)*th, c*tw:(c+1)*tw]
            vol_map[r, c] = variance_of_laplacian(tile)
            ten_map[r, c] = tenengrad(tile, grad_thresh)

    vol_blur = vol_map < vol_thresh
    ten_blur = ten_map < ten_thresh
    return vol_map, ten_map, vol_blur, ten_blur, th, tw


# ─────────────────────────────────────────────
# ROLLING HISTORY PLOT
# ─────────────────────────────────────────────

def draw_history_plot(vol_hist, ten_hist, vol_thresh, ten_thresh,
                      plot_w=420, plot_h=140):
    """
    Draw a small side-by-side time-series of VoL and Tenengrad scores.
    A horizontal dashed line marks each threshold.
    """
    canvas = np.full((plot_h, plot_w, 3), 28, dtype=np.uint8)
    half_w = plot_w // 2
    margin = 8

    def draw_series(hist, thresh, col, x_off, label):
        arr = np.array(hist, dtype=np.float64)
        if len(arr) < 2:
            return
        max_val = max(arr.max(), thresh * 1.5, 1.0)
        pw = half_w - margin * 2
        ph = plot_h - margin * 2 - 18   # leave room for label

        # threshold line
        ty = int((1.0 - thresh / max_val) * ph) + margin + 18
        ty = np.clip(ty, margin + 18, plot_h - margin)
        cv2.line(canvas, (x_off + margin, ty),
                 (x_off + margin + pw, ty), (120, 120, 120), 1)

        # series polyline
        pts = []
        for i, v in enumerate(arr):
            px = int(i / (len(arr) - 1) * pw) + x_off + margin
            py = int((1.0 - np.clip(v / max_val, 0, 1)) * ph) + margin + 18
            pts.append((px, py))
        pts = np.array(pts, dtype=np.int32)
        cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)

        # fill under curve
        fill_pts = [pts[0]] + list(pts) + [(pts[-1][0], plot_h - margin)]
        fill_pts = [(x_off + margin, plot_h - margin)] + fill_pts
        cv2.fillPoly(canvas, [np.array(fill_pts)], tuple(c // 4 for c in col))

        # label + current value
        cur = arr[-1]
        state = "BLUR" if cur < thresh else "SHARP"
        state_col = C_BLUR if cur < thresh else C_SHARP
        cv2.putText(canvas, f"{label}:{cur:.0f} [{state}]",
                    (x_off + margin, margin + 13),
                    cv2.FONT_HERSHEY_PLAIN, 0.85, state_col, 1, cv2.LINE_AA)

    draw_series(vol_hist, vol_thresh, C_VOL, 0,        "VoL")
    draw_series(ten_hist, ten_thresh, C_TEN, half_w,   "TEN")

    # divider
    cv2.line(canvas, (half_w, 0), (half_w, plot_h), (60, 60, 60), 1)
    return canvas


# ─────────────────────────────────────────────
# TILE OVERLAY
# ─────────────────────────────────────────────

def draw_tile_overlay(frame, vol_map, ten_map, vol_blur, ten_blur,
                      th, tw, tile_rows, tile_cols, mode='vol'):
    """
    Colour each tile green (sharp) or red-blue (blurry).
    Shows the metric value inside each tile.
    mode: 'vol' | 'ten' | 'both'
    """
    vis = frame.copy()
    blur_map = vol_blur if mode == 'vol' else (ten_blur if mode == 'ten'
                                               else (vol_blur & ten_blur))
    val_map  = vol_map  if mode != 'ten' else ten_map

    for r in range(tile_rows):
        for c in range(tile_cols):
            x1, y1 = c * tw, r * th
            x2, y2 = x1 + tw, y1 + th
            is_blur = bool(blur_map[r, c])
            col     = C_BLUR if is_blur else C_SHARP
            alpha   = 0.38   if is_blur else 0.12

            overlay = vis.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), col, -1)
            cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 1)

            # value label
            val = val_map[r, c]
            lbl = f"{val:.0f}," if val < 10000 else f"{val/1000:.1f}k"
            cv2.putText(vis, lbl, (x1 + 4, y2 - 6),
                        cv2.FONT_HERSHEY_PLAIN, 0.8, col, 1, cv2.LINE_AA)
    return vis


# ─────────────────────────────────────────────
# STATUS BAR
# ─────────────────────────────────────────────

def draw_status(vis, vol_global, ten_global, vol_thresh, ten_thresh,
                vol_consec, ten_consec, alarm_frames, fps, mode, tile_rows, tile_cols):
    bar_h = 110
    cv2.rectangle(vis, (0, 0), (vis.shape[1], bar_h), C_DARK, -1)

    vol_blur = vol_global < vol_thresh
    ten_blur = ten_global < ten_thresh
    both_blur = vol_blur and ten_blur

    # Main status
    if both_blur:
        status, scol = "!! DEFOCUS BLUR DETECTED !!", C_BLUR
    elif vol_blur or ten_blur:
        status, scol = "WARNING — Possible blur", C_WARN
    else:
        status, scol = "SHARP — No blur", C_SHARP

    cv2.putText(vis, status, (12, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, scol, 2, cv2.LINE_AA)

    # Metric values
    vol_col = C_BLUR if vol_blur else C_SHARP
    ten_col = C_BLUR if ten_blur else C_SHARP

    cv2.putText(vis, f"VoL: {vol_global:.1f}", (12, 58),
                cv2.FONT_HERSHEY_PLAIN, 1.2, vol_col, 1, cv2.LINE_AA)
    cv2.putText(vis, f"(thresh {vol_thresh:.0f})", (150, 58),
                cv2.FONT_HERSHEY_PLAIN, 1.0, (130, 130, 130), 1, cv2.LINE_AA)

    cv2.putText(vis, f"TEN: {ten_global:.1f}", (12, 78),
                cv2.FONT_HERSHEY_PLAIN, 1.2, ten_col, 1, cv2.LINE_AA)
    cv2.putText(vis, f"(thresh {ten_thresh:.0f})", (150, 78),
                cv2.FONT_HERSHEY_PLAIN, 1.0, (130, 130, 130), 1, cv2.LINE_AA)

    info = (f"Alarm in: VoL {max(0,alarm_frames-vol_consec)}f  "
            f"TEN {max(0,alarm_frames-ten_consec)}f  |  "
            f"Grid {tile_rows}×{tile_cols}  |  Mode [{mode}]  |  FPS {fps:.1f}")
    cv2.putText(vis, info, (12, 100),
                cv2.FONT_HERSHEY_PLAIN, 1.0, (160, 160, 160), 1, cv2.LINE_AA)

    # Timestamp
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    cv2.putText(vis, ts, (vis.shape[1] - 100, 20),
                cv2.FONT_HERSHEY_PLAIN, 1.0, (130, 130, 130), 1)

    # Alarm border
    if both_blur:
        cv2.rectangle(vis, (0,0), (vis.shape[1]-1, vis.shape[0]-1), C_BLUR, 5)

    return vis


# ─────────────────────────────────────────────
# CALIBRATION
# ─────────────────────────────────────────────

def calibrate_from_frame(gray, grad_thresh, margin_factor=0.5):
    """
    Compute VoL and Tenengrad on current (assumed sharp) frame.
    Set thresholds at margin_factor × that value so that a partially
    blurred scene triggers an alert.
    """
    vol = variance_of_laplacian(gray)
    ten = tenengrad(gray, grad_thresh)
    vol_t = vol * margin_factor
    ten_t = ten * margin_factor
    print(f"[CAL] VoL={vol:.1f}  TEN={ten:.1f}  "
          f"→ thresh VoL={vol_t:.1f}  TEN={ten_t:.1f}")
    return vol_t, ten_t


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

def run(source, vol_thresh, ten_thresh, grad_thresh,
        tile_rows, tile_cols, alarm_frames, display_scale):

    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {source}", file=sys.stderr)
        sys.exit(1)

    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Cannot read frame.", file=sys.stderr)
        sys.exit(1)

    H, W = frame.shape[:2]
    print(f"[INFO] {W}×{H}  |  VoL_thresh={vol_thresh}  TEN_thresh={ten_thresh}")
    print("[INFO] Keys: Q=quit  S=snapshot  C=calibrate  V/T/B=tile mode")

    vol_hist  = deque(maxlen=HISTORY_LEN)
    ten_hist  = deque(maxlen=HISTORY_LEN)
    vol_consec = 0
    ten_consec = 0
    vol_alarm  = False
    ten_alarm  = False
    fps_time   = time.time()
    fps        = 0.0
    mode       = 'both'   # tile colour mode: 'vol', 'ten', 'both'
    log        = []

    cv2.namedWindow("Defocus Blur Detector", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.02)
            continue

        now = time.time()
        fps = 1.0 / max(now - fps_time, 1e-6)
        fps_time = now

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── Global metrics ──────────────────────────────────────────────────
        vol_global = variance_of_laplacian(gray)
        ten_global = tenengrad(gray, grad_thresh)

        vol_hist.append(vol_global)
        ten_hist.append(ten_global)

        # ── Hysteresis counters ─────────────────────────────────────────────
        if vol_global < vol_thresh:
            vol_consec += 1
        else:
            vol_consec = max(0, vol_consec - 1)

        if ten_global < ten_thresh:
            ten_consec += 1
        else:
            ten_consec = max(0, ten_consec - 1)

        prev_vol_alarm, prev_ten_alarm = vol_alarm, ten_alarm
        vol_alarm = vol_consec >= alarm_frames
        ten_alarm = ten_consec >= alarm_frames

        # Log transitions
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        if vol_alarm and not prev_vol_alarm:
            m = f"[VoL BLUR  {ts}]  VoL={vol_global:.1f}"
            print(m); log.append(m)
        if ten_alarm and not prev_ten_alarm:
            m = f"[TEN BLUR  {ts}]  TEN={ten_global:.1f}"
            print(m); log.append(m)
        if not vol_alarm and prev_vol_alarm:
            m = f"[VoL CLEAR {ts}]"
            print(m); log.append(m)
        if not ten_alarm and prev_ten_alarm:
            m = f"[TEN CLEAR {ts}]"
            print(m); log.append(m)

        # ── Tile analysis ───────────────────────────────────────────────────
        vol_map, ten_map, vol_blur_t, ten_blur_t, th, tw = analyse_tiles(
            gray, tile_rows, tile_cols, vol_thresh, ten_thresh, grad_thresh)

        # ── Draw ────────────────────────────────────────────────────────────
        vis = draw_tile_overlay(frame, vol_map, ten_map,
                                vol_blur_t, ten_blur_t,
                                th, tw, tile_rows, tile_cols, mode)

        vis = draw_status(vis, vol_global, ten_global, vol_thresh, ten_thresh,
                          vol_consec, ten_consec, alarm_frames, fps,
                          mode, tile_rows, tile_cols)

        # History plot — paste below the video
        plot = draw_history_plot(vol_hist, ten_hist, vol_thresh, ten_thresh,
                                 plot_w=W, plot_h=150)
        vis = np.vstack([vis, plot])

        if display_scale != 1.0:
            dw = int(vis.shape[1] * display_scale)
            dh = int(vis.shape[0] * display_scale)
            vis = cv2.resize(vis, (dw, dh))

        cv2.imshow("Defocus Blur Detector", vis)

        # ── Keys ─────────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('s'):
            fname = f"blur_snap_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(fname, frame)
            print(f"[SNAP] {fname}")
        elif key == ord('c'):
            vol_thresh, ten_thresh = calibrate_from_frame(gray, grad_thresh)
        elif key == ord('v'):
            mode = 'vol';  print("[MODE] Tile colour → Variance of Laplacian")
        elif key == ord('t'):
            mode = 'ten';  print("[MODE] Tile colour → Tenengrad")
        elif key == ord('b'):
            mode = 'both'; print("[MODE] Tile colour → Both (AND)")

    cap.release()
    cv2.destroyAllWindows()

    if log:
        print("\n── Event Log ──")
        for e in log:
            print(e)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Defocus Blur Detector — VoL + Tenengrad")
    ap.add_argument("--source",       default="0")
    ap.add_argument("--vol_thresh",   type=float, default=VOL_BLUR_THRESH,
                    help=f"VoL blur threshold (default {VOL_BLUR_THRESH})")
    ap.add_argument("--ten_thresh",   type=float, default=TEN_BLUR_THRESH,
                    help=f"Tenengrad blur threshold (default {TEN_BLUR_THRESH})")
    ap.add_argument("--grad_thresh",  type=float, default=TEN_GRAD_THRESH,
                    help=f"Sobel magnitude threshold inside Tenengrad (default {TEN_GRAD_THRESH})")
    ap.add_argument("--tile_rows",    type=int,   default=TILE_ROWS)
    ap.add_argument("--tile_cols",    type=int,   default=TILE_COLS)
    ap.add_argument("--alarm_frames", type=int,   default=ALARM_FRAMES)
    ap.add_argument("--scale",        type=float, default=DISPLAY_SCALE)
    args = ap.parse_args()

    run(
        source       = args.source,
        vol_thresh   = args.vol_thresh,
        ten_thresh   = args.ten_thresh,
        grad_thresh  = args.grad_thresh,
        tile_rows    = args.tile_rows,
        tile_cols    = args.tile_cols,
        alarm_frames = args.alarm_frames,
        display_scale= args.scale,
    )
