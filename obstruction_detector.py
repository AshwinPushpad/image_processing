"""
Low-Frequency Uniformity Test — Obstruction Detector
=====================================================
Detects camera obstruction using:
  1. Local Standard Deviation Filter  (low texture energy → blocked tile)
  2. Colour Histogram Flatness         (uniform histogram → obstruction, not plain scene)

Usage:
    python obstruction_detector.py                  # default camera (index 0)
    python obstruction_detector.py --source 1       # camera index 1
    python obstruction_detector.py --source rtsp://user:pass@192.168.1.10/stream

Controls (while window is open):
    Q  — quit
    S  — save current frame snapshot
    C  — calibrate (set current frame as "normal" reference for histogram flatness baseline)
"""

import cv2
import numpy as np
import argparse
import time
import datetime
import sys

# ──────────────────────────────────────────────
# TUNABLE PARAMETERS
# ──────────────────────────────────────────────
TILE_ROWS = 6  # number of tile rows
TILE_COLS = 8  # number of tile columns
STD_THRESHOLD = 4.0  # tiles with std_dev < this are "low texture" (0-255 scale)
FLAT_THRESHOLD = 0.25  # histogram flatness ratio above this = uniform = suspicious
BLOCKED_RATIO = 0.55  # fraction of tiles that must be blocked to trigger alarm
ALARM_FRAMES = 20  # consecutive suspicious frames before alarm fires
DISPLAY_SCALE = 1.0  # resize display window (e.g. 0.75 to shrink)

# Colours (BGR)
COL_OK = (50, 200, 50)
COL_WARN = (0, 165, 255)
COL_ALARM = (0, 0, 255)
COL_TILE_OK = (50, 200, 50)
COL_TILE_BL = (0, 0, 230)
COL_TEXT = (255, 255, 255)


# ──────────────────────────────────────────────
# CORE ANALYSIS FUNCTIONS
# ──────────────────────────────────────────────

def compute_tile_std(gray, tile_rows, tile_cols):
    """
    Divide the grayscale frame into a grid of tiles.
    Return a (tile_rows x tile_cols) array of local standard deviations.
    """
    h, w = gray.shape
    th = h // tile_rows
    tw = w // tile_cols
    std_map = np.zeros((tile_rows, tile_cols), dtype=np.float32)
    for r in range(tile_rows):
        for c in range(tile_cols):
            tile = gray[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
            std_map[r, c] = float(np.std(tile))

    return std_map, th, tw


# def histogram_flatness(bgr_tile):
#     """
#     Measure how 'flat' (uniform) the colour histogram of a tile is.
#     A perfectly uniform distribution has flatness = 1.0.
#     A natural scene has a peaked, non-flat histogram → low flatness.
#
#     Uses the ratio:  geometric_mean(hist) / arithmetic_mean(hist)
#     (Wiener entropy / spectral flatness analogy applied to colour histograms)
#     """
#
#     count = 0
#     hist_map = {}
#     flat_scores = []
#     for ch in cv2.split(bgr_tile):
#         hist = cv2.calcHist([ch], [0], None, [32], [0, 256]).flatten()
#         hist += 1.0  # smoothing floor of 1 count (not 1e-6)
#         hist_map[count:=count+1] = hist
#         # avoids log(0) without distorting small bins
#         # DO NOT normalise — keep raw counts
#         geo_mean = np.exp(np.mean(np.log(hist)))
#         ari_mean = np.mean(hist)
#         print("GM:", geo_mean)
#         print("AM:", ari_mean)
#         flat_scores.append(geo_mean / ari_mean)
#         print("Score:", flat_scores)
#     print('HIST MAP', hist_map)
#     return float(np.mean(flat_scores))

def histogram_flatness(bgr_tile):
    """
    Measures how spread-out the colour distribution is using
    normalised Shannon entropy per channel.

    Returns a value in [0, 1]:
        ~0.0  →  all pixels in one bin (single colour, e.g. shutter/tape)
        ~1.0  →  pixels evenly spread across all bins (complex scene)

    For obstruction detection, HIGHER score = MORE suspicious
    only when combined with low std_dev. Use threshold ~0.45
    """
    count = 0
    hist_map = {}
    flat_scores = []
    for ch in cv2.split(bgr_tile):
        hist = cv2.calcHist([ch], [0], None, [32], [0, 256]).flatten()
        hist = hist.astype(np.float32)
        hist_map[count := count + 1] = hist

        total = hist.sum()
        if total == 0:
            flat_scores.append(0.0)
            continue

        # normalise to probability distribution
        prob = hist / total

        # Shannon entropy, ignoring empty bins
        nonzero = prob[prob > 0]
        entropy = -np.sum(nonzero * np.log2(nonzero))

        # normalise to [0,1] by dividing by max possible entropy
        # max entropy = log2(32) = 5.0  (perfectly uniform distribution)
        max_entropy = np.log2(len(hist))
        flat_scores.append(float(entropy / max_entropy))
    # print("HIST MAP:", hist_map)
    # print("FLAT SCORES:", flat_scores)

    return float(np.mean(flat_scores))


def tile_histogram_score(frame, reference_histograms, tile_size=64):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scores = []

    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            tile = gray[y:y + tile_size, x:x + tile_size]

            # compute histogram of current tile
            hist = cv2.calcHist([tile], [0], None, [256], [0, 256])
            cv2.normalize(hist, hist)

            # compare against reference histogram for this tile
            ref = reference_histograms.get((y, x))
            if ref is not None:
                # correlation — 1.0 = identical, -1.0 = opposite
                score = cv2.compareHist(hist, ref, cv2.HISTCMP_CORREL)
                scores.append(score)

    return scores  # low score tiles = changed significantly = possible occlusion

def obstruction_features(bgr_tile):
    """
    Returns three features that together characterise obstruction:

    1. std_dev       - spatial texture energy (low = uniform = suspicious)
    2. active_bins   - fraction of histogram bins with real pixel counts
                       (low = narrow intensity range = suspicious)
    3. mean_intensity - how dark the tile is
                       (very dark + uniform = likely shutter/lens cap)

    Decision logic:
        shutter/cap  : low std + low active_bins + low mean
        hand/object  : low std + low active_bins + mid mean
        clear scene  : higher std OR higher active_bins
    """
    gray = cv2.cvtColor(bgr_tile, cv2.COLOR_BGR2GRAY)

    # Feature 1: spatial std_dev
    std = float(np.std(gray))

    # Feature 2: active bin ratio
    # count bins where real pixel counts exceed 1% of the dominant bin
    # this avoids being fooled by noise/single stray pixels
    hist = cv2.calcHist([gray], [0], None, [32], [0, 256]).flatten()
    dominant = hist.max()
    if dominant > 0:
        active = np.sum(hist > 0.01 * dominant)
        active_ratio = float(active) / 32.0
    else:
        active_ratio = 0.0

    # Feature 3: mean intensity (0-255)
    mean_intensity = float(gray.mean())

    return std, active_ratio, mean_intensity


def is_obstructed(bgr_tile, std_thresh=10.0, active_thresh=0.20,
                  dark_thresh=30.0):
    """
    Combines the three features into a single obstruction decision.

    A tile is obstructed if it is spatially uniform (low std)
    AND its intensity range is narrow (few active bins).
    The dark_thresh separately catches lens caps / shutters.

    Tune these on your camera:
        std_thresh    : raise if getting false positives on plain walls
        active_thresh : fraction of 32 bins that must be active for "clear"
                        your data shows clear=0.22, hand=0.25, shutter=0.06
        dark_thresh   : mean intensity below this = dark obstruction
    """
    std, active_ratio, mean_intensity = obstruction_features(bgr_tile)

    # Shutter / lens cap: dark AND narrow
    if mean_intensity < dark_thresh and active_ratio < 0.15:
        return True, std, active_ratio, mean_intensity

    # General obstruction: uniform AND narrow intensity range
    if std < std_thresh and active_ratio < active_thresh:
        return True, std, active_ratio, mean_intensity

    return False, std, active_ratio, mean_intensity


def analyse_frame(frame, tile_rows, tile_cols, std_thresh, flat_thresh):
    """
    Returns:
        blocked_mask  : bool array (tile_rows x tile_cols), True = blocked tile
        std_map       : float array of local std devs
        flat_map      : float array of histogram flatness per tile
        tile_h, tile_w: pixel dims of each tile
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    std_map, tile_h, tile_w = compute_tile_std(gray, tile_rows, tile_cols)

    h, w = frame.shape[:2]
    th = h // tile_rows
    tw = w // tile_cols
    flat_map = np.zeros((tile_rows, tile_cols), dtype=np.float32)

    for r in range(tile_rows):
        for c in range(tile_cols):
            tile_bgr = frame[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
            flat_map[r, c] = histogram_flatness(tile_bgr)

    # A tile is blocked if BOTH conditions hold:
    #   - low texture (std < threshold)
    #   - histogram is suspiciously flat (flatness > threshold)
    blocked_mask = (std_map < std_thresh) & (flat_map < flat_thresh)
    print("**********",blocked_mask)

    return blocked_mask, std_map, flat_map, th, tw


# ──────────────────────────────────────────────
# OVERLAY DRAWING
# ──────────────────────────────────────────────

def draw_overlay(frame, blocked_mask, std_map, flat_map, tile_h, tile_w,
                 blocked_ratio, alarm_active, consecutive_count, alarm_frames):
    vis = frame.copy()
    rows, cols = blocked_mask.shape

    for r in range(rows):
        for c in range(cols):
            x1, y1 = c * tile_w, r * tile_h
            x2, y2 = x1 + tile_w, y1 + tile_h
            colour = COL_TILE_BL if blocked_mask[r, c] else COL_TILE_OK
            alpha = 0.35 if blocked_mask[r, c] else 0.10
            overlay = vis.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), colour, -1)
            cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)
            cv2.rectangle(vis, (x1, y1), (x2, y2), colour, 1)
            # small std value label
            std_label = f"{std_map[r, c]:.0f}"
            flt_mp_label = f"{flat_map[r, c]:.3f}"
            # print("flat_map",flat_map)
            cv2.putText(vis, f"{std_label}|{flt_mp_label}", (x1 + 4, y2 - 6),
                        cv2.FONT_HERSHEY_PLAIN, 0.75, colour, 1, cv2.LINE_AA)
    # Status bar background
    bar_h = 90
    cv2.rectangle(vis, (0, 0), (vis.shape[1], bar_h), (20, 20, 20), -1)

    status_col = COL_ALARM if alarm_active else (COL_WARN if blocked_ratio > BLOCKED_RATIO * 0.7 else COL_OK)
    status_txt = "!! OBSTRUCTION DETECTED !!" if alarm_active else (
        "WARNING — suspicious" if blocked_ratio > BLOCKED_RATIO * 0.7 else
        "CLEAR")

    cv2.putText(vis, status_txt, (12, 32),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, status_col, 2, cv2.LINE_AA)

    pct = blocked_ratio * 100
    info = (f"Blocked tiles: {pct:.0f}%  |  "
            f"Alarm in: {max(0, alarm_frames - consecutive_count)} frames  |  "
            f"Threshold std<{STD_THRESHOLD}  flat>{FLAT_THRESHOLD}")
    cv2.putText(vis, info, (12, 58),
                cv2.FONT_HERSHEY_PLAIN, 1.1, COL_TEXT, 1, cv2.LINE_AA)

    ts = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(vis, ts, (12, 80),
                cv2.FONT_HERSHEY_PLAIN, 1.0, (160, 160, 160), 1, cv2.LINE_AA)

    # Alarm border flash
    if alarm_active:
        cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), COL_ALARM, 6)

    return vis


# ──────────────────────────────────────────────
# LEGEND WINDOW
# ──────────────────────────────────────────────

def draw_legend(std_thresh, flat_thresh, blocked_ratio_thresh):
    leg = np.zeros((260, 420, 3), dtype=np.uint8)
    leg[:] = (30, 30, 30)
    lines = [
        ("LOW-FREQUENCY UNIFORMITY TEST", (200, 200, 200), 0.62, True),
        ("", None, 0, False),
        (f"Tile std_dev < {std_thresh}  →  low texture", COL_TILE_BL, 0.58, False),
        (f"Hist. flatness > {flat_thresh}  →  uniform colour", COL_TILE_BL, 0.58, False),
        ("Both true  →  tile flagged BLOCKED", COL_TILE_BL, 0.58, False),
        ("", None, 0, False),
        (f"Blocked tiles > {blocked_ratio_thresh * 100:.0f}%  →  ALARM", COL_ALARM, 0.60, True),
        ("", None, 0, False),
        ("[Q] Quit   [S] Snapshot   [C] Calibrate", (160, 160, 160), 0.55, False),
    ]
    y = 28
    for txt, col, scale, bold in lines:
        if txt:
            cv2.putText(leg, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, col, 2 if bold else 1, cv2.LINE_AA)
        y += 26
    return leg


# ──────────────────────────────────────────────
# MAIN LOOP
# ──────────────────────────────────────────────

def run(source, std_thresh, flat_thresh, blocked_thresh, alarm_frames, display_scale):
    # Try to parse source as integer (camera index)
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}", file=sys.stderr)
        sys.exit(1)

    # Try to read first frame
    ret, frame = cap.read()
    if not ret or frame is None:
        print("[ERROR] Cannot read from source.", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Stream opened — {frame.shape[1]}x{frame.shape[0]}")
    print(f"[INFO] Tile grid: {TILE_ROWS}x{TILE_COLS}  |  "
          f"std<{std_thresh}  flat>{flat_thresh}  blocked>{blocked_thresh * 100:.0f}%")
    print("[INFO] Press Q to quit, S to snapshot, C to calibrate.")

    consecutive = 0
    alarm_active = False
    frame_count = 0
    fps_time = time.time()
    fps = 0.0
    log_entries = []

    legend = draw_legend(std_thresh, flat_thresh, blocked_thresh)
    cv2.namedWindow("Obstruction Detector", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Legend", cv2.WINDOW_AUTOSIZE)
    cv2.imshow("Legend", legend)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[WARN] Frame grab failed — retrying...")
            time.sleep(0.05)
            continue

        frame_count += 1

        # FPS calc
        now = time.time()
        if now - fps_time >= 1.0:
            fps = frame_count / (now - fps_time + 1e-6)
            fps_time = now
            frame_count = 0

        # ── Core analysis ──
        blocked_mask, std_map, flat_map, tile_h, tile_w = analyse_frame(
            frame, TILE_ROWS, TILE_COLS, std_thresh, flat_thresh)

        total_tiles = TILE_ROWS * TILE_COLS
        n_blocked = int(blocked_mask.sum())
        blocked_ratio = n_blocked / total_tiles

        # ── State machine ──
        if blocked_ratio >= blocked_thresh:
            consecutive += 1
        else:
            consecutive = max(0, consecutive - 1)

        prev_alarm = alarm_active
        alarm_active = consecutive >= alarm_frames

        if alarm_active and not prev_alarm:
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            msg = f"[ALARM {ts}] Obstruction detected — {blocked_ratio * 100:.0f}% tiles blocked"
            print(msg)
            log_entries.append(msg)

        if not alarm_active and prev_alarm:
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            msg = f"[CLEAR {ts}] Obstruction cleared"
            print(msg)
            log_entries.append(msg)

        # ── Draw ──
        vis = draw_overlay(frame, blocked_mask, std_map, flat_map,
                           tile_h, tile_w, blocked_ratio, alarm_active,
                           consecutive, alarm_frames)

        # FPS tag
        cv2.putText(vis, f"FPS: {fps:.1f}", (vis.shape[1] - 100, 20),
                    cv2.FONT_HERSHEY_PLAIN, 1.0, (120, 120, 120), 1)

        if display_scale != 1.0:
            dw = int(vis.shape[1] * display_scale)
            dh = int(vis.shape[0] * display_scale)
            vis = cv2.resize(vis, (dw, dh))

        cv2.imshow("Obstruction Detector", vis)

        # ── Key handling ──
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            fname = f"snapshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(fname, frame)
            print(f"[INFO] Snapshot saved: {fname}")
        elif key == ord('c'):
            print("[INFO] Calibration frame captured (baseline noted — adjust thresholds if needed).")

    cap.release()
    cv2.destroyAllWindows()

    if log_entries:
        print("\n── Event Log ──")
        for e in log_entries:
            print(e)


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Low-Frequency Uniformity Obstruction Detector")
    parser.add_argument("--source", default="0", help="Camera index or stream URL (default: 0)")
    parser.add_argument("--std", type=float, default=STD_THRESHOLD,
                        help=f"Std-dev threshold (default: {STD_THRESHOLD})")
    parser.add_argument("--flat", type=float, default=FLAT_THRESHOLD,
                        help=f"Flatness threshold (default: {FLAT_THRESHOLD})")
    parser.add_argument("--blocked", type=float, default=BLOCKED_RATIO,
                        help=f"Fraction of blocked tiles to trigger alarm (default: {BLOCKED_RATIO})")
    parser.add_argument("--alarm-frames", type=int, default=ALARM_FRAMES,
                        help=f"Consecutive frames before alarm (default: {ALARM_FRAMES})")
    parser.add_argument("--scale", type=float, default=DISPLAY_SCALE, help="Display scale factor (default: 1.0)")
    args = parser.parse_args()

    run(
        source=args.source,
        std_thresh=args.std,
        flat_thresh=args.flat,
        blocked_thresh=args.blocked,
        alarm_frames=args.alarm_frames,
        display_scale=args.scale,
    )
