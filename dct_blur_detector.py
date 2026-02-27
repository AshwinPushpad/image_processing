"""
Defocus Blur Detection — DCT Energy Ratio
==========================================
Detects defocus blur by measuring the ratio of high-frequency energy
to total energy in the DCT (Discrete Cosine Transform) domain.

THEORY
------
A sharp image contains significant high-frequency DCT coefficients
(fine details, edges, textures). Defocus blur acts as a low-pass filter,
attenuating high-frequency components — so the high-freq energy ratio drops.

For each 8×8 block (standard DCT block size):
  1. Apply 2D DCT  →  64 coefficients F(u,v)
  2. DC component   = F(0,0)   — block mean (always large, ignore)
  3. AC components  = all F(u,v) except F(0,0)
  4. Split AC into LOW-freq and HIGH-freq bands using a cutoff radius ω₀
  5. Score = Σ|F(u,v)|² for (u,v) in HIGH band  /  Σ|F(u,v)|² for ALL AC

  Sharp  → score near 1.0  (energy spread across all frequencies)
  Blurred→ score near 0.0  (energy concentrated in low-freq coefficients)

ADDITIONAL METRIC — AC Coefficient Sparsity
  The fraction of non-zero AC coefficients also drops with blur.
  Used as a corroborating indicator.

Usage
-----
    python dct_blur_detector.py                   # webcam 0
    python dct_blur_detector.py --source 1
    python dct_blur_detector.py --source rtsp://…
    python dct_blur_detector.py --cutoff 3 --thresh 0.08

Keys:  Q = quit | S = snapshot | C = calibrate from current sharp frame
"""

import cv2
import numpy as np
import argparse
import datetime
import time
import sys
from collections import deque

# ─────────────────────────────────────────────────────────
# PARAMETERS
# ─────────────────────────────────────────────────────────
BLOCK_SIZE    = 8        # DCT block size (standard JPEG block)
DCT_CUTOFF    = 3        # frequency radius separating low / high bands
                         # coefficients with u²+v² > CUTOFF² → high freq
DCT_THRESH    = 0.05     # high-freq energy ratio below this → blur
SPARSITY_THRESH = 0.30   # fraction of non-zero AC coeffs below this → blur
TILE_ROWS     = 4
TILE_COLS     = 6
HISTORY_LEN   = 150
ALARM_FRAMES  = 15
DISPLAY_SCALE = 1.0

# colours (BGR)
C_SHARP = (50,  210,  50)
C_BLUR  = (0,   0,   220)
C_WARN  = (0,   165, 255)
C_TEXT  = (255, 255, 255)
C_DARK  = (20,  20,  20)
C_DCT   = (120, 220, 255)   # cyan  — DCT ratio plot
C_SPAR  = (200, 130, 255)   # violet — sparsity plot


# ─────────────────────────────────────────────────────────
# PRE-COMPUTE DCT FREQUENCY MASKS  (done once at startup)
# ─────────────────────────────────────────────────────────

def build_frequency_masks(block_size, cutoff):
    """
    Build boolean masks for an (block_size × block_size) DCT coefficient grid.

    Each position (u, v) in the DCT grid represents a 2D spatial frequency.
    We define the frequency radius as r = sqrt(u² + v²).

        dc_mask   : True only at (0,0) — the DC term (block mean)
        low_mask  : True for AC coefficients with r <= cutoff
        high_mask : True for AC coefficients with r >  cutoff

    All three are mutually exclusive and together cover the full 8×8 grid.
    """
    u = np.arange(block_size)
    v = np.arange(block_size)
    uu, vv = np.meshgrid(u, v, indexing='ij')   # (8, 8) grids of u and v indices
    radius = np.sqrt(uu**2 + vv**2)

    dc_mask   = (uu == 0) & (vv == 0)
    low_mask  = (radius <= cutoff) & ~dc_mask
    high_mask = (radius >  cutoff)
    ac_mask   = ~dc_mask                         # all AC = low + high

    return dc_mask, low_mask, high_mask, ac_mask


# ─────────────────────────────────────────────────────────
# CORE DCT METRIC
# ─────────────────────────────────────────────────────────

def dct_energy_ratio(gray_patch, high_mask, ac_mask, sparsity_thresh=0.0):
    """
    Compute the DCT high-frequency energy ratio for a grayscale patch.

    Steps:
      1. Divide patch into non-overlapping 8×8 blocks.
      2. For each block apply cv2.dct() → 8×8 coefficient matrix F.
      3. Compute squared magnitudes |F(u,v)|².
      4. Accumulate energy in HIGH-freq band and in ALL AC coefficients.
      5. ratio = E_high / E_AC    (clamped to [0, 1])

    Also computes AC sparsity: fraction of |F| values above a small
    epsilon across all blocks — blurry images have fewer non-zero AC terms.

    Returns:
        ratio    : float in [0, 1]   high-freq energy ratio
        sparsity : float in [0, 1]   fraction of non-zero AC coefficients
    """
    H, W = gray_patch.shape
    bs   = high_mask.shape[0]   # block size (8)

    # number of complete blocks
    n_rows = H // bs
    n_cols = W // bs
    if n_rows == 0 or n_cols == 0:
        return 0.0, 0.0

    total_ac_energy   = 0.0
    total_high_energy = 0.0
    total_ac_count    = 0
    nonzero_ac_count  = 0
    eps = 1e-3   # threshold for "non-zero" coefficient

    patch_f32 = gray_patch[:n_rows*bs, :n_cols*bs].astype(np.float32)

    for r in range(n_rows):
        for c in range(n_cols):
            block = patch_f32[r*bs:(r+1)*bs, c*bs:(c+1)*bs]
            F     = cv2.dct(block)           # 2D DCT-II
            F_sq  = F ** 2                   # squared magnitudes

            ac_energy   = F_sq[ac_mask].sum()
            high_energy = F_sq[high_mask].sum()

            total_ac_energy   += ac_energy
            total_high_energy += high_energy

            # sparsity: count non-zero AC coefficients
            ac_coeffs = np.abs(F[ac_mask])
            total_ac_count   += ac_coeffs.size
            nonzero_ac_count += int((ac_coeffs > eps).sum())

    if total_ac_energy < 1e-10:
        return 0.0, 0.0

    ratio    = float(total_high_energy / total_ac_energy)
    sparsity = float(nonzero_ac_count  / total_ac_count) if total_ac_count > 0 else 0.0
    return ratio, sparsity


# ─────────────────────────────────────────────────────────
# TILE ANALYSIS
# ─────────────────────────────────────────────────────────

def analyse_tiles(gray, tile_rows, tile_cols, high_mask, ac_mask,
                  dct_thresh, sparsity_thresh):
    """
    Divide the frame into a grid, compute DCT metrics per tile.

    Returns:
        ratio_map    (tile_rows × tile_cols) float — high-freq energy ratio
        spar_map     (tile_rows × tile_cols) float — AC sparsity
        blur_mask    (tile_rows × tile_cols) bool  — True = blurry tile
        th, tw       tile pixel dimensions
    """
    H, W   = gray.shape
    th, tw = H // tile_rows, W // tile_cols

    ratio_map = np.zeros((tile_rows, tile_cols))
    spar_map  = np.zeros((tile_rows, tile_cols))

    for r in range(tile_rows):
        for c in range(tile_cols):
            tile = gray[r*th:(r+1)*th, c*tw:(c+1)*tw]
            ratio_map[r, c], spar_map[r, c] = dct_energy_ratio(
                tile, high_mask, ac_mask, sparsity_thresh)

    # Blur if EITHER indicator is below threshold
    blur_mask = (ratio_map < dct_thresh) | (spar_map < sparsity_thresh)
    return ratio_map, spar_map, blur_mask, th, tw


# ─────────────────────────────────────────────────────────
# VISUALISE THE DCT COEFFICIENT MAP  (diagnostic window)
# ─────────────────────────────────────────────────────────

def dct_coefficient_heatmap(gray, high_mask, low_mask, dc_mask,
                             sample_blocks=16, cell_px=28):
    """
    Average the |DCT coefficients| over a sample of image blocks and
    render them as a colour heatmap so you can see energy distribution.

    Blue  = DC component
    Green = low-frequency AC
    Red   = high-frequency AC  (drops when blurred)
    """
    H, W = gray.shape
    bs   = high_mask.shape[0]
    n_rows, n_cols = H // bs, W // bs

    # sample blocks from the centre of the image
    total_blocks  = n_rows * n_cols
    step          = max(1, total_blocks // sample_blocks)
    avg_F         = np.zeros((bs, bs), dtype=np.float64)
    count         = 0
    patch_f32     = gray[:n_rows*bs, :n_cols*bs].astype(np.float32)

    for idx in range(0, total_blocks, step):
        r = idx // n_cols
        c = idx %  n_cols
        block = patch_f32[r*bs:(r+1)*bs, c*bs:(c+1)*bs]
        avg_F += np.abs(cv2.dct(block))
        count += 1

    if count > 0:
        avg_F /= count

    # Normalise to 0-255 (log scale for visibility)
    log_F = np.log1p(avg_F)
    norm  = (log_F / (log_F.max() + 1e-9) * 255).astype(np.uint8)

    # Colour by band: DC=blue, low=green, high=red
    canvas_h = bs * cell_px
    canvas_w = bs * cell_px
    canvas   = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    for u in range(bs):
        for v in range(bs):
            x1, y1 = v * cell_px, u * cell_px
            x2, y2 = x1 + cell_px - 1, y1 + cell_px - 1
            intensity = int(norm[u, v])
            if dc_mask[u, v]:
                col = (intensity, 0, 0)          # blue  = DC
            elif low_mask[u, v]:
                col = (0, intensity, 0)          # green = low AC
            else:
                col = (0, 0, intensity)          # red   = high AC
            cv2.rectangle(canvas, (x1, y1), (x2, y2), col, -1)
            # draw grid lines
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 40, 40), 1)

    # Labels
    label_h = 60
    label   = np.full((label_h, canvas_w, 3), 20, dtype=np.uint8)
    for txt, col, xp in [("DC", (180,80,80), 4),
                          ("Low AC", (80,180,80), canvas_w//3),
                          ("High AC", (80,80,220), 2*canvas_w//3)]:
        cv2.putText(label, txt, (xp, 20),
                    cv2.FONT_HERSHEY_PLAIN, 1.0, col, 1, cv2.LINE_AA)
    cv2.putText(label, "Avg |DCT coefficients|  (log scale)",
                (4, 46), cv2.FONT_HERSHEY_PLAIN, 0.85, (160,160,160), 1)

    return np.vstack([canvas, label])


# ─────────────────────────────────────────────────────────
# ROLLING HISTORY PLOT
# ─────────────────────────────────────────────────────────

def draw_history_plot(ratio_hist, spar_hist, dct_thresh, spar_thresh,
                      plot_w=640, plot_h=140):
    canvas  = np.full((plot_h, plot_w, 3), 28, dtype=np.uint8)
    half_w  = plot_w // 2
    margin  = 8

    def draw_series(hist, thresh, col, x_off, label):
        arr = np.array(hist, dtype=np.float64)
        if len(arr) < 2:
            return
        max_val = max(arr.max(), thresh * 1.5, 1e-6)
        pw  = half_w - margin * 2
        ph  = plot_h - margin * 2 - 18

        # threshold line
        ty = int((1.0 - thresh / max_val) * ph) + margin + 18
        ty = int(np.clip(ty, margin + 18, plot_h - margin))
        cv2.line(canvas, (x_off + margin, ty),
                 (x_off + margin + pw, ty), (110, 110, 110), 1)

        # series
        pts = []
        for i, v in enumerate(arr):
            px = int(i / max(len(arr)-1, 1) * pw) + x_off + margin
            py = int((1.0 - np.clip(v / max_val, 0, 1)) * ph) + margin + 18
            pts.append((px, py))
        pts_np = np.array(pts, dtype=np.int32)
        cv2.polylines(canvas, [pts_np], False, col, 1, cv2.LINE_AA)

        fill_pts = ([(x_off + margin, plot_h - margin)]
                    + pts
                    + [(pts[-1][0], plot_h - margin)])
        cv2.fillPoly(canvas, [np.array(fill_pts, dtype=np.int32)],
                     tuple(c // 5 for c in col))

        cur   = arr[-1]
        state = "BLUR" if cur < thresh else "SHARP"
        scol  = C_BLUR if cur < thresh else C_SHARP
        cv2.putText(canvas, f"{label}: {cur:.3f}  [{state}]",
                    (x_off + margin, margin + 13),
                    cv2.FONT_HERSHEY_PLAIN, 0.9, scol, 1, cv2.LINE_AA)

    draw_series(ratio_hist, dct_thresh,  C_DCT,  0,       "HF-Ratio")
    draw_series(spar_hist,  spar_thresh, C_SPAR, half_w,  "Sparsity")
    cv2.line(canvas, (half_w, 0), (half_w, plot_h), (55, 55, 55), 1)
    return canvas


# ─────────────────────────────────────────────────────────
# TILE OVERLAY
# ─────────────────────────────────────────────────────────

def draw_tile_overlay(frame, ratio_map, blur_mask, th, tw, tile_rows, tile_cols):
    vis = frame.copy()
    for r in range(tile_rows):
        for c in range(tile_cols):
            x1, y1 = c*tw, r*th
            x2, y2 = x1+tw, y1+th
            is_blur = bool(blur_mask[r, c])
            col     = C_BLUR if is_blur else C_SHARP
            alpha   = 0.38 if is_blur else 0.10
            ov = vis.copy()
            cv2.rectangle(ov, (x1,y1), (x2,y2), col, -1)
            cv2.addWeighted(ov, alpha, vis, 1-alpha, 0, vis)
            cv2.rectangle(vis, (x1,y1), (x2,y2), col, 1)
            lbl = f"{ratio_map[r,c]:.2f}"
            cv2.putText(vis, lbl, (x1+4, y2-6),
                        cv2.FONT_HERSHEY_PLAIN, 0.85, col, 1, cv2.LINE_AA)
    return vis


# ─────────────────────────────────────────────────────────
# STATUS BAR
# ─────────────────────────────────────────────────────────

def draw_status(vis, ratio, sparsity, dct_thresh, spar_thresh,
                consec, alarm_frames, fps, tile_rows, tile_cols,
                cutoff, block_size):
    bar_h = 115
    cv2.rectangle(vis, (0,0), (vis.shape[1], bar_h), C_DARK, -1)

    ratio_blur = ratio    < dct_thresh
    spar_blur  = sparsity < spar_thresh
    both_blur  = ratio_blur and spar_blur

    if both_blur:
        status, scol = "!! DEFOCUS BLUR DETECTED !!", C_BLUR
    elif ratio_blur or spar_blur:
        status, scol = "WARNING — possible blur", C_WARN
    else:
        status, scol = "SHARP — No blur", C_SHARP

    cv2.putText(vis, status, (12, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, scol, 2, cv2.LINE_AA)

    rc = C_BLUR if ratio_blur else C_SHARP
    sc = C_BLUR if spar_blur  else C_SHARP

    cv2.putText(vis, f"HF-Energy Ratio: {ratio:.4f}", (12, 58),
                cv2.FONT_HERSHEY_PLAIN, 1.2, rc, 1, cv2.LINE_AA)
    cv2.putText(vis, f"(thresh {dct_thresh:.3f})", (230, 58),
                cv2.FONT_HERSHEY_PLAIN, 1.0, (130,130,130), 1, cv2.LINE_AA)

    cv2.putText(vis, f"AC Sparsity:      {sparsity:.4f}", (12, 78),
                cv2.FONT_HERSHEY_PLAIN, 1.2, sc, 1, cv2.LINE_AA)
    cv2.putText(vis, f"(thresh {spar_thresh:.3f})", (230, 78),
                cv2.FONT_HERSHEY_PLAIN, 1.0, (130,130,130), 1, cv2.LINE_AA)

    info = (f"Alarm in {max(0, alarm_frames-consec)}f  |  "
            f"Block {block_size}×{block_size}  cutoff r={cutoff}  |  "
            f"Grid {tile_rows}×{tile_cols}  |  FPS {fps:.1f}")
    cv2.putText(vis, info, (12, 102),
                cv2.FONT_HERSHEY_PLAIN, 1.0, (160,160,160), 1, cv2.LINE_AA)

    ts = datetime.datetime.now().strftime("%H:%M:%S")
    cv2.putText(vis, ts, (vis.shape[1]-100, 20),
                cv2.FONT_HERSHEY_PLAIN, 1.0, (130,130,130), 1)

    if both_blur:
        cv2.rectangle(vis, (0,0), (vis.shape[1]-1, vis.shape[0]-1), C_BLUR, 5)
    return vis


# ─────────────────────────────────────────────────────────
# CALIBRATION
# ─────────────────────────────────────────────────────────

def calibrate(gray, high_mask, ac_mask, margin=0.5):
    ratio, sparsity = dct_energy_ratio(gray, high_mask, ac_mask)
    rt = ratio    * margin
    st = sparsity * margin
    print(f"[CAL] HF-Ratio={ratio:.4f}  Sparsity={sparsity:.4f}  "
          f"→ thresh ratio={rt:.4f}  sparsity={st:.4f}")
    return rt, st


# ─────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────

def run(source, dct_thresh, spar_thresh, cutoff, block_size,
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
    print(f"[INFO] {W}×{H}  |  block={block_size}  cutoff={cutoff}  "
          f"thresh={dct_thresh}  sparsity_thresh={spar_thresh}")
    print("[INFO] Keys: Q=quit  S=snapshot  C=calibrate  D=toggle DCT heatmap")

    # Build frequency masks once
    dc_mask, low_mask, high_mask, ac_mask = build_frequency_masks(block_size, cutoff)

    ratio_hist = deque(maxlen=HISTORY_LEN)
    spar_hist  = deque(maxlen=HISTORY_LEN)
    consec     = 0
    alarm      = False
    fps_time   = time.time()
    fps        = 0.0
    show_dct   = False
    log        = []

    cv2.namedWindow("DCT Blur Detector", cv2.WINDOW_NORMAL)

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
        ratio, sparsity = dct_energy_ratio(gray, high_mask, ac_mask)
        ratio_hist.append(ratio)
        spar_hist.append(sparsity)

        # ── Hysteresis ──────────────────────────────────────────────────────
        if ratio < dct_thresh or sparsity < spar_thresh:
            consec += 1
        else:
            consec = max(0, consec - 1)

        prev_alarm = alarm
        alarm = consec >= alarm_frames

        ts = datetime.datetime.now().strftime("%H:%M:%S")
        if alarm and not prev_alarm:
            m = f"[BLUR  {ts}]  HF-Ratio={ratio:.4f}  Sparsity={sparsity:.4f}"
            print(m); log.append(m)
        if not alarm and prev_alarm:
            m = f"[CLEAR {ts}]"
            print(m); log.append(m)

        # ── Tile analysis ───────────────────────────────────────────────────
        ratio_map, spar_map, blur_mask, th, tw = analyse_tiles(
            gray, tile_rows, tile_cols,
            high_mask, ac_mask, dct_thresh, spar_thresh)

        # ── Draw ────────────────────────────────────────────────────────────
        vis = draw_tile_overlay(frame, ratio_map, blur_mask,
                                th, tw, tile_rows, tile_cols)
        vis = draw_status(vis, ratio, sparsity, dct_thresh, spar_thresh,
                          consec, alarm_frames, fps,
                          tile_rows, tile_cols, cutoff, block_size)

        plot = draw_history_plot(ratio_hist, spar_hist, dct_thresh, spar_thresh,
                                 plot_w=W, plot_h=140)
        vis = np.vstack([vis, plot])

        if display_scale != 1.0:
            vis = cv2.resize(vis,
                             (int(vis.shape[1]*display_scale),
                              int(vis.shape[0]*display_scale)))
        cv2.imshow("DCT Blur Detector", vis)

        # ── DCT heatmap window ───────────────────────────────────────────────
        if show_dct:
            heatmap = dct_coefficient_heatmap(gray, high_mask, low_mask, dc_mask)
            cv2.imshow("DCT Coefficient Map", heatmap)
        else:
            cv2.destroyWindow("DCT Coefficient Map") if cv2.getWindowProperty(
                "DCT Coefficient Map", cv2.WND_PROP_VISIBLE) >= 1 else None

        # ── Keys ─────────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('s'):
            fname = f"dct_snap_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(fname, frame)
            print(f"[SNAP] {fname}")
        elif key == ord('c'):
            dct_thresh, spar_thresh = calibrate(gray, high_mask, ac_mask)
        elif key == ord('d'):
            show_dct = not show_dct
            print(f"[DCT heatmap] {'ON' if show_dct else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    if log:
        print("\n── Event Log ──")
        for e in log: print(e)


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DCT Energy Ratio Blur Detector")
    ap.add_argument("--source",       default="0")
    ap.add_argument("--thresh",       type=float, default=DCT_THRESH,
                    help=f"HF-energy ratio blur threshold (default {DCT_THRESH})")
    ap.add_argument("--spar_thresh",  type=float, default=SPARSITY_THRESH,
                    help=f"AC sparsity blur threshold (default {SPARSITY_THRESH})")
    ap.add_argument("--cutoff",       type=int,   default=DCT_CUTOFF,
                    help=f"Frequency radius cutoff for high/low split (default {DCT_CUTOFF})")
    ap.add_argument("--block_size",   type=int,   default=BLOCK_SIZE,
                    help=f"DCT block size (default {BLOCK_SIZE})")
    ap.add_argument("--tile_rows",    type=int,   default=TILE_ROWS)
    ap.add_argument("--tile_cols",    type=int,   default=TILE_COLS)
    ap.add_argument("--alarm_frames", type=int,   default=ALARM_FRAMES)
    ap.add_argument("--scale",        type=float, default=DISPLAY_SCALE)
    args = ap.parse_args()

    run(
        source       = args.source,
        dct_thresh   = args.thresh,
        spar_thresh  = args.spar_thresh,
        cutoff       = args.cutoff,
        block_size   = args.block_size,
        tile_rows    = args.tile_rows,
        tile_cols    = args.tile_cols,
        alarm_frames = args.alarm_frames,
        display_scale= args.scale,
    )
