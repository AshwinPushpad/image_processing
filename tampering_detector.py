"""
Tampering Detection in Low-Power Smart Cameras
===============================================
Implementation of:
    Gaibotti, Marchisio, Sentinelli & Boracchi (2015)
    "Tampering Detection in Low-Power Smart Cameras", EANN 2015

The algorithm detects two types of tampering on a live camera stream:

  1. BLURRING  — rain drops, smearing, defocus on the lens
                 Detected by monitoring the average gradient norm  g(t)
                 over the whole image.

  2. DISPLACEMENT — camera nudged, rotated, or redirected
                 Detected by monitoring per-region luma l_k(t) and/or
                 frame-difference d_k(t) across K adaptively segmented regions.

PIPELINE
--------
TRAINING PHASE  (first T0 frames)
  1. For each training frame compute:
       lk(t)  = mean intensity in region k             [Eq. 5]
       dk(t)  = mean squared frame-diff in region k    [Eq. 6]
       g(t)   = mean gradient norm over whole image    [Eq. 7]
  2. Detrend each indicator sequence:
       ∂lk(t) = lk(t) - lk(t-1)                       [Eq. 8]
       ∂dk(t) = dk(t) - dk(t-1)
       ∂g(t)  = g(t)  - g(t-1)
  3. Compute mean and std-dev of every detrended indicator → confidence intervals

SCENE SEGMENTATION  (runs during training, Section 3.1)
  For every pixel x build feature vector:
       f(x) = [row, col, mean_intensity, std_intensity,
               mean_gradient, std_gradient]             [Eq. 10]
  Cluster pixels with weighted k-means (k chosen by Calinski-Harabasz).
  Apply morphological cleanup → K regions {R_k}.

OPERATIONAL PHASE  (every new frame, Algorithm 1)
  5.  Compute ∂g(t).  If |∂g(t)| > γg·σg  → BLUR ALERT
  9.  Compute ∂lk(t) for each region.
  10. Count how many regions are outliers  (|∂lk| > γl·σlk).
  12. If count ≥ Γl  → DISPLACEMENT ALERT

Usage
-----
    python tampering_detector.py                   # webcam 0
    python tampering_detector.py --source 1        # webcam 1
    python tampering_detector.py --source rtsp://…
    python tampering_detector.py --T0 150 --K 5 --gamma_l 4.0 --gamma_g 3.5
    python tampering_detector.py --use_fd          # use frame-diff instead of luma

Keys: Q = quit | S = snapshot
"""

import cv2
import numpy as np
import argparse
import datetime
import sys
import time
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score
from scipy.ndimage import label as scipy_label

# ──────────────────────────────────────────────────────────────────────────────
# DEFAULT PARAMETERS  (all overridable via CLI)
# ──────────────────────────────────────────────────────────────────────────────
T0_DEFAULT      = 120       # training frames
K_MIN           = 2         # min clusters to try
K_MAX           = 8         # max clusters to try
GAMMA_L         = 4.0       # σ-multiplier for luma/FD confidence interval
GAMMA_G         = 3.5       # σ-multiplier for gradient confidence interval
GAMMA_L_THRESH  = 1         # Γl: min regions that must fire to raise displacement alert
                            # paper shows Γl=1 gives best TPR at low FPR
MIN_REGION_PX   = 200       # morphological cleanup: remove regions smaller than this
DISPLAY_SCALE   = 1.0

# colours (BGR)
C_OK   = (50, 210, 50)
C_WARN = (0, 165, 255)
C_BLUR = (255, 100, 0)
C_DISP = (0, 0, 230)
C_TEXT = (255, 255, 255)
C_DARK = (20, 20, 20)


# ──────────────────────────────────────────────────────────────────────────────
# INDICATOR FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────────

def compute_luma(gray, region_mask):
    """
    Eq. 5:  lk(t) = (1 / #Rk) * Σ_{x∈Rk} z_t(x)
    Mean intensity of the frame inside region mask (boolean array).
    """
    pixels = gray[region_mask]
    if pixels.size == 0:
        return 0.0
    return float(pixels.mean()) / 255.0          # normalise to [0,1]


def compute_frame_diff(gray, gray_prev, region_mask):
    """
    Eq. 6:  dk(t) = (1 / #Rk) * Σ_{x∈Rk} (z_t(x) - z_{t-1}(x))²
    Mean squared pixel difference inside region between consecutive frames.
    """
    diff = gray.astype(np.float32) - gray_prev.astype(np.float32)
    diff_sq = diff ** 2
    pixels = diff_sq[region_mask]
    if pixels.size == 0:
        return 0.0
    return float(pixels.mean()) / (255.0 ** 2)   # normalise


def compute_gradient_norm(gray):
    """
    Eq. 7:  g(t) = Σ_x sqrt( (z_t * f_h)²(x) + (z_t * f_v)²(x) )
    Uses Sobel filters for horizontal (f_h) and vertical (f_v) derivatives.
    Returns the MEAN gradient norm (not sum) for size invariance.
    """
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_norm = np.sqrt(sobel_x**2 + sobel_y**2)
    return float(grad_norm.mean()) / 255.0        # normalise


def detrend(seq):
    """
    Eq. 8:  ∂l_k(t) = l_k(t) - l_k(t-1)
    First-order temporal derivative (removes slow illumination trends).
    Returns array of length len(seq)-1.
    """
    seq = np.array(seq)
    return seq[1:] - seq[:-1]


# ──────────────────────────────────────────────────────────────────────────────
# SCENE SEGMENTATION  (Section 3.1)
# ──────────────────────────────────────────────────────────────────────────────

def build_pixel_features(frames_gray):
    """
    Eq. 10:  f(x) = [row, col, mean_l(x), std_l(x), mean_g(x), std_g(x)]

    For each pixel x we collect:
      - Spatial coordinates (row, col) — encourages spatial cohesion
      - Temporal mean & std of intensity across training frames
      - Temporal mean & std of gradient norm at that pixel
    """
    H, W = frames_gray[0].shape
    n = len(frames_gray)

    # Stack all training frames: shape (n, H, W)
    stack = np.stack(frames_gray, axis=0).astype(np.float32) / 255.0

    mean_l = stack.mean(axis=0)           # (H, W)
    std_l  = stack.std(axis=0)            # (H, W)

    # Gradient norm per frame
    grad_stack = np.zeros_like(stack)
    for i, g in enumerate(frames_gray):
        sx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
        grad_stack[i] = np.sqrt(sx**2 + sy**2) / 255.0

    mean_g = grad_stack.mean(axis=0)
    std_g  = grad_stack.std(axis=0)

    # Spatial coordinates, normalised to [0,1]
    rows_idx = np.arange(H, dtype=np.float32) / H
    cols_idx = np.arange(W, dtype=np.float32) / W
    row_map, col_map = np.meshgrid(rows_idx, cols_idx, indexing='ij')  # (H,W)

    # Feature matrix: (H*W, 6)
    feat = np.stack([row_map, col_map, mean_l, std_l, mean_g, std_g], axis=-1)
    feat = feat.reshape(-1, 6)                     # flatten pixels
    return feat, H, W


def weighted_kmeans_features(feat, k):
    """
    Weighted k-means from Section 3.1:
    Each feature dimension is inversely weighted by its std across the dataset,
    so that dimensions with larger natural variance don't dominate the distance.
    Returns cluster labels (H*W,).
    """
    col_std = feat.std(axis=0) + 1e-8
    feat_w  = feat / col_std                      # scale each dimension

    km = KMeans(n_clusters=k, n_init=5, max_iter=300, random_state=42)
    labels = km.fit_predict(feat_w)
    return labels


def choose_k_calinski_harabasz(feat, k_min, k_max):
    """
    Section 3.1: choose K by Calinski-Harabasz criterion.
    Best K = argmax CH(k).
    """
    col_std = feat.std(axis=0) + 1e-8
    feat_w  = feat / col_std

    best_k, best_ch = k_min, -1
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=3, max_iter=200, random_state=42)
        labels = km.fit_predict(feat_w)
        ch = calinski_harabasz_score(feat_w, labels)
        if ch > best_ch:
            best_ch, best_k = ch, k
    return best_k


def morphological_cleanup(label_map, min_px):
    """
    Section 3.1: remove region boundaries artefacts and small regions.
    Small connected components are merged into their largest neighbour.
    """
    cleaned = label_map.copy()
    unique = np.unique(cleaned)
    for lbl in unique:
        mask = (cleaned == lbl)
        # connected components within this cluster label
        cc_map, n_cc = scipy_label(mask)
        for cc_id in range(1, n_cc + 1):
            cc_mask = (cc_map == cc_id)
            if cc_mask.sum() < min_px:
                # find neighbour labels (dilate 1 pixel)
                dilated = cv2.dilate(cc_mask.astype(np.uint8), np.ones((3,3), np.uint8))
                border  = dilated.astype(bool) & ~cc_mask
                neighbour_labels = cleaned[border]
                if neighbour_labels.size > 0:
                    dominant = np.bincount(neighbour_labels).argmax()
                    cleaned[cc_mask] = dominant
    return cleaned


def segment_scene(frames_gray, k_min, k_max, min_px, fixed_k=None):
    """
    Full scene segmentation pipeline (Section 3.1).
    Returns:
        region_map  : (H, W) int array with region ids 0..K-1
        K           : number of regions
    """
    print("[SEG] Building pixel feature vectors …")
    feat, H, W = build_pixel_features(frames_gray)

    if fixed_k is None:
        print(f"[SEG] Choosing K in [{k_min}, {k_max}] via Calinski-Harabasz …")
        K = choose_k_calinski_harabasz(feat, k_min, k_max)
    else:
        K = fixed_k
    print(f"[SEG] Using K={K} regions.")

    labels = weighted_kmeans_features(feat, K)
    region_map = labels.reshape(H, W)

    print("[SEG] Morphological cleanup …")
    region_map = morphological_cleanup(region_map, min_px)

    # Re-label contiguously 0..K'-1 after cleanup
    unique = np.unique(region_map)
    remap  = {old: new for new, old in enumerate(unique)}
    region_map = np.vectorize(remap.get)(region_map)
    K = len(unique)
    print(f"[SEG] Final K={K} regions after cleanup.")
    return region_map.astype(np.int32), K


# ──────────────────────────────────────────────────────────────────────────────
# TRAINING PHASE
# ──────────────────────────────────────────────────────────────────────────────

def training_phase(frames_gray, region_map, K, use_fd):
    """
    Algorithm 1, lines 1-2.

    Compute indicator sequences over training frames, detrend them,
    then store mean and std of the detrended sequences as confidence baselines.

    Returns dict of learned statistics.
    """
    n = len(frames_gray)

    # Raw indicator sequences
    l_seq = {k: [] for k in range(K)}   # luma per region
    d_seq = {k: [] for k in range(K)}   # frame-diff per region
    g_seq = []                           # gradient norm (whole image)

    region_masks = [(region_map == k) for k in range(K)]

    for t, gray in enumerate(frames_gray):
        g_seq.append(compute_gradient_norm(gray))
        for k in range(K):
            l_seq[k].append(compute_luma(gray, region_masks[k]))
            if t > 0:
                d_seq[k].append(compute_frame_diff(gray, frames_gray[t-1], region_masks[k]))

    # Detrend  [Eq. 8]
    dl_seq = {k: detrend(l_seq[k]) for k in range(K)}
    dd_seq = {k: detrend(d_seq[k]) for k in range(K)} if use_fd else {}
    dg_seq = detrend(g_seq)

    # Confidence interval parameters: mean and std of detrended sequences
    stats = {
        'mean_dl': {k: dl_seq[k].mean() for k in range(K)},
        'std_dl':  {k: dl_seq[k].std() + 1e-9 for k in range(K)},
        'mean_dg': dg_seq.mean(),
        'std_dg':  dg_seq.std() + 1e-9,
    }
    if use_fd:
        stats['mean_dd'] = {k: dd_seq[k].mean() for k in range(K)}
        stats['std_dd']  = {k: dd_seq[k].std() + 1e-9 for k in range(K)}

    # Store last training frame and last luma/gradient for detrending at t=T0+1
    stats['last_gray'] = frames_gray[-1]
    stats['last_l']    = {k: l_seq[k][-1] for k in range(K)}
    stats['last_g']    = g_seq[-1]
    if use_fd:
        stats['last_d'] = {k: d_seq[k][-1] if d_seq[k] else 0.0 for k in range(K)}

    return stats


# ──────────────────────────────────────────────────────────────────────────────
# OPERATIONAL PHASE — single frame detection
# ──────────────────────────────────────────────────────────────────────────────

def detect_frame(gray, stats, region_map, K, gamma_l, gamma_g, gamma_l_thresh,
                 use_fd):
    """
    Algorithm 1, lines 3-13.

    Returns:
        blur_alert        : bool
        displacement_alert: bool
        n_outlier_regions : int
        dg                : float  (detrended gradient)
        dl                : dict k→float (detrended luma per region)
        updated stats     : dict (last_gray, last_l, last_g updated in-place)
    """
    region_masks = [(region_map == k) for k in range(K)]

    # ── Current indicators ──────────────────────────────────────────────────
    g_t = compute_gradient_norm(gray)                      # Eq. 7
    l_t = {k: compute_luma(gray, region_masks[k])          # Eq. 5
           for k in range(K)}

    # ── Detrend [Eq. 8] ─────────────────────────────────────────────────────
    dg = g_t - stats['last_g']
    dl = {k: l_t[k] - stats['last_l'][k] for k in range(K)}

    if use_fd:
        d_t = {k: compute_frame_diff(gray, stats['last_gray'], region_masks[k])
               for k in range(K)}
        dd  = {k: d_t[k] - stats['last_d'][k] for k in range(K)}

    # ── Blur detection (line 6) ──────────────────────────────────────────────
    # Outlier if detrended gradient falls outside γg·σg confidence interval
    blur_alert = abs(dg - stats['mean_dg']) > gamma_g * stats['std_dg']

    # ── Displacement detection (lines 8-12) ─────────────────────────────────
    # Choose indicator: frame-difference or luma
    if use_fd:
        n_outliers = sum(
            1 for k in range(K)
            if abs(dd[k] - stats['mean_dd'][k]) > gamma_l * stats['std_dd'][k]
        )
    else:
        n_outliers = sum(
            1 for k in range(K)
            if abs(dl[k] - stats['mean_dl'][k]) > gamma_l * stats['std_dl'][k]
        )

    displacement_alert = (n_outliers >= gamma_l_thresh)

    # ── Update state for next frame ──────────────────────────────────────────
    stats['last_gray'] = gray
    stats['last_l']    = l_t
    stats['last_g']    = g_t
    if use_fd:
        stats['last_d'] = d_t

    return blur_alert, displacement_alert, n_outliers, dg, dl


# ──────────────────────────────────────────────────────────────────────────────
# VISUALISATION
# ──────────────────────────────────────────────────────────────────────────────

# Palette for region colouring (up to 10 distinct regions)
REGION_PALETTE = [
    (255,  80,  80), (80, 160, 255), (80, 230,  80), (230, 200,  50),
    (200,  80, 230), (50, 220, 210), (230, 130,  50), (140, 230, 130),
    (200, 100, 150), (100, 150, 230),
]


def draw_region_map(frame, region_map, K, alpha=0.25):
    """Overlay semi-transparent coloured region mask on the frame."""
    overlay = frame.copy()
    for k in range(K):
        mask = (region_map == k)
        colour = REGION_PALETTE[k % len(REGION_PALETTE)]
        overlay[mask] = colour
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)


def draw_status_bar(vis, phase, blur_alert, disp_alert, n_outliers, K,
                    frame_idx, t0, gamma_l_thresh, fps=0.0):
    bar_h = 100
    cv2.rectangle(vis, (0, 0), (vis.shape[1], bar_h), C_DARK, -1)

    # Phase label
    phase_txt = f"TRAINING  ({frame_idx}/{t0})" if phase == 'train' else "OPERATIONAL"
    cv2.putText(vis, phase_txt, (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, C_WARN if phase == 'train' else C_OK,
                2, cv2.LINE_AA)

    if phase == 'operational':
        # Alert line
        alerts = []
        if blur_alert:
            alerts.append(("!! BLUR DETECTED !!", C_BLUR))
        if disp_alert:
            alerts.append(("!! DISPLACEMENT DETECTED !!", C_DISP))
        if not alerts:
            alerts = [("CLEAR — No Tampering", C_OK)]

        x_off = 12
        for txt, col in alerts:
            cv2.putText(vis, txt, (x_off, 60),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, col, 2, cv2.LINE_AA)
            x_off += cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)[0][0] + 20

        info = (f"Outlier regions: {n_outliers}/{K}  "
                f"(Γl={gamma_l_thresh})   FPS: {fps:.1f}")
        cv2.putText(vis, info, (12, 86),
                    cv2.FONT_HERSHEY_PLAIN, 1.1, C_TEXT, 1, cv2.LINE_AA)

        # Alert borders
        if blur_alert:
            cv2.rectangle(vis, (0,0), (vis.shape[1]-1, vis.shape[0]-1), C_BLUR, 5)
        if disp_alert:
            cv2.rectangle(vis, (3,3), (vis.shape[1]-4, vis.shape[0]-4), C_DISP, 5)

    # Timestamp
    ts = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(vis, ts, (vis.shape[1]-230, 20),
                cv2.FONT_HERSHEY_PLAIN, 1.0, (140,140,140), 1)

    return vis


def draw_indicator_bars(frame, dg, dl, stats, K, gamma_l, gamma_g):
    """
    Draw small bar chart of per-region detrended luma outlier strength
    and overall gradient deviation in the bottom-right corner.
    """
    h, w = frame.shape[:2]
    bar_w, bar_h_max = 14, 60
    margin = 10
    panel_w = (bar_w + 4) * (K + 2) + margin * 2
    panel_h = bar_h_max + 40
    x0 = w - panel_w - 10
    y0 = h - panel_h - 10

    # semi-transparent background
    sub = frame[y0:y0+panel_h, x0:x0+panel_w]
    bg  = np.full_like(sub, 30)
    cv2.addWeighted(bg, 0.6, sub, 0.4, 0, sub)
    frame[y0:y0+panel_h, x0:x0+panel_w] = sub

    # gradient bar
    gx = x0 + margin
    dg_norm  = abs(dg - stats['mean_dg']) / (gamma_g * stats['std_dg'] + 1e-9)
    bar_fill = min(1.0, dg_norm)
    bh = int(bar_fill * bar_h_max)
    col = C_BLUR if dg_norm > 1.0 else (200, 200, 200)
    by  = y0 + bar_h_max - bh + 5
    cv2.rectangle(frame, (gx, by), (gx + bar_w, y0 + bar_h_max + 5), col, -1)
    cv2.putText(frame, "G", (gx+1, y0+panel_h-5),
                cv2.FONT_HERSHEY_PLAIN, 0.8, (200,200,200), 1)

    # per-region luma bars
    for k in range(K):
        kx = gx + (bar_w + 4) * (k + 2)
        dl_norm  = abs(dl[k] - stats['mean_dl'][k]) / (gamma_l * stats['std_dl'][k] + 1e-9)
        bar_fill = min(1.0, dl_norm)
        bh = int(bar_fill * bar_h_max)
        col_k = REGION_PALETTE[k % len(REGION_PALETTE)]
        col   = C_DISP if dl_norm > 1.0 else col_k
        by    = y0 + bar_h_max - bh + 5
        cv2.rectangle(frame, (kx, by), (kx + bar_w, y0 + bar_h_max + 5), col, -1)
        cv2.putText(frame, str(k), (kx+2, y0+panel_h-5),
                    cv2.FONT_HERSHEY_PLAIN, 0.8, (200,200,200), 1)

    cv2.putText(frame, "Outlier strength", (x0+margin, y0+3),
                cv2.FONT_HERSHEY_PLAIN, 0.75, (180,180,180), 1)
    return frame


# ──────────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ──────────────────────────────────────────────────────────────────────────────

def run(source, T0, k_min, k_max, fixed_k, gamma_l, gamma_g, gamma_l_thresh,
        use_fd, min_px, display_scale):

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
        print("[ERROR] Cannot read first frame.", file=sys.stderr)
        sys.exit(1)

    H, W = frame.shape[:2]
    print(f"[INFO] Stream: {W}×{H}  |  T0={T0}  |  γl={gamma_l}  γg={gamma_g}  Γl={gamma_l_thresh}")

    cv2.namedWindow("Boracchi 2015 — Tampering Detector", cv2.WINDOW_NORMAL)

    # ── TRAINING ─────────────────────────────────────────────────────────────
    print(f"[TRAIN] Collecting {T0} training frames …")
    training_frames_gray = []
    frame_idx = 0
    fps_time  = time.time()
    fps       = 0.0

    while len(training_frames_gray) < T0:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.02)
            continue

        frame_idx += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        training_frames_gray.append(gray)

        # Show progress
        vis = frame.copy()
        progress = len(training_frames_gray) / T0
        bar_len  = int(W * 0.6 * progress)
        cv2.rectangle(vis, (W//5, H//2-20), (W//5 + bar_len, H//2+20), C_OK, -1)
        cv2.rectangle(vis, (W//5, H//2-20), (W//5 + int(W*0.6), H//2+20), C_TEXT, 2)
        txt = f"Training: {len(training_frames_gray)}/{T0} frames"
        cv2.putText(vis, txt, (W//5, H//2-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, C_TEXT, 2, cv2.LINE_AA)
        vis = draw_status_bar(vis, 'train', False, False, 0, 0,
                              len(training_frames_gray), T0, gamma_l_thresh)
        if display_scale != 1.0:
            vis = cv2.resize(vis, (int(W*display_scale), int(H*display_scale)))
        cv2.imshow("Boracchi 2015 — Tampering Detector", vis)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            cap.release(); cv2.destroyAllWindows(); return

    # ── SEGMENTATION ─────────────────────────────────────────────────────────
    # Use first half of training frames for segmentation (as suggested in paper)
    seg_frames = training_frames_gray[:max(10, T0//2)]
    region_map, K = segment_scene(seg_frames, k_min, k_max, min_px, fixed_k)

    # Show segmentation result
    seg_vis = draw_region_map(frame, region_map, K, alpha=0.5)
    cv2.putText(seg_vis, f"Scene Segmentation — K={K} regions", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, C_TEXT, 2, cv2.LINE_AA)
    cv2.putText(seg_vis, "Press any key to continue …", (12, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, C_WARN, 1, cv2.LINE_AA)
    if display_scale != 1.0:
        seg_vis = cv2.resize(seg_vis, (int(W*display_scale), int(H*display_scale)))
    cv2.imshow("Boracchi 2015 — Tampering Detector", seg_vis)
    cv2.waitKey(0)

    # ── TRAIN INDICATORS ─────────────────────────────────────────────────────
    print("[TRAIN] Computing indicator statistics …")
    stats = training_phase(training_frames_gray, region_map, K, use_fd)
    print("[TRAIN] Done. Entering operational phase.")

    # ── OPERATIONAL LOOP ─────────────────────────────────────────────────────
    blur_alert = disp_alert = False
    n_outliers = 0
    dg = 0.0
    dl = {k: 0.0 for k in range(K)}
    op_frame = 0
    log = []

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.02)
            continue

        op_frame += 1
        now = time.time()
        fps = 1.0 / max(now - fps_time, 1e-6)
        fps_time = now

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        blur_alert, disp_alert, n_outliers, dg, dl = detect_frame(
            gray, stats, region_map, K,
            gamma_l, gamma_g, gamma_l_thresh, use_fd
        )

        # Log transitions
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        if blur_alert:
            msg = f"[BLUR      {ts}] frame {op_frame}"
            print(msg); log.append(msg)
        if disp_alert:
            msg = f"[DISPLACE  {ts}] frame {op_frame}  outlier_regions={n_outliers}/{K}"
            print(msg); log.append(msg)

        # ── Draw ──
        vis = draw_region_map(frame, region_map, K, alpha=0.18)
        vis = draw_status_bar(vis, 'operational', blur_alert, disp_alert,
                              n_outliers, K, op_frame, T0, gamma_l_thresh, fps)
        vis = draw_indicator_bars(vis, dg, dl, stats, K, gamma_l, gamma_g)

        if display_scale != 1.0:
            vis = cv2.resize(vis, (int(W*display_scale), int(H*display_scale)))
        cv2.imshow("Boracchi 2015 — Tampering Detector", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            fname = f"snap_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(fname, frame)
            print(f"[SNAP] {fname}")

    cap.release()
    cv2.destroyAllWindows()

    if log:
        print("\n── Event Log ──")
        for e in log:
            print(e)


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Boracchi et al. 2015 — Tampering Detection Algorithm")
    ap.add_argument("--source",        default="0",
                    help="Camera index or stream URL (default: 0)")
    ap.add_argument("--T0",            type=int,   default=T0_DEFAULT,
                    help=f"Training frames (default: {T0_DEFAULT})")
    ap.add_argument("--K",             type=int,   default=None,
                    help="Fix number of regions (default: auto via Calinski-Harabasz)")
    ap.add_argument("--k_min",         type=int,   default=K_MIN,
                    help=f"Min K to try (default: {K_MIN})")
    ap.add_argument("--k_max",         type=int,   default=K_MAX,
                    help=f"Max K to try (default: {K_MAX})")
    ap.add_argument("--gamma_l",       type=float, default=GAMMA_L,
                    help=f"σ-multiplier for luma/FD confidence interval (default: {GAMMA_L})")
    ap.add_argument("--gamma_g",       type=float, default=GAMMA_G,
                    help=f"σ-multiplier for gradient confidence interval (default: {GAMMA_G})")
    ap.add_argument("--gamma_l_thresh",type=int,   default=GAMMA_L_THRESH,
                    help=f"Γl: min outlier regions for displacement alert (default: {GAMMA_L_THRESH})")
    ap.add_argument("--use_fd",        action="store_true",
                    help="Use frame-difference d_k instead of luma l_k for displacement")
    ap.add_argument("--min_px",        type=int,   default=MIN_REGION_PX,
                    help=f"Min pixels per region after cleanup (default: {MIN_REGION_PX})")
    ap.add_argument("--scale",         type=float, default=DISPLAY_SCALE,
                    help="Display scale (default: 1.0)")
    args = ap.parse_args()

    run(
        source         = args.source,
        T0             = args.T0,
        k_min          = args.k_min,
        k_max          = args.k_max,
        fixed_k        = args.K,
        gamma_l        = args.gamma_l,
        gamma_g        = args.gamma_g,
        gamma_l_thresh = args.gamma_l_thresh,
        use_fd         = args.use_fd,
        min_px         = args.min_px,
        display_scale  = args.scale,
    )
