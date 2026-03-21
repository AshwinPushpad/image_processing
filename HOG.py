import cv2
import numpy as np
from skimage.feature import hog
from scipy.spatial.distance import cosine

def extract_hog(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 64))  # fixed size
    fd = hog(gray, orientations=9, pixels_per_cell=(8,8),
             cells_per_block=(2,2), block_norm='L2-Hys')
    return fd

def mean_gradient_magnitude(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    mag = np.sqrt(gx**2 + gy**2)
    return np.mean(mag)

def hog_bin_variance(hog_vec):
    # reshape into per-cell histograms and measure flatness
    bins = hog_vec.reshape(-1, 9)
    return np.mean(np.var(bins, axis=1))


def main():
    from utils.player import play_vid

    # source = 'rtsp://admin:admin@192.168.1.2:554/rtsp/streaming?channel=01&subtype=1'
    source = 0
    cap = cv2.VideoCapture(source)  # or RTSP URL for IP camera
    ret, ref_frame = cap.read()
    ref_hog = extract_hog(ref_frame)
    ref_grad = mean_gradient_magnitude(ref_frame)
    ref_var  = hog_bin_variance(ref_hog)
    cv2.imshow('ref_frame', ref_frame)

    # --- Live detection loop ---
    OBSTRUCT_THRESH = 0.08   # gradient drops to <8% of reference
    DEFOCUS_THRESH  = 0.30   # bin variance drops to <30% of reference
    SCENE_THRESH    = 0.45   # cosine distance > 0.45 = different scene


    while frame:= play_vid(src=source, drop_rate=5):
        curr_hog  = extract_hog(frame)
        curr_grad = mean_gradient_magnitude(frame)
        curr_var  = hog_bin_variance(curr_hog)
        cos_dist  = cosine(ref_hog, curr_hog)

        grad_ratio = curr_grad / (ref_grad + 1e-6)
        var_ratio  = curr_var  / (ref_var  + 1e-6)
        print(cos_dist, grad_ratio, var_ratio)

        if grad_ratio < OBSTRUCT_THRESH:
            print("ALERT: Obstruction detected")
        elif var_ratio < DEFOCUS_THRESH:
            print("ALERT: Defocus/blur detected")
        elif cos_dist > SCENE_THRESH:
            print("ALERT: Scene change detected")
        else:
            print("Normal")

if __name__ == '__main__':
    main()