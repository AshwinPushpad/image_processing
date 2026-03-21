import cv2
import numpy as np
from scipy.spatial.distance import cosine
from skimage.feature import hog
from scipy.stats import entropy
from skimage import color
from skimage import data
import matplotlib.pyplot as plt
from PIL import Image


class ReferencingHog:
    def __init__(self):
        self.ref_frame = None
        self.ref_hog = None
        self.ref_grad = None
        self.ref_var = None

        self.OBSTRUCT_THRESH = 0.08  # gradient drops to <8% of reference
        self.DEFOCUS_THRESH = 0.30  # bin variance drops to <30% of reference
        self.SCENE_THRESH = 0.45  # cosine distance > 0.45 = different scene

    def analyze_hog(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # gray = (gray * 255).astype("uint8")  # ✅ FIX

        print(gray.shape)
        image_gray = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)[1]

        # th2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        #                            cv2.THRESH_BINARY, 11, 2)
        # cv2.ADAPTIVE_THRESH_GAUSSIAN_C

        features, hog_image = hog(image_gray, orientations=9, pixels_per_cell=(8, 8),
                                  cells_per_block=(2, 2), visualize=True)

        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(image_gray, cmap='gray')
        plt.title('Input image')

        plt.subplot(1, 2, 2)
        plt.imshow(hog_image, cmap='gray')
        plt.title('HOG features')
        plt.show()
        return hog_image

    def extract_hog(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 64))  # fixed size
        feature, frame = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                             cells_per_block=(2, 2), block_norm='L2-Hys', visualize=True)
        return feature, frame

    def mean_gradient_magnitude(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        return np.mean(mag)

    def hog_bin_variance(self, hog_vec):
        # reshape into per-cell histograms and measure flatness
        bins = hog_vec.reshape(-1, 9)
        return np.mean(np.var(bins, axis=1))

    def analyze_hog2(self, frame):
        if self.ref_frame is None:
            self.ref_frame = frame
            self.ref_hog = self.extract_hog(self.ref_frame)
            self.ref_grad = self.mean_gradient_magnitude(self.ref_frame)
            self.ref_var = self.hog_bin_variance(self.ref_hog)

        curr_hog, hog_frame = self.extract_hog(frame)
        curr_grad = self.mean_gradient_magnitude(frame)
        curr_var = self.hog_bin_variance(curr_hog)
        cos_dist = cosine(self.ref_hog, curr_hog)

        grad_ratio = curr_grad / (self.ref_grad + 1e-6)
        var_ratio = curr_var / (self.ref_var + 1e-6)

        if grad_ratio < self.OBSTRUCT_THRESH:
            print("ALERT: Obstruction detected")
        elif var_ratio < self.DEFOCUS_THRESH:
            print("ALERT: Defocus/blur detected")
        elif cos_dist > self.SCENE_THRESH:
            print("ALERT: Scene change detected")
        else:
            print("Normal")
        return grad_ratio, cos_dist, var_ratio, hog_frame


class NonReferencingHog:
    def __init__(self):
        # ---- Thresholds (tune these on your camera) ----
        self.MAG_OBSTRUCT = 5.0  # mean gradient below this → obstructed
        self.VAR_DEFOCUS = 0.005  # bin variance below this → defocused
        self.ENT_DEFOCUS = 2.5  # entropy ABOVE this with low var → defocused
        self.ALERT_WINDOW = 15  # frames before firing alert (debounce)
        self.counts = {"obstruct": 0, "defocus": 0}
        self.frame_count = 0

    def extract_hog_vec(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.threshold(gray, 126, 255, cv2.THRESH_BINARY)[1]
        if self.frame_count == 5:
            self.frame_count = 0

        cv2.imwrite(
            f"C:\\Users\\user\\Projects\\Logiscan\\logiscan-ivms-streams\\tmp\\snapshots\\gray_{self.frame_count}.jpg",
            gray)

        self.frame_count += 1
        # gray = cv2.resize(gray, (128, 64))
        feature, frame = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                             cells_per_block=(2, 2), block_norm='L2-Hys', visualize=True)
        return feature, frame

    @staticmethod
    def mean_gradient_magnitude(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        return np.mean(np.sqrt(gx ** 2 + gy ** 2))

    @staticmethod
    def hog_entropy(hog_vec):
        # reshape into per-cell histograms, compute mean entropy across cells
        cells = hog_vec.reshape(-1, 9)
        # normalize each row so it sums to 1 (probability dist)
        cells = cells / (cells.sum(axis=1, keepdims=True) + 1e-8)
        return np.mean([entropy(row + 1e-8) for row in cells])

    @staticmethod
    def hog_bin_variance(hog_vec):
        cells = hog_vec.reshape(-1, 9)
        return np.mean(np.var(cells, axis=1))

    def analyze_hog(self, frame):
        hog_vec, hog_frame = self.extract_hog_vec(frame)
        mean_mag = self.mean_gradient_magnitude(frame)
        bin_var = self.hog_bin_variance(hog_vec)
        hog_ent = self.hog_entropy(hog_vec)
        print(self.counts)

        if mean_mag < self.MAG_OBSTRUCT:
            print("ALERT: Obstruction detected")
            self.counts["obstruct"] += 1
            self.counts["defocus"] = 0
        elif bin_var < self.VAR_DEFOCUS and hog_ent > self.ENT_DEFOCUS:
            self.counts["defocus"] += 1
            self.counts["obstruct"] = 0
        else:
            self.counts = {"obstruct": 0, "defocus": 0}  # reset on clean frame

        if self.counts["obstruct"] >= self.ALERT_WINDOW:
            print("ALERT: Camera obstructed")
        elif self.counts["defocus"] >= self.ALERT_WINDOW:
            print("ALERT: Camera defocused / blurred")
        else:
            print(f"OK  | mag={mean_mag:.1f}  var={bin_var:.4f}  ent={hog_ent:.2f}")

        return mean_mag, bin_var, hog_ent, hog_frame


class NoHog:
    def __init__(self):
        self.frame_count = 0

    def detect_obstruction_std(self, frame, threshold=12.0):
        """Simplest. Fails on dark rooms / uniform scenes."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return np.std(gray) < threshold

    def detect_obstruction_laplacian(self, frame, threshold=80.0):
        """Best single metric. Measures sharpness via 2nd derivative."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return lap.var() < threshold

    def detect_obstruction_dct(self, frame, threshold=0.92):
        """Frequency domain. High ratio = energy stuck in DC component."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_f = np.float32(gray)
        dct = cv2.dct(gray_f)
        low_freq = np.abs(dct[:8, :8]).sum()
        total = np.abs(dct).sum() + 1e-8
        return (low_freq / total) > threshold

    def detect_obstruction_combined(self, frame, lap_thresh=80.0, std_thresh=12.0):
        """Most robust. Both must fail — kills false positives."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lap_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        std_score = np.std(gray)
        if self.frame_count == 5:
            self.frame_count = 0

        cv2.imwrite(
            f"C:\\Users\\user\\Projects\\Logiscan\\logiscan-ivms-streams\\tmp\\snapshots\\gray_{self.frame_count}.jpg",
            gray)
        self.frame_count += 1
        return f"lap:{lap_score:.2f}, std:{std_score:.2f}"
        # return (lap_score < lap_thresh) and (std_score < std_thresh)
