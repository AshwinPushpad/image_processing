import numpy as np
import cv2
import argparse
import sys


def parse_source(source: str):
    """
    Converts source argument into either:
    - int (for webcam index)
    - str (for file path)
    """
    if source.isdigit():
        return int(source)
    return source


def scharr_magnitude(frame):
    """
    Apply Scharr filter and return gradient magnitude image.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    grad_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
    grad_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)

    magnitude = cv2.magnitude(grad_x, grad_y)

    # Normalize to 0–255 for display
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude.astype("uint8")


def tenengrad(frame, ksize=3):
    """
    Tenengrad focus measure visualization.
    Returns gradient magnitude image.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)

    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    # Normalize for display
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

    return magnitude.astype("uint8")


def tenengrad_score(frame, ksize=3):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    return np.mean(gx ** 2 + gy ** 2)


def sobel_edges(frame, ksize=3):
    """
    Sobel magnitude visualization.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    print(grad_x)
    magnitude = cv2.magnitude(grad_x, grad_y)

    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

    return magnitude.astype("uint8")


def laplacian_of_gaussian(frame, ksize=3, sigma=1.0):
    """
    Laplacian of Gaussian (LoG) edge detection.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # blurred = cv2.GaussianBlur(gray, (0, 0), sigma)

    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)

    abs_lap = np.absolute(lap)

    abs_lap = cv2.normalize(abs_lap, None, 0, 255, cv2.NORM_MINMAX)

    return abs_lap.astype("uint8")


def main():
    parser = argparse.ArgumentParser(description="Play Scharr filtered video")
    parser.add_argument(
        "--source",
        required=True,
        help="Video file path or camera index (e.g., 0)"
    )

    args = parser.parse_args()
    source = parse_source(args.source)

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open source {args.source}")
        sys.exit(1)

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        scharr_frame = scharr_magnitude(frame)
        sobel_frame = sobel_edges(frame)
        tengrd_frame = tenengrad(frame)
        # log_frame = laplacian_of_gaussian(frame)

        cv2.imshow("Scharr Filtered Video", scharr_frame)
        cv2.imshow("Tenengrad Filtered Video", tengrd_frame)
        cv2.imshow("Sobel Filtered Video", sobel_frame)
        # cv2.imshow("LoG Filtered Video", log_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
