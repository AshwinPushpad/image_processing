import cv2
import numpy as np

def create_grid(self, frames: list, win_name="Grid", resize_to=None):
    processed = []
    for img in frames:
        if img is None:
            raise ValueError("One of the images is None")

        # Convert grayscale → BGR
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # Resize if needed
        if resize_to:
            img = cv2.resize(img, resize_to)

        processed.append(img)

    # Ensure all images same size
    h, w = processed[0].shape[:2]

    processed = [cv2.resize(img, (w, h)) for img in processed]

    # Stack
    top = np.hstack((processed[0], processed[1]))
    bottom = np.hstack((processed[2], processed[3]))
    grid = np.vstack((top, bottom))

    cv2.imshow(win_name, grid)
    cv2.waitKey(1)
