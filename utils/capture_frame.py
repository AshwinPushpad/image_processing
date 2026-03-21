import os
from datetime import datetime

import cv2


def capture_frame(frame):
    capture_dir = 'captured_frames'
    os.makedirs(capture_dir, exist_ok=True)  # create folder if not exists

    f_name = os.path.join(
        capture_dir,
        datetime.now().strftime('%Y%m%d_%H%M%S') + ".jpg"
    )

    cv2.imwrite(f_name, frame)
