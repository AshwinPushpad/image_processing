import argparse
import os
import time
from datetime import datetime

import cv2


def capture_frame(frame):
    capture_dir = 'captured_frames'
    os.makedirs(capture_dir, exist_ok=True)   # create folder if not exists

    f_name = os.path.join(
        capture_dir,
        datetime.now().strftime('%Y%m%d_%H%M%S') + ".jpg"
    )

    cv2.imwrite(f_name, frame)

def play_vid(src):
    try:
        src = int(src)
    except (ValueError, TypeError):
        pass

    cap = cv2.VideoCapture(src)
    win_name = f'Stream'

    print(f"[INFO] Stream opened")
    print(f"[INSTRUCTIONS] Press q to quit.")
    print(f"[INSTRUCTIONS] Press s to take snapshot.", end="\n\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARN] Frame grab failed — retrying...")
                time.sleep(0.05)
                continue
            cv2.imshow(win_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                capture_frame(frame)
                print("[Capture] Snapshot saved]")
            if key == ord('q'):
                print("[Exit] Quiting Play")
                break
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    except KeyboardInterrupt:
        print("[Exit] Playback Interrupted")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Low-Frequency Uniformity Obstruction Detector")
    parser.add_argument("--source", default=0, help="Camera index or stream URL (default: 0)")
    args = parser.parse_args()

    play_vid(src=args.source)
