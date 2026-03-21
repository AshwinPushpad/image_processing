import argparse
import time
import cv2

from .capture_frame import capture_frame


def play_vid(src, drop_rate=0):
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
            for rate in range(1, drop_rate):
                ret = cap.grab()

            ret, frame = cap.read()

            if not ret or frame is None:
                print("[WARN] Frame grab failed — retrying...")
                time.sleep(0.05)
                continue


            yield frame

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

    while play_vid(src=args.source, drop_rate=5):
        pass
