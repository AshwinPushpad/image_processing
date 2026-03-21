import argparse
import time
import cv2

from scripts.HOG import NoHog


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
            for rate in range(drop_rate):
                ret = cap.grab()

            ret, frame = cap.read()

            if not ret or frame is None:
                print("[WARN] Frame grab failed — retrying...")
                time.sleep(0.05)
                continue


            yield frame

            # cv2.imshow(win_name, frame)

            # key = cv2.waitKey(1) & 0xFF
            # if key == ord('s'):
            #     print("[Capture] Snapshot saved]")
            # if key == ord('q'):
            #     print("[Exit] Quiting Play")
            #     break
            # if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
            #     break

    except KeyboardInterrupt:
        print("[Exit] Playback Interrupted")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Low-Frequency Uniformity Obstruction Detector")
    parser.add_argument("--source", default=0, help="Camera index or stream URL (default: 0)")
    args = parser.parse_args()

    # from scripts.HOG import NonReferencingHog, NoHog
    # hog = NoHog()

    from scripts.obstruction_detector import ObstructionDetector, is_obstructed, tile_histogram_score
    frame_count = 0
    ref_frame = None
    detector = ObstructionDetector().run
    # detector = NoHog().detect_obstruction_combined

    for frame in play_vid(src=args.source):
        if ref_frame is None:
            ref_frame = frame
            continue

        hog_frame = detector(frame)
        # print(hog_frame)

        if frame_count == 5:
            frame_count = 0

        # cv2.imwrite(
        #     f"C:\\Users\\user\\Projects\\Logiscan\\logiscan-ivms-streams\\tmp\\snapshots\\{frame_count}.jpg",
        #     frame)
        cv2.imwrite(
            f"C:\\Users\\user\\Projects\\Logiscan\\logiscan-ivms-streams\\tmp\\snapshots\\{frame_count}.jpg",
            frame)
        frame_count += 1

        # cv2.putText(
        #     frame,
        #     str(hog_frame),
        #     (10, 30),
        #     cv2.FONT_HERSHEY_SIMPLEX,
        #     1,
        #     (255, 0, 0),
        #     1,
        #     cv2.LINE_AA
        # )
        # cv2.imshow("Frame", frame)
        # cv2.waitKey(1)