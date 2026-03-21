import cv2
import numpy as np
from collections import deque


class Detector:
    def __init__(self, w=320, h=240, calibration_frames=600, fix_threshold=600,
                 trigger_threshold=3, learning_rate=0.002):
        self.w, self.h = w, h
        self.total_pixels = w * h

        self.calibration_frames = calibration_frames
        self.fix_threshold = fix_threshold
        self.trigger_threshold = trigger_threshold

        self.bg_model = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
        self.bg_model.setNMixtures(4)
        self.bg_model.setVarInit(100)
        self.learning_rate = learning_rate

        self.frame_count = 0
        self.validation_count = 0
        self.normal_edge_count = 0
        self.tamper_active = False
        self.tamper_fixed = False

        self.edr_buffer = deque(maxlen=600)
        self.reference_edge_density = None

        self.TAMPER_MULT = 0.7
        self.CLEAR_MULT = 0.3
        self.MIN_EDGE_RATIO = 0.6
        self.RECOVERY_FRAMES = 60

    def _extract_edges(self, gray):
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=1)
        gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=1)
        magnitude = (np.abs(gx) + np.abs(gy)) / 2
        edges = np.zeros_like(magnitude, dtype=np.uint8)
        edges[magnitude >= 10] = 255
        return edges

    def _compute_threshold(self, edge_count):
        ratio = edge_count / self.total_pixels
        if ratio < 0.052:
            return 150 / (edge_count / 255 + 1e-6)
        elif ratio < 0.092:
            return 400 / (edge_count / 255 + 1e-6)
        return 1500 / (edge_count / 255 + 1e-6)

    def process(self, frame):
        self.frame_count += 1

        frame = cv2.resize(frame, (self.w, self.h))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        fg_mask = self.bg_model.apply(frame, learningRate=self.learning_rate)
        fg_mask = cv2.dilate(fg_mask, np.ones((5, 5)))

        bg = self.bg_model.getBackgroundImage()
        if bg is None or self.frame_count <= 1:
            return {"tamper": False, "status": "init"}

        bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)

        bg_edges = self._extract_edges(bg_gray)
        cur_edges = self._extract_edges(gray)

        bg_mask = (fg_mask != 255)
        bg_edges[~bg_mask] = 0
        cur_edges[~bg_mask] = 0

        bg_edge_count = np.sum(bg_edges == 255)
        cur_edge_count = np.sum(cur_edges == 255)

        common = np.sum((bg_edges == 255) & (cur_edges == 255))
        edr = 1.0 - (common / (bg_edge_count + 1))

        cur_density = cur_edge_count / self.total_pixels

        if self.frame_count <= self.calibration_frames:
            self.edr_buffer.append(edr)
            if self.frame_count == self.calibration_frames:
                self.reference_edge_density = cur_density
            return {
                "tamper": False,
                "status": "calibrating",
                "progress": self.frame_count / self.calibration_frames,
                "edr": edr
            }

        edge_ratio = cur_density / (self.reference_edge_density + 1e-6)
        scene_has_edges = edge_ratio > self.MIN_EDGE_RATIO

        if scene_has_edges:
            self.edr_buffer.append(edr)
            self.normal_edge_count += 1
        else:
            self.normal_edge_count = 0

        aedr = np.mean(self.edr_buffer) if len(self.edr_buffer) > 0 else edr
        threshold = self._compute_threshold(bg_edge_count)

        edr_anomaly = edr > (aedr + threshold * self.TAMPER_MULT)
        edge_loss = not scene_has_edges
        recovery = self.normal_edge_count >= self.RECOVERY_FRAMES

        if (edr_anomaly or edge_loss) and not recovery:
            self.validation_count = min(self.validation_count + 1, 100)
        elif edr < (aedr + threshold * self.CLEAR_MULT) and scene_has_edges:
            self.validation_count = max(self.validation_count - 1, 0)

        self.tamper_active = self.validation_count >= self.trigger_threshold

        if self.validation_count >= self.fix_threshold:
            self.tamper_fixed = True
        elif self.validation_count == 0 and recovery:
            self.tamper_fixed = False  # Allow recovery

        return {
            "tamper": self.tamper_active or self.tamper_fixed,
            "status": "active",
            "edr": edr,
            "aedr": aedr,
            "threshold": threshold,
            "edge_density": cur_density,
            "edge_ratio": edge_ratio,
            "validation": self.validation_count,
            "fixed": self.tamper_fixed,
            "recovery": recovery,
            "adapting": scene_has_edges
        }


def main(source=0):
    cap = cv2.VideoCapture(source)
    detector = Detector()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        result = detector.process(frame)

        if result["status"] == "calibrating":
            color = (255, 165, 0)
            status = f"CALIBRATING {result['progress'] * 100:.0f}%"
        else:
            color = (0, 0, 255) if result["tamper"] else (0, 255, 0)
            status = "TAMPER" if result["tamper"] else "NORMAL"
            if result.get("recovery"):
                status += " [RECOVERY]"

        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), color, 3)
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if result["status"] == "active":
            info = [
                f"EDR: {result['edr']:.3f}",
                f"AEDR: {result['aedr']:.3f}",
                f"EdgeR: {result['edge_ratio']:.2f}",
                f"Val: {result['validation']}",
                f"Adapt: {'Y' if result['adapting'] else 'N'}"
            ]
            for i, text in enumerate(info):
                cv2.putText(frame, text, (10, 60 + i * 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Tamper Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    source = "rtsp://admin:Sky%409836@192.168.1.64:554/Streaming/Channels/101"
    main(source)