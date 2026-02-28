"""
run_webcam.py – Standalone continuous webcam detection script.
Run:  python run_webcam.py
Press 'q' to quit.
"""

import cv2
from detector import HumanRobotDetector


def main():
    detector = HumanRobotDetector(model_size="n", conf_threshold=0.35)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    print("VisionX Webcam Mode — Press 'q' to quit.")
    fps_counter = 0
    t0 = cv2.getTickCount()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ann, dets = detector.detect(frame)
        stats = detector.summary_stats(dets)

        # FPS overlay
        fps_counter += 1
        elapsed = (cv2.getTickCount() - t0) / cv2.getTickFrequency()
        fps = fps_counter / elapsed if elapsed > 0 else 0

        cv2.putText(
            ann, f"FPS: {fps:.1f}  |  Humans: {stats['humans']}  Robots: {stats['robots']}",
            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 212, 255), 2, cv2.LINE_AA
        )

        cv2.imshow("VisionX — Human vs Robot Detector  [q to quit]", ann)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
