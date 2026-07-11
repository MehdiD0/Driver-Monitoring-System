"""
Press 'q' to quit.
Press 'c' to recalibrate at any time.
"""

import sys
import time
import cv2

from detection.face_detector import FaceDetector
from detection.eye_detector import EyeDetector
from detection.phone_detector import PhoneDetector
from analysis.behavior_analysis import BehaviorAnalyzer
from alerts.alert_system import AlertSystem


def main():
    print("=" * 50)
    print("  Driver Monitoring System")
    print("=" * 50)
    print("Initializing detectors...")

    # --- Initialize all components ---
    face_detector = FaceDetector(
        model_path="face_landmarker.task",
        yaw_threshold=30,
        pitch_threshold=25,
    )
    print("  [✓] Face detector ready")

    eye_detector = EyeDetector(
        ear_threshold=0.22,
        consecutive_frames_threshold=15,
    )
    print("  [✓] Eye detector ready")

    phone_detector = PhoneDetector(
        model_path="yolov8n.pt",
        confidence_threshold=0.5,
    )
    print("  [✓] Phone detector ready")

    analyzer = BehaviorAnalyzer(
        state_change_frames=3,
    )
    print("  [✓] Behavior analyzer ready")

    alert_system = AlertSystem(
        alert_cooldown=3.0,
        sound_enabled=True,
    )
    print("  [✓] Alert system ready")

    # --- Open camera ---
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera. Check your webcam connection.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Kick off calibration — will silently collect next 30 frames
    face_detector.calibrate(frames=30)
    print("\n[INFO] Camera opened. Look at the camera — calibrating baseline...")
    print("[INFO] Press 'q' to quit, 'c' to recalibrate.\n")

    # FPS tracking
    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame from camera.")
                break

            # Mirror the frame (selfie mode)
            frame = cv2.flip(frame, 1)

            # ===== DETECTION LAYER =====

            # 1. Face detection + head pose
            face_result = face_detector.detect(frame)

            # 2. Eye detection (requires face landmarks)
            if face_result["face_detected"]:
                eye_result = eye_detector.detect(face_result["landmarks"])
            else:
                eye_result = eye_detector.detect(None)

            # 3. Phone detection
            phone_result = phone_detector.detect(frame)

            # ===== ANALYSIS LAYER =====
            analysis = analyzer.analyze(face_result, eye_result, phone_result)

            # ===== VISUALIZATION =====

            # Draw face landmarks
            if face_result["face_detected"]:
                frame = face_detector.draw_landmarks(frame, face_result["landmarks"])

            # Draw phone bounding box
            frame = phone_detector.draw_detection(frame, phone_result)

            # ===== ALERT LAYER =====
            frame = alert_system.update(frame, analysis)

            # ===== HUD OVERLAY =====
            if not face_result.get("calibrated", False):
                # Calibration banner
                cv2.putText(
                    frame, "Calibrating... look at camera",
                    (15, 120), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2, cv2.LINE_AA,
                )
            else:
                # Show live yaw/pitch deviation from baseline for debugging
                yaw = face_result["yaw"]
                pitch = face_result["pitch"]
                cv2.putText(
                    frame,
                    f"Yaw: {yaw:.1f}°  Pitch: {pitch:.1f}°",
                    (15, 120), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (200, 200, 200), 1, cv2.LINE_AA,
                )

            # Recalibrate hint
            cv2.putText(
                frame, "C: recalibrate",
                (15, frame.shape[0] - 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (150, 150, 150), 1, cv2.LINE_AA,
            )

            # ===== FPS COUNTER =====
            current_time = time.time()
            fps = 1.0 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
            prev_time = current_time

            cv2.putText(
                frame, f"FPS: {fps:.0f}",
                (15, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA,
            )

            # ===== DISPLAY =====
            cv2.imshow("Driver Monitoring System", frame)

            # Key handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("\n[INFO] Quitting...")
                break
            elif key == ord("c"):
                face_detector.calibrate(frames=30)
                print("[INFO] Recalibrating — look at the camera...")

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        face_detector.release()
        alert_system.release()
        print("[INFO] Resources released. Goodbye!")


if __name__ == "__main__":
    main()