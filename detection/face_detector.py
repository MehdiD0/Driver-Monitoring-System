import time

import cv2
import numpy as np
import mediapipe as mp

# Tasks API imports
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


class FaceDetector:

    # 3D model points for head pose estimation (generic face model)
    MODEL_POINTS = np.array([
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),      # Chin
        (-225.0, 170.0, -135.0),   # Left eye left corner
        (225.0, 170.0, -135.0),    # Right eye right corner
        (-150.0, -150.0, -125.0),  # Left mouth corner
        (150.0, -150.0, -125.0),   # Right mouth corner
    ], dtype=np.float64)

    # Corresponding MediaPipe Face Mesh landmark indices
    LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]

    def __init__(
        self,
        model_path: str = "face_landmarker.task",
        yaw_threshold: float = 30.0,
        pitch_threshold: float = 25.0,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):

        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold

        # Calibration state — safe defaults before calibrate() is called
        self._baseline_yaw = 0.0
        self._baseline_pitch = 0.0
        self._calibrated = False
        self._calibration_samples = []
        self._calibration_target = 0

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)

        # Used to generate monotonically increasing timestamps in ms
        self._start_time_ms = int(time.time() * 1000)

    def calibrate(self, frames: int = 30):

        self._calibration_samples = []
        self._calibration_target = frames
        self._calibrated = False
        self._baseline_yaw = 0.0
        self._baseline_pitch = 0.0

    def _update_calibration(self, yaw: float, pitch: float):

        # Not currently calibrating
        if self._calibrated or self._calibration_target == 0:
            return

        self._calibration_samples.append((yaw, pitch))

        if len(self._calibration_samples) >= self._calibration_target:
            yaws = [s[0] for s in self._calibration_samples]
            pitches = [s[1] for s in self._calibration_samples]
            self._baseline_yaw = sum(yaws) / len(yaws)
            self._baseline_pitch = sum(pitches) / len(pitches)
            self._calibrated = True
            self._calibration_samples = []
            print(
                f"[✓] Calibration done — "
                f"baseline yaw={self._baseline_yaw:.1f}°, "
                f"pitch={self._baseline_pitch:.1f}°"
            )

    def detect(self, frame: np.ndarray) -> dict:

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int(time.time() * 1000) - self._start_time_ms
        results = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if not results.face_landmarks:
            return {
                "face_detected": False,
                "landmarks": None,
                "yaw": 0.0,
                "pitch": 0.0,
                "looking_away": False,
                "calibrated": self._calibrated,
            }

        landmarks = results.face_landmarks[0]
        yaw, pitch = self._estimate_head_pose(landmarks, frame.shape)

        # Always update calibration BEFORE checking looking_away
        self._update_calibration(yaw, pitch)

        # Never flag distraction while calibration is still collecting samples
        if not self._calibrated:
            looking_away = False
        else:
            yaw_deviation = abs(yaw - self._baseline_yaw)
            pitch_deviation = abs(pitch - self._baseline_pitch)
            looking_away = (
                yaw_deviation > self.yaw_threshold
                or pitch_deviation > self.pitch_threshold
            )

        return {
            "face_detected": True,
            "landmarks": landmarks,
            "yaw": yaw,
            "pitch": pitch,
            "looking_away": looking_away,
            "calibrated": self._calibrated,
        }

    def _estimate_head_pose(self, landmarks: list, frame_shape: tuple) -> tuple[float, float]:

        h, w, _ = frame_shape

        image_points = np.array([
            (landmarks[idx].x * w, landmarks[idx].y * h)
            for idx in self.LANDMARK_INDICES
        ], dtype=np.float64)

        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype=np.float64)

        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, _ = cv2.solvePnP(
            self.MODEL_POINTS,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return 0.0, 0.0

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)

        return round(angles[1], 2), round(angles[0], 2)  # yaw, pitch

    def draw_landmarks(self, frame: np.ndarray, landmarks: list | None) -> np.ndarray:

        if landmarks is None:
            return frame

        h, w, _ = frame.shape
        for idx in self.LANDMARK_INDICES:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

        return frame

    def release(self):
        self.landmarker.close()