import numpy as np


class EyeDetector:

    # MediaPipe Face Mesh landmark indices for left and right eyes
    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

    def __init__(self, ear_threshold=0.22, consecutive_frames_threshold=15):
        self.ear_threshold = ear_threshold
        self.consecutive_frames_threshold = consecutive_frames_threshold
        self._closed_frame_count = 0

    def detect(self, landmarks):
        if landmarks is None:
            # No face detected — reset counter, don't assume drowsy
            self._closed_frame_count = 0
            return {
                "ear": 0.0,
                "eyes_closed": False,
                "drowsy": False,
                "closed_frames": 0,
            }

        # Compute EAR for each eye
        left_ear = self._compute_ear(landmarks, self.LEFT_EYE_INDICES)
        right_ear = self._compute_ear(landmarks, self.RIGHT_EYE_INDICES)
        avg_ear = (left_ear + right_ear) / 2.0

        # Check if eyes are closed this frame
        eyes_closed = avg_ear < self.ear_threshold

        if eyes_closed:
            self._closed_frame_count += 1
        else:
            self._closed_frame_count = 0

        # Drowsy = eyes closed for a sustained period (not just a blink)
        drowsy = self._closed_frame_count >= self.consecutive_frames_threshold

        return {
            "ear": round(avg_ear, 4),
            "eyes_closed": eyes_closed,
            "drowsy": drowsy,
            "closed_frames": self._closed_frame_count,
        }

    def _compute_ear(self, landmarks, eye_indices):
        
        # Extract (x, y) coordinates for the 6 eye landmarks
        points = []
        for idx in eye_indices:
            lm = landmarks[idx]
            points.append(np.array([lm.x, lm.y]))

        p1, p2, p3, p4, p5, p6 = points

        # Vertical distances
        vertical_1 = np.linalg.norm(p2 - p6)
        vertical_2 = np.linalg.norm(p3 - p5)

        # Horizontal distance
        horizontal = np.linalg.norm(p1 - p4)

        if horizontal == 0:
            return 0.0

        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear

    def reset(self):
        """Reset the consecutive frame counter."""
        self._closed_frame_count = 0
