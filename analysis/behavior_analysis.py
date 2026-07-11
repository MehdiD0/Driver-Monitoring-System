import time
from enum import Enum


class DriverState(Enum):
    NORMAL = "Normal"
    FACE_NOT_DETECTED = "Face Not Detected"
    DISTRACTED_LOOKING_AWAY = "Looking Away"
    DISTRACTED_PHONE = "Phone Detected"
    DROWSY = "Drowsy"


class BehaviorAnalyzer:

    # Risk levels mapped to driver states
    RISK_LEVELS = {
        DriverState.NORMAL: "low",
        DriverState.FACE_NOT_DETECTED: "medium",
        DriverState.DISTRACTED_LOOKING_AWAY: "medium",
        DriverState.DISTRACTED_PHONE: "high",
        DriverState.DROWSY: "high",
    }

    def __init__(self, state_change_frames=3):
        self.state_change_frames = state_change_frames

        # State tracking
        self._current_state = DriverState.NORMAL
        self._pending_state = DriverState.NORMAL
        self._pending_count = 0
        self._state_start_time = time.time()
        self._state_history = []  # List of (state, timestamp) tuples

    def analyze(self, face_result, eye_result, phone_result):

        # Determine raw state from detections (priority: DROWSY > PHONE > LOOKING_AWAY > FACE_NOT_DETECTED > NORMAL)
        raw_state = self._determine_raw_state(face_result, eye_result, phone_result)

        # Debounce: require consecutive frames before changing state
        self._update_state(raw_state)

        # Compute how long we've been in this state
        duration = round(time.time() - self._state_start_time, 1)

        # Generate details string
        details = self._generate_details(face_result, eye_result, phone_result)

        return {
            "state": self._current_state,
            "risk_level": self.RISK_LEVELS[self._current_state],
            "details": details,
            "duration": duration,
        }

    def _determine_raw_state(self, face_result, eye_result, phone_result):

        # Check drowsiness (highest priority — safety critical)
        if eye_result is not None and eye_result.get("drowsy", False):
            return DriverState.DROWSY

        # Check phone usage
        if phone_result is not None and phone_result.get("phone_detected", False):
            return DriverState.DISTRACTED_PHONE

        # Check if looking away
        if face_result is not None and face_result.get("looking_away", False):
            return DriverState.DISTRACTED_LOOKING_AWAY

        # Check if face is not detected at all
        if face_result is None or not face_result.get("face_detected", False):
            return DriverState.FACE_NOT_DETECTED

        return DriverState.NORMAL

    def _update_state(self, raw_state):
        
        if raw_state == self._current_state:
            # Already in this state — reset pending
            self._pending_state = raw_state
            self._pending_count = 0
            return

        if raw_state == self._pending_state:
            # Same pending state — increment counter
            self._pending_count += 1
        else:
            # New pending state — reset
            self._pending_state = raw_state
            self._pending_count = 1

        # Transition if debounce threshold reached
        if self._pending_count >= self.state_change_frames:
            # Log the state change
            self._state_history.append((self._current_state, time.time()))
            if len(self._state_history) > 100:
                self._state_history = self._state_history[-50:]  # Keep last 50

            self._current_state = raw_state
            self._state_start_time = time.time()
            self._pending_count = 0

    def _generate_details(self, face_result, eye_result, phone_result):
        """Generate a human-readable detail string about the current state."""
        state = self._current_state

        if state == DriverState.NORMAL:
            return "Driver is alert and attentive."

        elif state == DriverState.DROWSY:
            frames = eye_result.get("closed_frames", 0) if eye_result else 0
            ear = eye_result.get("ear", 0) if eye_result else 0
            return f"Drowsiness detected! EAR: {ear:.3f}, eyes closed for {frames} frames."

        elif state == DriverState.DISTRACTED_PHONE:
            conf = phone_result.get("confidence", 0) if phone_result else 0
            return f"Phone usage detected! Confidence: {conf:.0%}."

        elif state == DriverState.DISTRACTED_LOOKING_AWAY:
            yaw = face_result.get("yaw", 0) if face_result else 0
            pitch = face_result.get("pitch", 0) if face_result else 0
            return f"Driver looking away! Yaw: {yaw:.1f}°, Pitch: {pitch:.1f}°."

        elif state == DriverState.FACE_NOT_DETECTED:
            return "No face detected — driver may have left seat or camera is obstructed."

        return ""

    @property
    def current_state(self):
        """Get the current driver state."""
        return self._current_state

    @property
    def state_history(self):
        """Get the state change history."""
        return self._state_history.copy()
