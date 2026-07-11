import time
import threading

import cv2
import numpy as np

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

# Fallback to Windows beep if pygame is not available
try:
    import winsound
    WINSOUND_AVAILABLE = True
except ImportError:
    WINSOUND_AVAILABLE = False

import sys
sys.path.append("..")
from analysis.behavior_analysis import DriverState


class AlertSystem:

    # Color scheme for different risk levels (BGR format for OpenCV)
    COLORS = {
        "low": (0, 200, 0),        # Green
        "medium": (0, 200, 255),    # Yellow/Orange
        "high": (0, 0, 255),        # Red
    }

    # Status bar background colors with transparency (BGR)
    STATUS_BG = {
        "low": (20, 60, 20),        # Dark green
        "medium": (20, 50, 80),     # Dark orange
        "high": (30, 20, 80),       # Dark red
    }

    def __init__(self, alert_cooldown=3.0, sound_enabled=True):

        self.alert_cooldown = alert_cooldown
        self.sound_enabled = sound_enabled
        self._last_alert_time = 0
        self._alert_active = False

        # Initialize audio system
        if self.sound_enabled and PYGAME_AVAILABLE:
            try:
                pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
                self._audio_initialized = True
                # Generate alert sounds programmatically (no external files needed)
                self._warning_sound = self._generate_tone(frequency=800, duration_ms=300)
                self._danger_sound = self._generate_tone(frequency=1200, duration_ms=500)
            except Exception:
                self._audio_initialized = False
        else:
            self._audio_initialized = False

    def _generate_tone(self, frequency=800, duration_ms=300, volume=0.5):

        if not PYGAME_AVAILABLE:
            return None

        sample_rate = 44100
        n_samples = int(sample_rate * duration_ms / 1000)
        t = np.linspace(0, duration_ms / 1000, n_samples, endpoint=False)
        wave = np.sin(2 * np.pi * frequency * t) * volume * 32767
        wave = wave.astype(np.int16)

        # Pygame expects a 2D array for mono
        sound_array = np.column_stack([wave])  # Mono
        sound = pygame.sndarray.make_sound(sound_array)
        return sound

    def update(self, frame, analysis_result):

        state = analysis_result["state"]
        risk_level = analysis_result["risk_level"]
        details = analysis_result["details"]
        duration = analysis_result["duration"]

        # Visual alerts (always active)
        frame = self._draw_status_bar(frame, state, risk_level, details, duration)
        frame = self._draw_border(frame, risk_level)

        # Audio alerts (with cooldown)
        if risk_level in ("medium", "high"):
            self._trigger_audio_alert(risk_level)

        return frame

    def _draw_status_bar(self, frame, state, risk_level, details, duration):

        h, w, _ = frame.shape
        bar_height = 80

        # Create semi-transparent overlay
        overlay = frame.copy()
        bg_color = self.STATUS_BG[risk_level]
        cv2.rectangle(overlay, (0, 0), (w, bar_height), bg_color, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # State label
        color = self.COLORS[risk_level]
        state_text = f"State: {state.value}"
        cv2.putText(frame, state_text, (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

        # Detail text
        cv2.putText(frame, details, (15, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        # Duration in state
        duration_text = f"Duration: {duration:.1f}s"
        text_size, _ = cv2.getTextSize(duration_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(frame, duration_text, (w - text_size[0] - 15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        # Risk level indicator
        risk_text = f"Risk: {risk_level.upper()}"
        text_size, _ = cv2.getTextSize(risk_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(frame, risk_text, (w - text_size[0] - 15, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        return frame

    def _draw_border(self, frame, risk_level):

        if risk_level == "low":
            return frame

        h, w, _ = frame.shape
        color = self.COLORS[risk_level]
        thickness = 6 if risk_level == "high" else 3

        # Pulsing effect for high risk (alternate thickness)
        if risk_level == "high":
            pulse = int(time.time() * 4) % 2  # Pulse at ~4 Hz
            thickness = 8 if pulse else 4

        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, thickness)

        return frame

    def _trigger_audio_alert(self, risk_level):

        current_time = time.time()
        if current_time - self._last_alert_time < self.alert_cooldown:
            return  # Still in cooldown

        self._last_alert_time = current_time

        # Play in a separate thread to avoid blocking the video loop
        thread = threading.Thread(target=self._play_sound, args=(risk_level,), daemon=True)
        thread.start()

    def _play_sound(self, risk_level):

        if self._audio_initialized:
            try:
                if risk_level == "high" and self._danger_sound:
                    self._danger_sound.play()
                elif risk_level == "medium" and self._warning_sound:
                    self._warning_sound.play()
            except Exception:
                # Fall back to winsound
                self._play_winsound(risk_level)
        elif WINSOUND_AVAILABLE:
            self._play_winsound(risk_level)

    def _play_winsound(self, risk_level):

        try:
            if risk_level == "high":
                winsound.Beep(1200, 500)  # Higher pitch, longer
            else:
                winsound.Beep(800, 300)   # Lower pitch, shorter
        except Exception:
            pass  # Silently fail if audio isn't available at all

    def release(self):

        if self._audio_initialized:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
