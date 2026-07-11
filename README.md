# 🚗 Driver Monitoring System

> A real-time driver safety system that detects drowsiness, distraction, and phone usage using computer vision — all from a standard webcam.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-orange)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📋 Overview

The **Driver Monitoring System** is a modular, real-time computer vision pipeline that monitors a driver's behavior through a webcam. It detects three key danger signals:

- 😴 **Drowsiness** — tracks Eye Aspect Ratio (EAR) over consecutive frames
- 👀 **Head Pose Distraction** — measures yaw & pitch deviation from a personalized baseline
- 📱 **Phone Usage** — runs YOLOv8 object detection to spot phones in the driver's hand

When dangerous behavior is detected, the system triggers **visual alerts** (colored border, HUD overlay) and **audio alerts** (generated tones via pygame).

---

## ✨ Features

| Feature | Details |
|---|---|
| 😴 Drowsiness Detection | Eye Aspect Ratio (EAR) computed from MediaPipe face mesh landmarks |
| 🔄 Head Pose Estimation | 3D PnP solving with OpenCV using 6 facial anchor points |
| 📱 Phone Detection | YOLOv8n inference on every frame (COCO class 67 — "cell phone") |
| 🎯 Auto-Calibration | Collects 30-frame baseline per driver — robust to different face shapes |
| 🧠 Behavior State Machine | Debounced state transitions: Normal → Drowsy / Looking Away / Phone In Use |
| 🔔 Multi-level Alerts | Green / Yellow / Red HUD + pulsing border + audio tones with cooldown |
| ⚡ Real-time | Runs at full camera FPS with on-screen FPS counter |

---

## 🏗️ Project Structure

```
driver_monitoring_system/
│
├── main.py                      # Entry point — wires all components together
│
├── detection/
│   ├── face_detector.py         # MediaPipe face landmarker + head pose (PnP)
│   ├── eye_detector.py          # EAR-based drowsiness detection
│   └── phone_detector.py        # YOLOv8 phone detection
│
├── analysis/
│   └── behavior_analysis.py     # State machine — maps detections → driver state
│
├── alerts/
│   └── alert_system.py          # HUD overlay + audio alerts (pygame / winsound)
│
├── face_landmarker.task         # MediaPipe face landmark model (binary)
├── yolov8n.pt                   # YOLOv8 nano weights
└── requirements.txt
```

---

## 🧠 How It Works

```
Webcam Frame
     │
     ├──► FaceDetector     → face_detected, landmarks, yaw, pitch, looking_away
     ├──► EyeDetector      → EAR, eyes_closed, drowsy
     └──► PhoneDetector    → phone_detected, confidence, bounding box
                │
                ▼
         BehaviorAnalyzer  → driver state + risk level (low / medium / high)
                │
                ▼
          AlertSystem      → HUD overlay + audio alert
                │
                ▼
         cv2.imshow()      → Display
```

### Driver States (priority order)
1. 🔴 **DROWSY** — Eyes closed for ≥ 15 consecutive frames
2. 🔴 **DISTRACTED_PHONE** — Phone detected with ≥ 50% confidence
3. 🟡 **DISTRACTED_LOOKING_AWAY** — Head yaw > 30° or pitch > 25° from baseline
4. 🟡 **FACE_NOT_DETECTED** — No face visible
5. 🟢 **NORMAL** — Driver is alert and attentive

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- A webcam

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/driver-monitoring-system.git
cd driver-monitoring-system
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download model files

The following files are required but **not included** in the repo due to size:

| File | Source | Size |
|---|---|---|
| `face_landmarker.task` | [MediaPipe Models](https://developers.google.com/mediapipe/solutions/vision/face_landmarker#models) | ~3.6 MB |
| `yolov8n.pt` | Auto-downloaded by Ultralytics on first run | ~6.5 MB |

Place `face_landmarker.task` in the project root.

### 4. Run

```bash
python main.py
```

### Controls

| Key | Action |
|---|---|
| `q` | Quit |
| `c` | Recalibrate head pose baseline |

---

## ⚙️ Configuration

All thresholds can be tuned in `main.py`:

```python
FaceDetector(
    yaw_threshold=30,       # Degrees before "looking away" triggers
    pitch_threshold=25,
)

EyeDetector(
    ear_threshold=0.22,               # EAR below this = eyes closed
    consecutive_frames_threshold=15,  # Frames before drowsy alert
)

PhoneDetector(
    confidence_threshold=0.5,  # YOLO detection confidence cutoff
)

AlertSystem(
    alert_cooldown=3.0,   # Seconds between audio alerts
    sound_enabled=True,
)
```

---

## 📦 Requirements

```
opencv-python>=4.8.0
mediapipe>=0.10.0
numpy>=1.24.0
ultralytics>=8.0.0
pygame>=2.5.0
```

---

## 🔮 Possible Future Improvements

- [ ] Yawning detection using mouth aspect ratio (MAR)
- [ ] Seatbelt detection
- [ ] Session logging with timestamped event history
- [ ] Flutter mobile app integration for remote monitoring
- [ ] ONNX export for edge deployment (Raspberry Pi / Jetson)

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Google MediaPipe](https://mediapipe.dev/) — Face Landmarker model
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — Object detection
- [OpenCV](https://opencv.org/) — Computer vision backbone
