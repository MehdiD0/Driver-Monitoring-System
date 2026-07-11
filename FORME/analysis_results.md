# Driver Monitoring Model — Project Analysis

## Project Tree (Current)

```
driver_monitoring_model/
├── detection/                # Layer 1: Raw detection from camera frames
│   ├── face_detector.py      # ⬜ Empty
│   ├── eye_detector.py       # ⬜ Empty
│   └── phone_detector.py     # ⬜ Empty
├── analysis/                 # Layer 2: Interpret detections over time
│   └── behavior_analysis.py  # ⬜ Empty
├── alerts/                   # Layer 3: Trigger warnings/alarms
│   └── alert_system.py       # ⬜ Empty
├── main.py                   # Entry point & camera loop — ⬜ Empty
├── requirements.txt          # Dependencies — ⬜ Empty
└── z_Architecture.pdf        # Your reference architecture diagram
```

> [!IMPORTANT]
> Every file is currently empty. The structure is solid — it follows a clean **3-layer pipeline** pattern. Below is exactly what to implement in each file.

---

## Data Flow Pipeline

```mermaid
graph LR
    A["📷 Camera Frame"] --> B["detection/\nface_detector"]
    A --> C["detection/\neye_detector"]
    A --> D["detection/\nphone_detector"]
    B --> E["analysis/\nbehavior_analysis"]
    C --> E
    D --> E
    E --> F["alerts/\nalert_system"]
    F --> G["🔊 Audio / Visual\nWarning"]
```

Each frame flows through **Detection → Analysis → Alert** in a single pass.

---

## File-by-File Breakdown

---

### 1. `requirements.txt`

**Purpose**: Pin all third-party dependencies.

```
opencv-python          # Camera capture + image display
mediapipe              # Face mesh (468 landmarks) — used by face & eye detectors
numpy                  # Array math for landmark distances
ultralytics            # YOLOv8 — used by phone detector
pygame                 # (Optional) Play alarm sound files
```

> [!TIP]
> `mediapipe` gives you face landmarks out of the box (eyes, mouth, head pose) — no custom model training needed for face/eye detection. Use `ultralytics` YOLOv8 only for phone detection since it requires object classification.

---

### 2. `detection/face_detector.py`

**Purpose**: Detect the driver's face and extract **head pose** (yaw/pitch) to determine if the driver is looking away.

| What to implement | Details |
|---|---|
| **Class** | `FaceDetector` |
| **`__init__`** | Initialize `mediapipe.solutions.face_mesh` with `max_num_faces=1`, `refine_landmarks=True` |
| **`detect(frame)`** | Process an RGB frame → return face landmarks (468 points) or `None` if no face |
| **`estimate_head_pose(landmarks, frame_shape)`** | Use 6 key landmark indices (nose tip, chin, left/right eye corners, mouth corners) + `cv2.solvePnP` to compute **yaw** and **pitch** angles |
| **Return value** | A dict like `{"landmarks": [...], "yaw": float, "pitch": float, "face_detected": bool}` |

**Key logic**:
- Convert frame BGR → RGB before passing to MediaPipe
- If `|yaw| > 30°` or `|pitch| > 25°` → the driver is **looking away**
- The thresholds should be configurable (pass via constructor or constants at the top)

---

### 3. `detection/eye_detector.py`

**Purpose**: Detect **drowsiness** by computing the Eye Aspect Ratio (EAR) from face landmarks.

| What to implement | Details |
|---|---|
| **Class** | `EyeDetector` |
| **`__init__`** | Store EAR threshold (default `0.22`) and consecutive-frame threshold (default `15`) |
| **`compute_ear(eye_landmarks)`** | `EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2 × ‖p1−p4‖)` using the 6 landmark points per eye |
| **`detect(landmarks)`** | Extract left eye (indices 33,160,158,133,153,144) and right eye (indices 362,385,387,263,373,380) from MediaPipe's 468-point mesh → compute average EAR → track consecutive low-EAR frames |
| **Return value** | `{"ear": float, "eyes_closed": bool, "drowsy": bool}` |

**Key logic**:
- `eyes_closed` = `ear < threshold` for current frame
- `drowsy` = `eyes_closed` for ≥ N consecutive frames (sustained closure, not blinking)
- Reset the counter when eyes re-open

---

### 4. `detection/phone_detector.py`

**Purpose**: Detect if the driver is holding/using a **cell phone** using YOLOv8 object detection.

| What to implement | Details |
|---|---|
| **Class** | `PhoneDetector` |
| **`__init__`** | Load `YOLO("yolov8n.pt")` (nano model for speed). Store confidence threshold (default `0.5`) |
| **`detect(frame)`** | Run inference → filter results for class `"cell phone"` (COCO class 67) with confidence ≥ threshold |
| **Return value** | `{"phone_detected": bool, "confidence": float, "bbox": (x1,y1,x2,y2) or None}` |

**Key logic**:
- YOLOv8 nano runs fast enough for real-time (~30 FPS on CPU)
- Only care about class `67` ("cell phone") from the COCO class list
- Optionally draw the bounding box on the frame for visual feedback

---

### 5. `analysis/behavior_analysis.py`

**Purpose**: **Aggregate** all detector outputs and decide the driver's current state. This is the "brain" that turns raw detections into semantic states.

| What to implement | Details |
|---|---|
| **Class** | `BehaviorAnalyzer` |
| **`__init__`** | Store time-window settings, state history |
| **`analyze(face_result, eye_result, phone_result)`** | Combine all detector outputs → determine current `DriverState` |
| **`DriverState` enum** | `NORMAL`, `DROWSY`, `DISTRACTED_LOOKING_AWAY`, `DISTRACTED_PHONE`, `FACE_NOT_DETECTED` |
| **Return value** | `{"state": DriverState, "risk_level": str, "details": str}` |

**Key logic**:
- **Priority ranking**: `DROWSY` > `PHONE` > `LOOKING_AWAY` > `FACE_NOT_DETECTED` > `NORMAL`
- `risk_level`: `"high"` for drowsy/phone, `"medium"` for looking away, `"low"` for normal
- Track state over time (e.g., how long has the driver been in a risky state)
- Debounce: don't flip states on single-frame glitches — require ≥ 3 consecutive frames

---

### 6. `alerts/alert_system.py`

**Purpose**: Trigger **audio/visual warnings** based on the analyzed behavior state.

| What to implement | Details |
|---|---|
| **Class** | `AlertSystem` |
| **`__init__`** | Initialize `pygame.mixer` (if using sound), set cooldown timers |
| **`update(analysis_result)`** | Check `risk_level` → trigger appropriate alert |
| **`_play_alert(level)`** | Play a sound file or beep. `"high"` → loud alarm, `"medium"` → warning beep |
| **`_draw_overlay(frame, analysis_result)`** | Draw colored border / text on the frame. Red for high risk, yellow for medium |
| **Cooldown** | Don't spam alerts — wait ≥ 3 seconds between repeated alerts |

**Key logic**:
- Visual: overlay colored rectangle border + status text on the display frame
- Audio: use `pygame.mixer.Sound` or `winsound.Beep()` as a simpler alternative on Windows
- Return the annotated frame for display

---

### 7. `main.py`

**Purpose**: **Entry point** — ties everything together in a camera capture loop.

| What to implement | Details |
|---|---|
| Initialize | Create instances of all detectors + analyzer + alert system |
| Camera loop | `cv2.VideoCapture(0)` → read frames in a `while True` loop |
| Per-frame pipeline | `face_result → eye_result → phone_result → analyze → alert → display` |
| Display | `cv2.imshow()` the annotated frame |
| Exit | Break on `q` key press, release camera, destroy windows |

**Pseudocode**:
```python
face_detector = FaceDetector()
eye_detector  = EyeDetector()
phone_detector = PhoneDetector()
analyzer = BehaviorAnalyzer()
alert_system = AlertSystem()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)  # mirror mode

    face_result  = face_detector.detect(frame)
    eye_result   = eye_detector.detect(face_result["landmarks"]) if face_result["face_detected"] else None
    phone_result = phone_detector.detect(frame)

    analysis = analyzer.analyze(face_result, eye_result, phone_result)
    frame    = alert_system.update(frame, analysis)

    cv2.imshow("Driver Monitor", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
```

---

## Missing Files You Should Add

| File | Why |
|---|---|
| `detection/__init__.py` | Makes `detection/` a proper Python package for imports |
| `analysis/__init__.py` | Same |
| `alerts/__init__.py` | Same |
| `config.py` (optional) | Central place for all thresholds (EAR, yaw, pitch, cooldowns) |
| `sounds/alert.wav` | Alert sound file if using `pygame` for audio |

---

## Suggested Implementation Order

```mermaid
graph TD
    A["1️⃣ requirements.txt\n+ pip install"] --> B["2️⃣ face_detector.py\nMediaPipe face mesh"]
    B --> C["3️⃣ eye_detector.py\nEAR from landmarks"]
    B --> D["4️⃣ phone_detector.py\nYOLOv8 inference"]
    C --> E["5️⃣ behavior_analysis.py\nCombine states"]
    D --> E
    E --> F["6️⃣ alert_system.py\nWarnings"]
    F --> G["7️⃣ main.py\nCamera loop"]
```

> [!TIP]
> **Test each layer independently** before wiring them together. For example, test `face_detector.py` alone with a webcam feed before adding the eye detector on top.

---

## Questions for You

1. **Do you want audio alerts** (requires `pygame` or `winsound`) or **visual-only** alerts (colored overlays on the video)?
2. **Is the `z_Architecture.pdf`** the reference architecture from your course/instructor? If so, are there specific requirements I should follow from it?
3. **Should I start implementing the files** in the order above, or do you want to tackle a specific module first?
