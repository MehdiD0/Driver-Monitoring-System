import cv2
from ultralytics import YOLO


class PhoneDetector:

    PHONE_CLASS_ID = 67  # "cell phone" in COCO dataset

    def __init__(self, model_path="yolov8n.pt", confidence_threshold=0.5):
        self.confidence_threshold = confidence_threshold
        self.model = YOLO(model_path)

    def detect(self, frame):

        # Run YOLOv8 inference (verbose=False suppresses console output)
        results = self.model(frame, verbose=False)

        best_confidence = 0.0
        best_bbox = None

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                class_id = int(boxes.cls[i])
                confidence = float(boxes.conf[i])

                if class_id == self.PHONE_CLASS_ID and confidence >= self.confidence_threshold:
                    if confidence > best_confidence:
                        best_confidence = confidence
                        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                        best_bbox = (int(x1), int(y1), int(x2), int(y2))

        phone_detected = best_bbox is not None

        return {
            "phone_detected": phone_detected,
            "confidence": round(best_confidence, 4),
            "bbox": best_bbox,
        }

    def draw_detection(self, frame, detection_result):
        
        if detection_result["bbox"] is not None:
            x1, y1, x2, y2 = detection_result["bbox"]
            confidence = detection_result["confidence"]

            # Draw red bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # Draw label
            label = f"Phone: {confidence:.0%}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), (0, 0, 255), -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame
