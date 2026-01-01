from ultralytics import YOLO
import numpy as np


class ObjectDetector:
    """
    YOLOv8 object detector wrapper.
    Uses models/detector.pt
    """

    def __init__(self, weights_path: str):
        self.model = YOLO(weights_path)

    def detect(self, frame: np.ndarray):
        """
        :param frame: BGR image (H, W, 3)
        :return: list of detections with bbox + class_name
        """
        results = self.model.predict(frame, verbose=False)[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            class_id = int(box.cls.item())
            class_name = self.model.names[class_id]
            conf = float(box.conf.item())

            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "class_name": class_name,
                    "conf": conf,
                }
            )
        return detections
