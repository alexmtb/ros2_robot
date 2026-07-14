"""Cat detection backends implemented with OpenCV."""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    """One cat detection in image pixel coordinates."""

    x: int
    y: int
    width: int
    height: int
    confidence: float


class CatDetector:
    """Detect cats using an ONNX YOLO model or an OpenCV Haar cascade."""

    def __init__(
        self,
        model_path: str = '',
        cascade_path: str = '',
        confidence_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        input_size: int = 640,
        cat_class_id: int = 15,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self.cat_class_id = cat_class_id
        self.net = None
        self.cascade = None

        if model_path:
            path = Path(model_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f'ONNX model not found: {path}')
            self.net = cv2.dnn.readNetFromONNX(str(path))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.backend_name = 'OpenCV DNN (YOLO ONNX)'
        else:
            path = self._find_cascade(cascade_path)
            self.cascade = cv2.CascadeClassifier(str(path))
            if self.cascade.empty():
                raise RuntimeError(f'Could not load OpenCV cascade: {path}')
            self.backend_name = 'OpenCV Haar cat-face cascade'

    @staticmethod
    def _find_cascade(cascade_path: str) -> Path:
        if cascade_path:
            path = Path(cascade_path).expanduser()
            if path.is_file():
                return path
            raise FileNotFoundError(f'Cat-face cascade not found: {path}')

        candidates = []
        cv2_data = getattr(cv2, 'data', None)
        if cv2_data is not None:
            candidates.append(
                Path(cv2_data.haarcascades)
                / 'haarcascade_frontalcatface_extended.xml'
            )
        candidates.extend([
            Path('/usr/share/opencv4/haarcascades')
            / 'haarcascade_frontalcatface_extended.xml',
            Path('/usr/share/opencv/haarcascades')
            / 'haarcascade_frontalcatface_extended.xml',
        ])
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            'OpenCV cat-face cascade was not found. Install opencv-data or '
            'set the cascade_path parameter.'
        )

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Return all cat detections in a BGR image."""
        if image is None or image.size == 0:
            return []
        if self.net is not None:
            return self._detect_yolo(image)
        return self._detect_cascade(image)

    def _detect_cascade(self, image: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        boxes = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(40, 40),
        )
        # Haar cascades do not provide a calibrated probability.
        return [
            Detection(int(x), int(y), int(width), int(height), 1.0)
            for x, y, width, height in boxes
        ]

    def _detect_yolo(self, image: np.ndarray) -> list[Detection]:
        padded, scale, pad_x, pad_y = self._letterbox(image)
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)
        output = self.net.forward()
        if isinstance(output, (tuple, list)):
            output = output[0]
        return self._decode_yolo(
            np.asarray(output), image.shape[:2], scale, pad_x, pad_y
        )

    def _letterbox(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, float, int, int]:
        height, width = image.shape[:2]
        scale = min(self.input_size / width, self.input_size / height)
        resized_width = int(round(width * scale))
        resized_height = int(round(height * scale))
        resized = cv2.resize(
            image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
        )
        pad_x = (self.input_size - resized_width) // 2
        pad_y = (self.input_size - resized_height) // 2
        padded = cv2.copyMakeBorder(
            resized,
            pad_y,
            self.input_size - resized_height - pad_y,
            pad_x,
            self.input_size - resized_width - pad_x,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        return padded, scale, pad_x, pad_y

    def _decode_yolo(
        self,
        raw_output: np.ndarray,
        original_shape: Sequence[int],
        scale: float,
        pad_x: int,
        pad_y: int,
    ) -> list[Detection]:
        output = np.asarray(raw_output)
        if output.ndim == 3 and output.shape[0] == 1:
            output = output[0]
        if output.ndim == 1:
            output = output.reshape(1, -1)
        if output.ndim != 2:
            raise RuntimeError(f'Unsupported YOLO output shape: {raw_output.shape}')

        # Ultralytics models usually export [features, candidates].
        if output.shape[0] in (84, 85):
            output = output.T

        image_height, image_width = original_shape
        boxes: list[list[int]] = []
        scores: list[float] = []

        # Some end-to-end exports return x1, y1, x2, y2, score, class_id.
        end_to_end = output.shape[1] == 6
        for row in output:
            if end_to_end:
                class_id = int(row[5])
                confidence = float(row[4])
                if class_id != self.cat_class_id:
                    continue
                x1, y1, x2, y2 = row[:4]
                box_x = (float(x1) - pad_x) / scale
                box_y = (float(y1) - pad_y) / scale
                box_width = float(x2 - x1) / scale
                box_height = float(y2 - y1) / scale
            else:
                if row.size < self.cat_class_id + 5:
                    continue

                # YOLOv8/YOLO11: xywh + class scores (84 values for COCO).
                # YOLOv5: xywh + objectness + class scores (85 values).
                has_objectness = row.size == 85
                score_offset = 5 if has_objectness else 4
                scores_row = row[score_offset:]
                class_id = int(np.argmax(scores_row))
                confidence = float(scores_row[class_id])
                if has_objectness:
                    confidence *= float(row[4])
                if class_id != self.cat_class_id:
                    continue

                center_x, center_y, width, height = map(float, row[:4])
                box_x = (center_x - width / 2.0 - pad_x) / scale
                box_y = (center_y - height / 2.0 - pad_y) / scale
                box_width = width / scale
                box_height = height / scale

            if confidence < self.confidence_threshold:
                continue

            x = max(0, int(round(box_x)))
            y = max(0, int(round(box_y)))
            width = min(image_width - x, int(round(box_width)))
            height = min(image_height - y, int(round(box_height)))
            if width <= 0 or height <= 0:
                continue
            boxes.append([x, y, width, height])
            scores.append(confidence)

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(
            boxes, scores, self.confidence_threshold, self.nms_threshold
        )
        if len(indices) == 0:
            return []
        return [
            Detection(*boxes[int(index)], scores[int(index)])
            for index in np.asarray(indices).reshape(-1)
        ]


def draw_detections(
    image: np.ndarray, detections: Sequence[Detection], backend_name: str
) -> np.ndarray:
    """Draw detections and status on a copy of the BGR image."""
    annotated = image.copy()
    detected = bool(detections)
    color = (0, 200, 0) if detected else (0, 0, 220)
    status = f'CAT: {"YES" if detected else "NO"}'
    cv2.putText(
        annotated, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, color, 2, cv2.LINE_AA
    )
    cv2.putText(
        annotated, backend_name, (12, 55), cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (220, 220, 220), 1, cv2.LINE_AA
    )
    for detection in detections:
        point_1 = (detection.x, detection.y)
        point_2 = (
            detection.x + detection.width,
            detection.y + detection.height,
        )
        cv2.rectangle(annotated, point_1, point_2, (0, 255, 0), 2)
        label = f'cat {detection.confidence:.2f}'
        cv2.putText(
            annotated,
            label,
            (detection.x, max(18, detection.y - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return annotated
