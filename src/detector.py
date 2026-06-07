"""
detector.py — Core Age & Gender Detection Engine
Uses OpenCV DNN with pre-trained Caffe models
Author: Paladugu Nandith Kumar
"""

import cv2
import numpy as np
import os
from src.utils import compute_edge_density, get_age_category, get_confidence_label


# ── Model Config ───────────────────────────────────────────────
FACE_PROTO   = "models/deploy.prototxt"
FACE_MODEL   = "models/res10_300x300_ssd_iter_140000_fp16.caffemodel"
AGE_PROTO    = "models/age_deploy.prototxt"
AGE_MODEL    = "models/age_net.caffemodel"
GENDER_PROTO = "models/gender_deploy.prototxt"
GENDER_MODEL = "models/gender_net.caffemodel"

AGE_BUCKETS = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(21-24)", "(25-32)", "(38-43)", "(48-53)", "(60-100)"
]
GENDER_LIST = ["Male", "Female"]

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
PADDING = 20


class AgeGenderDetector:
    def __init__(self, use_gpu: bool = False, confidence_threshold: float = 0.7):
        self.confidence_threshold = confidence_threshold
        self.use_gpu = use_gpu
        self._load_models()

    def _load_models(self):
        """Load all three DNN models — face, age, gender."""
        print("Loading models...")

        if not os.path.exists(FACE_MODEL):
            print("Models not found! Run: python src/download_models.py")
            raise FileNotFoundError("Model files missing. See models/README.md")

        self.face_net   = cv2.dnn.readNet(FACE_MODEL,   FACE_PROTO)
        self.age_net    = cv2.dnn.readNet(AGE_MODEL,    AGE_PROTO)
        self.gender_net = cv2.dnn.readNet(GENDER_MODEL, GENDER_PROTO)

        if self.use_gpu:
            for net in [self.face_net, self.age_net, self.gender_net]:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

        print("Models loaded successfully!")

    def detect_faces(self, frame: np.ndarray) -> list:
        """Detect faces in a frame and return bounding boxes."""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, 1.0, (300, 300),
            [104, 117, 123], swapRB=False
        )
        self.face_net.setInput(blob)
        detections = self.face_net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > self.confidence_threshold:
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                faces.append({
                    "bbox": (x1, y1, x2, y2),
                    "face_confidence": round(float(confidence) * 100, 1)
                })
        return faces

    def predict_age_gender(self, face_img: np.ndarray) -> dict:
        """Predict age and gender from a cropped face image."""
        blob = cv2.dnn.blobFromImage(
            face_img, 1.0, (227, 227),
            MODEL_MEAN_VALUES, swapRB=False
        )

        # Gender
        self.gender_net.setInput(blob)
        gender_preds = self.gender_net.forward()
        gender_idx   = gender_preds[0].argmax()
        gender        = GENDER_LIST[gender_idx]
        gender_conf   = round(float(gender_preds[0][gender_idx]) * 100, 1)

        # Age
        self.age_net.setInput(blob)
        age_preds = self.age_net.forward()
        age_idx   = age_preds[0].argmax()
        age_range = AGE_BUCKETS[age_idx]
        age_conf  = round(float(age_preds[0][age_idx]) * 100, 1)

        return {
            "gender":      gender,
            "gender_conf": gender_conf,
            "age_range":   age_range,
            "age_conf":    age_conf,
            "age_category": get_age_category(age_range),
            "conf_label":   get_confidence_label(age_conf)
        }

    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Full pipeline: detect faces → predict age/gender → annotate frame.
        Returns annotated frame and list of results.
        """
        results = []
        faces   = self.detect_faces(frame)

        for i, face in enumerate(faces):
            x1, y1, x2, y2 = face["bbox"]

            # Pad face crop
            h, w = frame.shape[:2]
            x1p = max(0, x1 - PADDING)
            y1p = max(0, y1 - PADDING)
            x2p = min(w, x2 + PADDING)
            y2p = min(h, y2 + PADDING)

            face_img = frame[y1p:y2p, x1p:x2p]
            if face_img.size == 0:
                continue

            # Predict
            pred = self.predict_age_gender(face_img)
            edge_density = compute_edge_density(face_img)

            result = {
                **face,
                **pred,
                "edge_density": round(edge_density, 3),
                "face_id": i + 1
            }
            results.append(result)

            # Annotate frame
            frame = self._annotate(frame, result)

        return frame, results

    def _annotate(self, frame: np.ndarray, result: dict) -> np.ndarray:
        """Draw bounding box and labels on frame."""
        x1, y1, x2, y2 = result["bbox"]
        conf_label      = result["conf_label"]
        age_range       = result["age_range"].replace("(","").replace(")","").replace("-","–")
        category        = result["age_category"]

        # Label text
        label     = f"Face {result['face_id']}: {result['gender']}, {age_range} years ({category})"
        if conf_label:
            label += f" ({conf_label})"
        sub_label = (f"Age Conf: {result['age_conf']}% | "
                     f"Face Conf: {result['face_confidence']}%")
        edge_label = f"Edge Density: {result['edge_density']}"

        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Background for text
        cv2.rectangle(frame, (x1, y1 - 65), (x2, y1), (0, 255, 0), -1)

        # Draw text
        font  = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        cv2.putText(frame, label,     (x1+4, y1-45), font, scale, (255,255,255), 2)
        cv2.putText(frame, sub_label, (x1+4, y1-28), font, 0.45,  (255,255,255), 1)
        cv2.putText(frame, edge_label,(x1+4, y1-12), font, 0.45,  (255,255,255), 1)

        return frame
