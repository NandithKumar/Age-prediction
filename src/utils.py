"""
utils.py — Utility functions for Age & Gender Detection
Author: Paladugu Nandith Kumar
"""

import cv2
import numpy as np


def compute_edge_density(face_img: np.ndarray) -> float:
    """
    Compute edge density of a face image using Canny edge detection.
    Higher edge density = more facial detail/texture.
    """
    gray  = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return float(np.sum(edges > 0)) / edges.size


def get_age_category(age_range: str) -> str:
    """Map age range string to human-readable life stage category."""
    mapping = {
        "(0-2)":    "Infant",
        "(4-6)":    "Child",
        "(8-12)":   "Child",
        "(15-20)":  "Teenager",
        "(21-24)":  "Young Adult",
        "(25-32)":  "Young Adult",
        "(38-43)":  "Middle-Aged",
        "(48-53)":  "Middle-Aged",
        "(60-100)": "Senior",
    }
    return mapping.get(age_range, "Adult")


def get_confidence_label(confidence: float) -> str:
    """Return confidence tier label based on percentage."""
    if confidence >= 85:
        return "High Confidence"
    elif confidence >= 60:
        return "Medium Confidence"
    else:
        return "Low Confidence"


def print_banner():
    """Print ASCII banner on startup."""
    print("""
╔══════════════════════════════════════════════════════╗
║    Enhanced Real-time Age & Gender Detection         ║
║    Author : Paladugu Nandith Kumar                   ║
║    Stack  : Python · OpenCV · DNN · Caffe Models     ║
╚══════════════════════════════════════════════════════╝
    """)


def resize_frame(frame: np.ndarray, max_width: int = 800) -> np.ndarray:
    """Resize frame while maintaining aspect ratio."""
    h, w = frame.shape[:2]
    if w > max_width:
        scale  = max_width / w
        frame  = cv2.resize(frame, (max_width, int(h * scale)))
    return frame
