"""
image_predictor.py — Static image age & gender prediction
Author: Paladugu Nandith Kumar
"""

import cv2
import os
from src.detector import AgeGenderDetector


class ImagePredictor:
    def __init__(self, detector: AgeGenderDetector):
        self.detector = detector

    def predict(self, image_path: str, output_path: str = None, show: bool = True):
        """Run detection on a single image file."""
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not load image: {image_path}")
            return

        result_frame, results = self.detector.process_frame(frame)

        if not results:
            print("No faces detected in the image.")
        else:
            print(f"\nDetected {len(results)} face(s):")
            for r in results:
                print(f"  Face {r['face_id']}: {r['gender']}, "
                      f"{r['age_range']} years ({r['age_category']}) — "
                      f"Age Conf: {r['age_conf']}%")

        # Save output
        if output_path is None:
            base, ext = os.path.splitext(image_path)
            output_path = f"{base}_detected{ext}"

        cv2.imwrite(output_path, result_frame)
        print(f"Result saved: {output_path}")

        if show:
            cv2.imshow("Enhanced Age & Gender Detection", result_frame)
            print("Press any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return results
