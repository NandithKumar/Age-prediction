"""
webcam.py — Real-time webcam detection app
Handles live video capture, FPS tracking, and display
Author: Paladugu Nandith Kumar
"""

import cv2
import time
from src.detector import AgeGenderDetector


class WebcamApp:
    def __init__(self, detector: AgeGenderDetector, camera_index: int = 0):
        self.detector     = detector
        self.camera_index = camera_index

    def run(self):
        """Run real-time webcam detection."""
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

        print("Webcam started! Press 'q' to quit, 's' to save screenshot.")
        frame_count = 0
        fps         = 0
        prev_time   = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Process frame
            result_frame, results = self.detector.process_frame(frame)

            # FPS calculation
            curr_time = time.time()
            if curr_time - prev_time >= 0.5:
                fps       = frame_count / (curr_time - prev_time)
                frame_count = 0
                prev_time   = curr_time

            # Overlay stats
            cv2.putText(result_frame,
                        f"Frame: {frame_count} | FPS: {fps:.1f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
            cv2.putText(result_frame,
                        "Press 'q':quit, 's':save",
                        (10, result_frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0), 1)

            cv2.imshow("Enhanced Real-time Age & Gender Detection", result_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"outputs/screenshot_{int(time.time())}.jpg"
                cv2.imwrite(filename, result_frame)
                print(f"Screenshot saved: {filename}")

        cap.release()
        cv2.destroyAllWindows()
        print("Webcam closed.")

    def run_on_video(self, video_path: str, output_path: str = None):
        """Run detection on a video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video: {video_path}")
            return

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps    = cap.get(cv2.CAP_PROP_FPS)
            w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_num += 1
            result_frame, _ = self.detector.process_frame(frame)
            if writer:
                writer.write(result_frame)
            cv2.imshow("Video Detection", result_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        if writer:
            writer.release()
            print(f"Output saved to: {output_path}")
        cv2.destroyAllWindows()
