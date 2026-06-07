"""
Enhanced Real-time Age & Gender Detection
Main application entry point
Author: Paladugu Nandith Kumar
"""

import argparse
from src.detector import AgeGenderDetector
from src.webcam import WebcamApp
from src.image_predictor import ImagePredictor
from src.utils import print_banner


def main():
    print_banner()

    parser = argparse.ArgumentParser(
        description="Enhanced Real-time Age & Gender Detection System"
    )
    parser.add_argument(
        "--mode",
        choices=["webcam", "image", "video"],
        default="webcam",
        help="Run mode: webcam (live), image (single file), video (video file)"
    )
    parser.add_argument("--input",  type=str, help="Path to image or video file")
    parser.add_argument("--output", type=str, help="Path to save output file")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU acceleration")
    args = parser.parse_args()

    detector = AgeGenderDetector(use_gpu=not args.no_gpu)

    if args.mode == "webcam":
        app = WebcamApp(detector)
        app.run()

    elif args.mode == "image":
        if not args.input:
            print("Error: --input required for image mode")
            return
        predictor = ImagePredictor(detector)
        predictor.predict(args.input, output_path=args.output)

    elif args.mode == "video":
        if not args.input:
            print("Error: --input required for video mode")
            return
        app = WebcamApp(detector)
        app.run_on_video(args.input, output_path=args.output)


if __name__ == "__main__":
    main()
