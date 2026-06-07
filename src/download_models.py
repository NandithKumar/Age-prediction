"""
download_models.py — Downloads all required pre-trained Caffe models
Run this once before using the app: python src/download_models.py
Author: Paladugu Nandith Kumar
"""

import urllib.request
import os

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

MODELS = {
    "deploy.prototxt": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
    "res10_300x300_ssd_iter_140000_fp16.caffemodel": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20180220_uint8/res10_300x300_ssd_iter_140000_fp16.caffemodel",
    "age_deploy.prototxt": "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/age_net_definitions/deploy.prototxt",
    "age_net.caffemodel": "https://drive.google.com/uc?id=1kiusFljZc9QfcIYdU2s7xrtWHTraHwmW",
    "gender_deploy.prototxt": "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/gender_net_definitions/deploy.prototxt",
    "gender_net.caffemodel": "https://drive.google.com/uc?id=1W_moLzMlGiELyPxWiYQJ9KFaXroQ_NFQ",
}


def download(name, url):
    path = os.path.join(MODELS_DIR, name)
    if os.path.exists(path):
        print(f"  Already exists: {name}")
        return
    print(f"  Downloading {name}...")
    try:
        urllib.request.urlretrieve(url, path)
        print(f"  Done: {name}")
    except Exception as e:
        print(f"  Failed: {name} — {e}")
        print(f"  Download manually from: {url}")


if __name__ == "__main__":
    print("Downloading model files...\n")
    for name, url in MODELS.items():
        download(name, url)
    print("\nAll models ready!")
