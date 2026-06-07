# Models Directory

Pre-trained Caffe model weights go here. They are excluded from version control due to large file size.

## Download Models

Run the downloader script:
```bash
python src/download_models.py
```

## Required Files

| File | Purpose |
|------|---------|
| `deploy.prototxt` | Face detector architecture |
| `res10_300x300_ssd_iter_140000_fp16.caffemodel` | Face detector weights |
| `age_deploy.prototxt` | Age classifier architecture |
| `age_net.caffemodel` | Age classifier weights |
| `gender_deploy.prototxt` | Gender classifier architecture |
| `gender_net.caffemodel` | Gender classifier weights |
