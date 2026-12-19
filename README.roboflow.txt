
smoking detection - v18 75persen
==============================

This dataset was exported via roboflow.com on April 27, 2026 at 6:45 AM GMT

Roboflow is an end-to-end computer vision platform that helps you
* collaborate with your team on computer vision projects
* collect & organize images
* understand and search unstructured image data
* annotate, and create datasets
* export, train, and deploy computer vision models
* use active learning to improve your dataset over time

For state of the art Computer Vision training notebooks you can use with this dataset,
visit https://github.com/roboflow/notebooks

To find over 100k other datasets and pre-trained models, visit https://universe.roboflow.com

The dataset includes 2045 images.
Smoke are annotated in YOLO26 format.

The following pre-processing was applied to each image:
* Auto-orientation of pixel data (with EXIF-orientation stripping)
* Resize to 640x640 (Stretch)

No image augmentation techniques were applied.

## Test new images or videos

Put images or videos you want to test in the `new_images` folder beside this file.
This folder is for inference only; do not put these files inside the training dataset.
You do not need label files for inference.

From this project folder, install the required packages into the project's virtual
environment:

```powershell
.\.venv\Scripts\python.exe -m pip install pyyaml opencv-python ultralytics
```

Add your images/videos to `new_images` (subfolders are supported), then run:

```powershell
.\.venv\Scripts\python.exe combined_smoke_vape_yolov8.py --action infer --source new_images
```

The script uses the trained weights under `combined_smoke_vape/runs/` by default.
Annotated predictions are saved under `combined_smoke_vape/inference/predictions/`.
Its default confidence threshold is 0.40, based on the saved validation F1 curve.

