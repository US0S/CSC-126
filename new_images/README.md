# Put inference images here

Place images or videos you want the trained detector to analyze in this folder.
You can organize them into subfolders; the detector scans the folder tree.
No labels are needed. This folder is for inference only, not for training.

## Run the detector on Windows

```powershell
# Run these commands from the folder containing combined_smoke_vape_yolov8.py.
.\.venv\Scripts\python.exe -m pip install pyyaml opencv-python ultralytics
.\.venv\Scripts\python.exe combined_smoke_vape_yolov8.py --action infer --source new_images
```

The first command installs the required packages in the project's `.venv`.
The second runs inference. Annotated results are saved in
`combined_smoke_vape/inference/predictions/`.
The default confidence threshold is 0.40; use `--conf 0.25` to show more
low-confidence detections, or raise it to filter more aggressively.
