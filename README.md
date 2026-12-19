# Smoke and Vape Detection Using YOLOv8s

**CSC 126 - Graphics and Visual Computing (Section HXIJ1)**  
Final Project | 1st Semester, SY. 2026-2027  
Caraga State University - College of Computing and Information Sciences

**Group Members:**

- Niño Calubag
- CJ Capitan
- Nickolas Briones
- Nicko Peñaflor

**Instructor:** Ala-aan, Princess Beverly R.

---

## Project Overview

This project combines smoke and vape-device object-detection data into one
YOLO dataset with two classes: **Smoke** and **Vape**. The Colab workflow trains
a pretrained YOLOv8s model, evaluates it on validation and test splits, and
supports image or video inference.

The detector identifies visual patterns represented in its training labels. A
detection is not proof that a person is smoking or vaping and should not be used
as the sole basis for an accusation or decision.

## Dataset

The merged dataset contains **8,412 images**:

| Split      | Images | Smoke instances | Vape instances |
| ---------- | -----: | --------------: | -------------: |
| Train      |  6,705 |           1,543 |          7,121 |
| Validation |    989 |             417 |            971 |
| Test       |    718 |             527 |            544 |

Each image has a corresponding YOLO label file. Source classes are mapped as
follows:

- Smoking dataset `smoke` -> `Smoke` (class 0)
- Legacy Vape dataset `asap` and `vape-pod` -> `Vape` (class 1)
- Vape v2 dataset `vape` -> `Vape` (class 1)

**Dataset sources**

- **Smoke:** [Smoking Detection Image Dataset, spreadsheet entry #15](https://universe.roboflow.com/robby-mahendra-ugijg/smoking-detection-nlmah/dataset/17). The local export notes identify a v18 export containing 2,045 images and list a CC BY 4.0 license; the spreadsheet link points to v17, so confirm the version when citing the exact export.
- **Legacy Vape:** [Vape Project v3](https://universe.roboflow.com/bachir-mp2l/vape-project/dataset/3), with 2,296 source images. Its metadata marks the dataset **Private**; confirm permission before sharing the retained legacy images or the merged dataset.
- **Vape v2:** [Vape dataset v2](https://universe.roboflow.com/dj3/vape-xkhqs/dataset/2), exported with 5,292 images. The export metadata states **CC BY 4.0**. Of these, 1,221 exact image duplicates were already present, so 4,071 new images were added. The ZIP was removed after the merge was verified; [the merge manifest](./combined_smoke_vape/vape_v2_merge_manifest.json) records the source archive checksum and processing details.

The source exports were resized to 640x640. The import maps Vape source class 0
to combined class 1, converts 1,582 polygon annotations to enclosing bounding
boxes, recovers two previously empty labels for exact duplicate images, and
keeps source-name groups within a single split. Exact duplicate images were
removed.

### Dataset limitation

The test split now contains **544 Vape instances**. Exact duplicates were
removed, and Vape images with matching source-name groups were kept in one
split. Filename grouping cannot identify every visually similar or renamed
photo, so inspect test examples and treat results as estimates rather than a
guarantee of real-world performance.

## Model Training and Validation

The Colab notebook is configured for:

- **Model:** pretrained YOLOv8s
- **Runtime:** Google Colab GPU (T4 recommended)
- **Epochs:** up to 50, with early stopping after 15 epochs without validation improvement
- **Image size:** 640
- **Batch size:** automatic GPU selection (`batch=-1`)
- **Early-stopping patience:** 15
- **Augmentation:** moderate color and geometric augmentation

The previously recorded 30-epoch T4 run took about **26.8 minutes**. Its best
training-time validation checkpoint was epoch 29:

| Metric    | Validation |
| --------- | ---------: |
| Precision |     0.8113 |
| Recall    |     0.7186 |
| mAP50     |     0.7856 |
| mAP50-95  |     0.4292 |

These metrics are from the earlier 4,341-image dataset, before Vape v2 was
merged. Its mAP50-95 was still rising at epoch 30, so the notebook now permits
up to 50 epochs and stops early if validation plateaus. This is a training
schedule adjustment, not a measured accuracy improvement. Retrain on the
expanded dataset and inspect class-specific held-out test results before
reporting new performance.

## Run the Colab Workflow

1. Open [`smoke_vape_yolov8_colab.ipynb`](./smoke_vape_yolov8_colab.ipynb) in
   Google Colab.
2. Select **Runtime > Change runtime type > T4 GPU**.
3. After the updated dataset is pushed to the repository's `main` branch, run
   the notebook cells in order. It downloads the combined dataset from GitHub;
   no Drive dataset upload is required.
4. Review the validation and test metrics, then run the final download cell to
   save the checkpoint, plots, and inference results to your computer.

## Test New Images or Videos Locally

Put media in `new_images/`; subfolders are supported. Labels are not required
for inference. From the project folder, install dependencies and run:

```powershell
.\.venv\Scripts\python.exe -m pip install pyyaml opencv-python ultralytics
.\.venv\Scripts\python.exe combined_smoke_vape_yolov8.py --action infer --weights "path\to\best.pt" --source new_images
```

Replace `path\to\best.pt` with the downloaded trained checkpoint. Annotated
predictions are written to `combined_smoke_vape/inference/predictions/`.
The default confidence threshold is **0.40**, chosen from the saved validation
F1 curve (its overall peak was near 0.397). Raising it filters more uncertain
detections but can miss real objects; lowering it can increase false positives.
Unlabeled inference images are not an accuracy test set.

## Repository Structure

- `combined_smoke_vape/` - merged dataset (`train`, `valid`, and `test` images and labels) and prior run artifacts
- `combined_smoke_vape/vape_v2_merge_manifest.json` - source checksum, merge counts, class mapping, and split summary
- `merge_vape_dataset.py` - dry-run-first importer with duplicate, label, and split-isolation checks
- `smoke_vape_yolov8_colab.ipynb` - GitHub-based Colab training, evaluation, and inference workflow
- `combined_smoke_vape_yolov8.py` - local command-line training, evaluation, and inference script
- `new_images/` - local inference inputs; nested folders are scanned recursively
- `README.dataset.txt`, `README.roboflow.txt` - source and export attribution notes
