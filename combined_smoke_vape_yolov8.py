"""
Train the combined Smoke/Vape YOLOv8 dataset, evaluate it, and optionally run
inference on images or video.

Install dependencies:
    python -m pip install pyyaml ultralytics opencv-python

Example (run from this file's directory):
    python combined_smoke_vape_yolov8.py
    python combined_smoke_vape_yolov8.py --action infer --source "clip.mp4"
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import sys
import warnings
from collections import Counter
from pathlib import Path

try:
    import cv2
    import yaml
except ImportError as exc:
    raise SystemExit(
        "A required package is missing. Install with: "
        "python -m pip install pyyaml opencv-python"
    ) from exc


CLASS_NAMES = ["Smoke", "Vape"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
INFERENCE_EXTENSIONS = IMAGE_EXTENSIONS | {
    ".heic", ".heif", ".mpo", ".avif", ".dng", ".jp2",
    ".webm", ".mov", ".avi", ".m4v", ".mpg", ".mkv", ".mp4", ".wmv", ".ts", ".asf", ".gif",
}
RANDOM_SEED = 42


def parse_args() -> argparse.Namespace:
    """Parse paths and select which stages to run."""
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--action",
        choices=("train", "evaluate", "infer"),
        default="train",
        help="train and evaluate, evaluate existing weights, or run inference",
    )
    parser.add_argument("--dataset-dir", type=Path, default=project_root / "combined_smoke_vape")
    parser.add_argument("--output-dir", type=Path, default=project_root / "combined_smoke_vape")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLOv8 model/weights; default is nano")
    parser.add_argument("--weights", type=Path, help="Weights for evaluate/infer; defaults to this run's best.pt")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs (allowed range: 20-50)")
    parser.add_argument("--batch", default="auto", help="Batch size integer or 'auto'")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--source", help="Optional image, video, folder, or webcam index for inference")
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="Inference confidence threshold (0.40 selected from the validation F1 curve)",
    )
    return parser.parse_args()


def names_from_yaml(data: dict, yaml_path: Path) -> list[str]:
    """Normalize YOLO names metadata and verify it agrees with nc."""
    names = data.get("names")
    if isinstance(names, dict):
        try:
            names = [names[index] for index in range(len(names))]
        except KeyError as exc:
            raise ValueError(f"{yaml_path}: class-name keys must be contiguous from 0.") from exc
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"{yaml_path}: expected 'names' to be a list of class-name strings.")
    if data.get("nc") != len(names):
        raise ValueError(
            f"{yaml_path}: nc={data.get('nc')!r} does not match {len(names)} names."
        )
    return names


def inspect_dataset(source_name: str, root: Path) -> tuple[Path, dict, list[str]]:
    """Print the source YAML exactly, then load and check its class metadata."""
    root = root.resolve()
    yaml_path = root / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"{source_name}: data.yaml not found at {yaml_path}")

    print(f"\n--- {source_name}: {yaml_path} ---")
    print(yaml_path.read_text(encoding="utf-8"))
    with yaml_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{yaml_path}: expected a YAML mapping.")
    names = names_from_yaml(data, yaml_path)
    print(f"Confirmed classes (nc={data['nc']}): {names}")
    return root, data, names


def source_class_map(source_name: str, names: list[str]) -> dict[int, int]:
    """Validate the known exports and remap them to Smoke=0, Vape=1."""
    normalized = [name.strip().casefold() for name in names]
    if source_name == "smoking detection":
        if normalized != ["smoke"]:
            raise ValueError(
                f"Unexpected smoking dataset classes {names!r}; expected exactly ['smoke']. "
                "Review the labels and update the explicit mapping before continuing."
            )
        return {0: 0}

    if source_name == "vape Project":
        expected = {"asap", "vape-pod"}
        if len(normalized) != 2 or set(normalized) != expected:
            raise ValueError(
                f"Unexpected vape dataset classes {names!r}; expected exactly "
                "['asap', 'vape-pod']. Review the labels and update the explicit mapping."
            )
        # Both exported labels represent vape devices in this two-class project.
        return {class_id: 1 for class_id in range(len(names))}

    raise ValueError(f"Unknown source dataset: {source_name}")


def locate_split(root: Path, split: str) -> Path | None:
    """Locate common YOLO split spellings; absent optional splits are allowed."""
    spellings = {
        "train": ("train",),
        "val": ("valid", "val", "validation"),
        "test": ("test",),
    }[split]
    for spelling in spellings:
        split_root = root / spelling
        if split_root.is_dir():
            return split_root
    return None


def parse_yolo_label(
    label_path: Path,
    class_map: dict[int, int],
    label_stats: Counter,
) -> list[str] | None:
    """Validate YOLO boxes or polygons and return mapped YOLO detection boxes."""
    mapped_rows = []
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        warnings.warn(f"Cannot read label file {label_path}: {exc}")
        return None

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            class_id = int(fields[0])
            coordinates = [float(value) for value in fields[1:]]
        except ValueError:
            warnings.warn(f"{label_path}:{line_number}: non-numeric YOLO row; skipping image.")
            return None

        is_box = len(fields) == 5
        is_polygon = len(fields) >= 7 and len(coordinates) % 2 == 0
        if not is_box and not is_polygon:
            warnings.warn(
                f"{label_path}:{line_number}: expected a 5-field box or polygon "
                "with at least 3 points; skipping image."
            )
            return None
        if (
            class_id not in class_map
            or not all(math.isfinite(value) for value in coordinates)
            or not all(0.0 <= value <= 1.0 for value in coordinates)
        ):
            warnings.warn(
                f"{label_path}:{line_number}: invalid class ID or non-normalized "
                "coordinates; skipping image."
            )
            return None
        if is_box:
            x_center, y_center, width, height = coordinates
            x_min, y_min = x_center - width / 2.0, y_center - height / 2.0
            x_max, y_max = x_center + width / 2.0, y_center + height / 2.0
            label_stats["box_rows"] += 1
        else:
            x_values = coordinates[0::2]
            y_values = coordinates[1::2]
            x_min, x_max = min(x_values), max(x_values)
            y_min, y_max = min(y_values), max(y_values)
            x_center, y_center = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
            width, height = x_max - x_min, y_max - y_min
            label_stats["polygon_rows_converted"] += 1
        if (
            width <= 0.0
            or height <= 0.0
            or x_min < -1e-6
            or y_min < -1e-6
            or x_max > 1.0 + 1e-6
            or y_max > 1.0 + 1e-6
        ):
            warnings.warn(f"{label_path}:{line_number}: degenerate/out-of-bounds box; skipping image.")
            return None
        mapped_rows.append(
            f"{class_map[class_id]} {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}"
        )
    return mapped_rows


def read_split_records(
    source_name: str,
    root: Path,
    split: str,
    class_map: dict[int, int],
    label_stats: Counter,
) -> list[tuple[Path, list[str]]]:
    """Collect valid image/label pairs, warning and skipping incomplete samples."""
    split_root = locate_split(root, split)
    if split_root is None:
        warnings.warn(f"{source_name}: {split} split folder is missing under {root}.")
        return []

    image_dir = split_root / "images"
    label_dir = split_root / "labels"
    if not image_dir.is_dir():
        warnings.warn(f"{source_name}: missing image folder {image_dir}.")
        return []
    if not label_dir.is_dir():
        warnings.warn(f"{source_name}: missing labels folder {label_dir}; split skipped.")
        return []

    images = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    )
    label_stems = {path.stem for path in label_dir.glob("*.txt")}
    records = []
    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            warnings.warn(f"{source_name}: no label for {image_path.name}; skipping it.")
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            warnings.warn(f"{source_name}: unreadable/corrupt image {image_path}; skipping it.")
            continue
        mapped_rows = parse_yolo_label(label_path, class_map, label_stats)
        if mapped_rows is None:
            continue
        records.append((image_path, mapped_rows))

    orphan_count = len(label_stems - {image.stem for image in images})
    if orphan_count:
        warnings.warn(f"{source_name}: {orphan_count} label file(s) have no matching image in {split}.")
    print(f"{source_name} {split}: {len(records)} usable paired images")
    return records


def split_training_fallback(
    records: list[tuple[Path, list[str]]], fraction: float = 0.1
) -> tuple[list[tuple[Path, list[str]]], list[tuple[Path, list[str]]]]:
    """Create a deterministic validation holdout if an export lacks validation."""
    if len(records) < 2:
        warnings.warn("Cannot make a validation holdout from fewer than two training images.")
        return records, []
    shuffled = list(records)
    random.Random(RANDOM_SEED).shuffle(shuffled)
    holdout_count = max(1, round(len(shuffled) * fraction))
    return shuffled[holdout_count:], shuffled[:holdout_count]


def copy_records(
    source_name: str,
    records: list[tuple[Path, list[str]]],
    split: str,
    output_root: Path,
) -> int:
    """Copy images and mapped labels with stable source prefixes."""
    prefix = "smoke_" if source_name == "smoking detection" else "vape_"
    images_out = output_root / split / "images"
    labels_out = output_root / split / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    for image_path, rows in records:
        output_stem = prefix + image_path.stem
        suffix = 2
        while (labels_out / f"{output_stem}.txt").exists():
            output_stem = f"{prefix}{image_path.stem}_{suffix}"
            suffix += 1
        shutil.copy2(image_path, images_out / f"{output_stem}{image_path.suffix.lower()}")
        label_text = "\n".join(rows)
        (labels_out / f"{output_stem}.txt").write_text(
            label_text + ("\n" if label_text else ""), encoding="utf-8"
        )
    return len(records)


def write_unified_yaml(output_root: Path) -> Path:
    """Write paths relative to the generated dataset folder."""
    data = {
        "path": str(output_root.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    yaml_path = output_root / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)
    print(f"\nUnified YOLO data file:\n{yaml_path}\n{yaml_path.read_text(encoding='utf-8')}")
    return yaml_path


def summarize_dataset(output_root: Path) -> dict[str, dict[str, int]]:
    """Print image and per-class annotation totals for each combined split."""
    summary = {}
    for split in ("train", "valid", "test"):
        image_dir = output_root / split / "images"
        label_dir = output_root / split / "labels"
        images = [path for path in image_dir.glob("*") if path.suffix.casefold() in IMAGE_EXTENSIONS]
        instances = Counter()
        for label_path in label_dir.glob("*.txt"):
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    instances[line.split()[0]] += 1
        summary[split] = {
            "images": len(images),
            "Smoke": instances["0"],
            "Vape": instances["1"],
        }
        print(
            f"{split:>5}: {len(images):4} images | "
            f"Smoke instances={instances['0']:5} | Vape instances={instances['1']:5}"
        )
    return summary


def load_combined_dataset(dataset_root: Path, output_root: Path) -> tuple[Path, dict[str, dict[str, int]]]:
    """Validate the checked-in combined dataset and write a portable runtime YAML."""
    source_yaml = dataset_root / "data.yaml"
    if not source_yaml.is_file():
        raise FileNotFoundError(f"Combined dataset metadata not found: {source_yaml}")
    with source_yaml.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"{source_yaml}: expected a YAML mapping.")
    names = names_from_yaml(config, source_yaml)
    if names != CLASS_NAMES:
        raise ValueError(f"{source_yaml}: expected classes {CLASS_NAMES!r}, found {names!r}.")

    for split in ("train", "valid", "test"):
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing {split}/images or {split}/labels under {dataset_root}.")
        images = [path for path in image_dir.iterdir() if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS]
        if not images:
            raise ValueError(f"No images found in {image_dir}.")
        missing_labels = [path.name for path in images if not (label_dir / f"{path.stem}.txt").is_file()]
        if missing_labels:
            raise FileNotFoundError(
                f"{split} images are missing matching labels, for example: {missing_labels[:5]}"
            )
        print(f"{split}: {len(images)} images with matching labels")

    runtime_config = {
        "path": str(dataset_root.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    runtime_yaml = output_root / "data.runtime.yaml"
    with runtime_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(runtime_config, file, sort_keys=False)
    print(f"Runtime YOLO data file: {runtime_yaml}")
    return runtime_yaml, summarize_dataset(dataset_root)


def save_sample_visualizations(output_root: Path, limit: int = 6) -> None:
    """Render a few labeled training images for a quick annotation sanity check."""
    image_dir = output_root / "train" / "images"
    label_dir = output_root / "train" / "labels"
    candidates = sorted(path for path in image_dir.iterdir() if path.suffix.casefold() in IMAGE_EXTENSIONS)
    if not candidates:
        warnings.warn("No training images available for sample visualization.")
        return

    sample_dir = output_root / "sample_visualizations"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for image_path in candidates[:limit]:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) != 5:
                    continue
                class_id = int(fields[0])
                x_center, y_center, box_width, box_height = map(float, fields[1:])
                x1 = int((x_center - box_width / 2) * width)
                y1 = int((y_center - box_height / 2) * height)
                x2 = int((x_center + box_width / 2) * width)
                y2 = int((y_center + box_height / 2) * height)
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(
                    image,
                    CLASS_NAMES[class_id],
                    (max(0, x1), max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 220, 0),
                    2,
                )
        output_path = sample_dir / f"{image_path.stem}.jpg"
        if not cv2.imwrite(str(output_path), image):
            raise OSError(f"Could not save sample visualization: {output_path}")
    print(f"Sample bounding-box visualizations saved in {sample_dir}")


def prepare_dataset(args: argparse.Namespace) -> tuple[Path, dict[str, dict[str, int]]]:
    """Inspect both exports, verify labels, remap IDs, and build the merged dataset."""
    smoke_root, smoke_yaml, smoke_names = inspect_dataset("smoking detection", args.smoke_root)
    vape_root, vape_yaml, vape_names = inspect_dataset("vape Project", args.vape_root)
    smoke_map = source_class_map("smoking detection", smoke_names)
    vape_map = source_class_map("vape Project", vape_names)

    print("\n--- Export metadata ---")
    print(f"smoking detection: nc={smoke_yaml['nc']}, names={smoke_names}")
    print(f"vape Project: nc={vape_yaml['nc']}, names={vape_names}")
    print("Unified remapping: smoke class 0 -> Smoke (0); asap and vape-pod -> Vape (1).")
    print(
        "YOLO26-to-YOLOv8 check: normalized 5-field boxes are validated; "
        "segmentation polygons are converted to their enclosing normalized xywh box "
        "for YOLOv8 detection training."
    )
    print(
        "The exported YAML image paths are not reused: split folders are resolved from each "
        "dataset root, which avoids nested vape/ paths pointing at the smoke export."
    )

    all_records: dict[str, dict[str, list[tuple[Path, list[str]]]]] = {
        "smoking detection": {},
        "vape Project": {},
    }
    label_stats = Counter()
    for name, root, class_map in (
        ("smoking detection", smoke_root, smoke_map),
        ("vape Project", vape_root, vape_map),
    ):
        for split in ("train", "val", "test"):
            all_records[name][split] = read_split_records(
                name, root, split, class_map, label_stats
            )
        if not all_records[name]["train"]:
            raise ValueError(f"{name}: no usable training image/label pairs found.")
        if not all_records[name]["val"]:
            warnings.warn(f"{name}: no usable validation split; reserving 10% of train images.")
            train_records, val_records = split_training_fallback(all_records[name]["train"])
            all_records[name]["train"] = train_records
            all_records[name]["val"] = val_records
    print(
        "Label rows checked: "
        f"{label_stats['box_rows']} YOLO boxes, "
        f"{label_stats['polygon_rows_converted']} polygons converted to bounding boxes."
    )

    output_root = args.output_dir.resolve()
    if output_root in (smoke_root, vape_root):
        raise ValueError("Output directory cannot be the same as either source dataset root.")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_root}. Choose a new --output-dir "
            "so prior data is never overwritten or mixed with this run."
        )
    output_root.mkdir(parents=True, exist_ok=True)

    for output_split, source_split in (("train", "train"), ("valid", "val"), ("test", "test")):
        for name in ("smoking detection", "vape Project"):
            copy_records(name, all_records[name][source_split], output_split, output_root)

    data_yaml = write_unified_yaml(output_root)
    summary = summarize_dataset(output_root)
    if summary["test"]["images"] == 0:
        warnings.warn("No test images were merged; a separate test evaluation will be skipped.")
    for class_name in CLASS_NAMES:
        if summary["test"][class_name] < 10:
            warnings.warn(
                f"Test split has only {summary['test'][class_name]} {class_name} instance(s); "
                "per-class test metrics for this class will be unreliable."
            )
    save_sample_visualizations(output_root)
    print(f"\nDataset prepared: {data_yaml}")
    return data_yaml, summary


def batch_value(value: str) -> int:
    """Translate the user-friendly 'auto' option to Ultralytics autobatch (-1)."""
    if value.casefold() == "auto":
        return -1
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError("--batch must be -1, a positive integer, or 'auto'.") from exc
    if parsed != -1 and parsed < 1:
        raise ValueError("--batch must be -1, a positive integer, or 'auto'.")
    return parsed


def train_model(args: argparse.Namespace, data_yaml: Path) -> Path:
    """Train one pretrained YOLOv8n detector with moderate online augmentation."""
    if not 20 <= args.epochs <= 50:
        raise ValueError("--epochs must be between 20 and 50 for this project configuration.")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is required for training. Install with: "
            "python -m pip install ultralytics"
        ) from exc
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch_value(args.batch),
        patience=10,
        seed=RANDOM_SEED,
        deterministic=True,
        workers=2,
        project=str(args.output_dir.resolve() / "runs"),
        name="yolov8n_smoke_vape",
        plots=True,
        # Moderate transforms broaden lighting/viewpoint coverage without vertical flips.
        hsv_h=0.015,
        hsv_s=0.50,
        hsv_v=0.30,
        degrees=5.0,
        translate=0.10,
        scale=0.30,
        shear=0.0,
        perspective=0.0005,
        fliplr=0.50,
        flipud=0.0,
        mosaic=0.50,
        close_mosaic=10,
        mixup=0.0,
        copy_paste=0.0,
        verbose=True,
    )
    run_dir = Path(model.trainer.save_dir)
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Training finished but best checkpoint was not found: {best_weights}")
    print(f"\nBest weights: {best_weights}")
    print(f"Training plots (including results.png): {run_dir}")
    return best_weights


def report_metrics(results, split: str) -> None:
    """Print the requested aggregate metrics and per-class mAP50-95."""
    box = results.box
    print(f"\n--- {split} evaluation ---")
    print(f"Precision:  {float(box.mp):.4f}")
    print(f"Recall:     {float(box.mr):.4f}")
    print(f"mAP50:      {float(box.map50):.4f}")
    print(f"mAP50-95:   {float(box.map):.4f}")
    per_class = list(box.maps)
    for class_id, class_name in enumerate(CLASS_NAMES):
        if class_id < len(per_class):
            print(f"{class_name} mAP50-95: {float(per_class[class_id]):.4f}")
    speed = getattr(results, "speed", {}) or {}
    if speed:
        print(
            "Speed per image (ms): "
            + ", ".join(f"{key}={value:.2f}" for key, value in speed.items())
        )
    if getattr(results, "save_dir", None):
        print(f"Evaluation plots and outputs: {results.save_dir}")


def evaluate_model(weights: Path, data_yaml: Path, dataset_root: Path, output_root: Path) -> None:
    """Evaluate on validation and, when available, the held-out test split."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is required for evaluation. Install with: "
            "python -m pip install ultralytics"
        ) from exc
    model = YOLO(str(weights))
    validation = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=640,
        plots=True,
        project=str(output_root / "runs"),
        name="validation",
        exist_ok=True,
    )
    report_metrics(validation, "validation")

    test_images = list((dataset_root / "test" / "images").glob("*"))
    test_images = [path for path in test_images if path.suffix.casefold() in IMAGE_EXTENSIONS]
    if not test_images:
        warnings.warn("No merged test images; skipping held-out test evaluation.")
        return
    test = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=640,
        plots=True,
        project=str(output_root / "runs"),
        name="test",
        exist_ok=True,
    )
    report_metrics(test, "test")


def resolve_inference_source(source: str) -> str | list[str]:
    """Expand a folder recursively because Ultralytics does not recurse into nested folders."""
    source_path = Path(source).expanduser()
    if not source_path.is_dir():
        return source

    files = sorted(
        (
            path for path in source_path.rglob("*")
            if path.is_file() and path.suffix.casefold() in INFERENCE_EXTENSIONS
        ),
        key=lambda path: str(path).casefold(),
    )
    if not files:
        raise ValueError(f"No supported images or videos found under {source_path}.")
    print(f"Found {len(files)} supported image/video file(s) recursively under {source_path}.")
    return [str(path) for path in files]


def run_inference(weights: Path, source: str, output_root: Path, confidence: float) -> None:
    """Predict on still images/video and print each detected class and confidence."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is required for inference. Install with: "
            "python -m pip install ultralytics"
        ) from exc
    model = YOLO(str(weights))
    inference_source = resolve_inference_source(source)
    results = model.predict(
        source=inference_source,
        conf=confidence,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(output_root / "inference"),
        name="predictions",
        exist_ok=True,
        verbose=False,
    )
    detections = Counter()
    confidence_sums = Counter()
    total = 0
    print("\n--- Inference detections ---")
    for result in results:
        names = result.names
        if result.boxes is None:
            continue
        for box in result.boxes:
            class_id = int(box.cls.item())
            score = float(box.conf.item())
            class_name = names[class_id]
            detections[class_name] += 1
            confidence_sums[class_name] += score
            total += 1
            if total <= 30:
                print(f"{result.path}: {class_name} confidence={score:.3f}")
    print(f"Total detections: {total}")
    for class_name, count in detections.items():
        print(f"{class_name}: {count} detection(s), mean confidence={confidence_sums[class_name] / count:.3f}")
    if total > 30:
        print("Only the first 30 detections were printed.")
    print(f"Annotated images/video and confidence-label text saved in {output_root / 'inference' / 'predictions'}")


def main() -> None:
    args = parse_args()
    random.seed(RANDOM_SEED)
    dataset_root = args.dataset_dir.resolve()
    output_root = args.output_dir.resolve()
    data_yaml, _ = load_combined_dataset(dataset_root, output_root)
    weights = args.weights.resolve() if args.weights else None

    if args.action == "train":
        weights = train_model(args, data_yaml)
        evaluate_model(weights, data_yaml, dataset_root, output_root)
        if args.source:
            run_inference(weights, args.source, output_root, args.conf)
    elif args.action == "evaluate":
        if weights is None:
            weights = output_root / "runs" / "yolov8n_smoke_vape" / "weights" / "best.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"Model weights not found: {weights}")
        evaluate_model(weights, data_yaml, dataset_root, output_root)
    elif args.action == "infer":
        if not args.source:
            raise ValueError("--source is required with --action infer.")
        if weights is None:
            weights = output_root / "runs" / "yolov8n_smoke_vape" / "weights" / "best.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"Model weights not found: {weights}")
        run_inference(weights, args.source, output_root, args.conf)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, ValueError, OSError, yaml.YAMLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
