"""Safely merge a one-class Roboflow Vape export into the combined dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import yaml


SPLITS = ("train", "valid", "test")
SPLIT_PRIORITY = {"train": 0, "valid": 1, "test": 2}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MANIFEST_NAME = "vape_v2_merge_manifest.json"
DATASET_URL = "https://universe.roboflow.com/dj3/vape-xkhqs/dataset/2"


@dataclass
class ArchiveRecord:
    split: str
    member: zipfile.ZipInfo
    label_member: zipfile.ZipInfo
    source_group: str
    image_hash: str
    rows: list[str]


@dataclass
class ExistingRecord:
    split: str
    image_path: Path
    label_path: Path
    source_group: str
    rows: list[str]


def source_group(stem: str) -> str:
    value = stem.casefold()
    for prefix_type in ("vape_v2", "vape_reassigned"):
        for split in SPLITS:
            prefix = f"{prefix_type}_{split}_"
            if value.startswith(prefix):
                value = value[len(prefix):]
                break
    if value.startswith("vape_"):
        value = value[len("vape_"):]
    if ".rf." in value:
        value = value.split(".rf.", 1)[0]
    return value


def parse_vape_label(text: str, member_name: str) -> tuple[list[str], Counter]:
    rows = []
    stats = Counter()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            class_id = int(fields[0])
            coordinates = [float(value) for value in fields[1:]]
        except (ValueError, IndexError) as exc:
            raise ValueError(f"{member_name}:{line_number}: invalid numeric annotation") from exc
        if class_id != 0:
            raise ValueError(f"{member_name}:{line_number}: expected source class 0, got {class_id}")
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError(f"{member_name}:{line_number}: coordinates must be finite and normalized")

        if len(coordinates) == 4:
            x_center, y_center, width, height = coordinates
            x_min, y_min = x_center - width / 2, y_center - height / 2
            x_max, y_max = x_center + width / 2, y_center + height / 2
            stats["box_rows"] += 1
        elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
            x_values, y_values = coordinates[::2], coordinates[1::2]
            x_min, x_max = min(x_values), max(x_values)
            y_min, y_max = min(y_values), max(y_values)
            stats["polygon_rows"] += 1
        else:
            raise ValueError(
                f"{member_name}:{line_number}: expected a 5-field box or a polygon with at least 3 points"
            )

        width, height = x_max - x_min, y_max - y_min
        if width <= 0 or height <= 0 or min(x_min, y_min) < -1e-6 or max(x_max, y_max) > 1 + 1e-6:
            raise ValueError(f"{member_name}:{line_number}: degenerate or out-of-bounds annotation")
        x_min, y_min = max(0.0, x_min), max(0.0, y_min)
        x_max, y_max = min(1.0, x_max), min(1.0, y_max)
        x_center, y_center = (x_min + x_max) / 2, (y_min + y_max) / 2
        width, height = x_max - x_min, y_max - y_min
        rows.append(f"1 {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}")
    return rows, stats


def parse_existing_label(path: Path) -> list[str]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: existing dataset must contain YOLO detection boxes")
        try:
            class_id = int(fields[0])
            coords = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: invalid numeric annotation") from exc
        if class_id not in (0, 1) or not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
            raise ValueError(f"{path}:{line_number}: invalid class ID or normalized coordinates")
        x_center, y_center, width, height = coords
        if width <= 0 or height <= 0:
            raise ValueError(f"{path}:{line_number}: box width and height must be positive")
        if (
            x_center - width / 2 < -1e-6
            or y_center - height / 2 < -1e-6
            or x_center + width / 2 > 1 + 1e-6
            or y_center + height / 2 > 1 + 1e-6
        ):
            raise ValueError(f"{path}:{line_number}: box extends outside normalized image bounds")
        rows.append(" ".join(fields))
    return rows


def validate_archive(archive_path: Path) -> tuple[list[ArchiveRecord], str, Counter]:
    total_size = 0
    members_by_name = defaultdict(list)
    stats = Counter()
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in info.filename:
                raise ValueError(f"Unsafe ZIP member path: {info.filename}")
            total_size += info.file_size
            if info.file_size > 100 * 1024 * 1024 or total_size > 2 * 1024 * 1024 * 1024:
                raise ValueError("ZIP exceeds the safe input size limit")
            members_by_name[info.filename].append(info)

        for member_name, entries in members_by_name.items():
            if len(entries) > 1:
                hashes = {hashlib.sha256(archive.read(entry)).hexdigest() for entry in entries}
                if member_name != "data.yaml" or len(hashes) != 1:
                    raise ValueError(f"Unexpected duplicate ZIP member: {member_name}")

        yaml_entries = members_by_name.get("data.yaml", [])
        if not yaml_entries:
            raise ValueError("ZIP is missing its root data.yaml")
        config = yaml.safe_load(archive.read(yaml_entries[0]))
        if not isinstance(config, dict) or config.get("nc") != 1 or config.get("names") != ["vape"]:
            raise ValueError("Expected a one-class Vape dataset with names: ['vape']")

        image_members = {}
        label_members = {}
        for member_name, entries in members_by_name.items():
            path = PurePosixPath(member_name)
            if len(path.parts) == 3 and path.parts[0] in SPLITS:
                split, kind, filename = path.parts
                extension = Path(filename).suffix.casefold()
                if kind == "images" and extension in IMAGE_EXTENSIONS:
                    image_members[(split, Path(filename).stem)] = entries[0]
                elif kind == "labels" and extension == ".txt":
                    label_members[(split, Path(filename).stem)] = entries[0]

        if not image_members:
            raise ValueError("ZIP contains no split images")
        if set(image_members) != set(label_members):
            missing_labels = sorted(set(image_members) - set(label_members))
            orphan_labels = sorted(set(label_members) - set(image_members))
            raise ValueError(
                f"Image/label pairs do not match (missing labels: {missing_labels[:5]}, "
                f"orphan labels: {orphan_labels[:5]})"
            )

        records = []
        archive_hashes = set()
        for (split, stem), image_member in sorted(image_members.items()):
            label_member = label_members[(split, stem)]
            image_bytes = archive.read(image_member)
            image_hash = hashlib.sha256(image_bytes).hexdigest()
            if image_hash in archive_hashes:
                raise ValueError(f"Exact duplicate image bytes appear more than once: {image_member.filename}")
            archive_hashes.add(image_hash)
            image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.size == 0:
                raise ValueError(f"Unreadable image in ZIP: {image_member.filename}")
            label_text = archive.read(label_member).decode("utf-8")
            rows, label_stats = parse_vape_label(label_text, label_member.filename)
            stats.update(label_stats)
            if not rows:
                stats["empty_label_files"] += 1
            records.append(
                ArchiveRecord(
                    split=split,
                    member=image_member,
                    label_member=label_member,
                    source_group=source_group(stem),
                    image_hash=image_hash,
                    rows=rows,
                )
            )
        return records, file_sha256(archive_path), stats


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_existing(dataset_root: Path) -> tuple[list[ExistingRecord], dict[str, ExistingRecord]]:
    records = []
    by_hash = {}
    for split in SPLITS:
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing {split}/images or {split}/labels under {dataset_root}")
        images = [
            path for path in sorted(image_dir.iterdir())
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        ]
        image_stems = {path.stem.casefold() for path in images}
        label_stems = {path.stem.casefold() for path in label_dir.glob("*.txt")}
        if image_stems != label_stems:
            raise ValueError(f"{split}: image and label filenames do not form exact pairs")
        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(f"Missing label file for {image_path}")
            rows = parse_existing_label(label_path)
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in by_hash:
                raise ValueError(f"Existing dataset already has exact duplicate image content: {image_path}")
            record = ExistingRecord(
                split=split,
                image_path=image_path,
                label_path=label_path,
                source_group=source_group(image_path.stem),
                rows=rows,
            )
            records.append(record)
            by_hash[digest] = record
    return records, by_hash


def verify_dataset(dataset_root: Path) -> dict[str, dict[str, int]]:
    summary = {}
    hashes = {}
    vape_groups = defaultdict(set)
    for split in SPLITS:
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        counts = Counter()
        images = [p for p in image_dir.iterdir() if p.is_file() and p.suffix.casefold() in IMAGE_EXTENSIONS]
        labels = list(label_dir.glob("*.txt"))
        if len(images) != len(labels):
            raise ValueError(f"{split}: {len(images)} images but {len(labels)} label files")
        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(f"Missing label after merge: {label_path}")
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in hashes:
                raise ValueError(f"Exact image duplicate across splits: {image_path} and {hashes[digest]}")
            hashes[digest] = image_path
            rows = parse_existing_label(label_path)
            counts["images"] += 1
            for row in rows:
                class_id = int(row.split()[0])
                counts["Smoke" if class_id == 0 else "Vape"] += 1
                if class_id == 1:
                    vape_groups[source_group(image_path.stem)].add(split)
        summary[split] = dict(counts)
    conflicts = {group: sorted(splits) for group, splits in vape_groups.items() if len(splits) > 1}
    if conflicts:
        raise ValueError(f"Vape source groups still cross splits: {list(conflicts.items())[:10]}")
    return summary


def destination_name(record: ArchiveRecord) -> str:
    filename = f"vape_v2_{record.split}_{PurePosixPath(record.member.filename).name}"
    if len(filename) > 240:
        suffix = Path(filename).suffix
        digest = record.image_hash[:16]
        filename = f"vape_v2_{record.split}_{digest}{suffix}"
    return filename


def merge(archive_path: Path, dataset_root: Path, apply_changes: bool, delete_archive: bool) -> None:
    archive_path = archive_path.resolve()
    dataset_root = dataset_root.resolve()
    if archive_path == dataset_root or dataset_root in archive_path.parents:
        raise ValueError("Keep the source ZIP outside the combined dataset directory")
    if not archive_path.is_file():
        raise FileNotFoundError(f"Vape ZIP not found: {archive_path}")
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Combined dataset directory not found: {dataset_root}")
    manifest_path = dataset_root / MANIFEST_NAME
    if manifest_path.exists():
        raise FileExistsError(f"Merge manifest already exists: {manifest_path}; refusing to merge twice")
    if delete_archive and not apply_changes:
        raise ValueError("--delete-archive requires --apply")

    incoming, archive_hash, label_stats = validate_archive(archive_path)
    existing, existing_by_hash = read_existing(dataset_root)

    groups = defaultdict(set)
    existing_vape_records = []
    for record in existing:
        if any(row.startswith("1 ") for row in record.rows):
            groups[record.source_group].add(record.split)
            existing_vape_records.append(record)

    duplicate_count = 0
    promoted_labels = {}
    incoming_hashes = set()
    for record in incoming:
        groups[record.source_group].add(record.split)
        existing_match = existing_by_hash.get(record.image_hash)
        if existing_match is not None:
            duplicate_count += 1
            groups[existing_match.source_group].add(existing_match.split)
            old_classes = {int(row.split()[0]) for row in existing_match.rows}
            new_classes = {int(row.split()[0]) for row in record.rows}
            if old_classes and old_classes != {1}:
                raise ValueError(
                    f"Image overlap has conflicting classes: {existing_match.image_path} "
                    f"versus {record.member.filename}"
                )
            if not old_classes and new_classes:
                promoted_labels[existing_match.label_path] = record.rows
                if existing_match not in existing_vape_records:
                    existing_vape_records.append(existing_match)
            if old_classes == {1} and not new_classes:
                continue
        else:
            incoming_hashes.add(record.image_hash)

    target_split = {
        group: min(splits, key=lambda split: SPLIT_PRIORITY[split])
        for group, splits in groups.items()
    }
    new_records = [record for record in incoming if record.image_hash in incoming_hashes]
    moves = [
        record for record in existing_vape_records
        if target_split[record.source_group] != record.split
    ]
    moving_paths = {
        path
        for record in moves
        for path in (record.image_path, record.label_path)
    }
    reserved_images = {
        (split, path.name.casefold())
        for split in SPLITS
        for path in (dataset_root / split / "images").iterdir()
        if path.is_file() and path not in moving_paths
    }
    reserved_labels = {
        (split, path.name.casefold())
        for split in SPLITS
        for path in (dataset_root / split / "labels").glob("*.txt")
        if path not in moving_paths
    }
    relocation_names = {}
    name_conflicts = []
    for index, record in enumerate(moves):
        target = target_split[record.source_group]
        filename = f"vape_reassigned_{record.split}_{record.image_path.name}"
        if len(filename) > 240:
            filename = f"vape_reassigned_{record.split}_{file_sha256(record.image_path)[:16]}{record.image_path.suffix}"
        label_name = f"{Path(filename).stem}.txt"
        image_key = (target, filename.casefold())
        label_key = (target, label_name.casefold())
        if image_key in reserved_images or label_key in reserved_labels:
            name_conflicts.append(filename)
        reserved_images.add(image_key)
        reserved_labels.add(label_key)
        relocation_names[record.image_path] = filename
    for record in new_records:
        split = target_split[record.source_group]
        filename = destination_name(record)
        image_key = (split, filename.casefold())
        label_key = (split, f"{Path(filename).stem}.txt".casefold())
        if image_key in reserved_images or label_key in reserved_labels:
            name_conflicts.append(filename)
        reserved_images.add(image_key)
        reserved_labels.add(label_key)
    if name_conflicts:
        raise FileExistsError(f"Incoming output filenames conflict with existing files: {name_conflicts[:5]}")

    print(f"ZIP images validated: {len(incoming)}")
    print(f"New images to add: {len(new_records)}")
    print(f"Exact duplicates to skip: {duplicate_count}")
    print(f"Existing Vape labels to recover from matching ZIP annotations: {len(promoted_labels)}")
    print(f"Existing Vape image/label pairs to move for group isolation: {len(moves)}")
    print(f"Polygon annotations to convert to bounding boxes: {label_stats['polygon_rows']}")
    print(f"Existing Vape source groups to place: {len(groups)}")
    if not apply_changes:
        print("Dry run only. No dataset files or ZIP files were changed.")
        return

    stage = Path(tempfile.mkdtemp(prefix="vape-merge-", dir=str(dataset_root.parent)))
    staged_new = []
    staged_updates = {}
    staged_backups = {}
    staged_moves = []
    created_files = []
    manifest = {
        "source_archive": archive_path.name,
        "source_archive_sha256": archive_hash,
        "source_dataset": DATASET_URL,
        "license": "CC BY 4.0 (per ZIP data.yaml)",
        "class_mapping": {"source_class_0": "Vape (combined class 1)"},
        "polygon_conversion": "polygon vertices converted to their enclosing YOLO xywh box",
        "duplicate_images_skipped": duplicate_count,
        "new_images_added": len(new_records),
        "existing_labels_recovered": len(promoted_labels),
        "existing_vape_pairs_reassigned": len(moves),
        "converted_polygon_rows": label_stats["polygon_rows"],
        "source_groups_assigned_by_priority": "train, then valid, then test",
        "split_group_counts": dict(Counter(target_split.values())),
    }

    try:
        with zipfile.ZipFile(archive_path) as archive:
            for index, record in enumerate(new_records):
                filename = destination_name(record)
                staged_image = stage / "new" / "images" / filename
                staged_label = stage / "new" / "labels" / f"{Path(filename).stem}.txt"
                staged_image.parent.mkdir(parents=True, exist_ok=True)
                staged_label.parent.mkdir(parents=True, exist_ok=True)
                staged_image.write_bytes(archive.read(record.member))
                staged_label.write_text("\n".join(record.rows) + ("\n" if record.rows else ""), encoding="utf-8")
                staged_new.append(
                    (staged_image, staged_label, target_split[record.source_group], filename)
                )

        for index, (label_path, rows) in enumerate(promoted_labels.items()):
            backup = stage / "backups" / f"{index}.txt"
            update = stage / "updates" / f"{index}.txt"
            backup.parent.mkdir(parents=True, exist_ok=True)
            update.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(label_path, backup)
            update.write_text("\n".join(rows) + "\n", encoding="utf-8")
            staged_backups[label_path] = backup
            staged_updates[label_path] = update

        for index, record in enumerate(moves):
            target = target_split[record.source_group]
            filename = relocation_names[record.image_path]
            image_destination = dataset_root / target / "images" / filename
            label_destination = dataset_root / target / "labels" / f"{Path(filename).stem}.txt"
            image_destination.parent.mkdir(parents=True, exist_ok=True)
            label_destination.parent.mkdir(parents=True, exist_ok=True)
            staged_image = stage / "moves" / f"{index}.image"
            staged_label = stage / "moves" / f"{index}.label"
            staged_image.parent.mkdir(parents=True, exist_ok=True)
            staged_moves.append(
                (record.image_path, record.label_path, staged_image, staged_label, image_destination, label_destination)
            )
            record.image_path.rename(staged_image)
            record.label_path.rename(staged_label)

        for _, _, staged_image, staged_label, image_destination, label_destination in staged_moves:
            staged_image.rename(image_destination)
            staged_label.rename(label_destination)

        final_label_paths = {
            record.label_path: dataset_root / target_split[record.source_group] / "labels"
            / f"{Path(relocation_names[record.image_path]).stem}.txt"
            for record in moves
        }
        for label_path, update in staged_updates.items():
            final_label_path = final_label_paths.get(label_path, label_path)
            update.replace(final_label_path)

        for staged_image, staged_label, split, filename in staged_new:
            image_destination = dataset_root / split / "images" / filename
            label_destination = dataset_root / split / "labels" / f"{Path(filename).stem}.txt"
            image_destination.parent.mkdir(parents=True, exist_ok=True)
            label_destination.parent.mkdir(parents=True, exist_ok=True)
            staged_image.rename(image_destination)
            created_files.append(image_destination)
            staged_label.rename(label_destination)
            created_files.append(label_destination)

        summary = verify_dataset(dataset_root)
        manifest["final_splits"] = summary
        (stage / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (stage / MANIFEST_NAME).replace(manifest_path)
        created_files.append(manifest_path)
    except Exception:
        for path in reversed(created_files):
            if path.exists():
                path.unlink()
        move_by_label = {original_label: staged_label for _, original_label, _, staged_label, _, _ in staged_moves}
        destination_by_label = {original_label: destination for _, original_label, _, _, _, destination in staged_moves}
        for original_label, backup in staged_backups.items():
            if not backup.exists():
                continue
            staged_label = move_by_label.get(original_label)
            destination = destination_by_label.get(original_label)
            if destination is not None and destination.exists():
                backup.replace(destination)
            elif staged_label is not None and staged_label.exists():
                backup.replace(staged_label)
            else:
                backup.replace(original_label)
        for original_image, original_label, staged_image, staged_label, image_destination, label_destination in reversed(staged_moves):
            if label_destination.exists():
                label_destination.rename(original_label)
            elif staged_label.exists():
                staged_label.rename(original_label)
            if image_destination.exists():
                image_destination.rename(original_image)
            elif staged_image.exists():
                staged_image.rename(original_image)
        shutil.rmtree(stage, ignore_errors=True)
        raise

    shutil.rmtree(stage, ignore_errors=True)
    print("Combined dataset verified:")
    for split, counts in summary.items():
        print(
            f"  {split}: {counts.get('images', 0)} images, "
            f"{counts.get('Smoke', 0)} Smoke boxes, {counts.get('Vape', 0)} Vape boxes"
        )
    print(f"Merge manifest: {manifest_path}")

    if delete_archive:
        if file_sha256(archive_path) != archive_hash:
            raise ValueError("ZIP changed after import; it was not deleted")
        archive_path.unlink()
        print(f"Removed verified source ZIP: {archive_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    project_root = Path(__file__).resolve().parent
    parser.add_argument("--archive", type=Path, default=project_root / "Vape.v2i.yolo26.zip")
    parser.add_argument("--dataset", type=Path, default=project_root / "combined_smoke_vape")
    parser.add_argument("--apply", action="store_true", help="apply the validated merge; default is dry run")
    parser.add_argument(
        "--delete-archive",
        action="store_true",
        help="delete the ZIP only after the merge and all post-merge checks pass",
    )
    args = parser.parse_args()
    merge(args.archive, args.dataset, args.apply, args.delete_archive)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, ValueError, OSError, zipfile.BadZipFile, yaml.YAMLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
