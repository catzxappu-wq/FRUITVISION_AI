"""
FRUITVISION AI - Automated Directory Structure Generator
Creates the complete modular project folder structure and initializes
metadata CSV schemas required for dataset tracking and verification.
"""

from pathlib import Path
import csv
import sys


PROJECT_ROOT = Path(__file__).resolve().parent

DIRECTORIES = [
    # Core application modules
    "data_collection",
    "image_processing",
    "training",
    "models",
    "models/yolo",
    "models/ripeness",
    "models/freshness",
    "models/weather",
    "weather",
    "prediction",
    "database",
    "templates",
    "templates/auth",
    "templates/dashboard",
    "static",
    "static/css",
    "static/js",
    "static/uploads",
    "static/processed",
    "results",
    "results/yolo",
    "results/ripeness",
    "results/freshness",
    "results/weather",
    "results/comparisons",
    "results/reports",
    "documentation",
    "documentation/diagrams",
    "tests",

    # Datasets structure (exact layout required by specification)
    "datasets",
    "datasets/raw",
    "datasets/_cache",
    "datasets/object_detection",
    "datasets/object_detection/images/train",
    "datasets/object_detection/images/val",
    "datasets/object_detection/images/test",
    "datasets/object_detection/labels/train",
    "datasets/object_detection/labels/val",
    "datasets/object_detection/labels/test",
    "datasets/ripeness",
    "datasets/ripeness/train",
    "datasets/ripeness/val",
    "datasets/ripeness/test",
    "datasets/freshness",
    "datasets/freshness/train",
    "datasets/freshness/val",
    "datasets/freshness/test",
    "datasets/produce_catalog",
    "datasets/produce_catalog/train",
    "datasets/produce_catalog/val",
    "datasets/produce_catalog/test",
    "datasets/metadata",
]

METADATA_SCHEMAS = {
    "datasets/metadata/source_registry.csv": [
        "source_id",
        "source_name",
        "platform",
        "url",
        "license",
        "task_type",
        "download_date",
        "raw_file_count",
        "verified_file_count",
        "notes",
    ],
    "datasets/metadata/image_metadata.csv": [
        "image_id",
        "task_type",
        "source_id",
        "original_filename",
        "stored_path",
        "category",
        "produce_type",
        "ripeness_label",
        "freshness_label",
        "defect_labels",
        "width",
        "height",
        "file_size_bytes",
        "sha256",
        "dhash",
        "group_identity",
        "is_augmented",
        "split",
    ],
    "datasets/metadata/labels.csv": [
        "label_id",
        "task_type",
        "class_index",
        "class_name",
        "produce_category",
        "produce_type",
        "description",
    ],
    "datasets/metadata/split_manifest.csv": [
        "image_id",
        "task_type",
        "group_identity",
        "split",
        "stored_path",
        "label_path",
        "class_label",
        "source_id",
    ],
    "datasets/metadata/weather_metadata.csv": [
        "record_id",
        "location_name",
        "latitude",
        "longitude",
        "observation_date",
        "temperature_c",
        "temp_min_c",
        "temp_max_c",
        "relative_humidity_pct",
        "rainfall_mm",
        "wind_speed_kmh",
        "hist_7d_avg_temp_c",
        "hist_7d_avg_humidity_pct",
        "exposure_type",
        "storage_condition",
        "source_api",
    ],
}


def create_project_structure(root: Path = PROJECT_ROOT) -> dict:
    """Create all project directories, package __init__.py files, and CSV headers."""
    created_dirs = 0
    created_files = 0

    for rel_dir in DIRECTORIES:
        dir_path = root / rel_dir
        if not dir_path.exists():
            dir_path.mkdir(parents=True, exist_ok=True)
            created_dirs += 1

    python_packages = [
        "data_collection",
        "image_processing",
        "training",
        "weather",
        "prediction",
        "database",
        "tests",
    ]
    for pkg in python_packages:
        init_file = root / pkg / "__init__.py"
        if not init_file.exists():
            init_file.write_text(f'"""FRUITVISION AI - {pkg} package."""\n', encoding="utf-8")
            created_files += 1

    for rel_csv, headers in METADATA_SCHEMAS.items():
        csv_path = root / rel_csv
        if not csv_path.exists():
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(headers)
            created_files += 1

    return {
        "root": str(root),
        "total_directories": len(DIRECTORIES),
        "newly_created_directories": created_dirs,
        "newly_created_files": created_files,
    }


if __name__ == "__main__":
    summary = create_project_structure()
    print(f"[FRUITVISION AI] Project root: {summary['root']}")
    print(
        f"[FRUITVISION AI] Verified {summary['total_directories']} directories "
        f"({summary['newly_created_directories']} newly created, "
        f"{summary['newly_created_files']} files initialized)."
    )
    sys.exit(0)
