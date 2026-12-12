"""
FRUITVISION AI - Phase 1 & Phase 2 Verification Tests
Validates folder structure, config, produce taxonomy, metadata schemas,
and dataset verification/leakage-free splitting logic.
"""

import csv
import json
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
from setup_folders import DIRECTORIES, METADATA_SCHEMAS, create_project_structure  # noqa: E402
from data_collection.produce_catalog import CATALOG, ProduceSpec  # noqa: E402
from data_collection.verify_dataset import assign_group_splits  # noqa: E402


def test_directory_structure_exists():
    create_project_structure(PROJECT_ROOT)
    for rel_dir in DIRECTORIES:
        assert (PROJECT_ROOT / rel_dir).is_dir(), f"Missing directory: {rel_dir}"


def test_metadata_csv_headers():
    for rel_csv, expected_headers in METADATA_SCHEMAS.items():
        csv_path = PROJECT_ROOT / rel_csv
        assert csv_path.exists(), f"Missing metadata CSV: {rel_csv}"
        with csv_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            headers = next(reader)
        assert headers == expected_headers


def test_produce_catalog_coverage_and_ripeness_rules():
    assert len(CATALOG.fruits()) >= 28
    assert len(CATALOG.vegetables()) >= 28

    # Biological ripeness mapping checks
    assert CATALOG.get_biological_ripeness_label("Banana", "unripe") == "Green"
    assert CATALOG.get_biological_ripeness_label("Banana", "semi_ripe") == "Turning"
    assert CATALOG.get_biological_ripeness_label("Tomato", "ripe") == "Red-Ripe"
    assert CATALOG.get_biological_ripeness_label("Potato", "ripe").startswith("Maturity/Freshness")

    # Alias resolution checks
    assert CATALOG.resolve("Eggplant").canonical_name == "brinjal"
    assert CATALOG.resolve("Bell Pepper").canonical_name == "capsicum"
    assert CATALOG.resolve("UnsupportedAlienFruit") is None


def test_dynamic_category_extension(tmp_path):
    custom_file = tmp_path / "custom_categories.json"
    from data_collection.produce_catalog import ProduceCatalog

    cat = ProduceCatalog(custom_path=custom_file)
    new_spec = ProduceSpec(
        canonical_name="starfruit",
        display_name="Starfruit",
        category="fruit",
        ripeness_applicable=True,
        ripeness_stages=["Green", "Yellow-Ripe", "Overripe"],
    )
    cat.add_category(new_spec, persist=True)
    reloaded = ProduceCatalog(custom_path=custom_file)
    assert reloaded.resolve("Starfruit") is not None
    assert reloaded.resolve("Starfruit").canonical_name == "starfruit"


def test_leakage_free_group_split():
    # Create 20 groups, each with 2 augmented/related items
    records = []
    for g in range(20):
        for copy_i in range(2):
            records.append(
                {
                    "image_id": f"img_{g}_{copy_i}",
                    "group_identity": f"grp_{g}",
                    "ripeness_label": "ripe" if g % 2 == 0 else "unripe",
                    "split": "",
                }
            )

    assign_group_splits(records, train_ratio=0.70, val_ratio=0.15, seed=Config.RANDOM_SEED)

    # Verify same group_identity never crosses splits
    group_splits = {}
    for r in records:
        gid = r["group_identity"]
        if gid in group_splits:
            assert group_splits[gid] == r["split"], f"Data leakage detected for {gid}"
        else:
            group_splits[gid] = r["split"]

    split_counts = {"train": 0, "val": 0, "test": 0}
    for r in records:
        split_counts[r["split"]] += 1
    assert split_counts["train"] > split_counts["val"]
    assert split_counts["val"] > 0
    assert split_counts["test"] > 0


def test_materialized_datasets_meet_targets_and_no_leakage():
    stats_path = Config.METADATA_DIR / "dataset_statistics.json"
    manifest_path = Config.METADATA_DIR / "split_manifest.csv"
    yaml_path = Config.OBJ_DET_DIR / "data.yaml"
    assert stats_path.exists()
    assert manifest_path.exists()
    assert yaml_path.exists()

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["total_verified_images"] >= 18000
    assert stats["tasks"]["object_detection"]["total"] >= 10000
    assert stats["tasks"]["ripeness"]["total"] >= 5000
    assert stats["tasks"]["freshness"]["total"] >= 3000

    # Verify zero group leakage across splits in real split_manifest.csv
    seen_groups = {}
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["task_type"], row["group_identity"])
            if key in seen_groups:
                assert seen_groups[key] == row["split"], f"Leakage in {key}"
            else:
                seen_groups[key] = row["split"]

