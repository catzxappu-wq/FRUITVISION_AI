"""
FRUITVISION AI - Dataset Verification, Deduplication & Leakage-Free Splitting (Phase 2 & 3)
1. Verifies every staged image (readable, non-corrupted, valid dimensions).
2. Computes SHA-256 exact hash and dHash perceptual hash to detect duplicates.
3. Removes corrupted and duplicate records within each task dataset.
4. Splits data into 70% Train / 15% Val / 15% Test grouped by group_identity
   so augmented or same-specimen/source frames never leak across splits.
5. Materializes final datasets under datasets/{object_detection,ripeness,freshness,produce_catalog}/
   and writes split_manifest.csv, updated image_metadata.csv, source_registry.csv,
   and dataset_statistics.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imagehash
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402


def compute_hashes(img_path: Path) -> Tuple[str, str]:
    raw_bytes = img_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    with Image.open(img_path) as im:
        im.load()
        rgb = im.convert("RGB")
        dh = str(imagehash.dhash(rgb))
    return sha, dh


def assign_group_splits(
    task_records: List[Dict],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    """
    Assign 'train', 'val', or 'test' to each record in-place while keeping all
    members of the same group_identity in the exact same split (zero leakage).
    """
    rng = random.Random(seed)
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for rec in task_records:
        groups[rec["group_identity"]].append(rec)

    # Stratify at group level by primary class label
    by_label: Dict[str, List[str]] = defaultdict(list)
    for gid, grecs in groups.items():
        lbl = grecs[0].get("ripeness_label") or grecs[0].get("freshness_label") or grecs[0].get("produce_type") or "other"
        by_label[lbl].append(gid)

    for lbl, gids in by_label.items():
        rng.shuffle(gids)
        total_items = sum(len(groups[g]) for g in gids)
        train_cap = total_items * train_ratio
        val_cap = total_items * (train_ratio + val_ratio)

        running = 0
        for idx, gid in enumerate(gids):
            if idx == 0 or running < train_cap:
                split = "train"
            elif running < val_cap:
                split = "val"
            else:
                split = "test"
            for rec in groups[gid]:
                rec["split"] = split
            running += len(groups[gid])


def _fast_transfer(src: Path, dst: Path, move: bool) -> None:
    if move:
        try:
            os.replace(src, dst)
            return
        except OSError:
            pass
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(src, dst)


def materialize_record(rec: Dict, staging_root: Path, move_from_staging: bool = True) -> Tuple[Path, str]:
    task = rec["task_type"]
    split = rec["split"]
    src_img = Config.DATASETS_DIR / rec["stored_path"].replace("\\", "/")

    if task == "object_detection":
        dst_img = Config.OBJ_DET_DIR / "images" / split / src_img.name
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        _fast_transfer(src_img, dst_img, move_from_staging)

        src_lbl = staging_root / "object_detection" / "labels" / f"{src_img.stem}.txt"
        dst_lbl = Config.OBJ_DET_DIR / "labels" / split / f"{src_img.stem}.txt"
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        if src_lbl.exists():
            _fast_transfer(src_lbl, dst_lbl, move_from_staging)
        return dst_img, dst_lbl.relative_to(Config.DATASETS_DIR).as_posix()

    if task == "ripeness":
        cls_name = rec["ripeness_label"] or "unknown"
        dst_img = Config.RIPENESS_DIR / split / cls_name / src_img.name
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        _fast_transfer(src_img, dst_img, move_from_staging)
        return dst_img, cls_name

    if task == "freshness":
        cls_name = rec["freshness_label"] or "unknown"
        dst_img = Config.FRESHNESS_DIR / split / cls_name / src_img.name
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        _fast_transfer(src_img, dst_img, move_from_staging)
        return dst_img, cls_name

    # produce_catalog
    cls_name = rec["produce_type"] or "unknown"
    dst_img = Config.PRODUCE_CATALOG_DIR / split / cls_name / src_img.name
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    _fast_transfer(src_img, dst_img, move_from_staging)
    return dst_img, cls_name


def clear_split_dirs() -> None:
    for base in (Config.OBJ_DET_DIR / "images", Config.OBJ_DET_DIR / "labels",
                 Config.RIPENESS_DIR, Config.FRESHNESS_DIR, Config.PRODUCE_CATALOG_DIR):
        for sp in ("train", "val", "test"):
            p = base / sp
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
            p.mkdir(parents=True, exist_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="FRUITVISION AI Dataset Verification & Splitting")
    parser.add_argument("--clean-splits", action="store_true", help="Clear existing split dirs before materializing.")
    parser.add_argument("--dedup-dhash", action="store_true", default=True, help="Remove exact + dHash duplicates per task.")
    args = parser.parse_args()

    meta_path = Config.METADATA_DIR / "image_metadata.csv"
    if not meta_path.exists():
        print("image_metadata.csv not found. Run prepare_dataset.py first.")
        return 1

    with meta_path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    if not rows:
        print("No staged image records found in image_metadata.csv.")
        return 1

    staging_root = Config.DATASETS_DIR / "_staging"
    if args.clean_splits:
        clear_split_dirs()

    print(f"[1/4] Verifying {len(rows)} staged image files & computing SHA-256 + dHash...")
    corrupted_count = 0
    dup_count = 0
    seen_sha_per_task: Dict[str, set] = defaultdict(set)
    seen_dhash_per_task: Dict[str, set] = defaultdict(set)
    verified_by_task: Dict[str, List[Dict]] = defaultdict(list)

    def _hash_one(rec: Dict) -> Optional[Tuple[Dict, str, str]]:
        img_path = Config.DATASETS_DIR / rec["stored_path"]
        if not img_path.exists():
            return None
        try:
            sha, dh = compute_hashes(img_path)
            return rec, sha, dh
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(tqdm(pool.map(_hash_one, rows), total=len(rows), desc="Verify & Hash", leave=False))

    for res in results:
        if res is None:
            corrupted_count += 1
            continue
        rec, sha, dh = res
        task = rec["task_type"]
        if sha in seen_sha_per_task[task] or (args.dedup_dhash and dh in seen_dhash_per_task[task]):
            dup_count += 1
            continue

        seen_sha_per_task[task].add(sha)
        seen_dhash_per_task[task].add(dh)
        rec["sha256"] = sha
        rec["dhash"] = dh
        verified_by_task[task].append(rec)

    print(f"  -> Corrupted/missing removed: {corrupted_count}")
    print(f"  -> Duplicates removed: {dup_count}")

    print("[2/4] Running grouped 70/15/15 split (leakage-free)...")
    for task, task_recs in verified_by_task.items():
        assign_group_splits(
            task_recs,
            train_ratio=Config.TRAIN_RATIO,
            val_ratio=Config.VAL_RATIO,
            seed=Config.RANDOM_SEED,
        )

    print("[3/4] Materializing final train/val/test folders...")
    split_manifest_rows = []
    final_records = []
    stats = {
        "corrupted_removed": corrupted_count,
        "duplicates_removed": dup_count,
        "tasks": {},
        "total_verified_images": 0,
    }
    verified_per_source: Counter = Counter()

    for task, task_recs in verified_by_task.items():
        split_counts: Counter = Counter()
        class_counts: Counter = Counter()
        for rec in tqdm(task_recs, desc=f"Materialize {task}", leave=False):
            dst_img, lbl_ref = materialize_record(rec, staging_root)
            rec["stored_path"] = dst_img.relative_to(Config.DATASETS_DIR).as_posix()
            final_records.append(rec)
            split_counts[rec["split"]] += 1
            cls_lbl = rec["ripeness_label"] or rec["freshness_label"] or rec["produce_type"]
            class_counts[cls_lbl] += 1
            verified_per_source[rec["source_id"]] += 1

            split_manifest_rows.append(
                {
                    "image_id": rec["image_id"],
                    "task_type": task,
                    "group_identity": rec["group_identity"],
                    "split": rec["split"],
                    "stored_path": rec["stored_path"],
                    "label_path": lbl_ref if task == "object_detection" else "",
                    "class_label": cls_lbl,
                    "source_id": rec["source_id"],
                }
            )

        stats["tasks"][task] = {
            "total": len(task_recs),
            "splits": dict(split_counts),
            "num_classes": len(class_counts),
            "top_classes": dict(class_counts.most_common(15)),
        }
        stats["total_verified_images"] += len(task_recs)

    print("[4/4] Saving updated metadata CSVs and dataset_statistics.json...")
    meta_fields = list(rows[0].keys())
    with meta_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=meta_fields)
        w.writeheader()
        w.writerows(final_records)

    manifest_fields = [
        "image_id", "task_type", "group_identity", "split",
        "stored_path", "label_path", "class_label", "source_id",
    ]
    with (Config.METADATA_DIR / "split_manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=manifest_fields)
        w.writeheader()
        w.writerows(split_manifest_rows)

    # Update verified_file_count in source_registry.csv
    reg_path = Config.METADATA_DIR / "source_registry.csv"
    if reg_path.exists():
        with reg_path.open("r", newline="", encoding="utf-8") as fh:
            reg_rows = list(csv.DictReader(fh))
        if reg_rows:
            reg_fields = list(reg_rows[0].keys())
            for r in reg_rows:
                r["verified_file_count"] = str(verified_per_source.get(r["source_id"], 0))
            with reg_path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=reg_fields)
                w.writeheader()
                w.writerows(reg_rows)

    stats_path = Config.METADATA_DIR / "dataset_statistics.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if staging_root.exists():
        shutil.rmtree(staging_root, ignore_errors=True)

    print("\n=== VERIFICATION & SPLIT REPORT ===")
    print(f"Total verified unique images: {stats['total_verified_images']}")
    for t, info in stats["tasks"].items():
        print(f"  {t}: {info['total']} images | splits={info['splits']} | classes={info['num_classes']}")
    print(f"Saved stats -> {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
