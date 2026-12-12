"""
FRUITVISION AI - Dataset Preparation & Standardization (Phase 2 & 3)
Organizes raw downloaded datasets into standardized staging pools for:
  A. Object detection (YOLO format + data.yaml)
  B. Ripeness classification (unripe, semi_ripe, ripe, overripe)
  C. Freshness & defect classification (fresh, defective_rotten)
  D. Produce catalog classification (60+ fruit & vegetable categories)

Writes image_metadata.csv and labels.csv with group identities so downstream
verification and 70/15/15 splitting remain completely free of data leakage.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
from data_collection.produce_catalog import CATALOG  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _link_or_copy(src: Path, dst: Path) -> None:
    """Use zero-cost hardlink when supported on same filesystem, else copy2."""
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def _extract_group_id(path: Path, source_id: str) -> str:
    """
    Derive physical/original group identity to prevent data leakage across splits.
    Strips common augmentation suffixes (_aug, _flip, _rot, _0, etc.).
    """
    stem = path.stem.lower()
    stem = re.sub(r"(_aug|_flip|_rot|_blur|_noise|_bright|_copy|_crop)[-_a-z0-9]*$", "", stem)
    # Fruits-360 filenames often encode specimen ID like 'r_123_100' or '123_100'
    m = re.match(r"^([a-z]*_?\d+)_\d+$", stem)
    if m:
        stem = m.group(1)
    return f"{source_id}::{path.parent.name.lower()}::{stem}"


def _is_augmented_name(path: Path) -> bool:
    s = path.stem.lower()
    return any(tok in s for tok in ("_aug", "_flip", "_rot", "_blur", "_noise", "_bright", "augmented"))


def _map_ripeness_label(raw_label: str) -> Optional[Tuple[str, str]]:
    """
    Map raw folder/label string to (produce_type, universal_ripeness_stage).
    Returns None if label does not represent a ripeness stage.
    """
    norm = _slug(raw_label)
    if any(k in norm for k in ("overripe", "over_ripe", "rotten", "spoiled", "decay")):
        stage = "overripe"
    elif any(k in norm for k in ("unripe", "raw", "green", "immature")):
        stage = "unripe"
    elif any(k in norm for k in ("semi_ripe", "semiripe", "turning", "breaker", "half_ripe", "mid")):
        stage = "semi_ripe"
    elif "ripe" in norm:
        stage = "ripe"
    else:
        return None

    # Identify produce type from tokens
    tokens = norm.split("_")
    produce = "unknown"
    for tok in tokens:
        spec = CATALOG.resolve(tok)
        if spec:
            produce = spec.canonical_name
            break
    if produce == "unknown":
        # Try 2-word combinations
        for i in range(len(tokens) - 1):
            spec = CATALOG.resolve(f"{tokens[i]}_{tokens[i+1]}")
            if spec:
                produce = spec.canonical_name
                break
    return produce, stage


def _map_freshness_label(raw_label: str) -> Optional[Tuple[str, str, str]]:
    """
    Map raw label to (produce_type, freshness_label, defect_labels).
    freshness_label in {'fresh', 'defective_rotten'}.
    """
    norm = _slug(raw_label)
    if any(k in norm for k in ("rotten", "stale", "spoiled", "bad", "mold", "mould", "defect", "bruis", "rot")):
        freshness = "defective_rotten"
        defects = "rot_discoloration_or_surface_damage"
    elif any(k in norm for k in ("fresh", "healthy", "good")):
        freshness = "fresh"
        defects = "none"
    else:
        return None

    produce = "unknown"
    for tok in norm.split("_"):
        if tok in ("fresh", "rotten", "stale", "healthy", "good", "bad", "spoiled"):
            continue
        spec = CATALOG.resolve(tok)
        if spec:
            produce = spec.canonical_name
            break
    return produce, freshness, defects


def _safe_image_info(img_path: Path) -> Optional[Tuple[int, int, int]]:
    try:
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im:
            w, h = im.size
        if w < 16 or h < 16:
            return None
        return w, h, img_path.stat().st_size
    except Exception:
        return None


def _collect_lvis_yolo(staging_dir: Path, records: List[Dict], labels_out: List[Dict]) -> None:
    src_dir = Config.RAW_DATASETS_DIR / "lvis_fruits_veg_yolo"
    if not src_dir.exists():
        print("  [SKIP] lvis_fruits_veg_yolo not found.")
        return

    yaml_files = list(src_dir.rglob("data.yaml"))
    if not yaml_files:
        print("  [WARN] No data.yaml found in lvis_fruits_veg_yolo.")
        return

    data_cfg = yaml.safe_load(yaml_files[0].read_text(encoding="utf-8"))
    raw_names = data_cfg.get("names", [])
    if isinstance(raw_names, dict):
        raw_names = [raw_names[k] for k in sorted(raw_names.keys())]

    # Map dataset class indices to unified YOLO class list
    unified_classes: List[str] = []
    idx_to_unified: Dict[int, int] = {}
    for idx, cname in enumerate(raw_names):
        parts = [p.strip() for p in str(cname).split("/") if p.strip()]
        spec = None
        for part in parts:
            spec = CATALOG.resolve(part)
            if spec:
                break
        canon = spec.canonical_name if spec else _slug(parts[0] if parts else str(cname))
        if canon not in unified_classes:
            unified_classes.append(canon)
        idx_to_unified[idx] = unified_classes.index(canon)

    for u_idx, cname in enumerate(unified_classes):
        spec = CATALOG.resolve(cname)
        labels_out.append(
            {
                "label_id": f"od_{u_idx}",
                "task_type": "object_detection",
                "class_index": u_idx,
                "class_name": cname,
                "produce_category": spec.category if spec else "produce",
                "produce_type": cname,
                "description": f"YOLO detection class for {spec.display_name if spec else cname}",
            }
        )

    out_img_dir = staging_dir / "object_detection" / "images"
    out_lbl_dir = staging_dir / "object_detection" / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    img_files = [p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    print(f"  [lvis_fruits_veg_yolo] Indexing {len(img_files)} candidate detection images...")

    for img_path in tqdm(img_files, desc="LVIS YOLO", leave=False):
        # Locate matching YOLO .txt label file
        lbl_candidates = [
            Path(str(img_path).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt"),
            img_path.with_suffix(".txt"),
        ]
        lbl_path = next((c for c in lbl_candidates if c.exists()), None)
        if lbl_path is None:
            continue

        info = _safe_image_info(img_path)
        if not info:
            continue
        w, h, fsize = info

        # Remap class indices cleanly
        valid_lines = []
        primary_class = "unknown"
        for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                old_cid = int(float(parts[0]))
                coords = [float(x) for x in parts[1:5]]
            except ValueError:
                continue
            if not all(0.0 <= c <= 1.0 for c in coords):
                continue
            new_cid = idx_to_unified.get(old_cid, old_cid)
            if primary_class == "unknown" and new_cid < len(unified_classes):
                primary_class = unified_classes[new_cid]
            valid_lines.append(f"{new_cid} " + " ".join(f"{c:.6f}" for c in coords))

        if not valid_lines:
            continue

        img_id = f"od_lvis_{img_path.stem}"
        dst_img = out_img_dir / f"{img_id}{img_path.suffix.lower()}"
        dst_lbl = out_lbl_dir / f"{img_id}.txt"
        _link_or_copy(img_path, dst_img)
        dst_lbl.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")

        spec = CATALOG.resolve(primary_class)
        records.append(
            {
                "image_id": img_id,
                "task_type": "object_detection",
                "source_id": "lvis_fruits_veg_yolo",
                "original_filename": img_path.name,
                "stored_path": dst_img.relative_to(Config.DATASETS_DIR).as_posix(),
                "category": spec.category if spec else "produce",
                "produce_type": primary_class,
                "ripeness_label": "",
                "freshness_label": "",
                "defect_labels": "",
                "width": w,
                "height": h,
                "file_size_bytes": fsize,
                "sha256": "",
                "dhash": "",
                "group_identity": _extract_group_id(img_path, "lvis_fruits_veg_yolo"),
                "is_augmented": str(_is_augmented_name(img_path)).lower(),
                "split": "",
            }
        )


def _collect_mendeley_yolo_and_ripeness(
    staging_dir: Path, records: List[Dict], existing_yolo_classes: List[str]
) -> None:
    src_dir = Config.RAW_DATASETS_DIR / "mendeley_mango_banana_yolo"
    if not src_dir.exists():
        print("  [SKIP] mendeley_mango_banana_yolo not found.")
        return

    out_od_img = staging_dir / "object_detection" / "images"
    out_od_lbl = staging_dir / "object_detection" / "labels"
    out_rip_dir = staging_dir / "ripeness"
    out_od_img.mkdir(parents=True, exist_ok=True)
    out_od_lbl.mkdir(parents=True, exist_ok=True)
    out_rip_dir.mkdir(parents=True, exist_ok=True)

    img_files = [p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    print(f"  [mendeley_mango_banana_yolo] Indexing {len(img_files)} candidate images...")

    for idx, img_path in enumerate(tqdm(img_files, desc="Mendeley", leave=False)):
        info = _safe_image_info(img_path)
        if not info:
            continue
        w, h, fsize = info
        parent_str = "/".join(img_path.parts[-4:]).lower()

        # Infer produce & ripeness from folder hierarchy
        produce = "mango" if "mango" in parent_str else ("banana" if "banana" in parent_str else "unknown")
        rip_mapped = _map_ripeness_label(img_path.parent.name + "_" + parent_str)

        # If ripeness folder exists, stage into ripeness pool
        if rip_mapped:
            p_type, stage = rip_mapped
            if p_type == "unknown":
                p_type = produce
            stage_dir = out_rip_dir / stage
            stage_dir.mkdir(parents=True, exist_ok=True)
            img_id = f"rip_mend_{idx:06d}"
            dst_rip = stage_dir / f"{img_id}{img_path.suffix.lower()}"
            shutil.copy2(img_path, dst_rip)
            records.append(
                {
                    "image_id": img_id,
                    "task_type": "ripeness",
                    "source_id": "mendeley_mango_banana_yolo",
                    "original_filename": img_path.name,
                    "stored_path": dst_rip.relative_to(Config.DATASETS_DIR).as_posix(),
                    "category": "fruit",
                    "produce_type": p_type,
                    "ripeness_label": stage,
                    "freshness_label": "",
                    "defect_labels": "",
                    "width": w,
                    "height": h,
                    "file_size_bytes": fsize,
                    "sha256": "",
                    "dhash": "",
                    "group_identity": _extract_group_id(img_path, "mendeley_mango_banana_yolo"),
                    "is_augmented": str(_is_augmented_name(img_path)).lower(),
                    "split": "",
                }
            )

        # Check if YOLO .txt label accompanies this image
        lbl_candidates = [
            Path(str(img_path).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt"),
            img_path.with_suffix(".txt"),
        ]
        lbl_path = next((c for c in lbl_candidates if c.exists()), None)
        if lbl_path and produce in existing_yolo_classes:
            cid = existing_yolo_classes.index(produce)
            valid_lines = []
            for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    try:
                        coords = [float(x) for x in parts[1:5]]
                        if all(0.0 <= c <= 1.0 for c in coords):
                            valid_lines.append(f"{cid} " + " ".join(f"{c:.6f}" for c in coords))
                    except ValueError:
                        continue
            if valid_lines:
                od_id = f"od_mend_{idx:06d}"
                dst_od = out_od_img / f"{od_id}{img_path.suffix.lower()}"
                (out_od_lbl / f"{od_id}.txt").write_text("\n".join(valid_lines) + "\n", encoding="utf-8")
                shutil.copy2(img_path, dst_od)
                records.append(
                    {
                        "image_id": od_id,
                        "task_type": "object_detection",
                        "source_id": "mendeley_mango_banana_yolo",
                        "original_filename": img_path.name,
                        "stored_path": dst_od.relative_to(Config.DATASETS_DIR).as_posix(),
                        "category": "fruit",
                        "produce_type": produce,
                        "ripeness_label": rip_mapped[1] if rip_mapped else "",
                        "freshness_label": "",
                        "defect_labels": "",
                        "width": w,
                        "height": h,
                        "file_size_bytes": fsize,
                        "sha256": "",
                        "dhash": "",
                        "group_identity": _extract_group_id(img_path, "mendeley_mango_banana_yolo"),
                        "is_augmented": str(_is_augmented_name(img_path)).lower(),
                        "split": "",
                    }
                )


def _collect_hf_ripeness(staging_dir: Path, records: List[Dict]) -> None:
    for src_id in ("hf_fruit_ripeness", "hf_banana_ripeness"):
        src_dir = Config.RAW_DATASETS_DIR / src_id
        if not src_dir.exists():
            print(f"  [SKIP] {src_id} not found.")
            continue

        out_dir = staging_dir / "ripeness"
        img_files = [p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        print(f"  [{src_id}] Indexing {len(img_files)} images...")

        for idx, img_path in enumerate(tqdm(img_files, desc=src_id, leave=False)):
            label_hint = img_path.parent.name
            if src_id == "hf_banana_ripeness" and "banana" not in label_hint.lower():
                label_hint = f"banana_{label_hint}"
            mapped = _map_ripeness_label(label_hint)
            if not mapped:
                continue
            produce, stage = mapped
            info = _safe_image_info(img_path)
            if not info:
                continue
            w, h, fsize = info

            stage_dir = out_dir / stage
            stage_dir.mkdir(parents=True, exist_ok=True)
            img_id = f"rip_{src_id[:7]}_{idx:06d}"
            dst = stage_dir / f"{img_id}{img_path.suffix.lower()}"
            _link_or_copy(img_path, dst)

            spec = CATALOG.resolve(produce)
            records.append(
                {
                    "image_id": img_id,
                    "task_type": "ripeness",
                    "source_id": src_id,
                    "original_filename": img_path.name,
                    "stored_path": dst.relative_to(Config.DATASETS_DIR).as_posix(),
                    "category": spec.category if spec else "fruit",
                    "produce_type": produce,
                    "ripeness_label": stage,
                    "freshness_label": "",
                    "defect_labels": "",
                    "width": w,
                    "height": h,
                    "file_size_bytes": fsize,
                    "sha256": "",
                    "dhash": "",
                    "group_identity": _extract_group_id(img_path, src_id),
                    "is_augmented": str(_is_augmented_name(img_path)).lower(),
                    "split": "",
                }
            )


def _collect_hf_freshness(staging_dir: Path, records: List[Dict]) -> None:
    for src_id in ("hf_fruit_quality", "hf_fresh_rotten_fruit", "github_fruit_veg_freshness"):
        src_dir = Config.RAW_DATASETS_DIR / src_id
        if not src_dir.exists():
            print(f"  [SKIP] {src_id} not found.")
            continue

        out_dir = staging_dir / "freshness"
        img_files = [p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        print(f"  [{src_id}] Indexing {len(img_files)} images...")

        for idx, img_path in enumerate(tqdm(img_files, desc=src_id, leave=False)):
            mapped = _map_freshness_label(img_path.parent.name)
            if not mapped:
                mapped = _map_freshness_label(img_path.parent.parent.name + "_" + img_path.parent.name)
            if not mapped:
                continue
            produce, freshness, defects = mapped
            info = _safe_image_info(img_path)
            if not info:
                continue
            w, h, fsize = info

            cls_dir = out_dir / freshness
            cls_dir.mkdir(parents=True, exist_ok=True)
            img_id = f"fr_{src_id[:6]}_{idx:06d}"
            dst = cls_dir / f"{img_id}{img_path.suffix.lower()}"
            _link_or_copy(img_path, dst)

            spec = CATALOG.resolve(produce)
            records.append(
                {
                    "image_id": img_id,
                    "task_type": "freshness",
                    "source_id": src_id,
                    "original_filename": img_path.name,
                    "stored_path": dst.relative_to(Config.DATASETS_DIR).as_posix(),
                    "category": spec.category if spec else "fruit",
                    "produce_type": produce,
                    "ripeness_label": "",
                    "freshness_label": freshness,
                    "defect_labels": defects,
                    "width": w,
                    "height": h,
                    "file_size_bytes": fsize,
                    "sha256": "",
                    "dhash": "",
                    "group_identity": _extract_group_id(img_path, src_id),
                    "is_augmented": str(_is_augmented_name(img_path)).lower(),
                    "split": "",
                }
            )


def _collect_fruits360(staging_dir: Path, records: List[Dict], max_per_category: int = 120) -> None:
    """
    Collect curated images per produce category from Fruits-360 into produce_catalog
    (and supplement ripeness for explicitly ripeness-labeled classes like Avocado ripe).
    """
    src_dir = Config.RAW_DATASETS_DIR / "github_fruits360"
    if not src_dir.exists():
        print("  [SKIP] github_fruits360 not found.")
        return

    out_cat_dir = staging_dir / "produce_catalog"
    out_rip_dir = staging_dir / "ripeness"
    class_dirs = [d for d in src_dir.rglob("*") if d.is_dir() and any(f.suffix.lower() in IMAGE_EXTS for f in d.iterdir() if f.is_file())]
    print(f"  [github_fruits360] Found {len(class_dirs)} folder classes.")

    per_canon_count: Dict[str, int] = {}
    idx_counter = 0

    for cdir in tqdm(class_dirs, desc="Fruits-360", leave=False):
        folder_name = cdir.name
        # Extract base produce name (e.g. 'Apple Braeburn' -> 'Apple')
        base_token = folder_name.split()[0] if folder_name else ""
        spec = CATALOG.resolve(folder_name) or CATALOG.resolve(base_token)
        if not spec:
            continue

        canon = spec.canonical_name
        already = per_canon_count.get(canon, 0)
        if already >= max_per_category:
            continue

        imgs = sorted([f for f in cdir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS])
        take = imgs[: max(1, max_per_category - already)]

        for img_path in take:
            info = _safe_image_info(img_path)
            if not info:
                continue
            w, h, fsize = info
            idx_counter += 1
            per_canon_count[canon] = per_canon_count.get(canon, 0) + 1

            dst_dir = out_cat_dir / canon
            dst_dir.mkdir(parents=True, exist_ok=True)
            img_id = f"cat_f360_{idx_counter:06d}"
            dst = dst_dir / f"{img_id}{img_path.suffix.lower()}"
            _link_or_copy(img_path, dst)

            records.append(
                {
                    "image_id": img_id,
                    "task_type": "produce_catalog",
                    "source_id": "github_fruits360",
                    "original_filename": img_path.name,
                    "stored_path": dst.relative_to(Config.DATASETS_DIR).as_posix(),
                    "category": spec.category,
                    "produce_type": canon,
                    "ripeness_label": "",
                    "freshness_label": "",
                    "defect_labels": "",
                    "width": w,
                    "height": h,
                    "file_size_bytes": fsize,
                    "sha256": "",
                    "dhash": "",
                    "group_identity": _extract_group_id(img_path, "github_fruits360"),
                    "is_augmented": "false",
                    "split": "",
                }
            )

            # Supplement ripeness ONLY if folder name explicitly declares ripeness
            if "ripe" in folder_name.lower():
                stage = "ripe"
                r_dir = out_rip_dir / stage
                r_dir.mkdir(parents=True, exist_ok=True)
                r_id = f"rip_f360_{idx_counter:06d}"
                r_dst = r_dir / f"{r_id}{img_path.suffix.lower()}"
                _link_or_copy(img_path, r_dst)
                records.append(
                    {
                        "image_id": r_id,
                        "task_type": "ripeness",
                        "source_id": "github_fruits360",
                        "original_filename": img_path.name,
                        "stored_path": r_dst.relative_to(Config.DATASETS_DIR).as_posix(),
                        "category": spec.category,
                        "produce_type": canon,
                        "ripeness_label": stage,
                        "freshness_label": "",
                        "defect_labels": "",
                        "width": w,
                        "height": h,
                        "file_size_bytes": fsize,
                        "sha256": "",
                        "dhash": "",
                        "group_identity": _extract_group_id(img_path, "github_fruits360"),
                        "is_augmented": "false",
                        "split": "",
                    }
                )


SOURCE_CLASS_MAPS: Dict[str, Dict[str, str]] = {
    "hf_agml_fruit_det": {
        "0": "avocado",
        "1": "rockmelon",
        "2": "apple",
        "3": "orange",
        "4": "strawberry",
        "5": "mango",
        "6": "capsicum",
    },
    "hf_bangladesh_veg_det": {
        "0": "beetroot",
        "1": "bitter_gourd",
        "2": "bottle_gourd",
        "3": "cabbage",
        "4": "capsicum",
        "5": "carrot",
        "6": "cauliflower",
        "7": "coriander",
        "8": "cucumber",
        "9": "brinjal",
        "10": "banana",
        "11": "beans",
        "12": "green_chilli",
        "13": "papaya",
        "14": "lemon",
        "15": "potato",
        "16": "pumpkin",
        "17": "radish",
        "18": "snake_gourd",
        "19": "onion",
        "20": "tomato",
        "21": "turnip",
    },
}


def _collect_hf_object_detection_sources(
    staging_dir: Path, records: List[Dict], existing_yolo_classes: List[str]
) -> None:
    out_img_dir = staging_dir / "object_detection" / "images"
    out_lbl_dir = staging_dir / "object_detection" / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    for src_id in ("hf_agml_fruit_det", "hf_bangladesh_veg_det", "hf_kitchen_produce_det"):
        src_dir = Config.RAW_DATASETS_DIR / src_id
        manifest_file = src_dir / "hf_objects_manifest.json"
        if not manifest_file.exists():
            print(f"  [SKIP] {src_id} manifest not found.")
            continue

        class_map = SOURCE_CLASS_MAPS.get(src_id, {})
        items = json.loads(manifest_file.read_text(encoding="utf-8"))
        print(f"  [{src_id}] Processing {len(items)} annotated records...")
        for idx, item in enumerate(items):
            img_path = src_dir / item["image_path"]
            if not img_path.exists():
                continue
            w = max(1, int(item["width"]))
            h = max(1, int(item["height"]))
            bboxes = item.get("bboxes", [])
            cats = item.get("categories", [])
            valid_lines = []
            primary = "unknown"

            for bbox, cname in zip(bboxes, cats):
                if len(bbox) < 4:
                    continue
                mapped_name = class_map.get(str(cname), str(cname))
                spec = CATALOG.resolve(mapped_name)
                canon = spec.canonical_name if spec else _slug(mapped_name)
                if not canon or canon == "unknown":
                    canon = "produce"
                if canon not in existing_yolo_classes:
                    existing_yolo_classes.append(canon)
                cid = existing_yolo_classes.index(canon)
                if primary == "unknown":
                    primary = canon
                # COCO bbox [x_min, y_min, bw, bh] -> YOLO normalized [xc, yc, bw, bh]
                x, y, bw, bh = [float(v) for v in bbox[:4]]
                if bw <= 1.0 and bh <= 1.0 and x <= 1.0 and y <= 1.0:
                    xc, yc, nw, nh = x + bw / 2.0, y + bh / 2.0, bw, bh
                else:
                    xc = (x + bw / 2.0) / w
                    yc = (y + bh / 2.0) / h
                    nw = bw / w
                    nh = bh / h
                xc = min(max(xc, 0.0), 1.0)
                yc = min(max(yc, 0.0), 1.0)
                nw = min(max(nw, 0.001), 1.0)
                nh = min(max(nh, 0.001), 1.0)
                valid_lines.append(f"{cid} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

            if not valid_lines:
                continue
            img_id = f"od_{src_id[:8]}_{idx:06d}"
            dst_img = out_img_dir / f"{img_id}.jpg"
            _link_or_copy(img_path, dst_img)
            (out_lbl_dir / f"{img_id}.txt").write_text("\n".join(valid_lines) + "\n", encoding="utf-8")

            spec = CATALOG.resolve(primary)
            records.append(
                {
                    "image_id": img_id,
                    "task_type": "object_detection",
                    "source_id": src_id,
                    "original_filename": img_path.name,
                    "stored_path": dst_img.relative_to(Config.DATASETS_DIR).as_posix(),
                    "category": spec.category if spec else "produce",
                    "produce_type": primary,
                    "ripeness_label": "",
                    "freshness_label": "",
                    "defect_labels": "",
                    "width": w,
                    "height": h,
                    "file_size_bytes": img_path.stat().st_size,
                    "sha256": "",
                    "dhash": "",
                    "group_identity": _extract_group_id(img_path, src_id),
                    "is_augmented": "false",
                    "split": "",
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="FRUITVISION AI Dataset Preparation")
    parser.add_argument("--clean-staging", action="store_true", help="Reset staging directory first.")
    parser.add_argument("--max-catalog-per-class", type=int, default=120)
    args = parser.parse_args()

    staging_dir = Config.DATASETS_DIR / "_staging"
    if args.clean_staging and staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []
    labels_out: List[Dict] = []

    print("[1/5] Preparing LVIS Fruit & Vegetable YOLO Object Detection...")
    _collect_lvis_yolo(staging_dir, records, labels_out)
    yolo_classes = [r["class_name"] for r in labels_out if r["task_type"] == "object_detection"]

    print("[2/5] Preparing HF Object Detection sources (AgML & Bangladesh Veg)...")
    _collect_hf_object_detection_sources(staging_dir, records, yolo_classes)

    print("[3/5] Preparing Mendeley Mango & Banana YOLO + Ripeness...")
    _collect_mendeley_yolo_and_ripeness(staging_dir, records, yolo_classes)

    print("[4/5] Preparing Hugging Face Ripeness & Freshness datasets...")
    _collect_hf_ripeness(staging_dir, records)
    _collect_hf_freshness(staging_dir, records)

    print("[5/5] Preparing Fruits-360 Produce Catalog...")
    _collect_fruits360(staging_dir, records, max_per_category=args.max_catalog_per_class)

    # Add ripeness, freshness, and catalog labels to labels.csv
    for idx, stage in enumerate(["unripe", "semi_ripe", "ripe", "overripe"]):
        labels_out.append(
            {
                "label_id": f"rip_{idx}",
                "task_type": "ripeness",
                "class_index": idx,
                "class_name": stage,
                "produce_category": "all",
                "produce_type": "all",
                "description": f"Universal ripeness stage: {stage}",
            }
        )
    for idx, state in enumerate(["fresh", "defective_rotten"]):
        labels_out.append(
            {
                "label_id": f"fr_{idx}",
                "task_type": "freshness",
                "class_index": idx,
                "class_name": state,
                "produce_category": "all",
                "produce_type": "all",
                "description": f"Freshness/defect state: {state}",
            }
        )

    # Write portable YOLO data.yaml (omitting 'path' makes Ultralytics resolve relative to data.yaml's parent)
    od_yaml_path = Config.OBJ_DET_DIR / "data.yaml"
    od_yaml_data = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(yolo_classes),
        "names": yolo_classes,
    }
    od_yaml_path.write_text(yaml.safe_dump(od_yaml_data, sort_keys=False), encoding="utf-8")

    # Save image_metadata.csv and labels.csv
    meta_fields = [
        "image_id", "task_type", "source_id", "original_filename", "stored_path",
        "category", "produce_type", "ripeness_label", "freshness_label", "defect_labels",
        "width", "height", "file_size_bytes", "sha256", "dhash", "group_identity",
        "is_augmented", "split",
    ]
    with (Config.METADATA_DIR / "image_metadata.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=meta_fields)
        w.writeheader()
        w.writerows(records)

    lbl_fields = [
        "label_id", "task_type", "class_index", "class_name",
        "produce_category", "produce_type", "description",
    ]
    with (Config.METADATA_DIR / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=lbl_fields)
        w.writeheader()
        w.writerows(labels_out)

    by_task: Dict[str, int] = {}
    for r in records:
        by_task[r["task_type"]] = by_task.get(r["task_type"], 0) + 1
    print("\n[FRUITVISION AI] Staging Summary:")
    for t, c in sorted(by_task.items()):
        print(f"  - {t}: {c} staged image records")
    print(f"  - Total staged records: {len(records)}")
    print(f"  - YOLO classes ({len(yolo_classes)}): {od_yaml_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
