"""
FRUITVISION AI - Automated Public Dataset Downloader (Phase 2)
Downloads real, publicly available, permissively licensed agricultural and produce
datasets from GitHub and Hugging Face Hub using IPv4-preferred, HTTP-Range-resumable
downloads so large archives survive transient connection drops without cache bloat.
Logs provenance, licenses, and raw file counts into datasets/metadata/source_registry.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402

# Prefer IPv4 to avoid broken IPv6 TLS handshake timeouts on Windows networks
_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    try:
        return _ORIG_GETADDRINFO(host, port, socket.AF_INET, type, proto, flags)
    except socket.gaierror:
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)


socket.getaddrinfo = _ipv4_getaddrinfo

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


DATASET_SOURCES: List[Dict] = [
    {
        "source_id": "lvis_fruits_veg_yolo",
        "source_name": "Fruits-And-Vegetables-Detection-Dataset (LVIS Subset)",
        "platform": "GitHub",
        "method": "git_clone",
        "url": "https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset.git",
        "license": "MIT",
        "task_type": "object_detection",
        "notes": "8,401 train/val/test images across 63 fruit/vegetable classes in YOLO format derived from LVIS.",
    },
    {
        "source_id": "hf_agml_fruit_det",
        "source_name": "Project-AgML/fruit_detection_worldwide",
        "platform": "Hugging Face",
        "method": "hf_parquet",
        "hf_repo": "Project-AgML/fruit_detection_worldwide",
        "files": [
            "data/train-00000-of-00002.parquet",
            "data/train-00001-of-00002.parquet",
        ],
        "url": "https://huggingface.co/datasets/Project-AgML/fruit_detection_worldwide",
        "license": "CC BY / Open AgML",
        "task_type": "object_detection",
        "max_samples": 2500,
        "notes": "Real orchard/field fruit detection images with bounding boxes.",
    },
    {
        "source_id": "hf_bangladesh_veg_det",
        "source_name": "InriaXagriscienceFM/multiple_smartphone_bangladesh_vegetable_detection",
        "platform": "Hugging Face",
        "method": "hf_parquet",
        "hf_repo": "InriaXagriscienceFM/multiple_smartphone_bangladesh_vegetable_detection",
        "files": [
            "data/train-00000-of-00001.parquet",
        ],
        "url": "https://huggingface.co/datasets/InriaXagriscienceFM/multiple_smartphone_bangladesh_vegetable_detection",
        "license": "Open Research",
        "task_type": "object_detection",
        "max_samples": 1500,
        "notes": "Multi-smartphone vegetable detection images (brinjal, tomato, potato, okra, chilli, gourds, etc.).",
    },
    {
        "source_id": "hf_fruit_ripeness",
        "source_name": "darthraider/fruit-ripeness-detection-dataset",
        "platform": "Hugging Face",
        "method": "hf_parquet",
        "hf_repo": "darthraider/fruit-ripeness-detection-dataset",
        "files": [
            "data/train-00000-of-00001.parquet",
            "data/test-00000-of-00001.parquet",
        ],
        "url": "https://huggingface.co/datasets/darthraider/fruit-ripeness-detection-dataset",
        "license": "Apache-2.0",
        "task_type": "ripeness",
        "max_samples": 6000,
        "notes": "Fruit ripeness dataset (unripe/ripe stages across mango, banana, etc.).",
    },
    {
        "source_id": "hf_banana_ripeness",
        "source_name": "Project-AgML/BananaImageBD_ripeness_classification",
        "platform": "Hugging Face",
        "method": "hf_parquet",
        "hf_repo": "Project-AgML/BananaImageBD_ripeness_classification",
        "files": [
            "raw/train-00000-of-00001.parquet",
            "augmented/train-00000-of-00001.parquet",
        ],
        "url": "https://huggingface.co/datasets/Project-AgML/BananaImageBD_ripeness_classification",
        "license": "CC BY / Open AgML",
        "task_type": "ripeness",
        "max_samples": 1500,
        "notes": "Multi-stage banana ripeness dataset including unripe, semi-ripe, ripe, and overripe.",
    },
    {
        "source_id": "hf_fruit_quality",
        "source_name": "Genius-Society/fruit_quality",
        "platform": "Hugging Face",
        "method": "hf_arrow",
        "hf_repo": "Genius-Society/fruit_quality",
        "files": [
            "default/validation/data-00000-of-00001.arrow",
            "default/test/data-00000-of-00001.arrow",
            "default/train/data-00000-of-00004.arrow",
        ],
        "url": "https://huggingface.co/datasets/Genius-Society/fruit_quality",
        "license": "Open / Hugging Face",
        "task_type": "freshness",
        "max_samples": 5000,
        "notes": "Fresh vs. defective/rotten produce quality images across apples, bananas, cucumbers, oranges, tomatoes, etc.",
    },
    {
        "source_id": "github_fruits360",
        "source_name": "fruits-360/fruits-360-100x100",
        "platform": "GitHub",
        "method": "github_zip",
        "zip_url": "https://github.com/fruits-360/fruits-360-100x100/archive/refs/heads/main.zip",
        "url": "https://github.com/fruits-360/fruits-360-100x100",
        "license": "MIT",
        "task_type": "produce_catalog",
        "notes": "Fruits-360 100x100 benchmark dataset covering 130+ fruit and vegetable varieties.",
    },
]


def count_images_in_dir(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def extract_nested_zips(root_dir: Path, remove_zips: bool = True) -> int:
    extracted = 0
    for zp in list(root_dir.rglob("*.zip")):
        try:
            print(f"  [UNZIP] Extracting {zp.relative_to(root_dir)} -> {zp.parent.name}/")
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(zp.parent)
            extracted += 1
            if remove_zips:
                zp.unlink(missing_ok=True)
        except Exception as exc:
            print(f"  [WARN] Failed to extract {zp.name}: {exc}")
    return extracted


def download_file_resumable(url: str, out_path: Path, max_retries: int = 8, timeout: int = 60) -> bool:
    """Download a file using HTTP Range resume and exponential backoff on transient failures."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = out_path.with_suffix(out_path.suffix + ".part")

    if out_path.exists() and out_path.stat().st_size > 0:
        return True

    for attempt in range(1, max_retries + 1):
        downloaded = part_path.stat().st_size if part_path.exists() else 0
        headers = {"User-Agent": "FRUITVISION-AI/1.0"}
        if downloaded > 0:
            headers["Range"] = f"bytes={downloaded}-"

        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as resp:
                if resp.status_code == 416:
                    # Already complete
                    part_path.rename(out_path)
                    return True
                resp.raise_for_status()

                is_resume = resp.status_code == 206
                mode = "ab" if is_resume else "wb"
                if not is_resume and downloaded > 0:
                    downloaded = 0

                content_len = int(resp.headers.get("content-length", 0))
                total = downloaded + content_len if content_len > 0 else 0

                with part_path.open(mode) as fh, tqdm(
                    total=total or None,
                    initial=downloaded,
                    unit="B",
                    unit_scale=True,
                    desc=out_path.name,
                    leave=False,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
                            pbar.update(len(chunk))

            part_path.rename(out_path)
            return True
        except Exception as exc:
            wait_s = min(30, 2 ** min(attempt, 4))
            print(f"  [RETRY {attempt}/{max_retries}] {out_path.name}: {exc} (waiting {wait_s}s)")
            time.sleep(wait_s)

    return False


def clone_github_repo(url: str, dest: Path) -> bool:
    if dest.exists() and count_images_in_dir(dest) > 250:
        extract_nested_zips(dest, remove_zips=True)
        print(f"  [SKIP] Already present with images: {dest}")
        return True
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "-c", "http.postBuffer=524288000", "clone", "--depth", "1", url, str(dest)]
    print(f"  [GIT] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"  [ERROR] git clone failed: {proc.stderr.strip()}")
        return False
    git_dir = dest / ".git"
    if git_dir.exists():
        shutil.rmtree(git_dir, ignore_errors=True)
    extract_nested_zips(dest, remove_zips=True)
    return True


def download_github_zip(zip_url: str, dest: Path) -> bool:
    if dest.exists() and count_images_in_dir(dest) > 500:
        print(f"  [SKIP] Already present with images: {dest}")
        return True
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = Config.CACHE_DIR / f"{dest.name}_repo.zip"
    print(f"  [ZIP] Downloading {zip_url}")
    if not download_file_resumable(zip_url, zip_path, max_retries=10, timeout=90):
        return False
    print(f"  [ZIP] Extracting {zip_path.name} -> {dest}")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest)
        zip_path.unlink(missing_ok=True)
        return True
    except Exception as exc:
        print(f"  [ERROR] Extraction failed: {exc}")
        return False


def _export_datasets_table(ds, features, split_name: str, dest: Path, exported_so_far: int, max_samples: Optional[int], manifest_records: List[Dict], shard_idx: int = 0) -> int:
    img_col = "image" if "image" in ds.column_names else next(
        (c for c in ds.column_names if "img" in c.lower()), None
    )
    if not img_col:
        print(f"  [WARN] No image column in {split_name}: {ds.column_names}")
        return 0

    limit = (max_samples - exported_so_far) if max_samples else len(ds)
    if limit <= 0:
        return 0

    indices = list(range(len(ds)))
    if len(indices) > limit:
        step = max(1, len(indices) // limit)
        indices = indices[::step][:limit]

    exported = 0
    for idx in tqdm(indices, desc=f"Export {dest.name}:{split_name}", leave=False):
        row = ds[idx]
        img = row.get(img_col)
        if img is None:
            continue

        # Object-detection style rows
        if "objects" in row and isinstance(row["objects"], dict):
            out_img_dir = dest / "images" / split_name
            out_img_dir.mkdir(parents=True, exist_ok=True)
            img_path = out_img_dir / f"{split_name}_s{shard_idx}_{idx:06d}.jpg"
            try:
                img.convert("RGB").save(img_path, format="JPEG", quality=92)
            except Exception:
                continue

            objs = row["objects"]
            cat_feat = None
            if "objects" in features and hasattr(features["objects"], "feature"):
                obj_feats = features["objects"].feature
                if isinstance(obj_feats, dict):
                    cat_feat = obj_feats.get("category") or obj_feats.get("label") or obj_feats.get("categories")
                    if hasattr(cat_feat, "feature"):
                        cat_feat = cat_feat.feature
            bboxes = objs.get("bbox", [])
            cats = objs.get("category", objs.get("label", objs.get("categories", [])))
            cat_names = []
            for c in cats:
                if isinstance(c, int) and cat_feat is not None and hasattr(cat_feat, "int2str"):
                    cat_names.append(str(cat_feat.int2str(c)))
                else:
                    cat_names.append(str(c))
            manifest_records.append(
                {
                    "image_path": str(img_path.relative_to(dest)),
                    "split": split_name,
                    "width": img.width,
                    "height": img.height,
                    "bboxes": bboxes,
                    "categories": cat_names,
                }
            )
            exported += 1
        else:
            # Classification row — combine state + produce when both columns exist
            def _decode_col(col_name: str) -> Optional[str]:
                if col_name not in row or row[col_name] is None:
                    return None
                val = row[col_name]
                feat = features.get(col_name)
                if isinstance(val, int) and feat is not None and hasattr(feat, "int2str"):
                    return str(feat.int2str(val))
                if isinstance(val, list) and len(val) > 0:
                    return str(val[0])
                return str(val)

            state_val = _decode_col("quality") or _decode_col("freshness") or _decode_col("ripeness")
            cat_val = _decode_col("category") or _decode_col("label") or _decode_col("labels") or _decode_col("class")
            if state_val and cat_val and state_val.lower() not in cat_val.lower():
                label_str = f"{state_val}_{cat_val}"
            else:
                label_str = cat_val or state_val or "unknown"

            safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label_str)
            out_dir = dest / split_name / safe_label
            out_dir.mkdir(parents=True, exist_ok=True)
            img_path = out_dir / f"{split_name}_s{shard_idx}_{idx:06d}.jpg"
            try:
                img.convert("RGB").save(img_path, format="JPEG", quality=92)
                exported += 1
            except Exception:
                continue

    return exported


def download_hf_files_and_export(
    hf_repo: str,
    rel_files: List[str],
    dest: Path,
    method: str,
    max_samples: Optional[int] = None,
    keep_cache: bool = False,
) -> bool:
    done_marker = dest / ".completed_files.json"
    completed_files: List[str] = []
    if done_marker.exists():
        try:
            completed_files = json.loads(done_marker.read_text(encoding="utf-8"))
        except Exception:
            completed_files = []

    existing_count = count_images_in_dir(dest)
    if (max_samples and existing_count >= max_samples) or (
        len(completed_files) >= len(rel_files) and existing_count > 0
    ):
        print(f"  [SKIP] Already exported {existing_count} images in: {dest}")
        return True

    from datasets import Dataset, load_dataset

    tmp_dir = Config.CACHE_DIR / hf_repo.replace("/", "__")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(tmp_dir)
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    dest.mkdir(parents=True, exist_ok=True)
    total_exported = existing_count
    manifest_records: List[Dict] = []
    manifest_path = dest / "hf_objects_manifest.json"
    if manifest_path.exists():
        try:
            manifest_records = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest_records = []

    any_failed = False
    for shard_idx, rel in enumerate(rel_files):
        if rel in completed_files:
            print(f"  [SKIP] Already completed {rel}")
            continue
        if max_samples and total_exported >= max_samples:
            break
        url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/{rel}"
        safe_blob_name = rel.replace("/", "__")
        local_blob = tmp_dir / safe_blob_name
        # Migrate legacy flat .part if present
        legacy_part = tmp_dir / f"{Path(rel).name}.part"
        if legacy_part.exists() and not local_blob.with_suffix(local_blob.suffix + ".part").exists():
            legacy_part.rename(local_blob.with_suffix(local_blob.suffix + ".part"))

        print(f"  [HF-FILE] Downloading {rel} ...")
        if not download_file_resumable(url, local_blob, max_retries=10, timeout=90):
            print(f"  [WARN] Failed to download {rel}")
            any_failed = True
            continue

        split_name = "test" if "test" in rel.lower() else ("val" if "val" in rel.lower() else "train")
        try:
            if method == "hf_arrow":
                ds = Dataset.from_file(str(local_blob))
            else:
                ds = load_dataset("parquet", data_files=str(local_blob), split="train", cache_dir=str(tmp_dir / "pq_cache"))
            n = _export_datasets_table(
                ds, ds.features, split_name, dest, total_exported, max_samples, manifest_records, shard_idx=shard_idx
            )
            total_exported += n
            completed_files.append(rel)
            done_marker.write_text(json.dumps(completed_files, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"  [ERROR] Failed to parse {local_blob.name}: {exc}")
            any_failed = True
        finally:
            if not keep_cache and local_blob.exists():
                local_blob.unlink(missing_ok=True)

    if manifest_records:
        manifest_path.write_text(json.dumps(manifest_records, indent=2), encoding="utf-8")

    if not keep_cache and not any_failed and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"  [HF] Total real images in {dest}: {total_exported}")
    return total_exported > 0 and not any_failed


def update_source_registry(entries: List[Dict]) -> None:
    reg_path = Config.METADATA_DIR / "source_registry.csv"
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_id", "source_name", "platform", "url", "license",
        "task_type", "download_date", "raw_file_count", "verified_file_count", "notes",
    ]
    existing: Dict[str, Dict] = {}
    if reg_path.exists():
        with reg_path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                existing[row["source_id"]] = row
    for e in entries:
        existing[e["source_id"]] = e
    with reg_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in existing.values():
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def main() -> int:
    parser = argparse.ArgumentParser(description="FRUITVISION AI Dataset Downloader")
    parser.add_argument("--sources", nargs="+", default=["all"], help="Source IDs to download, or 'all'.")
    parser.add_argument("--keep-cache", action="store_true", help="Keep temporary archive/parquet cache.")
    args = parser.parse_args()

    selected = (
        DATASET_SOURCES
        if "all" in args.sources
        else [s for s in DATASET_SOURCES if s["source_id"] in args.sources]
    )
    if not selected:
        print("No matching source IDs found.")
        return 1

    registry_updates: List[Dict] = []
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for src in selected:
        sid = src["source_id"]
        dest = Config.RAW_DATASETS_DIR / sid
        print(f"\n=== [{sid}] {src['source_name']} ({src['platform']}, License: {src['license']}) ===")
        method = src["method"]
        ok = False
        if method == "git_clone":
            ok = clone_github_repo(src["url"], dest)
        elif method == "github_zip":
            ok = download_github_zip(src["zip_url"], dest)
        elif method in ("hf_parquet", "hf_arrow"):
            ok = download_hf_files_and_export(
                src["hf_repo"],
                src["files"],
                dest,
                method=method,
                max_samples=src.get("max_samples"),
                keep_cache=args.keep_cache,
            )

        raw_count = count_images_in_dir(dest)
        print(f"  -> Status: {'OK' if ok else 'FAILED/PARTIAL'} | Raw image count: {raw_count}")
        registry_updates.append(
            {
                "source_id": sid,
                "source_name": src["source_name"],
                "platform": src["platform"],
                "url": src["url"],
                "license": src["license"],
                "task_type": src["task_type"],
                "download_date": now_iso,
                "raw_file_count": raw_count,
                "verified_file_count": "",
                "notes": src["notes"] + ("" if ok else " [INCOMPLETE OR FAILED]"),
            }
        )

    update_source_registry(registry_updates)
    print("\n[FRUITVISION AI] Updated datasets/metadata/source_registry.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
