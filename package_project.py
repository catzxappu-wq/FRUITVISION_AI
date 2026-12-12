"""
FRUITVISION AI - Cross-Platform Shareable Archive Packager
Builds a clean, relocatable ZIP archive ready to share on Windows, macOS, or Linux.

Modes:
  --mode portable (default):
      Excludes OS-specific .venv, caches, raw downloads, and bulk split images (~70 MB).
      Includes all source code, web UI, 4 trained models, evaluation charts, PDF reports,
      academic documentation, SQLite DB, dataset metadata CSVs, and YOLO data.yaml.
      Recipients can extract and run the web app & inference immediately.

  --mode full:
      Includes all 20,895 materialized train/val/test dataset images as well (~2.1 GB),
      excluding only .venv, .git, caches, and duplicate datasets/raw archives.
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SKIP_TOP_DIRS = {
    ".venv",
    ".git",
    ".pytest_cache",
    ".yolo_cfg",
    ".mpl_cfg",
    ".torch_cache",
    "__pycache__",
}

SKIP_REL_PREFIXES_COMMON = (
    "datasets/raw",
    "datasets/_cache",
    "datasets/_staging",
)

SKIP_REL_PREFIXES_PORTABLE = SKIP_REL_PREFIXES_COMMON + (
    "datasets/object_detection/images",
    "datasets/object_detection/labels",
    "datasets/ripeness",
    "datasets/freshness",
)


def _should_skip(rel_posix: str, mode: str) -> bool:
    parts = rel_posix.split("/")
    if any(p in SKIP_TOP_DIRS for p in parts):
        return True
    if parts[-1].endswith((".pyc", ".pyo", ".tmp")):
        return True
    if parts[-1] == ".env":
        return True

    prefixes = SKIP_REL_PREFIXES_PORTABLE if mode == "portable" else SKIP_REL_PREFIXES_COMMON
    for pref in prefixes:
        if rel_posix == pref or rel_posix.startswith(pref + "/"):
            return True
    return False


def build_zip(out_path: Path, mode: str = "portable") -> tuple[int, int]:
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root_name = PROJECT_ROOT.name

    file_count = 0
    raw_bytes = 0
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
            cur = Path(dirpath)
            rel_dir = cur.relative_to(PROJECT_ROOT).as_posix()
            # Prune skipped directories before descending for speed
            kept_dirs = []
            for d in sorted(dirnames):
                child_rel = d if rel_dir == "." else f"{rel_dir}/{d}"
                if not _should_skip(child_rel, mode):
                    kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                fpath = cur / fname
                if fpath.resolve() == out_path:
                    continue
                rel_file = fname if rel_dir == "." else f"{rel_dir}/{fname}"
                if _should_skip(rel_file, mode):
                    continue
                arcname = f"{root_name}/{rel_file}"
                zf.write(fpath, arcname=arcname)
                file_count += 1
                try:
                    raw_bytes += fpath.stat().st_size
                except OSError:
                    pass

    return file_count, raw_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description="Package FRUITVISION AI into a shareable ZIP archive.")
    parser.add_argument("--mode", choices=["portable", "full"], default="portable")
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output zip path (default: ../FRUITVISION_AI_<mode>.zip)",
    )
    args = parser.parse_args()

    default_name = "FRUITVISION_AI_Portable.zip" if args.mode == "portable" else "FRUITVISION_AI_Full_With_Datasets.zip"
    out_path = Path(args.output) if args.output else (PROJECT_ROOT.parent / default_name)

    print(f"[Package] Building {args.mode} archive -> {out_path}")
    count, raw_bytes = build_zip(out_path, mode=args.mode)
    zip_bytes = out_path.stat().st_size
    print(
        f"[Package] Done! Files={count} | Uncompressed={raw_bytes / 1e6:.2f} MB | "
        f"ZIP size={zip_bytes / 1e6:.2f} MB -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
