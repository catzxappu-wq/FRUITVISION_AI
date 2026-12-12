"""
FRUITVISION AI - Phase 4 OpenCV Image Processing Tests
Tests preprocessing, foreground segmentation, color profiling, texture analysis,
defect detection, and visualization export on synthetic & real dataset images.
"""

from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
from image_processing.preprocess import process_and_extract  # noqa: E402


def test_opencv_pipeline_synthetic_produce_with_dark_spot(tmp_path):
    # White background with a bright yellow-green produce circle + a dark spot
    img = np.full((240, 240, 3), 245, dtype=np.uint8)
    cv2.circle(img, (120, 120), 75, (0, 210, 220), -1)  # BGR yellow
    cv2.circle(img, (105, 110), 12, (15, 15, 20), -1)   # dark spot

    in_path = tmp_path / "synthetic_banana.jpg"
    vis_path = tmp_path / "vis_panel.jpg"
    cv2.imwrite(str(in_path), img)

    feats, artifacts = process_and_extract(in_path, save_visualization_path=vis_path)
    assert vis_path.exists()
    assert feats.foreground_coverage_pct > 20.0
    assert feats.yellow_pct > 40.0
    assert feats.dark_spot_count >= 1
    assert feats.dark_spots_pct > 0.5
    assert feats.visible_deterioration_score > 0.0
    assert artifacts["annotated_bgr"].shape == (320, 320, 3)


def test_opencv_pipeline_on_real_dataset_samples(tmp_path):
    # Pick one real image from each task dataset (object_detection, ripeness, freshness)
    samples = [
        next((Config.OBJ_DET_DIR / "images" / "train").glob("*.jpg")),
        next((Config.RIPENESS_DIR / "train" / "ripe").glob("*.jpg")),
        next((Config.FRESHNESS_DIR / "train" / "defective_rotten").glob("*.jpg")),
    ]
    for idx, sample_path in enumerate(samples):
        vis_out = tmp_path / f"real_vis_{idx}.jpg"
        feats, _ = process_and_extract(sample_path, save_visualization_path=vis_out)
        assert vis_out.exists()
        assert feats.width > 0 and feats.height > 0
        assert sum(feats.color_histogram_summary["hue_16"]) > 0.99
        assert feats.laplacian_sharpness >= 0.0
