"""
FRUITVISION AI - OpenCV Image Processing & Surface Feature Extraction (Phase 4)
Implements loading, resizing, denoising, CLAHE normalization, foreground
segmentation, RGB/HSV conversion, color histograms, texture analysis,
contour & morphological operations, produce color percentages (green, yellow,
red, brown), and visible defect/dark-spot/bruising analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class ProduceVisualFeatures:
    width: int
    height: int
    foreground_coverage_pct: float
    green_pct: float
    yellow_pct: float
    red_pct: float
    brown_pct: float
    mean_hue: float
    mean_saturation: float
    mean_value: float
    surface_texture_roughness: float
    laplacian_sharpness: float
    edge_density_pct: float
    dark_spots_pct: float
    dark_spot_count: int
    bruising_pct: float
    visible_deterioration_score: float
    contour_count: int
    color_histogram_summary: Dict[str, List[float]]


def load_image(source: str | Path | np.ndarray) -> np.ndarray:
    """Load an image as a BGR uint8 numpy array."""
    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        return source.copy()
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    # Support Unicode Windows paths cleanly via numpy fromfile + imdecode
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Unable to decode image: {path}")
    return img


def resize_image(
    img_bgr: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    keep_aspect: bool = False,
) -> np.ndarray:
    """Resize BGR image to target_size (width, height)."""
    tw, th = target_size
    if not keep_aspect:
        interp = cv2.INTER_AREA if (img_bgr.shape[1] > tw or img_bgr.shape[0] > th) else cv2.INTER_LINEAR
        return cv2.resize(img_bgr, (tw, th), interpolation=interp)

    h, w = img_bgr.shape[:2]
    scale = min(tw / max(w, 1), th / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def denoise_image(img_bgr: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """Remove sensor noise while preserving defect edges and surface texture."""
    if method == "gaussian":
        return cv2.GaussianBlur(img_bgr, (5, 5), 0)
    if method == "median":
        return cv2.medianBlur(img_bgr, 5)
    return cv2.bilateralFilter(img_bgr, d=7, sigmaColor=45, sigmaSpace=45)


def normalize_image(img_bgr: np.ndarray, apply_clahe: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply CLAHE lighting normalization on LAB L-channel (uint8 BGR output)
    and return both normalized uint8 BGR and float32 [0, 1] RGB array.
    """
    if apply_clahe:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_norm = clahe.apply(l_ch)
        norm_bgr = cv2.cvtColor(cv2.merge((l_norm, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    else:
        norm_bgr = img_bgr.copy()

    norm_rgb_float = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return norm_bgr, norm_rgb_float


def to_rgb_and_hsv(img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert BGR image to RGB and OpenCV HSV (H:0-179, S:0-255, V:0-255)."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)


def segment_foreground(img_bgr: np.ndarray) -> np.ndarray:
    """
    Segment produce foreground from studio/white or cluttered backgrounds using
    saturation + Otsu thresholding + morphological cleanup.
    Returns a binary uint8 mask (0 or 255).
    """
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Separate colored produce from near-white/gray backgrounds
    _, sat_mask = cv2.threshold(s_ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    non_white = ((s_ch > 28) | (v_ch < 210)).astype(np.uint8) * 255
    combined = cv2.bitwise_or(sat_mask, non_white)

    # Morphological closing + opening to fill holes and remove tiny speckles
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

    fg_ratio = float(np.count_nonzero(cleaned)) / max(1, h * w)
    # Fallback to central ROI if background dominates or mask collapsed
    if fg_ratio < 0.05 or fg_ratio > 0.98:
        fallback = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            fallback,
            (w // 2, h // 2),
            (max(1, int(w * 0.42)), max(1, int(h * 0.42))),
            0, 0, 360, 255, -1,
        )
        return fallback
    return cleaned


def extract_color_histogram(img_hsv: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, List[float]]:
    """Extract normalized HSV histograms (16 hue bins, 8 sat bins, 8 val bins)."""
    h_hist = cv2.calcHist([img_hsv], [0], mask, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([img_hsv], [1], mask, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([img_hsv], [2], mask, [8], [0, 256]).flatten()

    def _norm(arr: np.ndarray) -> List[float]:
        total = float(arr.sum())
        if total <= 0:
            return [0.0] * len(arr)
        return [round(float(x / total), 4) for x in arr]

    return {"hue_16": _norm(h_hist), "sat_8": _norm(s_hist), "val_8": _norm(v_hist)}


def extract_texture_and_contours(
    img_bgr: np.ndarray, mask: np.ndarray
) -> Tuple[float, float, float, int, List[np.ndarray]]:
    """Compute Laplacian sharpness, Sobel surface roughness, Canny edge density, and contours."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    fg_pixels = mask > 0

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_vals = lap[fg_pixels] if np.any(fg_pixels) else lap.flatten()
    lap_var = float(np.var(lap_vals))

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    roughness = float(np.mean(grad_mag[fg_pixels])) if np.any(fg_pixels) else float(np.mean(grad_mag))

    edges = cv2.Canny(gray, 60, 160)
    fg_count = max(1, int(np.count_nonzero(fg_pixels)))
    edge_density_pct = (float(np.count_nonzero(edges & mask)) / fg_count) * 100.0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    significant_contours = [c for c in contours if cv2.contourArea(c) >= 64.0]
    return lap_var, roughness, edge_density_pct, len(significant_contours), significant_contours


def analyze_visible_defects(
    img_hsv: np.ndarray, mask: np.ndarray
) -> Tuple[float, int, float, np.ndarray, np.ndarray]:
    """
    Detect dark spots and bruising/discoloration regions within the foreground mask.
    Returns: (dark_spots_pct, dark_spot_count, bruising_pct, dark_mask, bruise_mask)
    """
    h_ch, s_ch, v_ch = img_hsv[:, :, 0], img_hsv[:, :, 1], img_hsv[:, :, 2]
    fg = mask > 0
    fg_area = max(1, int(np.count_nonzero(fg)))

    # Dark spots: unusually low brightness inside foreground produce surface
    dark_spots = (fg & (v_ch < 60)).astype(np.uint8) * 255
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark_spots = cv2.morphologyEx(dark_spots, cv2.MORPH_OPEN, k_small)

    spot_contours, _ = cv2.findContours(dark_spots, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_spots = [c for c in spot_contours if 6.0 <= cv2.contourArea(c) <= fg_area * 0.35]
    dark_spot_area = sum(cv2.contourArea(c) for c in valid_spots)
    dark_spots_pct = min(100.0, (dark_spot_area / fg_area) * 100.0)

    # Bruising / brown deterioration: brownish hue (5..24) with muted/darkened value
    bruise_bool = fg & (h_ch >= 5) & (h_ch <= 24) & (s_ch >= 25) & (v_ch >= 35) & (v_ch <= 135)
    bruise_mask = (bruise_bool.astype(np.uint8)) * 255
    bruise_mask = cv2.morphologyEx(bruise_mask, cv2.MORPH_OPEN, k_small)
    bruising_pct = min(100.0, (float(np.count_nonzero(bruise_mask)) / fg_area) * 100.0)

    return dark_spots_pct, len(valid_spots), bruising_pct, dark_spots, bruise_mask


def compute_produce_color_percentages(img_hsv: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Calculate green, yellow, red, and brown percentages inside foreground mask."""
    h_ch, s_ch, v_ch = img_hsv[:, :, 0], img_hsv[:, :, 1], img_hsv[:, :, 2]
    fg = mask > 0
    fg_area = max(1, int(np.count_nonzero(fg)))

    sat_ok = s_ch >= 35
    val_ok = v_ch >= 40

    green_mask = fg & sat_ok & val_ok & (h_ch >= 35) & (h_ch <= 85)
    yellow_mask = fg & sat_ok & (v_ch >= 90) & (h_ch >= 20) & (h_ch < 35)
    red_mask = fg & sat_ok & val_ok & ((h_ch <= 12) | (h_ch >= 165))
    brown_mask = fg & (s_ch >= 25) & (v_ch >= 25) & (v_ch <= 135) & (h_ch >= 6) & (h_ch <= 24)

    return {
        "green_pct": round((float(np.count_nonzero(green_mask)) / fg_area) * 100.0, 2),
        "yellow_pct": round((float(np.count_nonzero(yellow_mask)) / fg_area) * 100.0, 2),
        "red_pct": round((float(np.count_nonzero(red_mask)) / fg_area) * 100.0, 2),
        "brown_pct": round((float(np.count_nonzero(brown_mask)) / fg_area) * 100.0, 2),
    }


def process_and_extract(
    source: str | Path | np.ndarray,
    target_size: Tuple[int, int] = (320, 320),
    save_visualization_path: Optional[str | Path] = None,
) -> Tuple[ProduceVisualFeatures, Dict[str, np.ndarray]]:
    """
    Full Phase 4 OpenCV pipeline:
    Load -> Resize -> Denoise -> Normalize (CLAHE) -> Segment Foreground ->
    RGB/HSV -> Histograms -> Texture & Contours -> Defect Analysis -> Optional Visual Panel.
    """
    raw_bgr = load_image(source)
    resized_bgr = resize_image(raw_bgr, target_size=target_size, keep_aspect=True)
    denoised_bgr = denoise_image(resized_bgr, method="bilateral")
    norm_bgr, _ = normalize_image(denoised_bgr, apply_clahe=True)

    fg_mask = segment_foreground(norm_bgr)
    _, hsv = to_rgb_and_hsv(norm_bgr)

    color_pcts = compute_produce_color_percentages(hsv, fg_mask)
    hist_summary = extract_color_histogram(hsv, fg_mask)
    lap_var, roughness, edge_density, contour_cnt, contours = extract_texture_and_contours(
        norm_bgr, fg_mask
    )
    dark_pct, spot_cnt, bruise_pct, dark_mask, bruise_mask = analyze_visible_defects(hsv, fg_mask)

    fg_bool = fg_mask > 0
    fg_cov = (float(np.count_nonzero(fg_bool)) / max(1, fg_mask.size)) * 100.0
    mean_h = float(np.mean(hsv[:, :, 0][fg_bool])) if np.any(fg_bool) else 0.0
    mean_s = float(np.mean(hsv[:, :, 1][fg_bool])) if np.any(fg_bool) else 0.0
    mean_v = float(np.mean(hsv[:, :, 2][fg_bool])) if np.any(fg_bool) else 0.0

    # Composite visible deterioration indicator (0..100) — strictly visual, not food-safety proof
    deterioration_score = min(
        100.0,
        round(dark_pct * 2.2 + bruise_pct * 1.5 + min(spot_cnt, 25) * 0.8, 2),
    )

    # Create annotated visual inspection image (contours + defect overlays)
    annotated = norm_bgr.copy()
    cv2.drawContours(annotated, contours, -1, (0, 220, 120), 2)
    annotated[dark_mask > 0] = (0, 0, 255)      # highlight dark spots in red
    annotated[bruise_mask > 0] = (0, 165, 255)  # highlight bruising/browning in orange

    if save_visualization_path is not None:
        out_path = Path(save_visualization_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fg_vis = cv2.bitwise_and(norm_bgr, norm_bgr, mask=fg_mask)
        panel = np.hstack([resized_bgr, fg_vis, annotated])
        ok, buf = cv2.imencode(out_path.suffix or ".jpg", panel)
        if ok:
            out_path.write_bytes(buf.tobytes())

    features = ProduceVisualFeatures(
        width=int(raw_bgr.shape[1]),
        height=int(raw_bgr.shape[0]),
        foreground_coverage_pct=round(fg_cov, 2),
        green_pct=color_pcts["green_pct"],
        yellow_pct=color_pcts["yellow_pct"],
        red_pct=color_pcts["red_pct"],
        brown_pct=color_pcts["brown_pct"],
        mean_hue=round(mean_h, 2),
        mean_saturation=round(mean_s, 2),
        mean_value=round(mean_v, 2),
        surface_texture_roughness=round(roughness, 2),
        laplacian_sharpness=round(lap_var, 2),
        edge_density_pct=round(edge_density, 2),
        dark_spots_pct=round(dark_pct, 2),
        dark_spot_count=int(spot_cnt),
        bruising_pct=round(bruise_pct, 2),
        visible_deterioration_score=deterioration_score,
        contour_count=int(contour_cnt),
        color_histogram_summary=hist_summary,
    )

    artifacts = {
        "resized_bgr": resized_bgr,
        "normalized_bgr": norm_bgr,
        "foreground_mask": fg_mask,
        "annotated_bgr": annotated,
        "dark_mask": dark_mask,
        "bruise_mask": bruise_mask,
    }
    return features, artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description="FRUITVISION AI OpenCV Image Processor")
    parser.add_argument("--image", required=True, help="Path to an input image.")
    parser.add_argument("--save-vis", default=None, help="Optional path to save processed 3-panel visualization.")
    args = parser.parse_args()

    feats, _ = process_and_extract(args.image, save_visualization_path=args.save_vis)
    print(json.dumps(asdict(feats), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
