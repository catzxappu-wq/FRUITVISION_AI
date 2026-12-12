"""
FRUITVISION AI - Unified Multi-Model Inspection & Weather-Adaptive Predictor
Combines:
  1. YOLO Multi-Object Detection (models/yolo/best.pt)
  2. OpenCV Image Processing & Defect Feature Extraction
  3. Ripeness Classification (models/ripeness/best_model.pth)
  4. Freshness & Multi-Defect Analysis (models/freshness/best_model.pth + OpenCV cues)
  5. Open-Meteo Real Weather + RF/GBDT Risk Advisory (models/weather/weather_risk_model.joblib)
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
from data_collection.produce_catalog import CATALOG  # noqa: E402
from image_processing.preprocess import load_image, process_and_extract  # noqa: E402
from training.cnn_utils import BaselineProduceCNN, build_mobilenet_v2  # noqa: E402
from weather.weather_service import fetch_weather_for_location, generate_weather_advisory  # noqa: E402


def _build_classifier_from_ckpt(ckpt_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    classes = list(ckpt["classes"])
    arch = ckpt.get("arch", "")
    img_size = int(ckpt.get("img_size", 160))

    if "MobileNetV2" in arch:
        model = build_mobilenet_v2(len(classes))
    else:
        model = BaselineProduceCNN(len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return model, classes, tf


class FruitVisionPredictor:
    """Thread-safe unified inference orchestrator for CLI and Flask web requests."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.yolo_model = None
        self.ripeness_bundle = None
        self.freshness_bundle = None
        self.weather_bundle = None
        self._load_available_models()

    def _load_available_models(self) -> None:
        yolo_pt = Config.YOLO_MODEL_DIR / "best.pt"
        if yolo_pt.exists():
            from ultralytics import YOLO
            self.yolo_model = YOLO(str(yolo_pt))

        rip_pt = Config.RIPENESS_MODEL_DIR / "best_model.pth"
        if rip_pt.exists():
            self.ripeness_bundle = _build_classifier_from_ckpt(rip_pt, self.device)

        fr_pt = Config.FRESHNESS_MODEL_DIR / "best_model.pth"
        if fr_pt.exists():
            self.freshness_bundle = _build_classifier_from_ckpt(fr_pt, self.device)

        w_path = Config.WEATHER_MODEL_DIR / "weather_risk_model.joblib"
        if w_path.exists():
            self.weather_bundle = joblib.load(w_path)

    def _classify_crop(self, crop_bgr: np.ndarray, bundle) -> Dict[str, Any]:
        if bundle is None:
            return {"label": "unavailable", "confidence": 0.0, "probabilities": {}}
        model, classes, tf = bundle
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = tf(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()
        top_idx = int(np.argmax(probs))
        return {
            "label": classes[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
        }

    @staticmethod
    def _derive_visible_defect_labels(fresh_res: Dict[str, Any], feats: Any) -> List[str]:
        defects: List[str] = []
        if feats.dark_spots_pct >= 1.5 or feats.dark_spot_count >= 4:
            defects.append("black_spots")
        if feats.bruising_pct >= 8.0:
            defects.append("bruises")
        if feats.brown_pct >= 15.0:
            defects.append("discoloration")
        if feats.surface_texture_roughness >= 95.0 and feats.visible_deterioration_score >= 30.0:
            defects.append("shrivelling_or_surface_damage")
        if fresh_res["label"] == "defective_rotten" and fresh_res["confidence"] >= 0.55:
            if feats.visible_deterioration_score >= 35.0:
                defects.append("rot_like_deterioration")
            else:
                defects.append("surface_damage")

        if not defects:
            if fresh_res["label"] == "fresh":
                defects.append("fresh_appearance")
            else:
                defects.append("mild_surface_blemish")
        return sorted(set(defects))

    def _predict_weather_risk(
        self,
        produce_name: str,
        ripeness_stage: str,
        deterioration_score: float,
        weather: Dict[str, Any],
        storage_condition: str,
    ) -> Optional[Dict[str, Any]]:
        if self.weather_bundle is None or not weather.get("available"):
            return None
        spec = CATALOG.resolve(produce_name)
        opt_t_max = spec.optimal_temp_c[1] if spec else 12.0
        eth = 1 if (spec and spec.ethylene_sensitive) else 0

        rip_map = {"unripe": 0.15, "semi_ripe": 0.45, "ripe": 0.75, "overripe": 0.95}
        rip_score = rip_map.get(ripeness_stage, 0.50)
        refrigerated = 1 if storage_condition == "refrigerated" else 0
        temp_c = float(weather["temperature_c"])
        hum_pct = float(weather["relative_humidity_pct"])
        rain_mm = float(weather.get("rainfall_mm", 0.0))
        h7_t = float(weather.get("hist_7d_avg_temp_c") or temp_c)
        h7_h = float(weather.get("hist_7d_avg_humidity_pct") or hum_pct)

        eff_t = 6.0 if refrigerated else temp_c
        temp_excess = max(0.0, eff_t - opt_t_max)
        hum_stress = max(0.0, hum_pct - 85.0)

        row_map = {
            "visual_ripeness_score": rip_score,
            "visual_defect_score": float(deterioration_score),
            "ethylene_sensitive": eth,
            "optimal_temp_max_c": opt_t_max,
            "temperature_c": temp_c,
            "relative_humidity_pct": hum_pct,
            "rainfall_mm": rain_mm,
            "hist_7d_avg_temp_c": h7_t,
            "hist_7d_avg_humidity_pct": h7_h,
            "refrigerated": refrigerated,
            "temp_excess_c": temp_excess,
            "humidity_stress_pct": hum_stress,
        }
        feat_names = self.weather_bundle["features"]
        X = np.array([[row_map[f] for f in feat_names]], dtype=float)
        clf = self.weather_bundle["model"]
        prob = float(clf.predict_proba(X)[0][1])
        return {
            "model_name": self.weather_bundle.get("name", "WeatherContextModel"),
            "spoilage_risk_probability": round(prob, 4),
            "spoilage_risk_class": "High Risk" if prob >= 0.5 else "Low/Moderate Risk",
        }

    def predict(
        self,
        image_path: str | Path,
        location_name: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        exposure_type: str = "ambient",
        storage_condition: str = "unrefrigerated",
        conf_threshold: float = Config.YOLO_CONF_THRESHOLD,
        save_outputs: bool = True,
    ) -> Dict[str, Any]:
        img_path = Path(image_path)
        raw_bgr = load_image(img_path)
        h, w = raw_bgr.shape[:2]

        run_id = uuid.uuid4().hex[:10]
        Config.PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)
        proc_vis_path = Config.PROCESSED_FOLDER / f"proc_{run_id}.jpg" if save_outputs else None
        det_vis_path = Config.PROCESSED_FOLDER / f"det_{run_id}.jpg" if save_outputs else None

        global_feats, _ = process_and_extract(
            raw_bgr, target_size=(320, 320), save_visualization_path=proc_vis_path
        )

        # Fetch real weather via Open-Meteo
        weather = fetch_weather_for_location(
            location_name=location_name, latitude=latitude, longitude=longitude
        )

        detections: List[Dict[str, Any]] = []
        annotated_bgr = raw_bgr.copy()

        if self.yolo_model is not None:
            yolo_res = self.yolo_model.predict(
                source=raw_bgr,
                conf=conf_threshold,
                iou=Config.YOLO_IOU_THRESHOLD,
                max_det=30,
                verbose=False,
            )[0]

            if yolo_res.boxes is not None and len(yolo_res.boxes) > 0:
                for box in yolo_res.boxes:
                    xyxy = [int(round(v)) for v in box.xyxy[0].tolist()]
                    x1, y1, x2, y2 = max(0, xyxy[0]), max(0, xyxy[1]), min(w, xyxy[2]), min(h, xyxy[3])
                    if x2 <= x1 or y2 <= y1:
                        continue
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    raw_cls_name = str(yolo_res.names.get(cls_id, "unknown"))
                    spec = CATALOG.resolve(raw_cls_name)

                    if conf < conf_threshold or spec is None:
                        produce_key = raw_cls_name
                        display_name = f"Unknown / Unsupported ({raw_cls_name})"
                        category = "unknown"
                        ripeness_applicable = False
                    else:
                        produce_key = spec.canonical_name
                        display_name = spec.display_name
                        category = spec.category
                        ripeness_applicable = spec.ripeness_applicable

                    crop = raw_bgr[y1:y2, x1:x2]
                    crop_feats, _ = process_and_extract(crop, target_size=(224, 224))
                    fresh_res = self._classify_crop(crop, self.freshness_bundle)
                    defect_labels = self._derive_visible_defect_labels(fresh_res, crop_feats)

                    if ripeness_applicable:
                        rip_res = self._classify_crop(crop, self.ripeness_bundle)
                        bio_rip = CATALOG.get_biological_ripeness_label(produce_key, rip_res["label"])
                    else:
                        rip_res = {"label": "not_applicable", "confidence": 1.0, "probabilities": {}}
                        bio_rip = "Maturity/Freshness Assessed (Ripeness N/A)"

                    advisory = generate_weather_advisory(
                        produce_key,
                        rip_res["label"],
                        fresh_res["label"],
                        weather,
                        exposure_type=exposure_type,
                        storage_condition=storage_condition,
                    )
                    weather_risk = self._predict_weather_risk(
                        produce_key,
                        rip_res["label"],
                        crop_feats.visible_deterioration_score,
                        weather,
                        storage_condition,
                    )

                    # Draw bounding box on annotated image
                    box_color = (46, 125, 50) if fresh_res["label"] == "fresh" else (0, 69, 255)
                    cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), box_color, 2)
                    lbl_txt = f"{display_name} {conf:.2f} | {fresh_res['label']}"
                    cv2.putText(
                        annotated_bgr,
                        lbl_txt,
                        (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        box_color,
                        2,
                        cv2.LINE_AA,
                    )

                    detections.append(
                        {
                            "produce_type": produce_key,
                            "display_name": display_name,
                            "category": category,
                            "confidence": round(conf, 4),
                            "bbox_xyxy": [x1, y1, x2, y2],
                            "ripeness_stage_universal": rip_res["label"],
                            "ripeness_stage_biological": bio_rip,
                            "ripeness_confidence": rip_res["confidence"],
                            "freshness_label": fresh_res["label"],
                            "freshness_confidence": fresh_res["confidence"],
                            "visible_defects": defect_labels,
                            "opencv_features": asdict(crop_feats),
                            "weather_advisory": advisory,
                            "weather_risk_model": weather_risk,
                        }
                    )

        # Fallback if no bounding box met confidence threshold
        if not detections:
            fresh_res = self._classify_crop(raw_bgr, self.freshness_bundle)
            defect_labels = self._derive_visible_defect_labels(fresh_res, global_feats)
            advisory = generate_weather_advisory(
                "produce", "unknown", fresh_res["label"], weather, exposure_type, storage_condition
            )
            detections.append(
                {
                    "produce_type": "unknown_or_unsupported",
                    "display_name": "Unknown / Unsupported Produce",
                    "category": "unknown",
                    "confidence": 0.0,
                    "bbox_xyxy": [0, 0, w, h],
                    "ripeness_stage_universal": "not_applicable",
                    "ripeness_stage_biological": "Unknown category — ripeness not claimed",
                    "ripeness_confidence": 0.0,
                    "freshness_label": fresh_res["label"],
                    "freshness_confidence": fresh_res["confidence"],
                    "visible_defects": defect_labels,
                    "opencv_features": asdict(global_feats),
                    "weather_advisory": advisory,
                    "weather_risk_model": None,
                }
            )

        if det_vis_path is not None:
            ok, buf = cv2.imencode(".jpg", annotated_bgr)
            if ok:
                det_vis_path.write_bytes(buf.tobytes())

        fruit_count = sum(1 for d in detections if d["category"] == "fruit")
        veg_count = sum(1 for d in detections if d["category"] == "vegetable")
        unknown_count = sum(1 for d in detections if d["category"] == "unknown")

        return {
            "run_id": run_id,
            "input_image": str(img_path),
            "annotated_image_path": str(det_vis_path) if det_vis_path else None,
            "processed_panel_path": str(proc_vis_path) if proc_vis_path else None,
            "counts": {
                "total_objects": len(detections),
                "fruits": fruit_count,
                "vegetables": veg_count,
                "unknown": unknown_count,
            },
            "global_opencv_features": asdict(global_feats),
            "weather": weather,
            "detections": detections,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="FRUITVISION AI Unified Predictor")
    parser.add_argument("--image", required=True)
    parser.add_argument("--location", default="Bengaluru")
    parser.add_argument("--exposure", default="ambient")
    parser.add_argument("--storage", default="unrefrigerated")
    args = parser.parse_args()

    predictor = FruitVisionPredictor()
    res = predictor.predict(
        args.image,
        location_name=args.location,
        exposure_type=args.exposure,
        storage_condition=args.storage,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
