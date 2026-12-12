"""
FRUITVISION AI - Unified Model Evaluation Aggregator (Phase 9)
Reads genuine test evaluation results from models/{yolo,ripeness,freshness,weather}/,
verifies saved model artifacts on disk, and generates a consolidated JSON & CSV
evaluation summary under results/evaluation_summary.json and results/evaluation_table.csv.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def aggregate_evaluations() -> Dict[str, Any]:
    yolo_m = _load_json(Config.YOLO_MODEL_DIR / "yolo_metrics.json")
    rip_m = _load_json(Config.RIPENESS_MODEL_DIR / "ripeness_metrics.json")
    fresh_m = _load_json(Config.FRESHNESS_MODEL_DIR / "freshness_metrics.json")
    weather_m = _load_json(Config.WEATHER_MODEL_DIR / "weather_metrics.json")

    rows: List[Dict[str, Any]] = []

    if yolo_m:
        rows.append(
            {
                "module": "Object Detection",
                "model_name": yolo_m.get("model_architecture", "yolov8n"),
                "primary_metric": "mAP50",
                "primary_score": yolo_m.get("test_mAP50", 0.0),
                "secondary_metric": "mAP50-95",
                "secondary_score": yolo_m.get("test_mAP50_95", 0.0),
                "precision": yolo_m.get("test_precision", 0.0),
                "recall": yolo_m.get("test_recall", 0.0),
                "artifact_exists": (Config.YOLO_MODEL_DIR / "best.pt").exists(),
            }
        )

    if rip_m:
        selected = rip_m.get("selected_model")
        cand = next((c for c in rip_m.get("candidates", []) if c.get("architecture") == selected), {})
        rows.append(
            {
                "module": "Ripeness Classification",
                "model_name": selected or "MobileNetV2",
                "primary_metric": "Accuracy",
                "primary_score": cand.get("test_accuracy", 0.0),
                "secondary_metric": "F1-Weighted",
                "secondary_score": cand.get("test_f1_weighted", 0.0),
                "precision": cand.get("test_precision_weighted", 0.0),
                "recall": cand.get("test_recall_weighted", 0.0),
                "artifact_exists": (Config.RIPENESS_MODEL_DIR / "best_model.pth").exists(),
            }
        )

    if fresh_m:
        selected = fresh_m.get("selected_model")
        cand = next((c for c in fresh_m.get("candidates", []) if c.get("architecture") == selected), {})
        rows.append(
            {
                "module": "Freshness & Defect Classification",
                "model_name": selected or "MobileNetV2",
                "primary_metric": "Accuracy",
                "primary_score": cand.get("test_accuracy", 0.0),
                "secondary_metric": "F1-Weighted",
                "secondary_score": cand.get("test_f1_weighted", 0.0),
                "precision": cand.get("test_precision_weighted", 0.0),
                "recall": cand.get("test_recall_weighted", 0.0),
                "artifact_exists": (Config.FRESHNESS_MODEL_DIR / "best_model.pth").exists(),
            }
        )

    if weather_m:
        selected = weather_m.get("selected_model")
        m_stats = (weather_m.get("models") or {}).get(selected, {})
        rows.append(
            {
                "module": "Weather-Context Risk",
                "model_name": selected or "RandomForest",
                "primary_metric": "Accuracy",
                "primary_score": m_stats.get("accuracy", 0.0),
                "secondary_metric": "F1-Score",
                "secondary_score": m_stats.get("f1_score", 0.0),
                "precision": m_stats.get("precision", 0.0),
                "recall": m_stats.get("recall", 0.0),
                "artifact_exists": (Config.WEATHER_MODEL_DIR / "weather_risk_model.joblib").exists(),
            }
        )

    Config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "summary_rows": rows,
        "yolo": yolo_m,
        "ripeness": rip_m,
        "freshness": fresh_m,
        "weather": weather_m,
    }
    (Config.RESULTS_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if rows:
        csv_path = Config.RESULTS_DIR / "evaluation_table.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    return summary


def main() -> int:
    summary = aggregate_evaluations()
    print("=== FRUITVISION AI EVALUATION SUMMARY ===")
    for row in summary["summary_rows"]:
        print(
            f"  [{row['module']}] {row['model_name']} | "
            f"{row['primary_metric']}={row['primary_score']} | "
            f"{row['secondary_metric']}={row['secondary_score']} | "
            f"artifact={row['artifact_exists']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
