"""
FRUITVISION AI - YOLO Multi-Object Fruit & Vegetable Detection Trainer (Phase 5)
Trains Ultralytics YOLO on datasets/object_detection/data.yaml (65 classes),
evaluates on the untouched test split (Precision, Recall, mAP50, mAP50-95),
and exports best weights + metrics + plots to models/yolo/ and results/yolo/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import sys
from pathlib import Path

# Prefer IPv4 when Ultralytics fetches pretrained weights on Windows
_ORIG_GAI = socket.getaddrinfo


def _ipv4_gai(host, port, family=0, type=0, proto=0, flags=0):
    try:
        return _ORIG_GAI(host, port, socket.AF_INET, type, proto, flags)
    except socket.gaierror:
        return _ORIG_GAI(host, port, family, type, proto, flags)


socket.getaddrinfo = _ipv4_gai

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def train_and_evaluate(
    base_model: str = "yolov8n.pt",
    epochs: int = 10,
    imgsz: int = 416,
    batch: int = 16,
    fraction: float = 1.0,
    patience: int = 5,
    workers: int = 2,
    device: str = "auto",
) -> dict:
    data_yaml = Config.OBJ_DET_DIR / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"YOLO data.yaml not found at {data_yaml}")

    resolved_device = ("0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    run_project = Config.RESULTS_DIR / "yolo"
    run_project.mkdir(parents=True, exist_ok=True)
    Config.YOLO_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[YOLO] Base model: {base_model} | Device: {resolved_device} | Epochs: {epochs} | imgsz: {imgsz} | fraction: {fraction}")
    model = YOLO(base_model)

    train_results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        fraction=fraction,
        patience=patience,
        workers=workers,
        device=resolved_device,
        project=str(run_project),
        name="train_run",
        exist_ok=True,
        verbose=True,
        plots=True,
        seed=Config.RANDOM_SEED,
    )

    best_src = run_project / "train_run" / "weights" / "best.pt"
    if not best_src.exists():
        best_src = run_project / "train_run" / "weights" / "last.pt"
    best_dst = Config.YOLO_MODEL_DIR / "best.pt"
    if best_src.exists():
        shutil.copy2(best_src, best_dst)

    print(f"\n[YOLO] Evaluating best model on untouched TEST split: {best_dst}")
    eval_model = YOLO(str(best_dst))
    test_metrics = eval_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=resolved_device,
        project=str(run_project),
        name="test_eval",
        exist_ok=True,
        plots=True,
    )

    metrics_dict = {
        "model_architecture": base_model,
        "device": resolved_device,
        "epochs_configured": epochs,
        "imgsz": imgsz,
        "train_fraction": fraction,
        "num_classes": len(eval_model.names),
        "test_precision": round(float(test_metrics.box.mp), 4),
        "test_recall": round(float(test_metrics.box.mr), 4),
        "test_mAP50": round(float(test_metrics.box.map50), 4),
        "test_mAP50_95": round(float(test_metrics.box.map), 4),
        "weights_path": Config.to_project_rel(best_dst),
    }

    metrics_path = Config.YOLO_MODEL_DIR / "yolo_metrics.json"
    metrics_path.write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")
    (run_project / "yolo_metrics.json").write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")

    print("\n=== YOLO TEST EVALUATION SUMMARY ===")
    print(json.dumps(metrics_dict, indent=2))
    return metrics_dict


def main() -> int:
    parser = argparse.ArgumentParser(description="FRUITVISION AI YOLO Training & Evaluation")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    train_and_evaluate(
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        patience=args.patience,
        workers=args.workers,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
