"""
FRUITVISION AI - Freshness & Visible Defect Training & Evaluation (Phase 7)
Compares BaselineProduceCNN vs. MobileNetV2 transfer learning on
datasets/freshness/{train,val,test} ('fresh' vs. 'defective_rotten'),
saves the best validated model, and exports test metrics & plots.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
from training.cnn_utils import (  # noqa: E402
    BaselineProduceCNN,
    build_image_loaders,
    build_mobilenet_v2,
    train_and_evaluate_variant,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="FRUITVISION AI Freshness & Defect Training")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    torch.manual_seed(Config.RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[FRESHNESS] Device: {device} | img_size={args.img_size} | epochs={args.epochs}")

    train_loader, val_loader, test_loader, classes, class_weights = build_image_loaders(
        Config.FRESHNESS_DIR, img_size=args.img_size, batch_size=args.batch_size
    )
    print(f"[FRESHNESS] Classes ({len(classes)}): {classes}")

    results_dir = Config.RESULTS_DIR / "freshness"
    Config.FRESHNESS_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    cnn_res = train_and_evaluate_variant(
        "Freshness_BaselineCNN",
        BaselineProduceCNN(len(classes)),
        train_loader, val_loader, test_loader, classes, class_weights,
        epochs=args.epochs, lr=args.lr, img_size=args.img_size, device=device,
        save_path=Config.FRESHNESS_MODEL_DIR / "freshness_cnn.pth",
        results_dir=results_dir,
    )

    mb_res = train_and_evaluate_variant(
        "Freshness_MobileNetV2",
        build_mobilenet_v2(len(classes)),
        train_loader, val_loader, test_loader, classes, class_weights,
        epochs=args.epochs, lr=args.lr * 0.5, img_size=args.img_size, device=device,
        save_path=Config.FRESHNESS_MODEL_DIR / "freshness_mobilenetv2.pth",
        results_dir=results_dir,
    )

    winner = mb_res if mb_res["best_val_accuracy"] >= cnn_res["best_val_accuracy"] else cnn_res
    best_ckpt_dst = Config.FRESHNESS_MODEL_DIR / "best_model.pth"
    winner_ckpt = Path(winner["checkpoint_path"])
    if not winner_ckpt.is_absolute():
        winner_ckpt = Config.BASE_DIR / winner_ckpt
    best_ckpt_dst.write_bytes(winner_ckpt.read_bytes())

    summary = {
        "task": "freshness_and_defect_classification",
        "classes": classes,
        "selected_model": winner["architecture"],
        "selected_checkpoint": Config.to_project_rel(best_ckpt_dst),
        "candidates": [cnn_res, mb_res],
    }
    (Config.FRESHNESS_MODEL_DIR / "freshness_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (results_dir / "freshness_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== FRESHNESS MODEL COMPARISON ===")
    for c in summary["candidates"]:
        print(f"  {c['architecture']}: val_acc={c['best_val_accuracy']} | test_acc={c['test_accuracy']} | test_f1_w={c['test_f1_weighted']}")
    print(f"  -> Selected Best Model: {winner['architecture']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
