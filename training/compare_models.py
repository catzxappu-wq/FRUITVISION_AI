"""
FRUITVISION AI - Model Comparison & Visualization Generator (Phase 9)
Compares CNN vs. MobileNetV2 across ripeness and freshness, and Visual-Only vs.
Weather-Context risk prediction, exporting comparison charts and PDF/CSV reports
under results/comparisons/ and results/reports/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
from training.evaluate_models import aggregate_evaluations  # noqa: E402


def generate_comparison_charts(summary: Dict[str, Any]) -> Dict[str, str]:
    out_dir = Config.RESULTS_DIR / "comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: Dict[str, str] = {}

    # 1. CNN vs MobileNetV2 comparison for Ripeness & Freshness
    labels = []
    acc_scores = []
    f1_scores = []

    for task_key, prefix in (("ripeness", "Ripeness"), ("freshness", "Freshness")):
        block = summary.get(task_key) or {}
        for cand in block.get("candidates", []):
            labels.append(f"{prefix}\n{cand.get('architecture', '').split('_')[-1]}")
            acc_scores.append(float(cand.get("test_accuracy", 0.0)))
            f1_scores.append(float(cand.get("test_f1_weighted", 0.0)))

    if labels:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        x = np.arange(len(labels))
        ax.bar(x - 0.18, acc_scores, width=0.35, label="Test Accuracy", color="#1b5e20")
        ax.bar(x + 0.18, f1_scores, width=0.35, label="Test F1 (Weighted)", color="#ffb300")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.08)
        ax.set_title("Baseline CNN vs. MobileNetV2 Transfer Learning (Test Split)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        for i, (a, f) in enumerate(zip(acc_scores, f1_scores)):
            ax.text(i - 0.18, a + 0.015, f"{a:.2f}", ha="center", fontsize=8)
            ax.text(i + 0.18, f + 0.015, f"{f:.2f}", ha="center", fontsize=8)
        fig.tight_layout()
        p1 = out_dir / "cnn_vs_mobilenetv2_comparison.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        generated["cnn_vs_mobilenetv2"] = Config.to_project_rel(p1)

    # 2. Visual-only vs Weather-context comparison
    weather_block = summary.get("weather") or {}
    models_dict = weather_block.get("models") or {}
    if models_dict:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        m_names = list(models_dict.keys())
        m_acc = [float(models_dict[k].get("accuracy", 0.0)) for k in m_names]
        m_f1 = [float(models_dict[k].get("f1_score", 0.0)) for k in m_names]
        m_auc = [float(models_dict[k].get("roc_auc", 0.0)) for k in m_names]
        x = np.arange(len(m_names))
        w = 0.25
        ax.bar(x - w, m_acc, width=w, label="Accuracy", color="#2e7d32")
        ax.bar(x, m_f1, width=w, label="F1-Score", color="#fb8c00")
        ax.bar(x + w, m_auc, width=w, label="ROC-AUC", color="#0277bd")
        ax.set_xticks(x)
        ax.set_xticklabels(m_names, rotation=10, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title("Visual-Only vs. Weather-Context Risk Comparison")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p2 = out_dir / "visual_vs_weather_risk_comparison.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        generated["visual_vs_weather"] = Config.to_project_rel(p2)

    (out_dir / "comparison_manifest.json").write_text(json.dumps(generated, indent=2), encoding="utf-8")
    return generated


def main() -> int:
    summary = aggregate_evaluations()
    charts = generate_comparison_charts(summary)
    print("Generated comparison charts:", json.dumps(charts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
