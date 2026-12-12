"""
FRUITVISION AI - Downloadable PDF & CSV Report Generator
Generates formatted agricultural inspection reports and model evaluation reports
using ReportLab under results/reports/.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402


def generate_inspection_pdf(detail: Dict[str, Any], out_path: Path | None = None) -> Path:
    reports_dir = Config.RESULTS_DIR / "reports"
    try:
        reports_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        from config import RUNTIME_TMP_DIR
        reports_dir = RUNTIME_TMP_DIR / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
    if out_path is None:
        out_path = reports_dir / f"inspection_{detail.get('run_id', 'report')}.pdf"

    doc = SimpleDocTemplate(str(out_path), pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("FRUITVISION AI — Agricultural Inspection Report", styles["Title"]),
        Paragraph(
            f"Run ID: {detail.get('run_id', '')} | Timestamp: {detail.get('created_at', '')}",
            styles["Normal"],
        ),
        Spacer(1, 10),
        Paragraph(
            f"Total Objects: {detail.get('total_objects', 0)} | "
            f"Fruits: {detail.get('fruit_count', 0)} | "
            f"Vegetables: {detail.get('vegetable_count', 0)} | "
            f"Unknown: {detail.get('unknown_count', 0)}",
            styles["Heading3"],
        ),
        Spacer(1, 8),
    ]

    if detail.get("location_name"):
        story.append(
            Paragraph(
                f"Weather Context ({detail.get('location_name')}): "
                f"Temp={detail.get('temperature_c')}°C, "
                f"Humidity={detail.get('relative_humidity_pct')}%, "
                f"Rainfall={detail.get('rainfall_mm')}mm, "
                f"Source={detail.get('source_api')}",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 10))

    table_data = [["Produce", "Category", "Det Conf", "Ripeness", "Freshness", "Visible Defects", "Deterioration"]]
    for obj in detail.get("detected_objects", []):
        table_data.append(
            [
                str(obj.get("display_name", "")),
                str(obj.get("category", "")),
                f"{float(obj.get('confidence', 0.0)):.2f}",
                str(obj.get("ripeness_biological", "")),
                f"{obj.get('freshness_label', '')} ({float(obj.get('freshness_confidence', 0.0)):.2f})",
                ", ".join(obj.get("visible_defects") or []),
                f"{float(obj.get('deterioration_score', 0.0)):.1f}/100",
            ]
        )

    tbl = Table(table_data, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b5e20")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "Disclaimer: FRUITVISION AI performs visual surface inspection and weather-context "
            "guidance. It does not guarantee food safety or detect internal contamination.",
            styles["Italic"],
        )
    )
    doc.build(story)
    return out_path


def generate_evaluation_pdf(out_path: Path | None = None) -> Path:
    reports_dir = Config.RESULTS_DIR / "reports"
    try:
        reports_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        from config import RUNTIME_TMP_DIR
        reports_dir = RUNTIME_TMP_DIR / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
    if out_path is None:
        out_path = reports_dir / "fruitvision_model_evaluation_report.pdf"

    eval_path = Config.RESULTS_DIR / "evaluation_summary.json"
    summary = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {"summary_rows": []}

    doc = SimpleDocTemplate(str(out_path), pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("FRUITVISION AI — Model Evaluation Report", styles["Title"]),
        Paragraph(
            f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            styles["Normal"],
        ),
        Spacer(1, 12),
    ]

    table_data = [["Module", "Model", "Primary Metric", "Secondary Metric", "Precision", "Recall"]]
    for r in summary.get("summary_rows", []):
        table_data.append(
            [
                str(r.get("module", "")),
                str(r.get("model_name", "")),
                f"{r.get('primary_metric')}: {r.get('primary_score')}",
                f"{r.get('secondary_metric')}: {r.get('secondary_score')}",
                str(r.get("precision", "")),
                str(r.get("recall", "")),
            ]
        )

    tbl = Table(table_data, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b5e20")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ]
        )
    )
    story.append(tbl)
    doc.build(story)
    return out_path
