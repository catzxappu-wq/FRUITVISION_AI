"""
FRUITVISION AI - SQLite Database Manager (Phase 12)
Creates and manages the 7 relational tables:
  users, predictions, detected_objects, weather_records,
  fruit_categories, model_metrics, dataset_records.
All queries are strictly parameterized to prevent SQL injection.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from werkzeug.security import check_password_hash, generate_password_hash

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
from data_collection.produce_catalog import CATALOG  # noqa: E402


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'inspector',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS weather_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    location_name TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    temperature_c REAL,
    relative_humidity_pct REAL,
    rainfall_mm REAL,
    wind_speed_kmh REAL,
    hist_7d_avg_temp_c REAL,
    hist_7d_avg_humidity_pct REAL,
    source_api TEXT NOT NULL,
    observed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL UNIQUE,
    user_id INTEGER,
    weather_record_id INTEGER,
    source_mode TEXT NOT NULL DEFAULT 'upload',
    original_image_path TEXT NOT NULL,
    annotated_image_path TEXT,
    processed_panel_path TEXT,
    total_objects INTEGER NOT NULL DEFAULT 0,
    fruit_count INTEGER NOT NULL DEFAULT 0,
    vegetable_count INTEGER NOT NULL DEFAULT 0,
    unknown_count INTEGER NOT NULL DEFAULT 0,
    exposure_type TEXT DEFAULT 'ambient',
    storage_condition TEXT DEFAULT 'unrefrigerated',
    global_features_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
    FOREIGN KEY (weather_record_id) REFERENCES weather_records(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS detected_objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER NOT NULL,
    produce_type TEXT NOT NULL,
    display_name TEXT NOT NULL,
    category TEXT NOT NULL,
    confidence REAL NOT NULL,
    bbox_json TEXT NOT NULL,
    ripeness_universal TEXT,
    ripeness_biological TEXT,
    ripeness_confidence REAL,
    freshness_label TEXT,
    freshness_confidence REAL,
    visible_defects_json TEXT,
    deterioration_score REAL,
    weather_risk_json TEXT,
    advisory_json TEXT,
    FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS fruit_categories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_name TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    category TEXT NOT NULL,
    ripeness_applicable INTEGER NOT NULL DEFAULT 0,
    ripeness_stages_json TEXT,
    optimal_temp_min REAL,
    optimal_temp_max REAL,
    optimal_humidity_min REAL,
    optimal_humidity_max REAL,
    ethylene_sensitive INTEGER NOT NULL DEFAULT 0,
    typical_shelf_life_days INTEGER DEFAULT 7
);

CREATE TABLE IF NOT EXISTS model_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    module_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    primary_metric_name TEXT NOT NULL,
    primary_metric_value REAL NOT NULL,
    secondary_metric_name TEXT,
    secondary_metric_value REAL,
    precision_val REAL,
    recall_val REAL,
    details_json TEXT,
    evaluated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    platform TEXT NOT NULL,
    license TEXT NOT NULL,
    task_type TEXT NOT NULL,
    raw_file_count INTEGER DEFAULT 0,
    verified_file_count INTEGER DEFAULT 0,
    notes TEXT,
    synced_at TEXT NOT NULL
);
"""


@contextmanager
def get_connection(db_path: Path = Config.SQLITE_DB_PATH) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = Config.SQLITE_DB_PATH) -> None:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)

        # Seed default admin & inspector users if users table is empty
        cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if cnt == 0:
            conn.execute(
                "INSERT INTO users (username, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                ("admin", "admin@fruitvision.local", generate_password_hash("FruitVision@2026"), "admin", now_iso),
            )
            conn.execute(
                "INSERT INTO users (username, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                ("inspector", "inspector@fruitvision.local", generate_password_hash("Inspector@2026"), "inspector", now_iso),
            )

        # Sync produce catalog into fruit_categories
        for spec in CATALOG.all_specs():
            conn.execute(
                """
                INSERT INTO fruit_categories (
                    canonical_name, display_name, category, ripeness_applicable,
                    ripeness_stages_json, optimal_temp_min, optimal_temp_max,
                    optimal_humidity_min, optimal_humidity_max, ethylene_sensitive,
                    typical_shelf_life_days
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_name) DO UPDATE SET
                    display_name=excluded.display_name,
                    category=excluded.category,
                    ripeness_applicable=excluded.ripeness_applicable,
                    ripeness_stages_json=excluded.ripeness_stages_json
                """,
                (
                    spec.canonical_name,
                    spec.display_name,
                    spec.category,
                    int(spec.ripeness_applicable),
                    json.dumps(spec.ripeness_stages),
                    spec.optimal_temp_c[0],
                    spec.optimal_temp_c[1],
                    spec.optimal_humidity_pct[0],
                    spec.optimal_humidity_pct[1],
                    int(spec.ethylene_sensitive),
                    spec.typical_shelf_life_days,
                ),
            )

    sync_dataset_and_metric_tables(db_path)


def sync_dataset_and_metric_tables(db_path: Path = Config.SQLITE_DB_PATH) -> None:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    reg_path = Config.METADATA_DIR / "source_registry.csv"
    eval_path = Config.RESULTS_DIR / "evaluation_summary.json"

    with get_connection(db_path) as conn:
        if reg_path.exists():
            conn.execute("DELETE FROM dataset_records")
            with reg_path.open("r", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    conn.execute(
                        """
                        INSERT INTO dataset_records (
                            source_id, source_name, platform, license, task_type,
                            raw_file_count, verified_file_count, notes, synced_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row.get("source_id", ""),
                            row.get("source_name", ""),
                            row.get("platform", ""),
                            row.get("license", ""),
                            row.get("task_type", ""),
                            int(row.get("raw_file_count") or 0),
                            int(row.get("verified_file_count") or 0),
                            row.get("notes", ""),
                            now_iso,
                        ),
                    )

        if eval_path.exists():
            summary = json.loads(eval_path.read_text(encoding="utf-8"))
            conn.execute("DELETE FROM model_metrics")
            for row in summary.get("summary_rows", []):
                conn.execute(
                    """
                    INSERT INTO model_metrics (
                        module_name, model_name, primary_metric_name, primary_metric_value,
                        secondary_metric_name, secondary_metric_value, precision_val,
                        recall_val, details_json, evaluated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row.get("module", ""),
                        row.get("model_name", ""),
                        row.get("primary_metric", ""),
                        float(row.get("primary_score") or 0.0),
                        row.get("secondary_metric", ""),
                        float(row.get("secondary_score") or 0.0),
                        float(row.get("precision") or 0.0),
                        float(row.get("recall") or 0.0),
                        json.dumps(row),
                        now_iso,
                    ),
                )


def authenticate_user(username: str, password: str, db_path: Path = Config.SQLITE_DB_PATH) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, email, password_hash, role FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    if row and check_password_hash(row["password_hash"], password):
        return {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
            "role": row["role"],
        }
    return None


def create_user(username: str, email: str, password: str, role: str = "inspector", db_path: Path = Config.SQLITE_DB_PATH) -> int:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO users (username, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
            (username.strip(), email.strip().lower(), generate_password_hash(password), role, now_iso),
        )
        return int(cur.lastrowid)


def save_prediction_result(
    result: Dict[str, Any],
    user_id: Optional[int],
    source_mode: str = "upload",
    exposure_type: str = "ambient",
    storage_condition: str = "unrefrigerated",
    db_path: Path = Config.SQLITE_DB_PATH,
) -> int:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    weather = result.get("weather") or {}

    with get_connection(db_path) as conn:
        weather_id = None
        if weather.get("available"):
            w_cur = conn.execute(
                """
                INSERT INTO weather_records (
                    location_name, latitude, longitude, temperature_c,
                    relative_humidity_pct, rainfall_mm, wind_speed_kmh,
                    hist_7d_avg_temp_c, hist_7d_avg_humidity_pct, source_api, observed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    weather.get("location_name", ""),
                    weather.get("latitude"),
                    weather.get("longitude"),
                    weather.get("temperature_c"),
                    weather.get("relative_humidity_pct"),
                    weather.get("rainfall_mm"),
                    weather.get("wind_speed_kmh"),
                    weather.get("hist_7d_avg_temp_c"),
                    weather.get("hist_7d_avg_humidity_pct"),
                    weather.get("source_api", "Open-Meteo"),
                    weather.get("observation_timestamp", now_iso),
                ),
            )
            weather_id = int(w_cur.lastrowid)

        counts = result.get("counts") or {}
        p_cur = conn.execute(
            """
            INSERT INTO predictions (
                run_id, user_id, weather_record_id, source_mode,
                original_image_path, annotated_image_path, processed_panel_path,
                total_objects, fruit_count, vegetable_count, unknown_count,
                exposure_type, storage_condition, global_features_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["run_id"],
                user_id,
                weather_id,
                source_mode,
                Config.to_project_rel(result.get("input_image")),
                Config.to_project_rel(result.get("annotated_image_path")),
                Config.to_project_rel(result.get("processed_panel_path")),
                int(counts.get("total_objects", 0)),
                int(counts.get("fruits", 0)),
                int(counts.get("vegetables", 0)),
                int(counts.get("unknown", 0)),
                exposure_type,
                storage_condition,
                json.dumps(result.get("global_opencv_features") or {}),
                now_iso,
            ),
        )
        prediction_id = int(p_cur.lastrowid)

        for det in result.get("detections", []):
            feats = det.get("opencv_features") or {}
            conn.execute(
                """
                INSERT INTO detected_objects (
                    prediction_id, produce_type, display_name, category, confidence,
                    bbox_json, ripeness_universal, ripeness_biological, ripeness_confidence,
                    freshness_label, freshness_confidence, visible_defects_json,
                    deterioration_score, weather_risk_json, advisory_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prediction_id,
                    det.get("produce_type", ""),
                    det.get("display_name", ""),
                    det.get("category", "unknown"),
                    float(det.get("confidence", 0.0)),
                    json.dumps(det.get("bbox_xyxy", [])),
                    det.get("ripeness_stage_universal", ""),
                    det.get("ripeness_stage_biological", ""),
                    float(det.get("ripeness_confidence", 0.0)),
                    det.get("freshness_label", ""),
                    float(det.get("freshness_confidence", 0.0)),
                    json.dumps(det.get("visible_defects", [])),
                    float(feats.get("visible_deterioration_score", 0.0)),
                    json.dumps(det.get("weather_risk_model")),
                    json.dumps(det.get("weather_advisory")),
                ),
            )
    return prediction_id


def get_dashboard_summary(db_path: Path = Config.SQLITE_DB_PATH) -> Dict[str, Any]:
    with get_connection(db_path) as conn:
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total_inspections,
                COALESCE(SUM(total_objects), 0) AS total_objects,
                COALESCE(SUM(fruit_count), 0) AS total_fruits,
                COALESCE(SUM(vegetable_count), 0) AS total_vegetables
            FROM predictions
            """
        ).fetchone()
        ripeness_rows = conn.execute(
            "SELECT ripeness_universal, COUNT(*) AS cnt FROM detected_objects GROUP BY ripeness_universal"
        ).fetchall()
        freshness_rows = conn.execute(
            "SELECT freshness_label, COUNT(*) AS cnt FROM detected_objects GROUP BY freshness_label"
        ).fetchall()
        recent = conn.execute(
            """
            SELECT p.id, p.run_id, p.source_mode, p.total_objects, p.fruit_count,
                   p.vegetable_count, p.created_at, w.location_name, w.temperature_c,
                   w.relative_humidity_pct
            FROM predictions p
            LEFT JOIN weather_records w ON p.weather_record_id = w.id
            ORDER BY p.id DESC LIMIT 10
            """
        ).fetchall()
        metrics = conn.execute("SELECT * FROM model_metrics ORDER BY id").fetchall()
        latest_weather = conn.execute(
            "SELECT * FROM weather_records ORDER BY id DESC LIMIT 1"
        ).fetchone()

    return {
        "totals": dict(totals) if totals else {"total_inspections": 0, "total_objects": 0, "total_fruits": 0, "total_vegetables": 0},
        "ripeness_distribution": {r["ripeness_universal"] or "unknown": r["cnt"] for r in ripeness_rows},
        "freshness_distribution": {r["freshness_label"] or "unknown": r["cnt"] for r in freshness_rows},
        "recent_predictions": [dict(r) for r in recent],
        "model_metrics": [dict(m) for m in metrics],
        "latest_weather": dict(latest_weather) if latest_weather else None,
    }


def get_prediction_detail(prediction_id: int, db_path: Path = Config.SQLITE_DB_PATH) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        pred = conn.execute(
            """
            SELECT p.*, w.location_name, w.latitude, w.longitude, w.temperature_c,
                   w.relative_humidity_pct, w.rainfall_mm, w.wind_speed_kmh,
                   w.hist_7d_avg_temp_c, w.hist_7d_avg_humidity_pct, w.source_api
            FROM predictions p
            LEFT JOIN weather_records w ON p.weather_record_id = w.id
            WHERE p.id = ?
            """,
            (prediction_id,),
        ).fetchone()
        if not pred:
            return None
        objs = conn.execute(
            "SELECT * FROM detected_objects WHERE prediction_id = ? ORDER BY id",
            (prediction_id,),
        ).fetchall()
    detail = dict(pred)
    detail["global_features"] = json.loads(detail.get("global_features_json") or "{}")
    parsed_objs = []
    for o in objs:
        d = dict(o)
        d["bbox_xyxy"] = json.loads(d.get("bbox_json") or "[]")
        d["visible_defects"] = json.loads(d.get("visible_defects_json") or "[]")
        d["weather_risk_model"] = json.loads(d.get("weather_risk_json") or "null")
        d["advisory"] = json.loads(d.get("advisory_json") or "{}")
        parsed_objs.append(d)
    detail["detected_objects"] = parsed_objs
    return detail


def get_all_predictions(limit: int = 100, db_path: Path = Config.SQLITE_DB_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT p.*, w.location_name, w.temperature_c, w.relative_humidity_pct
            FROM predictions p
            LEFT JOIN weather_records w ON p.weather_record_id = w.id
            ORDER BY p.id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
