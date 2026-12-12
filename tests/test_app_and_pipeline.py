"""
FRUITVISION AI - Complete Application, Security, Database & Pipeline Tests (Phase 13)
Tests SQLite schema, auth/RBAC, CSRF protection, file upload validation,
Open-Meteo advisory rules, unified predictor, and PDF/CSV report generation.
"""

import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app  # noqa: E402
from database.db import authenticate_user, get_dashboard_summary, init_db  # noqa: E402
from weather.weather_service import generate_weather_advisory  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_fruitvision.db"
    app = create_app(db_path=db_file, init_predictor=False)
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False  # Separate test validates CSRF explicitly
    with app.test_client() as c:
        yield c


def _make_sample_jpg_bytes() -> io.BytesIO:
    arr = np.full((224, 224, 3), 240, dtype=np.uint8)
    arr[50:170, 50:170] = [230, 190, 30]
    im = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG")
    buf.seek(0)
    return buf


def test_auth_and_rbac(client):
    # Unauthenticated redirect
    resp = client.get("/")
    assert resp.status_code == 302

    # Inspector login succeeds, admin route returns 403
    login_resp = client.post("/login", data={"username": "inspector", "password": "Inspector@2026"}, follow_redirects=True)
    assert login_resp.status_code == 200
    assert client.get("/admin").status_code == 403

    # Admin login succeeds and /admin returns 200
    client.post("/logout", follow_redirects=True)
    client.post("/login", data={"username": "admin", "password": "FruitVision@2026"}, follow_redirects=True)
    admin_resp = client.get("/admin")
    assert admin_resp.status_code == 200


def test_csrf_enforced_when_enabled(tmp_path):
    db_file = tmp_path / "csrf_test.db"
    app = create_app(db_path=db_file, init_predictor=False)
    app.config["TESTING"] = True
    # WTF_CSRF_ENABLED remains True
    with app.test_client() as c:
        resp = c.post("/login", data={"username": "admin", "password": "FruitVision@2026"})
        assert resp.status_code == 400


def test_upload_validation_and_end_to_end_detection(client):
    client.post("/login", data={"username": "inspector", "password": "Inspector@2026"}, follow_redirects=True)

    # Reject non-image file
    bad_resp = client.post(
        "/detect",
        data={"image": (io.BytesIO(b"not an image"), "malicious.txt")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"Unsupported file type" in bad_resp.data

    # Reject corrupted jpg bytes
    corrupt_resp = client.post(
        "/detect",
        data={"image": (io.BytesIO(b"corrupted-bytes"), "broken.jpg")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"corrupted or not a valid image" in corrupt_resp.data

    # Valid detection request
    real_samples = list((PROJECT_ROOT / "datasets" / "object_detection" / "images" / "test").glob("*.jpg"))
    img_data = io.BytesIO(real_samples[0].read_bytes()) if real_samples else _make_sample_jpg_bytes()
    det_resp = client.post(
        "/detect",
        data={
            "image": (img_data, "sample.jpg"),
            "location": "Bengaluru",
            "exposure_type": "ambient",
            "storage_condition": "unrefrigerated",
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert det_resp.status_code == 200
    assert b"Inspection Results" in det_resp.data

    # Verify history, detail, CSV export, and PDF report endpoints
    assert client.get("/history").status_code == 200
    assert client.get("/prediction/1").status_code == 200
    pdf_resp = client.get("/prediction/1/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"

    csv_resp = client.get("/reports/export-csv")
    assert csv_resp.status_code == 200
    assert b"run_id" in csv_resp.data


def test_weather_advisory_never_overrides_visual_and_handles_offline():
    offline_weather = {"available": False, "error": "timeout"}
    adv = generate_weather_advisory("banana", "overripe", "defective_rotten", offline_weather)
    assert adv["weather_available"] is False
    assert adv["risk_level"] == "High"
    assert "food safety" in adv["disclaimer"].lower()


def test_database_initialization_and_summary(tmp_path):
    db_file = tmp_path / "db_check.db"
    init_db(db_file)
    assert authenticate_user("admin", "FruitVision@2026", db_path=db_file) is not None
    assert authenticate_user("admin", "WrongPassword", db_path=db_file) is None
    summary = get_dashboard_summary(db_path=db_file)
    assert "totals" in summary


def test_portability_and_cross_platform_paths():
    import yaml
    from flask import Flask
    from app import app as top_level_app, _to_static_rel
    from config import Config

    assert isinstance(top_level_app, Flask)

    # Relative POSIX conversion must work across Windows and Unix-style paths
    assert Config.to_project_rel(r"C:\some\dir\FRUITVISION_AI\static\uploads\img.jpg") == "static/uploads/img.jpg"
    assert Config.to_project_rel("/home/dev/FRUITVISION_AI/models/yolo/best.pt") == "models/yolo/best.pt"

    # Static path resolver must handle both POSIX relative paths and legacy Windows paths
    assert _to_static_rel("static/uploads/sample.jpg") == "uploads/sample.jpg"
    assert _to_static_rel(r"C:\legacy\FRUITVISION_AI\static\processed\det_1.jpg") == "processed/det_1.jpg"

    # YOLO data.yaml must not contain a machine-specific absolute 'path'
    data_yaml = Config.OBJ_DET_DIR / "data.yaml"
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert "path" not in cfg
    assert (data_yaml.parent / cfg["train"]).exists()
    assert (data_yaml.parent / cfg["val"]).exists()
    assert (data_yaml.parent / cfg["test"]).exists()

    # Evaluation manifest must not hardcode developer home directories
    eval_summary = (Config.RESULTS_DIR / "evaluation_summary.json").read_text(encoding="utf-8")
    assert "C:\\Users\\" not in eval_summary and "C:/Users/" not in eval_summary
