"""
FRUITVISION AI - Main Flask Web Application (Phases 10-12)
Weather Adaptive Fruit and Vegetable Intelligence System.
Provides secure authentication, CSRF protection, live camera & image upload
detection, Open-Meteo weather integration, dataset/model dashboards, and PDF/CSV reports.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import uuid
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from flask import Flask
from flask import (
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from flask_wtf.csrf import CSRFProtect
from PIL import Image
from werkzeug.utils import secure_filename

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
from data_collection.produce_catalog import CATALOG, ProduceSpec  # noqa: E402
from database.db import (  # noqa: E402
    authenticate_user,
    create_user,
    get_all_predictions,
    get_connection,
    get_dashboard_summary,
    get_prediction_detail,
    init_db,
    save_prediction_result,
    sync_dataset_and_metric_tables,
)
from prediction.predict import FruitVisionPredictor  # noqa: E402
from prediction.report_generator import generate_evaluation_pdf, generate_inspection_pdf  # noqa: E402
from weather.weather_service import fetch_weather_for_location  # noqa: E402

csrf = CSRFProtect()
_PREDICTOR: Optional[FruitVisionPredictor] = None

# Explicit module-level Flask instance for WSGI/Vercel static & runtime inspection
app = Flask(__name__, template_folder="templates", static_folder="static")


def get_predictor() -> FruitVisionPredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = FruitVisionPredictor()
    return _PREDICTOR


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def _to_static_rel(abs_or_rel_path: Optional[str]) -> str:
    if not abs_or_rel_path:
        return ""
    norm = str(abs_or_rel_path).strip().replace("\\", "/")
    if norm.startswith("static/"):
        return norm[len("static/"):]
    if "/static/" in norm:
        return norm.rsplit("/static/", 1)[1].lstrip("/")
    p = Path(norm)
    try:
        rel = p.resolve().relative_to((PROJECT_ROOT / "static").resolve())
        return rel.as_posix()
    except Exception:
        return ""


def login_required(fn: Callable) -> Callable:
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to access FRUITVISION AI.", "warning")
            return redirect(url_for("login", next=request.path))
        return fn(*args, **kwargs)

    return wrapper


def admin_required(fn: Callable) -> Callable:
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login", next=request.path))
        if session.get("role") != "admin":
            abort(403)
        return fn(*args, **kwargs)

    return wrapper


def register_app(app: Flask, db_path: Optional[Path] = None, init_predictor: bool = False) -> Flask:
    app.config.from_object(Config)
    if db_path is not None:
        app.config["SQLITE_DB_PATH"] = db_path
    else:
        app.config["SQLITE_DB_PATH"] = Config.SQLITE_DB_PATH

    Config.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    Config.PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

    csrf.init_app(app)
    init_db(app.config["SQLITE_DB_PATH"])
    if init_predictor:
        get_predictor()

    @app.context_processor
    def inject_globals() -> Dict[str, Any]:
        return {
            "app_name": Config.APP_NAME,
            "app_subtitle": Config.APP_SUBTITLE,
            "current_user": {
                "id": session.get("user_id"),
                "username": session.get("username"),
                "role": session.get("role"),
            } if "user_id" in session else None,
        }

    # --- Authentication Routes ---
    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            user = authenticate_user(username, password, db_path=app.config["SQLITE_DB_PATH"])
            if user:
                session.clear()
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                session["role"] = user["role"]
                session.permanent = True
                flash(f"Welcome back, {user['username']}!", "success")
                next_url = request.args.get("next") or url_for("dashboard")
                return redirect(next_url)
            flash("Invalid username or password.", "danger")
        return render_template("auth/login.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "")
            if len(username) < 3 or len(password) < 6 or "@" not in email:
                flash("Provide valid username (3+ chars), email, and password (6+ chars).", "danger")
            else:
                try:
                    create_user(username, email, password, role="inspector", db_path=app.config["SQLITE_DB_PATH"])
                    flash("Account created! Please sign in.", "success")
                    return redirect(url_for("login"))
                except Exception:
                    flash("Username or email is already registered.", "danger")
        return render_template("auth/register.html")

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        flash("Signed out successfully.", "info")
        return redirect(url_for("login"))

    # --- Core Dashboard & Detection ---
    @app.route("/")
    @login_required
    def dashboard():
        db_p = app.config["SQLITE_DB_PATH"]
        sync_dataset_and_metric_tables(db_p)
        summary = get_dashboard_summary(db_p)
        return render_template("dashboard/index.html", summary=summary)

    @app.route("/detect", methods=["GET", "POST"])
    @login_required
    def detect():
        if request.method == "GET":
            return render_template("dashboard/detect.html", result=None, prediction_id=None)

        file = request.files.get("image")
        if not file or not file.filename:
            flash("Please upload an image or capture a camera frame.", "danger")
            return redirect(url_for("detect"))

        if not allowed_file(file.filename):
            flash("Unsupported file type. Allowed: PNG, JPG, JPEG, WEBP, BMP.", "danger")
            return redirect(url_for("detect"))

        safe_name = f"{uuid.uuid4().hex[:10]}_{secure_filename(file.filename)}"
        upload_path = Config.UPLOAD_FOLDER / safe_name
        file.save(upload_path)

        # Verify uploaded file is a genuine readable image
        try:
            with Image.open(upload_path) as im:
                im.verify()
        except Exception:
            upload_path.unlink(missing_ok=True)
            flash("Uploaded file is corrupted or not a valid image.", "danger")
            return redirect(url_for("detect"))

        location_name = request.form.get("location", "").strip() or None
        lat_raw = request.form.get("latitude", "").strip()
        lon_raw = request.form.get("longitude", "").strip()
        lat = float(lat_raw) if lat_raw else None
        lon = float(lon_raw) if lon_raw else None
        if lat is not None and not (-90.0 <= lat <= 90.0):
            lat = None
        if lon is not None and not (-180.0 <= lon <= 180.0):
            lon = None

        exposure = request.form.get("exposure_type", "ambient")
        storage = request.form.get("storage_condition", "unrefrigerated")
        source_mode = request.form.get("source_mode", "upload")

        predictor = get_predictor()
        result = predictor.predict(
            upload_path,
            location_name=location_name,
            latitude=lat,
            longitude=lon,
            exposure_type=exposure,
            storage_condition=storage,
            save_outputs=True,
        )
        result["input_image_rel"] = _to_static_rel(str(upload_path))
        result["annotated_image_rel"] = _to_static_rel(result.get("annotated_image_path"))
        result["processed_panel_rel"] = _to_static_rel(result.get("processed_panel_path"))

        pred_id = save_prediction_result(
            result,
            user_id=session.get("user_id"),
            source_mode=source_mode,
            exposure_type=exposure,
            storage_condition=storage,
            db_path=app.config["SQLITE_DB_PATH"],
        )

        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"prediction_id": pred_id, "result": result})

        return render_template(
            "dashboard/detect.html",
            result=result,
            prediction_id=pred_id,
        )

    @app.route("/history")
    @login_required
    def history():
        preds = get_all_predictions(limit=100, db_path=app.config["SQLITE_DB_PATH"])
        return render_template("dashboard/history.html", predictions=preds)

    @app.route("/prediction/<int:pred_id>")
    @login_required
    def prediction_detail(pred_id: int):
        detail = get_prediction_detail(pred_id, db_path=app.config["SQLITE_DB_PATH"])
        if not detail:
            abort(404)
        detail["original_rel"] = _to_static_rel(detail.get("original_image_path"))
        detail["annotated_rel"] = _to_static_rel(detail.get("annotated_image_path"))
        detail["processed_rel"] = _to_static_rel(detail.get("processed_panel_path"))
        return render_template("dashboard/detail.html", detail=detail)

    @app.route("/prediction/<int:pred_id>/pdf")
    @login_required
    def prediction_pdf(pred_id: int):
        detail = get_prediction_detail(pred_id, db_path=app.config["SQLITE_DB_PATH"])
        if not detail:
            abort(404)
        pdf_path = generate_inspection_pdf(detail)
        return send_file(pdf_path, as_attachment=True, download_name=pdf_path.name)

    @app.route("/weather", methods=["GET", "POST"])
    @login_required
    def weather_dashboard():
        weather_data = None
        location = "Bengaluru"
        if request.method == "POST":
            location = request.form.get("location", "Bengaluru").strip() or "Bengaluru"
            weather_data = fetch_weather_for_location(location_name=location)
        else:
            weather_data = fetch_weather_for_location(location_name=location)

        w_metrics_path = Config.RESULTS_DIR / "weather" / "weather_metrics.json"
        w_metrics = json.loads(w_metrics_path.read_text(encoding="utf-8")) if w_metrics_path.exists() else {}
        return render_template(
            "dashboard/weather.html",
            weather=weather_data,
            location=location,
            weather_metrics=w_metrics,
        )

    @app.route("/datasets", methods=["GET", "POST"])
    @login_required
    def datasets_page():
        if request.method == "POST":
            cname = request.form.get("canonical_name", "").strip().lower().replace(" ", "_")
            dname = request.form.get("display_name", "").strip()
            cat = request.form.get("category", "fruit")
            rip_app = request.form.get("ripeness_applicable") == "on"
            if cname and dname:
                spec = ProduceSpec(
                    canonical_name=cname,
                    display_name=dname,
                    category=cat,
                    ripeness_applicable=rip_app,
                    ripeness_stages=["Unripe", "Semi-Ripe", "Ripe", "Overripe"] if rip_app else [],
                )
                CATALOG.add_category(spec, persist=True)
                init_db(app.config["SQLITE_DB_PATH"])
                flash(f"Added produce category '{dname}' to scalable catalog.", "success")
            else:
                flash("Category name and display name are required.", "danger")
            return redirect(url_for("datasets_page"))

        stats_path = Config.METADATA_DIR / "dataset_statistics.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        with get_connection(app.config["SQLITE_DB_PATH"]) as conn:
            sources = [dict(r) for r in conn.execute("SELECT * FROM dataset_records ORDER BY id").fetchall()]
            categories = [dict(r) for r in conn.execute("SELECT * FROM fruit_categories ORDER BY category, display_name").fetchall()]
        return render_template("dashboard/datasets.html", stats=stats, sources=sources, categories=categories)

    @app.route("/evaluation")
    @login_required
    def evaluation_page():
        eval_path = Config.RESULTS_DIR / "evaluation_summary.json"
        summary = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {"summary_rows": []}
        return render_template("dashboard/evaluation.html", summary=summary)

    @app.route("/evaluation/pdf")
    @login_required
    def evaluation_pdf():
        pdf_path = generate_evaluation_pdf()
        return send_file(pdf_path, as_attachment=True, download_name=pdf_path.name)

    @app.route("/results-file/<path:subpath>")
    @login_required
    def serve_result_artifact(subpath: str):
        target = (Config.RESULTS_DIR / subpath).resolve()
        if not target.is_relative_to(Config.RESULTS_DIR.resolve()) or not target.is_file():
            abort(404)
        return send_file(target)

    @app.route("/reports")
    @login_required
    def reports_page():
        preds = get_all_predictions(limit=50, db_path=app.config["SQLITE_DB_PATH"])
        return render_template("dashboard/reports.html", predictions=preds)

    @app.route("/reports/export-csv")
    @login_required
    def export_history_csv():
        preds = get_all_predictions(limit=500, db_path=app.config["SQLITE_DB_PATH"])
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["id", "run_id", "source_mode", "total_objects", "fruits", "vegetables", "location", "temp_c", "humidity_pct", "created_at"])
        for p in preds:
            writer.writerow([
                p["id"], p["run_id"], p["source_mode"], p["total_objects"],
                p["fruit_count"], p["vegetable_count"], p.get("location_name", ""),
                p.get("temperature_c", ""), p.get("relative_humidity_pct", ""), p["created_at"],
            ])
        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=fruitvision_predictions.csv"},
        )

    @app.route("/admin")
    @admin_required
    def admin_dashboard():
        with get_connection(app.config["SQLITE_DB_PATH"]) as conn:
            users = [dict(r) for r in conn.execute("SELECT id, username, email, role, created_at FROM users ORDER BY id").fetchall()]
            cat_count = conn.execute("SELECT COUNT(*) FROM fruit_categories").fetchone()[0]
            pred_count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        model_status = {
            "yolo_weights": (Config.YOLO_MODEL_DIR / "best.pt").exists(),
            "ripeness_weights": (Config.RIPENESS_MODEL_DIR / "best_model.pth").exists(),
            "freshness_weights": (Config.FRESHNESS_MODEL_DIR / "best_model.pth").exists(),
            "weather_model": (Config.WEATHER_MODEL_DIR / "weather_risk_model.joblib").exists(),
        }
        return render_template(
            "dashboard/admin.html",
            users=users,
            cat_count=cat_count,
            pred_count=pred_count,
            model_status=model_status,
        )

    @app.errorhandler(403)
    def forbidden(_):
        return render_template("auth/error.html", code=403, message="Administrator privileges required."), 403

    @app.errorhandler(404)
    def not_found(_):
        return render_template("auth/error.html", code=404, message="Requested resource not found."), 404

    @app.errorhandler(413)
    def too_large(_):
        flash("Uploaded image exceeds the 16 MB size limit.", "danger")
        return redirect(url_for("detect"))

    return app


def create_app(db_path: Optional[Path] = None, init_predictor: bool = False) -> Flask:
    flask_app = Flask(__name__, template_folder="templates", static_folder="static")
    return register_app(flask_app, db_path=db_path, init_predictor=init_predictor)


register_app(app, init_predictor=False)


if __name__ == "__main__":
    get_predictor()
    app.run(host=Config.HOST, port=Config.PORT, debug=False)
