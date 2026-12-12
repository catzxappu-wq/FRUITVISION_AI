"""
FRUITVISION AI - Central Configuration
Weather Adaptive Fruit and Vegetable Intelligence System
"""

import os
import shutil
import tempfile
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

IS_SERVERLESS = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
_WRITABLE_ROOT = (not IS_SERVERLESS) and os.access(BASE_DIR, os.W_OK)
RUNTIME_TMP_DIR = Path(tempfile.gettempdir()) / "fruitvision_runtime"
_CACHE_BASE = BASE_DIR if _WRITABLE_ROOT else (RUNTIME_TMP_DIR / "cache")

# Keep matplotlib, torch hub, and ultralytics runtime config/caches inside writable directory
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CACHE_BASE / ".yolo_cfg"))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_BASE / ".mpl_cfg"))
os.environ.setdefault("TORCH_HOME", str(_CACHE_BASE / ".torch_cache"))


def _resolve_sqlite_path() -> Path:
    env_path = os.environ.get("FRUITVISION_DB_PATH")
    if env_path:
        return Path(env_path)
    bundled_db = BASE_DIR / "database" / "fruitvision.db"
    if _WRITABLE_ROOT:
        return bundled_db
    RUNTIME_TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_db = RUNTIME_TMP_DIR / "fruitvision.db"
    if bundled_db.exists() and not tmp_db.exists():
        shutil.copy2(bundled_db, tmp_db)
    return tmp_db


class Config:
    # Application Identity
    BASE_DIR = BASE_DIR
    APP_NAME = "FRUITVISION AI"
    APP_SUBTITLE = "Weather Adaptive Fruit and Vegetable Intelligence System"
    VERSION = "1.0.0"

    # Security & Flask Settings
    SECRET_KEY = os.environ.get("FRUITVISION_SECRET_KEY", "dev-change-in-production-fruitvision-2026")
    HOST = os.environ.get("FRUITVISION_HOST", "127.0.0.1")
    PORT = int(os.environ.get("PORT", os.environ.get("FRUITVISION_PORT", "5000")))
    WTF_CSRF_ENABLED = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    PERMANENT_SESSION_LIFETIME_MINUTES = 120

    @classmethod
    def to_project_rel(cls, path_value: os.PathLike | str | None) -> str:
        """Convert any path inside BASE_DIR (or legacy OS path) into a portable POSIX relative path."""
        if not path_value:
            return ""
        raw = str(path_value).strip().replace("\\", "/")
        p = Path(raw)
        try:
            return p.resolve().relative_to(cls.BASE_DIR.resolve()).as_posix()
        except Exception:
            proj_name = cls.BASE_DIR.name
            marker = f"/{proj_name}/"
            if marker in raw:
                return raw.split(marker, 1)[1].lstrip("/")
            return raw.lstrip("/")

    # File Upload Constraints
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

    # Core Paths
    DATASETS_DIR = BASE_DIR / "datasets"
    RAW_DATASETS_DIR = DATASETS_DIR / "raw"
    CACHE_DIR = DATASETS_DIR / "_cache"
    METADATA_DIR = DATASETS_DIR / "metadata"

    OBJ_DET_DIR = DATASETS_DIR / "object_detection"
    RIPENESS_DIR = DATASETS_DIR / "ripeness"
    FRESHNESS_DIR = DATASETS_DIR / "freshness"
    PRODUCE_CATALOG_DIR = DATASETS_DIR / "produce_catalog"

    MODELS_DIR = BASE_DIR / "models"
    YOLO_MODEL_DIR = MODELS_DIR / "yolo"
    RIPENESS_MODEL_DIR = MODELS_DIR / "ripeness"
    FRESHNESS_MODEL_DIR = MODELS_DIR / "freshness"
    WEATHER_MODEL_DIR = MODELS_DIR / "weather"

    RESULTS_DIR = BASE_DIR / "results"
    DATABASE_DIR = BASE_DIR / "database"
    SQLITE_DB_PATH = _resolve_sqlite_path()

    UPLOAD_FOLDER = (BASE_DIR / "static" / "uploads") if _WRITABLE_ROOT else (RUNTIME_TMP_DIR / "uploads")
    PROCESSED_FOLDER = (BASE_DIR / "static" / "processed") if _WRITABLE_ROOT else (RUNTIME_TMP_DIR / "processed")

    # Dataset Split Ratios (strict 70 / 15 / 15)
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    RANDOM_SEED = 42

    # Dataset Acquisition Targets (from project specification)
    TARGET_OBJECT_DETECTION_IMAGES = 10000
    TARGET_RIPENESS_IMAGES = 5000
    TARGET_FRESHNESS_IMAGES = 3000

    # Model Inference Defaults
    YOLO_CONF_THRESHOLD = float(os.environ.get("YOLO_CONF_THRESHOLD", 0.20))
    YOLO_IOU_THRESHOLD = float(os.environ.get("YOLO_IOU_THRESHOLD", 0.45))
    CLASSIFIER_CONF_THRESHOLD = float(os.environ.get("CLASSIFIER_CONF_THRESHOLD", 0.45))
    IMAGE_SIZE_YOLO = 640
    IMAGE_SIZE_CNN = 224

    # Open-Meteo API Endpoints (no API key required)
    OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
    OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
    WEATHER_REQUEST_TIMEOUT = 10
