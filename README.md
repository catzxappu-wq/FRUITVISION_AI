# FRUITVISION AI
**Weather Adaptive Fruit and Vegetable Intelligence System**

A portable, cross-platform (Windows / macOS / Linux / Docker) AI agricultural inspection web application combining:
- **Multi-Object Detection** (Ultralytics YOLOv8n across 65 produce classes)
- **Image Processing & Defect Feature Extraction** (OpenCV)
- **Ripeness Classification** (MobileNetV2 transfer learning)
- **Freshness & Visible Defect Analysis** (MobileNetV2 + OpenCV surface cues)
- **Weather-Adaptive Advisory** (Open-Meteo API + Gradient Boosting / Random Forest)
- **Full-Stack Web Platform** (Flask + Bootstrap 5 + SQLite)

## Portable Quick Start (Any OS)

All application paths, datasets, models, SQLite records, and YOLO configs resolve dynamically relative to the project root, so the folder can be moved anywhere across Windows, macOS, or Linux.

### 1. Environment Setup

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux (Bash):**
```bash
chmod +x setup_env.sh
./setup_env.sh
source .venv/bin/activate
```

**Manual Setup (Any OS):**
```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
python setup_folders.py
```

### 2. Run the Web Application

Using the active environment (works on Windows, macOS, and Linux):
```bash
python run_app.py
```

Optional flags and environment variables:
- `python run_app.py --host 0.0.0.0 --port 8080`
- `python run_app.py --lazy-models` (defer loading PyTorch/YOLO until the first inspection)
- `FRUITVISION_SECRET_KEY` — set a custom secret key for production deployments
- `FRUITVISION_DB_PATH` — override the SQLite database file path

### 3. Container / Docker Execution

```bash
docker build -t fruitvision-ai .
docker run -p 5000:5000 fruitvision-ai
```

### 4. Dataset, Training & Verification Pipeline

```bash
# Acquire & prepare datasets (Phase 2 & 3)
python data_collection/download_datasets.py
python data_collection/prepare_dataset.py
python data_collection/verify_dataset.py

# Train / evaluate models (Phases 5-9)
python training/train_yolo.py
python training/train_ripeness.py
python training/train_freshness.py
python training/train_weather_model.py
python training/evaluate_models.py
python training/compare_models.py

# Run full verification suite
pytest -v tests/
```

See [documentation/TECHNICAL_ARCHITECTURE.md](documentation/TECHNICAL_ARCHITECTURE.md) and [documentation/ACADEMIC_PROJECT_REPORT.md](documentation/ACADEMIC_PROJECT_REPORT.md) for full details.
