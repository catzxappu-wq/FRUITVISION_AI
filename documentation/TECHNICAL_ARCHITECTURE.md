# FRUITVISION AI — Technical Architecture & Environment Guide

## 1. System Overview
**FRUITVISION AI** (*Weather Adaptive Fruit and Vegetable Intelligence System*) is a modular multi-model computer vision and agricultural decision-support platform. It combines:
1. **Multi-Object Detection (YOLO / Ultralytics)** for locating and counting fruits and vegetables in images and live webcam frames, with explicit handling for unknown/unsupported produce.
2. **Classical Image Processing (OpenCV)** for HSV color profiling (green, yellow, red, brown percentages), surface texture (Laplacian/GLCM-inspired stats), contour geometry, and visible defect region highlighting.
3. **Ripeness Classification (MobileNetV2 Transfer Learning)** predicting universal and produce-specific biological ripeness stages (e.g., *Banana*: Green / Turning / Ripe / Overripe; *Tomato*: Green / Breaker / Turning / Red-Ripe), while routing non-ripening vegetables to maturity & freshness assessment.
4. **Freshness & Defect Classification (Multi-Label / Multi-Class CNN)** identifying fresh condition vs. deterioration indicators (bruises, dark spots, surface damage, shrivelling, visible mould-like growth, rot-like deterioration, sprouting, discoloration).
5. **Weather-Adaptive Advisory Engine (Open-Meteo API + Random Forest / Gradient Boosting)** combining live/historical meteorological context (temperature, relative humidity, rainfall, wind speed) with produce-specific storage sensitivity without overriding visual predictions.
6. **Full-Stack Web Application (Flask + Bootstrap 5 + SQLite)** with secure authentication, CSRF protection, upload/camera inspection, prediction history, dataset & model dashboards, and PDF/CSV reporting.

---

## 2. High-Level Pipeline Architecture

```
+-----------------------------------------------------------------------+
|                        FRONTEND (Bootstrap 5 + JS)                    |
|  Dashboard | Live Camera & Upload | History | Weather | Eval | Admin  |
+-----------------------------------+-----------------------------------+
                                    | HTTPS / CSRF-Protected Forms & JSON
                                    v
+-----------------------------------------------------------------------+
|                       FLASK BACKEND (app.py)                          |
|  Auth & RBAC | File Validator | Prediction Orchestrator | Report Gen  |
+-----+-------------------+-------------------+-------------------+-----+
      |                   |                   |                   |
      v                   v                   v                   v
+-----------+     +---------------+     +-------------+     +-----------+
|  OpenCV   |     |  Model 1:     |     | Model 2 & 3:|     | Weather   |
|  Preproc  |     |  YOLO Multi-  |     | MobileNetV2 |     | Open-Meteo|
|  & Feature|     |  Object Det.  |     | Ripeness &  |     | + Model 4 |
|  Extract  |     |  (BoundingBox)|     | Freshness   |     | RF / GBDT |
+-----------+     +---------------+     +-------------+     +-----------+
      |                   |                   |                   |
      +-------------------+-------------------+-------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                 SQLite Database (database/fruitvision.db)             |
| users | predictions | detected_objects | weather_records | metrics    |
+-----------------------------------------------------------------------+
```

---

## 3. Dataset Architecture & Leakage Prevention

```
datasets/
├── object_detection/
│   ├── images/{train,val,test}/     (Target: 10,000+ images, 70/15/15)
│   └── labels/{train,val,test}/     (YOLO normalized xywh .txt files)
├── ripeness/
│   └── {train,val,test}/<stage>/    (Target: 5,000+ images, 70/15/15)
├── freshness/
│   └── {train,val,test}/<state>/    (Target: 3,000+ images, 70/15/15)
├── produce_catalog/
│   └── {train,val,test}/<produce>/  (Scalable produce recognition pool)
└── metadata/
    ├── source_registry.csv          (Provenance, URLs, licenses, counts)
    ├── image_metadata.csv           (Hashes, dimensions, labels, group ID)
    ├── labels.csv                   (Unified class index mapping)
    ├── split_manifest.csv           (Auditable 70/15/15 split assignments)
    └── weather_metadata.csv         (Real Open-Meteo historical records)
```

### Leakage Prevention Strategy
- Every image receives a `SHA-256` exact hash and a `dHash` perceptual hash.
- Exact duplicates are removed prior to splitting.
- Images originating from the same source video frame sequence, augmented copy, or physical specimen ID share a `group_identity` and are assigned together via grouped stratified splitting (`70% train / 15% val / 15% test`).
- The `test` split is locked and never touched during hyperparameter tuning.

---

## 4. Cross-Platform Environment Setup (Windows / macOS / Linux / Docker)

### Prerequisites
- Python 3.10 or 3.11 (64-bit)
- Git
- Optional: NVIDIA GPU with CUDA drivers (auto-detected by `setup_env.ps1` / `setup_env.sh`)

### Automated Setup Commands

**Windows (PowerShell):**
```powershell
cd path/to/FRUITVISION_AI
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
.\.venv\Scripts\Activate.ps1
python run_app.py
```

**macOS / Linux (Bash):**
```bash
cd path/to/FRUITVISION_AI
chmod +x setup_env.sh && ./setup_env.sh
source .venv/bin/activate
python run_app.py
```

### Manual Setup Commands (Any OS)
```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
python setup_folders.py
python run_app.py
```

---

## 5. Development Phases
1. **Phase 1**: Environment setup, folder creation, produce taxonomy, architecture.
2. **Phase 2**: Automated public dataset acquisition (GitHub, HuggingFace, Mendeley).
3. **Phase 3**: Image verification, deduplication, YOLO/classification preparation, 70/15/15 splitting.
4. **Phase 4**: OpenCV image processing & surface defect feature extraction.
5. **Phase 5**: YOLO multi-object detection training & evaluation.
6. **Phase 6**: Ripeness classification (MobileNetV2) training & evaluation.
7. **Phase 7**: Freshness & defect classification training & evaluation.
8. **Phase 8**: Open-Meteo weather integration & RF/GBDT weather-context modeling.
9. **Phase 9**: Cross-model evaluation, visual vs. weather-context comparison, graphs.
10. **Phase 10–12**: Flask backend, Bootstrap 5 frontend, SQLite integration & security hardening.
11. **Phase 13–14**: End-to-end automated testing & academic BCA AIML project documentation.
