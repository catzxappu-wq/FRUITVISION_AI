# FRUITVISION AI: Weather Adaptive Fruit and Vegetable Detection, Ripeness and Freshness Analysis Using Image Processing and Deep Learning

**Academic Project Documentation — BCA (Artificial Intelligence & Machine Learning)**  
**System Name:** FRUITVISION AI (*Weather Adaptive Fruit and Vegetable Intelligence System*)

---

## 1. Abstract
Agricultural post-harvest loss remains a major challenge across supply chains, retail markets, and farms due to delayed ripeness grading, undetected surface spoilage, and unfavorable ambient storage weather. **FRUITVISION AI** is a full-stack intelligent agricultural inspection web application that integrates computer vision, deep learning, classical image processing, and real-time meteorological analysis. The platform combines four specialized models: (1) **YOLOv8n** for multi-object fruit and vegetable detection across 65 produce classes; (2) **MobileNetV2** transfer learning for biologically accurate produce ripeness classification (`unripe`, `semi_ripe`, `ripe`, `overripe`); (3) **MobileNetV2** CNN for freshness and visible defect assessment (`fresh` vs. `defective_rotten`); and (4) **Gradient Boosting / Random Forest** weather-context risk modeling powered by real **Open-Meteo** meteorological data. Additionally, an **OpenCV** preprocessing module extracts foreground-masked color profiles (green, yellow, red, brown percentages), surface texture roughness, dark spots, and bruising indicators. Trained and evaluated on **20,895** verified, deduplicated public images partitioned via leakage-free grouped `70% / 15% / 15%` splits, the system achieves **98.57%** test accuracy on ripeness classification, **98.29%** test accuracy on freshness classification, and **97.66%** accuracy on weather-context spoilage risk prediction (`+0.3074` F1 gain over visual-only features). The platform is deployed as a secure **Flask + Bootstrap 5 + SQLite** web application supporting image upload, live webcam inspection, prediction history, dataset management, and downloadable PDF/CSV reports.

---

## 2. Introduction
Fresh fruits and vegetables are perishable agricultural commodities whose market value, shelf life, and consumer acceptability depend heavily on maturity stage, surface quality, and post-harvest storage conditions. Traditional manual sorting relies on subjective human judgment, which is time-consuming, inconsistent under fatigue, and lacks integration with local temperature and humidity conditions. Advances in deep learning—particularly single-stage object detectors (YOLO), lightweight convolutional transfer-learning architectures (MobileNetV2), and classical computer vision feature extraction (OpenCV)—enable automated, repeatable visual inspection. By coupling visual predictions with real-time meteorological telemetry from the Open-Meteo API, FRUITVISION AI provides actionable post-harvest storage and handling recommendations without overriding the underlying visual assessment.

---

## 3. Problem Statement
Manual fruit and vegetable grading suffers from three critical limitations:
1. **Inconsistent multi-object visual inspection:** Inspecting mixed produce baskets manually is slow and error-prone when distinguishing ripeness transitions and early surface blemishes.
2. **Lack of biological specificity:** Generic classifiers often force ripeness labels onto non-ripening vegetables (e.g., potatoes, onions) or ignore species-specific terminology (e.g., *Green/Turning/Ripe/Overripe* for banana vs. *Green/Breaker/Turning/Red-Ripe* for tomato).
3. **Absence of environmental context:** Visual quality alone does not indicate how fast produce will deteriorate under prevailing ambient heat, high humidity, or rainfall.

---

## 4. Objectives
- Automatically acquire, verify, deduplicate, and split real public agricultural image datasets (`object_detection`, `ripeness`, `freshness`) with strict leakage prevention (`70% / 15% / 15%`).
- Implement an OpenCV image-processing pipeline for noise reduction, CLAHE illumination normalization, foreground segmentation, HSV color profiling, texture analysis, and visible defect overlay.
- Train and evaluate a YOLO multi-object detector supporting 65 produce classes and explicit unknown/unsupported handling.
- Train and compare baseline CNN vs. MobileNetV2 models for ripeness and freshness/defect classification.
- Integrate real Open-Meteo current and 7-day historical weather data and evaluate whether weather context improves post-harvest spoilage risk prediction.
- Deliver a secure, responsive Flask + Bootstrap 5 + SQLite web application supporting live camera capture, upload analysis, prediction history, model evaluation dashboards, and PDF/CSV reports.

---

## 5. Existing System
Existing agricultural inspection setups typically fall into two categories:
- **Manual visual grading:** Labor-intensive inspection by market sorters with no quantitative defect tracking or historical audit log.
- **Single-task academic prototypes:** Standalone classification notebooks trained on isolated studio datasets (e.g., single-fruit white-background crops) that cannot detect multiple objects in one scene, lack defect localization overlays, omit weather adaptation, and provide no persistent multi-user web interface.

---

## 6. Proposed System
**FRUITVISION AI** unifies four complementary AI modules inside a modular Python architecture:
1. **Scalable Produce Taxonomy (`data_collection/produce_catalog.py`):** Covers 64+ fruit and vegetable species (32 fruits, 32 vegetables) with alias normalization, biological ripeness rules, optimal storage ranges, and JSON-based dynamic category extension.
2. **OpenCV Surface Analyzer (`image_processing/preprocess.py`):** Extracts quantitative color percentages, Laplacian sharpness, Sobel surface roughness, dark-spot counts, bruising percentages, and visual overlay panels.
3. **Multi-Model Deep Learning Pipeline (`training/` & `prediction/predict.py`):** YOLOv8n locates and counts produce items; MobileNetV2 classifies ripeness and freshness per detected bounding box; OpenCV + CNN cues derive multi-label visible defect tags.
4. **Weather-Adaptive Engine (`weather/weather_service.py` & `training/train_weather_model.py`):** Queries live and historical Open-Meteo telemetry and computes produce-specific storage advisories and Gradient Boosting risk probabilities while strictly preserving visual predictions.

---

## 7. Literature Review
1. **Redmon et al. / Ultralytics YOLO:** Single-stage object detection reformulates localization and classification as a unified regression task, enabling real-time multi-object produce detection.
2. **Sandler et al. (MobileNetV2, CVPR 2018):** Inverted residual blocks with linear bottlenecks and depthwise separable convolutions deliver high accuracy with low parameter count (~3.4M parameters), ideal for transfer learning on resource-constrained hardware.
3. **Sa et al. (DeepFruits, Sensors 2016) & LVIS / AgML Benchmarks:** Demonstrated multi-fruit detection in natural field and retail scenes using deep convolutional detectors.
4. **Muresan & Oltean (Fruits-360) & Post-Harvest Freshness Studies:** Highlighted the importance of separating foreground produce from background clutter and tracking visible surface browning/spotting for automated quality grading.

---

## 8. System Requirements
- **Operating System:** Windows 10 / Windows 11 (64-bit)
- **Web Browser:** Modern HTML5 browser with WebRTC `getUserMedia` support (Chrome, Edge, Firefox) for live camera capture
- **Network:** Internet connectivity for initial public dataset download and live Open-Meteo weather API queries (graceful offline fallback supported during inference)

---

## 9. Hardware Requirements
- **Processor:** Multi-core x86_64 CPU (tested on AMD Ryzen 7 4800H)
- **RAM:** Minimum 8 GB (16 GB recommended for multi-epoch training)
- **Storage:** Minimum 8–10 GB free disk space for Python virtual environment, verified datasets, and trained model checkpoints
- **GPU (Optional):** NVIDIA CUDA-capable GPU (e.g., RTX 3050) accelerates YOLO and CNN training; CPU execution is fully supported out-of-the-box
- **Camera (Optional):** Integrated or USB webcam for live inspection mode

---

## 10. Software Requirements
- **Programming Language:** Python 3.11.9
- **Deep Learning & Vision:** PyTorch (`2.15.0+cpu`), TorchVision (`0.29.2+cpu`), Ultralytics YOLO (`8.4.231`), OpenCV (`5.1.0`), Pillow (`13.0.0`), ImageHash (`4.3.2`)
- **Machine Learning & Data Science:** Scikit-learn (`1.9.1`), Pandas (`3.1.2`), NumPy (`2.4.6`), Matplotlib (`3.11.2`), Seaborn (`0.13.2`), Joblib
- **Web Framework & Security:** Flask (`3.1.3`), Flask-WTF (`1.3.0`, CSRF protection), Werkzeug (`3.1.9`, password hashing & filename sanitization), ReportLab (`5.1.3`, PDF generation)
- **Database:** SQLite 3 (relational schema with foreign keys & parameterized SQL)
- **Frontend:** HTML5, CSS3, JavaScript (ES6), Bootstrap 5.3, Chart.js 4.4

---

## 11. Architecture Diagram

```mermaid
flowchart TD
    UI["Bootstrap 5 Frontend (Upload, Live Camera, Dashboards)"] -->|HTTPS + CSRF| FLASK["Flask Backend (app.py)"]
    FLASK --> AUTH["Auth, RBAC & File Validator"]
    FLASK --> PRED["Unified Predictor (prediction/predict.py)"]
    PRED --> OCV["OpenCV Processor (preprocess.py)"]
    PRED --> M1["Model 1: YOLOv8n Multi-Object Detector"]
    M1 -->|Cropped Produce Boxes| M2["Model 2: MobileNetV2 Ripeness"]
    M1 -->|Cropped Produce Boxes| M3["Model 3: MobileNetV2 Freshness"]
    PRED --> WAPI["Open-Meteo Weather API"]
    WAPI --> M4["Model 4: Gradient Boosting Risk"]
    FLASK --> DB[("SQLite DB (fruitvision.db)")]
    FLASK --> PDF["ReportLab PDF & CSV Exporter"]
```

---

## 12. Data Flow Diagram

```mermaid
flowchart LR
    U["User / Inspector"] -->|Image + Location| V["File & Input Validation"]
    V --> OCV["OpenCV Denoise, CLAHE & Segmentation"]
    V --> YOLO["YOLO Multi-Object Detection"]
    YOLO -->|Bounding Boxes| CROP["Object Crops + Catalog Lookup"]
    CROP --> RIP["Ripeness Classifier + Biological Map"]
    CROP --> FRS["Freshness Classifier + Defect Cues"]
    U -->|City / Coords| OM["Open-Meteo Current + 7-Day Weather"]
    OM --> ADV["Weather Risk & Advisory Engine"]
    RIP --> RES["Consolidated Result JSON"]
    FRS --> RES
    ADV --> RES
    RES --> SQL[("SQLite Tables")]
    RES --> VIEW["Web Results & PDF Report"]
```

---

## 13. Use Case Diagram

```mermaid
flowchart LR
    INS["Inspector User"] --> UC1["Sign In / Register"]
    INS --> UC2["Inspect Uploaded Image"]
    INS --> UC3["Capture & Inspect Live Camera"]
    INS --> UC4["Query Live Weather Advisory"]
    INS --> UC5["View History & Download PDF/CSV"]
    INS --> UC6["View Model Evaluation & Datasets"]
    ADM["Admin User"] --> UC1
    ADM --> UC7["Register New Produce Categories"]
    ADM --> UC8["Monitor System Health & Users"]
```

---

## 14. ER Diagram

```mermaid
erDiagram
    users ||--o{ predictions : creates
    weather_records ||--o{ predictions : contextualizes
    predictions ||--|{ detected_objects : contains

    users {
        int id PK
        string username
        string email
        string password_hash
        string role
    }
    weather_records {
        int id PK
        string location_name
        float temperature_c
        float relative_humidity_pct
        float rainfall_mm
        float hist_7d_avg_temp_c
    }
    predictions {
        int id PK
        string run_id
        int user_id FK
        int weather_record_id FK
        string source_mode
        int total_objects
        int fruit_count
        int vegetable_count
        string created_at
    }
    detected_objects {
        int id PK
        int prediction_id FK
        string produce_type
        string category
        float confidence
        string ripeness_biological
        string freshness_label
        float deterioration_score
    }
    fruit_categories {
        int id PK
        string canonical_name
        string category
        int ripeness_applicable
    }
    model_metrics {
        int id PK
        string module_name
        string model_name
        float primary_metric_value
    }
    dataset_records {
        int id PK
        string source_id
        string license
        int verified_file_count
    }
```

---

## 15. Methodology
1. **Automated Data Acquisition & Provenance:** Python scripts clone/stream permissively licensed public datasets and log URLs, licenses, and raw counts in `datasets/metadata/source_registry.csv`.
2. **Integrity Verification & Deduplication:** Every image is decoded with Pillow, hashed using exact `SHA-256` and perceptual `dHash`, removing `969` duplicate records across tasks.
3. **Leakage-Free Splitting:** Records are grouped by `group_identity` (source + folder + base specimen stem) and split `70%` Train / `15%` Validation / `15%` Test (`datasets/metadata/split_manifest.csv`).
4. **OpenCV Feature Extraction:** Resized images undergo bilateral filtering, LAB CLAHE normalization, HSV saturation/Otsu foreground segmentation, color histogram extraction, Sobel/Laplacian texture analysis, and dark-spot/bruising contour scoring.
5. **Model Training & Validation:** Separate models are trained per task (`YOLOv8n`, `BaselineCNN` vs. `MobileNetV2` for ripeness and freshness, and `RandomForest` vs. `GradientBoosting` for weather-context risk) and evaluated on untouched test splits.
6. **Web Deployment & Verification:** Integrated into Flask with CSRF protection, parameterized SQLite persistence, live webcam capture, and automated `pytest` verification.

---

## 16. Dataset Details
A total of **20,895** unique verified image records and **726** genuine Open-Meteo daily historical weather records were prepared:

| Task | Sources & Licenses | Total Verified | Train (70%) | Val (15%) | Test (15%) | Classes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Object Detection** | LVIS Fruits & Vegetables (MIT), Bangladesh Multi-Veg (Open Research / CC BY 4.0), AgML Fruit Det Worldwide (CC BY) | **10,153** | 7,136 | 1,521 | 1,496 | 65 |
| **Ripeness Classification** | `darthraider/fruit-ripeness-detection-dataset` (Apache-2.0), `Project-AgML/BananaImageBD_ripeness_classification` (CC BY) | **6,055** | 4,240 | 909 | 906 | 4 (`unripe`, `semi_ripe`, `ripe`, `overripe`) |
| **Freshness & Defect** | `Genius-Society/fruit_quality` (Hugging Face Open) | **4,687** | 3,282 | 703 | 702 | 2 (`fresh`, `defective_rotten`) |
| **Weather History** | Open-Meteo Archive API (Bengaluru, Nashik, Pune, Nagpur, Shimla, Madurai; 120-day series) | **726** | 506 | 92 | 128 | 2 (Low/Moderate vs. High Spoilage Risk) |

---

## 17. Algorithms
- **YOLOv8n (You Only Look Once v8 Nano):** CSPDarknet-inspired C2f backbone with SPPF and decoupled anchor-free detection head predicting bounding boxes and 66 class probabilities in a single forward pass.
- **MobileNetV2 Transfer Learning:** Depthwise separable convolutions and inverted residual linear bottlenecks pretrained on ImageNet (`weights=DEFAULT`), fine-tuned with class-weighted Cross-Entropy loss and Cosine Annealing LR scheduling.
- **BaselineProduceCNN:** Custom 3-block Conv2D + BatchNorm + ReLU + MaxPool + AdaptiveAvgPool2D architecture used as a non-pretrained comparison baseline.
- **Gradient Boosting & Random Forest Classifiers:** Ensemble tree models trained on visual maturity/defect indicators combined with real thermal excess, relative humidity stress, rainfall, and 7-day rolling averages.
- **OpenCV Image Processing:** Bilateral denoising, CLAHE contrast enhancement, Otsu + HSV thresholding, morphological opening/closing, Canny edges, Sobel gradient magnitude, and Laplacian sharpness variance.

---

## 18. Model Training
- **Model 1 (`training/train_yolo.py`):** Trained `yolov8n.pt` on CPU (`imgsz=320`, `batch=32`, `epochs=4`, `fraction=0.25`) across 66 classes (`8.3 GFLOPs`, `3.04M` params).
- **Model 2 (`training/train_ripeness.py`):** Trained `BaselineProduceCNN` and `MobileNetV2` (`img_size=160`, `batch_size=32`, `epochs=6`) with inverse-frequency class weights to address `semi_ripe` / `overripe` imbalance.
- **Model 3 (`training/train_freshness.py`):** Trained `BaselineProduceCNN` and `MobileNetV2` (`img_size=160`, `batch_size=32`, `epochs=5`) on balanced `fresh` vs. `defective_rotten` samples.
- **Model 4 (`training/train_weather_model.py`):** Trained `VisualOnly_RandomForest`, `WeatherContext_RandomForest`, and `WeatherContext_GradientBoosting` using grouped location-month splitting.

---

## 19. Testing
Comprehensive automated verification via `pytest`:
- `tests/test_phase1_phase2.py` (**6 tests passed**): Directory structure, metadata CSV headers, 64-species produce catalog & biological ripeness rules, dynamic JSON category extension, grouped leakage-free split unit test, and full `20,895`-image `split_manifest.csv` zero-leakage check.
- `tests/test_phase4_image_processing.py` (**2 tests passed**): Synthetic produce defect detection and real dataset sample OpenCV feature extraction + 3-panel visualization export.
- `tests/test_app_and_pipeline.py` (**5 tests passed**): Authentication & role-based access control (`403` for non-admin on `/admin`), strict Flask-WTF CSRF enforcement (`400` without token), malicious/corrupted file upload rejection, end-to-end `/detect` -> `/history` -> `/prediction/1` -> PDF report -> CSV export, and offline weather fallback behavior.

---

## 20. Results

### Summary Table (Untouched Held-Out Test Splits)

| Module | Selected Model | Primary Metric | Secondary Metric | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Object Detection** | `yolov8n.pt` (4 epochs CPU, `imgsz=320`) | `mAP50 = 0.0613` | `mAP50-95 = 0.0316` | `0.5154` | `0.0891` |
| **Ripeness Classification** | `Ripeness_MobileNetV2` | **`Accuracy = 0.9857`** | **`F1-Weighted = 0.9862`** | `0.9873` | `0.9857` |
| **Freshness & Defect** | `Freshness_MobileNetV2` | **`Accuracy = 0.9829`** | **`F1-Weighted = 0.9829`** | `0.9832` | `0.9829` |
| **Weather-Context Risk** | `WeatherContext_GradientBoosting` | **`Accuracy = 0.9766`** | **`F1-Score = 0.8235`** | `1.0000` | `0.7000` |

### Model Comparison Highlights
- **Transfer Learning vs. Baseline CNN:** `MobileNetV2` outperformed `BaselineProduceCNN` by **+11.26%** on ripeness (`98.57%` vs. `87.31%`) and **+12.54%** on freshness (`98.29%` vs. `85.75%`).
- **Weather-Context vs. Visual-Only Risk:** Adding real Open-Meteo temperature, humidity, rainfall, and 7-day rolling averages improved post-harvest spoilage risk F1-score from `0.5161` (`VisualOnly_RandomForest`) to `0.8235` (`WeatherContext_GradientBoosting`)—a **+0.3074 F1 gain** (`ROC-AUC = 0.9983`).

---

## 21. Limitations
1. **CPU Training Budget for 66-Class YOLO:** Because training ran on CPU with `4` epochs and `0.25` training fraction at `imgsz=320`, overall YOLO `mAP50` across all 66 unbalanced LVIS classes is `0.0613` (though prominent classes such as `papaya`, `pumpkin`, `cauliflower`, and `cabbage` reached `0.31–0.40` AP50). Rare classes with very few samples need GPU multi-epoch training at `imgsz=640`.
2. **Visual-Only Scope:** Computer vision inspects external surface characteristics only; it cannot verify internal decay, pesticide residues, or microbiological food safety.
3. **Weather Dependency:** Live weather requires internet access to Open-Meteo; when offline, the system displays an explicit unavailability notice and falls back to produce-specific optimal storage ranges.

---

## 22. Future Enhancements
- Train YOLOv8s / YOLOv11s on GPU for 50+ epochs at `640x640` with class-balanced oversampling across all 65+ classes.
- Expand `datasets/ripeness/` with multi-stage images for additional climacteric fruits (tomato, avocado, papaya, guava).
- Add IoT cold-storage sensor telemetry (MQTT temperature/humidity probes) alongside Open-Meteo ambient forecasts.
- Export ONNX / TensorRT / TFLite models for offline mobile and edge-device deployment at farm collection centers.

---

## 23. Conclusion
**FRUITVISION AI** demonstrates a complete, reproducible, modular AI system for agricultural produce inspection. By combining YOLOv8 multi-object detection, OpenCV surface defect analysis, MobileNetV2 ripeness and freshness classification, and genuine Open-Meteo weather-context modeling within a secure Flask + SQLite web platform, the project fulfills all academic, engineering, and practical objectives of a final-year BCA AI & ML capstone system.

---

## 24. References
1. Jocher, G., et al. *Ultralytics YOLOv8 Documentation*. https://docs.ultralytics.com/
2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. IEEE/CVF CVPR.
3. Gupta, A., Dollar, P., & Girshick, R. (2019). *LVIS: A Dataset for Large Vocabulary Instance Segmentation*. CVPR.
4. Heyen, H. *Fruits-And-Vegetables-Detection-Dataset (LVIS Subset)*. GitHub (MIT License).
5. Jahan, S., et al. (2025). *Multiple Smartphone Bangladesh Vegetable Detection Dataset*. Project-AgML / Mendeley Data (CC BY 4.0).
6. Sa, I., et al. (2016). *DeepFruits: A Fruit Detection System Using Deep Neural Networks*. Sensors, 16(8), 1222.
7. Zipfel, P. *Open-Meteo Free Weather & Historical Archive API*. https://open-meteo.com/
8. Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools.
