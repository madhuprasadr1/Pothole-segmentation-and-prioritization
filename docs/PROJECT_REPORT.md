# Complete End-to-End File-Wise Implementation & Project Report

**Project:** Pothole Detection & Repair Prioritization (YOLO26 + 3D Depth-Supervised Severity + Real-Time Web Studio)  
**Problem Statement:** Road damage after monsoon causes safety hazards and vehicle repair costs.  
**Business Outcome:** Safer journeys for people through automated hazard detection, tracking, severity estimation, and ranked `P1 / P2 / P3` repair work orders.  
**Hardware / Software Verified On:** Windows 11, Python `3.14.0`, PyTorch `2.14.1+cu126`, Ultralytics `8.4.227`, OpenCV `5.1.0.95`, `lap 0.5.14`, **NVIDIA GeForce RTX 2050 (4.0 GB VRAM)**.

---

## 1. End-to-End System Architecture & Data Flow

```mermaid
flowchart TB
  subgraph Raw["1. Raw Multi-Source Datasets (data/raw/)"]
    R1["PUBLIC POTHOLE DATASET (PothRGBD)<br/>1,000 RGB + Depth .npy + Polygon Masks"]
    R2["MWPD (Multi-Weather)<br/>3,087 Multi-Weather Images + BBoxes"]
    R3["VOC dataset (Severity-BBox)<br/>717 Images + Pascal VOC XMLs"]
  end

  subgraph Prep["2. Offline Dataset Engineering & 3D Depth Teacher"]
    P1["src/prepare_dataset.py<br/>Leak-free session & 15s-buffered split"] --> P2["src/depth_analysis.py<br/>3D IRLS road-plane fit + quality gates"]
    R1 --> P1
    P2 --> P3["src/make_severity_dataset.py<br/>RGB crops + VOC + balanced train"]
    R3 --> P3
    P1 --> M1["src/merge_datasets.py<br/>Box-to-polygon merge + negative support"]
    R2 --> M1
    R3 --> M1
  end

  subgraph Train["3. Model Training & Verification"]
    M1 --> T1["src/train.py<br/>YOLO26s-seg (combined multi-weather)"]
    P3 --> T2["src/train_severity.py<br/>YOLO26n-cls (RGB-only severity)"]
    T1 --> W1["weights/pothole_seg_best.pt (23.3 MB)"]
    T2 --> W2["weights/severity_best.pt (3.19 MB)"]
    W1 --> E1["src/evaluate.py & src/validate_prototype.py"]
    W2 --> E2["src/evaluate_severity.py (incl. Spearman rho)"]
  end

  subgraph Runtime["4. Real-Time Inference & Drag-and-Drop Studio"]
    IN["Video / Webcam / GPS Log (time_s,lat,lon)"] --> APP["src/app.py + src/web_ui.html<br/>Browser Drag-and-Drop MJPEG Studio"]
    IN --> CLI["src/infer_video.py<br/>CLI Video Pipeline"]
    APP --> SYS["PotholeSystem<br/>ROI Crop -> YOLO26s-seg -> Area Gate -> ByteTrack -> YOLO26n-cls Vote"]
    CLI --> SYS
    W1 --> SYS
    W2 --> SYS
    SYS --> PRI["src/priority.py<br/>0-100 Risk Score -> P1 / P2 / P3"]
    PRI --> OUT["Outputs: priority_report.csv, priority_report.geojson,<br/>detections.csv, summary.json, annotated.mp4, crops/"]
  end
```

---

## 2. Dataset Inventory & Directory Layout

| Directory | Contents & Counts | Purpose |
|---|---|---|
| `data/raw/PUBLIC POTHOLE DATASET/` | `1,000` `.jpg`, `1,000` `.txt` polygon labels, `1,000` `(480, 640)` `uint16` depth `.npy` maps across `2025-02-27` (`232`) and `2025-03-05` (`768`) | Close-range RGB-D ground-truth source |
| `data/raw/MWPD/` | `2,730` train / `260` valid / `97` test images (`3,087` total) with `5`-token YOLO bounding-box labels | Multi-weather puddles, rain, shadows, dashcam angles |
| `data/raw/VOC dataset/` | `717` images + `717` Pascal VOC XML annotations (`minor_pothole`, `medium_pothole`, `major_pothole`) | Extra dashcam detections & human severity labels |
| `data/processed/` | `636` train / `125` val / `232` test PothRGBD images (`manifest.csv`, `pothole_measurements.csv`, `severity_thresholds.json`, `depth_summary.png`, `dataset.yaml`) | Leak-free RGB-D split and 3D physical measurements |
| `data/combined/` | `4,623` train (`mwpd 2,730`, `rfseg 720`, `pothrgbd 636`, `voc 537`) / `552` val / `402` test (`694` inst), `dataset.yaml` | Unified multi-weather polygon dataset |
| `data/severity/` | `1,200` train (`400` per class balanced) / `322` val / `358` test crops + `metadata.csv` | Balanced RGB severity classification dataset |
| `weights/` | `pothole_seg_best.pt` (`23,338,781` B, `YOLO26s-seg`), `severity_best.pt` (`11,033,666` B, `YOLO26s-cls`), `pothole_seg_rf_deep100.pt` | Active production checkpoints + close-up variant |
| `videos/` | `sample_video.mp4` (`1280x720`, `25 FPS`, `375` frames) | Unseen wet-road dashcam stress-test clip |
| `runs/` | `pothole_seg/`, `pothole_seg_combined/`, `severity_cls/`, `eval/`, `severity_eval/`, `prototype_sim/`, `infer/` | Training logs, plots, metrics, and inference outputs |

---

## 3. Complete File-Wise Implementation Reference

### 3.1 Root Configuration, Environment & Launch Files

| File | Size / Lines | Detailed Implementation & Role |
|---|---|---|
| `.gitignore` | 14 lines (161 B) | Excludes `.venv/`, `__pycache__/`, `*.pyc`, `data/{raw,processed,severity}/*`, `runs/*`, `weights/*`, `videos/*`, `*.pt`, `*.engine`, `*.onnx` while keeping `.gitkeep` placeholders and `data/raw/PUT_DATASET_HERE.txt`. |
| `requirements.txt` | 9 lines (180 B) | Pins runtime dependencies after CUDA PyTorch installation: `ultralytics>=8.4.0`, `lap>=0.5.12` (required by ByteTrack's linear assignment), `opencv-python>=4.9`, `numpy`, `pandas`, `matplotlib`, `pyyaml`, `tqdm`. |
| `launch_app.bat` | 8 lines (157 B) | Windows one-click batch launcher that changes into the repo directory and invokes `.venv\Scripts\python.exe src\app.py --open` (falling back to global `python`). |
| `.vscode/launch.json` | 14 lines (1,725 B) | Preconfigured VS Code debug targets (`0 Check GPU` through `6 Run on video` and `6 Run on webcam`), pointing `6 Run on video` to `videos/sample_video.mp4 --roi-top 0.35 --name demo`. |
| `.vscode/settings.json` | 6 lines (239 B) | Sets `.venv/Scripts/python.exe` as workspace interpreter, enables terminal venv activation, hides `__pycache__`, and adds `src` to `python.analysis.extraPaths`. |
| `README.md` | 108 lines (7,910 B) | User quickstart covering CUDA installation, offline training workflow, combined MWPD+VOC workflow, drag-and-drop studio instructions, honest domain limitations, and script index. |
| `docs/ARCHITECTURE.md` | 129 lines (12,320 B) | System block diagram, data flow, interface schemas, hardware/software stack, licensing notes (`AGPL-3.0`), validation KPIs, and 5-phase municipal roadmap. |

---

### 3.2 Core Python Modules (`src/`)

#### 1. `src/__init__.py` (0 lines)
Marks `src` as a Python package for imports and test discovery.

#### 2. `src/utils.py` (72 lines, 2,384 B)
* **Constants:** `ROOT` (project root `Path`), `TS_RE` (`r"(\d{8})_(\d{6})"`), `SEV_NAMES = ["low", "medium", "high"]`, `SEV_LEVEL = {"low": 0, "medium": 1, "high": 2}`, and OpenCV BGR palette `SEV_COLORS`.
* **Functions:**
  * `parse_ts(name)` / `ts_key(name)`: Extracts `YYYYMMDD_HHMMSS` capture timestamps from Roboflow/RealSense filenames.
  * `read_polygons(label_path, w, h)`: Parses YOLO segmentation `.txt` files (`class x1 y1 ...` with `>= 7` tokens), skipping box-only lines and scaling normalized coordinates to pixel dimensions `(w, h)`.
  * `find_raw_root(raw)`: Locates the PothRGBD root inside `data/raw/`. Prioritizes directories containing `images/`, `labels/`, **and** `depths/` so co-located datasets like `MWPD` never shadow PothRGBD.
  * `device_arg(device)`: Normalizes `"0"` -> `0` for Ultralytics GPU selection while keeping `"cpu"` intact.

#### 3. `src/check_gpu.py` (29 lines, 1,072 B)
* `main()`: Prints Python version, PyTorch CUDA build, `torch.cuda.is_available()`, GPU name and VRAM, executes a `1024x1024` CUDA tensor `matmul` sanity test, and checks `ultralytics.__version__`.

#### 4. `src/prepare_dataset.py` (146 lines, 6,183 B)
* `link_or_copy(src, dst)`: Hard-links images and depth arrays via `os.link` (falling back to `shutil.copy2`) to avoid duplicating raw files on disk.
* `main()`: Prevents burst-frame data leakage on PothRGBD (`1,000` images):
  * Holds out the entire `20250227` capture day (`232` images, `240` potholes) as the untouched `test` split.
  * Divides `20250305` chronologically into 25-frame blocks, assigning every 6th block (`b % 6 == 3`) to `val` (`125` images, `157` potholes).
  * Drops any `train` frame within `--buffer-sec 15` of any `val` frame (`7` frames dropped, leaving `636` train images with an observed minimum gap of `18 s`).
  * Resolves same-second timestamp collisions (`20250305_060305`, `20250305_124716`) via `_2` suffix and writes `manifest.csv` and `dataset.yaml`.

#### 5. `src/depth_analysis.py` (379 lines, 16,126 B)
* **Functions:** `fit_plane()`, `fit_plane_3d()`, `analyse()`, `_save_summary_plot()`, `main()`.
* **Implementation Details:**
  * Rejects RealSense `uint16` saturation sentinels (`>= 65535` and `0`) and restricts valid depth to `[200 mm, 4000 mm]`.
  * Decodes YOLO polygons in RGB image coordinates `(iw, ih)` (fixing out-of-bounds crop boxes on the 15 cropped RGB images whose sizes differ from `(480, 640)` depth maps) and scales polygons to depth coordinates `(dw, dh)` while logging `shape_match`.
  * Extracts surrounding road pixels using a morphological annulus (`gap_px = 6`, `ring_px = 30`, masking out sibling potholes).
  * `fit_plane_3d()` back-projects ring pixels into 3D metric camera space `X = (x - cx)*Z/fx`, `Y = (y - cy)*Z/fy` and fits `Z = aX + bY + c` via 4-iteration IRLS (`k = 2.5 sigma`, early-break guarded so inlier count never drops below 100). This eliminates perspective curvature on tilted handheld captures (up to `35.2 deg`), achieving a median road-plane noise floor of **`3.7 mm` RMSE**.
  * Computes perpendicular depth `res` along plane normal `(-a, -b, 1) / norm`, intersects each pixel ray `(u, v, 1)` with the plane (`z_plane = c / max(1 - a*u - b*v, 0.2)`), and integrates metric footprint `area_cm2` and `volume_cm3` scaled by `1 / coverage`.
  * Applies quality gates (`min_coverage = 0.50`, `max_rmse_mm = 25.0`, `max_z_ref_mm = 3500`, `max_tilt_deg = 45.0`, `depth_p95_mm > 0`), filtering `40` corrupted/oblique outliers out of `1,090` instances to retain **`1,050` clean measurements** (median depth **`32.5 mm`**, train tertiles **`low < 24.0 mm <= medium < 39.1 mm <= high`**).
  * Saves `pothole_measurements.csv`, `severity_thresholds.json`, and a 3-panel `depth_summary.png` (depth histogram with shaded bands, area-vs-depth scatter, and plane RMSE noise floor).

#### 6. `src/download_datasets.py` (110 lines, 4,737 B)
* `DATASETS`: Metadata registry for `mwpd` (`jocelyndumlao/multi-weather-pothole-detection-mwpd`) and `severity_bbox` (`idanbaru/annotated-potholes-with-severity-levels`).
* `extract_zip()`: Extracts browser-downloaded ZIP archives (including nested Kaggle `archive.zip` wrappers) into `data/raw_mwpd/` or `data/raw_severity_bbox/`.
* `download_via_kaggle()`: Optional lazy Kaggle API downloader with clear setup/fallback instructions.

#### 7. `src/merge_datasets.py` (282 lines, 12,137 B)
* `bbox_line_to_seg_line()` / `convert_label_file_to_seg()`: Auto-converts 4-value YOLO bounding boxes (`cls cx cy w h`) into normalized 4-corner polygon masks (`0 x1 y1 x2 y1 x2 y2 x1 y2`) while preserving existing multi-point polygons and normalizing class index to `0`.
* `parse_voc_xml_to_seg_lines()`: Parses Pascal VOC XML bounding boxes into YOLO-seg polygon lines plus `(severity, (x1, y1, x2, y2))` tuples using `VOC_SEVERITY_MAP`.
* `find_mwpd_base()` & `_first_existing()`: Auto-discovers `data/raw/MWPD` or `data/raw_mwpd` and `data/raw/VOC dataset` or `data/raw_severity_bbox`.
* `merge_datasets()`: Preserves the leak-free PothRGBD split (`pothrgbd_*`), merges MWPD (`mwpd_*`), splits VOC `75/15/10` (`voc_*`), optionally ingests negative background images (`neg_*` with empty `.txt` labels), and writes `data/combined/dataset.yaml` and `data/combined/mwpd_dataset.yaml`.

#### 8. `src/make_severity_dataset.py` (160 lines, 6,587 B)
* Reads `pothole_measurements.csv` and crops RGB regions with `25%` (`--margin 0.25`) surrounding road context (`min_size = 48 px`).
* `_extract_voc_crops()`: Optionally extracts crops from Pascal VOC `minor/medium/major` annotations (`--voc "data/raw/VOC dataset"`).
* `_balance_train_split()`: Optional `--balance` downsampling so `train/` has equal samples per class (`400` per class = `1,200` balanced crops).
* Writes `data/severity/{train,val,test}/{low,medium,high}/*.jpg` and `data/severity/metadata.csv` (linking PothRGBD crops to ground-truth `depth_p95_mm`).

#### 9. `src/train.py` (96 lines, 4,119 B)
* Supports `--combined` (auto-selecting `data/combined/dataset.yaml`), `--model` (`yolo26n-seg.pt` / `yolo26s-seg.pt`), `--batch`, `--epochs`, `--scale` (default `0.75`), `--mixup` (`0.1`), `--copy-paste` (`0.15`), `--resume`, and CUDA guard.
* Trains with AMP FP16, cosine LR, `close_mosaic=10`, `flipud=0.0`, `fliplr=0.5`, `degrees=5.0`, and copies `runs/<name>/weights/best.pt` -> `weights/pothole_seg_best.pt`.

#### 10. `src/train_severity.py` (67 lines, 2,148 B)
* Trains `yolo26n-cls.pt` at `224x224` (`epochs=45`, `batch=32`, `patience=20`, `cos_lr=True`, `dropout=0.15`).
* Explicitly sets **`erasing=0.0` and `auto_augment=None`** with gentle color jitter (`hsv_h=0.005`, `hsv_s=0.15`, `hsv_v=0.15`) so interior dark-shadow cues used to infer pothole depth are not erased during augmentation. Copies best weights to `weights/severity_best.pt`.

#### 11. `src/evaluate.py` (94 lines, 3,344 B)
* Runs `model.val()` on `--split {val,test}` against `--data`, recording Box & Mask `precision`, `recall`, `f1`, `mAP50`, `mAP50-95`.
* Runs a synchronized CUDA batch-1 latency benchmark over up to `100` images (with 5-image warmup) and writes `runs/eval/<name>/metrics.json`.

#### 12. `src/evaluate_severity.py` (210 lines, 8,200 B)
* `_rankdata_avg_ties()` & `spearman_rank_corr()`: Pure-NumPy tie-averaged Spearman rank correlation (no `scipy` dependency).
* `compute_metrics()`: Computes overall accuracy, macro-F1, **within-1-tier accuracy**, **critical `high_as_low_rate`** (safety misses), per-class precision/recall/F1/support, and confusion matrix.
* `_load_depth_lookup()`: Joins test predictions against `data/severity/metadata.csv` to compute Spearman $\rho$ between continuous expected severity (`sum(P_c * c)`) and ground-truth `depth_p95_mm`. Saves `metrics.json`, `confusion_matrix.csv`, and `confusion_matrix.png`.

#### 13. `src/export.py` (26 lines, 1,007 B)
* Exports `weights/pothole_seg_best.pt` to `onnx`, `engine` (TensorRT), `openvino`, or `tflite` with optional `--half`.

#### 14. `src/priority.py` (43 lines, 1,714 B)
* Defines `ROAD_EXPOSURE` (`highway: 1.0`, `arterial: 0.8`, `collector: 0.65`, `local: 0.5`, `lane: 0.3`), `SEV_SCORE` (`0: 0.33`, `1: 0.66`, `2: 1.0`), and `WEIGHTS` (`severity: 0.45`, `size: 0.20`, `conf: 0.15`, `exposure: 0.20`).
* `priority_score()`: Validates `sev_level` and non-negative area, clamps `conf` and `exposure` to `[0, 1]`, saturates footprint ratio at `10%` frame area, and returns a `0.0–100.0` score.
* `band()`: Maps score `>= 70 -> P1`, `>= 45 -> P2`, else `P3`.

#### 15. `src/infer_video.py`, `src/botsort_pothole.yaml` & `src/bytetrack_pothole.yaml`
* `Track`: Dataclass holding `tid`, frame bounds, `first_t`, `n`, `conf_sum`, `max_area`, `Counter` of severity `votes`, `best_crop`, `best_bottom_xy`, and interpolated/projected `lat`/`lon`.
* `PotholeSystem._detect_and_track()` & `_build_tracker()`: Separates `YOLO.predict()` (`960 px`, `conf=0.20` CLI / `0.18` web, `iou=0.55`) from `BOTSORT` (`gmc_method: sparseOptFlow`, `track_high_thresh=0.14`, `match_thresh=0.85`) so **every** valid detection renders visually (preserving frame-1 / edge potholes instead of slicing unactivated tracks out), while confirmed `track_id`s (`min_frames=2`) log cleanly without ID inflation.
* Enforces area gates (`--min-area-ratio 0.0001`, `--max-area-ratio 0.55`), runs `YOLO26s-cls` severity voting (`--cls-every 8`), and exports `annotated.mp4`, `detections.csv`, `priority_report.csv`, `summary.json`, `crops/`, and `priority_report.geojson`.

#### 16. `src/validate_prototype.py`
* `_select_test_potholes()`, `_build_corridor_video()`: Selects `12` clean single-instance held-out `2025-02-27` test potholes (`4` low, `4` medium, `4` high), synthesizes a continuous panning road corridor + synthetic `sim_gps.csv`, and evaluates recall, duplicate ID rate, voted severity accuracy, priority Spearman rank correlation, top-k overlap, and FPS.

#### 17. Live 3D Spatial Studio & Mobile HTTPS Suite (`src/geo_ref.py`, `src/geo_db.py`, `src/ingest.py`, `src/map_layers.py`, `src/ssl_utils.py`, `src/app.py`, `src/web_ui.html`, `src/mobile_ui.html`, `src/static/map.html`, `tools/sim_phone_client.py`)
* **Monocular Geo-Projection (`geo_ref.py`):** Projects mask bottom-centre pixel row to ground distance (`d = h / tan(pitch + alpha)`, clamped `2–25 m`), offsets vehicle fix along device/derived heading (`> 1 m/s`), filters GPS `> 30 m` accuracy, smooths via EMA (`alpha = 0.45`), and flags missing heading as `geo_quality = "low"`.
* **Persistent GeoDB (`geo_db.py`):** Grid-cell spatially indexed SQLite (`data/geo/potholes.sqlite`, swappable `GeoRepository`) merging multi-pass detections within `5 m` (widening automatically when fixes are imprecise), enforcing `report_id` idempotency and optional `privacy_blur` on `~12 KB` thumbnail crops.
* **Single-GPU Queue & Session Isolation (`ingest.py`):** Per-session 1-slot queue evicts stale frames under slow links while saving/restoring each camera's isolated `BOTSORT` state and `BaseTrack._count`.
* **Server-Side 3D Pydeck Map & HTTPS Capture (`map_layers.py`, `ssl_utils.py`, `app.py`, `static/map.html`, `mobile_ui.html`):** Generates `pydeck` JSON specs (`ColumnLayer`, pulsing `ScatterplotLayer`, `HeatmapLayer`/`HexagonLayer`, `PathLayer`, heading `IconLayer`, `P1` `TextLayer`) rendered offline from `/static/vendor/deck-bundle.js` with `204` revision caching and preserved `viewState`; auto-generates SAN TLS certificates + QR onboarding for `/mobile` (`800 px` rear-camera JPEG + `watchPosition` + Wake Lock).
* **White Frosted AI Studio (`web_ui.html`):** Full-window drag-and-drop over [`src/static/hero-bg.webp`](file:///c:/Users/TARUN/Downloads/pothole_project/pothole_project/src/static/hero-bg.webp), aligned side-by-side Original Input `<video>` (HTTP `206` byte-range) + Live AI Output, separate Ranked Geo DB + 3D Map, Detection Sensitivity presets (`High Recall 960px`, `Max Sensitivity 1280px`), and printable `/api/work-order.html` dispatch sheets.

---

### 3.3 Automated Test Suite (`tests/` — `31 / 31` Passing)

| Test File | Tests Covered |
|---|---|
| `tests/test_evaluate_severity.py` | 5 tests: confusion matrix, per-class metrics, `within_one_accuracy`, `high_as_low_rate`, input validation, tie-aware `spearman_rank_corr`. |
| `tests/test_pipeline.py` | 9 tests: `priority_score` clamping/bands, polygon/timestamp utils, 3D tilted-plane `analyse()` depth recovery under `65535` sentinels, `fit_plane` safeguard, ROI filtering, GeoJSON reports, and untracked visual retention + `botsort_pothole.yaml` loading. |
| `tests/test_app.py` | 1 E2E HTTP integration test: `/`, `/api/info`, binary `/api/upload`, tracker reset, `/api/status`, live MJPEG `--frame` stream, `priority_report.csv`. |
| `tests/test_merge_datasets.py` | 3 tests: `bbox_line_to_seg_line`, Pascal VOC XML parsing, full multi-dataset + negative merge. |
| `tests/test_geo_phase1.py` | 6 tests: pinhole distance clamping, lat/lon offsets, accuracy gating (`> 30 m`), `5 m` merge vs `20 m` distinct, `report_id` idempotency, 1-slot stale eviction, ingest endpoints. |
| `tests/test_map_phase2.py` | 2 tests: `pydeck` layer serialization, `MAPBOX_API_KEY` style switching, `/api/map/state` `204` revision behavior, offline JS bundle serving. |
| `tests/test_mobile_https_phase3.py` | 2 tests: SAN self-signed X.509 cert generation, ASCII/SVG QR helpers, `/mobile` HTTPS server TLS ingest. |
| `tests/test_ui_phase4.py` | 1 test: `/api/route-upload`, video upload with `route_id` (`SIMULATED GPS`), `/api/work-order.html` ranking, dashboard UI controls. |
| `tests/test_benchmark_phase5.py` | 2 tests: `5,000`-row synthetic SQLite spatial lookup (`0.02 ms`) + `pydeck` build (`362.9 ms`), dual-pass `sim_phone_client.py` with injected connection drop & retry. |

---

## 4. End-to-End Experimental Results & Latest Verified Snapshot (RTX 2050 4 GB VRAM)

| Subsystem / Run | Verified Result | Source / Verification |
|---|---|---|
| **Segmentation (`YOLO26s-seg`) on Combined Test (`402` imgs, `694` inst)** | **Box `mAP50 = 0.845`** (`P=0.829, R=0.777, F1=0.802`), **Mask `mAP50 = 0.841`** (`mAP50-95 = 0.511`), **`36.2 FPS` (`27.6 ms`)** | `python src/evaluate.py --data data/combined/dataset.yaml --split test` |
| **Segmentation on PothRGBD Session (`n=232`)** | Mask `mAP50 = 0.957` (`P=0.926, R=0.925, F1=0.926`), `51.4 FPS` (`19.5 ms`) | `runs/eval/eval_pothrgbd/metrics.json` |
| **RGB Severity (`YOLO26s-cls`, `n=358` Test Crops)** | **Within-1 `96.37%`**, Top-1 `61.45%` (`Macro-F1=0.600`), **Critical `high->low` miss `5.30%`**, **Spearman `0.6198`** (`n=238`) | `python src/evaluate_severity.py` (`runs/severity_eval/metrics.json`) |
| **Prototype Corridor Sim (`validate_prototype.py`)** | **Recall `100%` (`12/12`)**, `1.33` IDs/pothole, Voted Sev `75.0%` (`91.7%` within-1), **Priority Spearman `0.7672`**, **`25.1 FPS` E2E** | `runs/prototype_sim/validation_report.json` |
| **Wet Dashcam `videos/sample_video.mp4` (`375` frames)** | **58 confirmed potholes** (`30 P1, 18 P2, 10 P3`; `36 high, 11 med, 11 low`; **`17.0 FPS` at `960 px`**, up from `5` baseline / `25` prior) | `python src/infer_video.py --source videos/sample_video.mp4` |
| **Dual-Pass Phone Simulator (`conf=0.18`, `0.284 km`)** | **`87.0 ms` mean E2E (`99.4 ms` p95)** at **`5.6 FPS`**, **`71` obs -> `18` unique (`53` merged, `74.6%` dedupe)**, `1` drop retried, **`521.6 MB/h` upload** | `tools/sim_phone_client.py --second-pass --conf 0.18` |
| **5,000-Row GeoDB + Pydeck Benchmark** | Spatial lookup **`0.02 ms`**, full list **`78.3 ms`**, `pydeck` JSON build **`362.9 ms`** | `tests/test_benchmark_phase5.py` |
| **Automated Tests & White UI Browser Verification** | **`31 / 31` unit/integration tests passing (`14.09 s`)** + Playwright Chromium WebGL E2E verified (`0` page errors) | `python -m unittest discover -s tests -v` + `docs/img/studio_dashboard.png` |

---

## 5. Observed Caveats & Next Production Steps

1. **Box-Converted Polygons vs. Pure Organic Contours:** MWPD and VOC datasets contain 4-coordinate bounding boxes converted to rectangular polygons by `merge_datasets.py`; adding purely segmented dashcam datasets (or fine-tuning jointly rather than overwriting with single-source data) preserves multi-scale recall while tightening boundaries.
2. **Planned Production Rollout (`docs/ARCHITECTURE.md`):** Collect 5–10 h local monsoon night/wiper dashcam footage, export TensorRT FP16 `.engine` via `src/export.py` for Jetson Orin Nano deployment (~$400–$650 vehicle BOM, syncing `~31.4 MB/h` crops+JSON), swap SQLite `GeoRepository` to PostGIS HA, blind-audit `P1/P2/P3` vs PWD civil engineers (target Spearman `rho >= 0.80`), and resolve `AGPL-3.0` Ultralytics commercial licensing.
