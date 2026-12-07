# Pothole Detection & Repair Prioritization (YOLO26 + Depth-Supervised Severity + 3D Map)

**Problem Statement:** Post-monsoon road damage (water-filled potholes, edge craters, pavement raveling) causes severe road-safety hazards and recurring vehicle repair costs.  
**Business Outcome:** **Safe journeys for people** by turning ordinary phone cameras, dashcams, and road videos into an automated, severity-ranked (`P1 / P2 / P3`), spatially deduplicated **3D hazard map and repair work-order queue**.

---

## Why This Matters (Customer & Industry Pain Points)
* **Commuters & Two-Wheeler Riders:** Water-filled potholes mask true depth in glare and low light, causing abrupt braking, falls, and swerving collisions.
* **Vehicle Owners & Fleets:** Bent rims, tire blowouts, and broken suspension struts drive high out-of-pocket maintenance costs after every monsoon.
* **Public Works Departments (PWDs):** Manual windshield surveys miss defects or double-count across passes, while reactive citizen complaints dispatch crews FIFO instead of fixing the most dangerous `P1` arterial craters first.

## What This Project Does
1. **Detects & segments potholes without hidden misses (`YOLO26s-seg` + `BoT-SORT GMC`):** Runs optical-flow camera-motion-compensated tracking (`src/botsort_pothole.yaml`) at `960 px` default (`conf = 0.18`) with lossless visual retention in `src/infer_video.py`, rendering all detected masks cleanly while isolating per-session persistent `track_id`s.
2. **Measures 3D physical severity offline (`depth_analysis.py`):** Uses Intel RealSense D415 depth maps **only during training** with 3D metric IRLS road-plane fitting (`3.7 mm` median RMSE noise floor across `1,050` clean potholes; tertiles `low < 24.0 mm <= medium < 39.1 mm <= high`).
3. **Predicts severity from RGB alone (`YOLO26s-cls`):** Depth-teacher distillation with `erasing=0.0` preserves dark interior depth shadows so field vehicles need only an ordinary camera + GPS.
4. **Projects & deduplicates onto a Live 3D Map (`src/geo_ref.py`, `src/geo_db.py`, `src/map_layers.py`):** Pinhole flat-ground projection (`d = h / tan(pitch + alpha)`, clamped `2–25 m`, `<= 30 m` accuracy gate) merges repeat detections across passes within `5 m` in SQLite and builds interactive server-side `pydeck` 3D columns (`P1 / P2 / P3`) plus printable HTML work orders.
5. **White Frosted AI Web Studio & Mobile HTTPS Capture (`src/web_ui.html`, `src/mobile_ui.html`):** Whole-window video drag-and-drop, aligned side-by-side **Original Input `<video>`** and **Live AI Output**, separate **Ranked Geo DB** + **Interactive 3D Map**, and telemetry/calibration controls below.

---

## Verified Benchmark Snapshot (RTX 2050 4 GB VRAM)
* **Multi-Weather Segmentation (`evaluate.py --data data/combined/dataset.yaml --split test`, `n=402` imgs / `694` potholes):** Box **`mAP50 = 0.845`** (`P=0.829, R=0.777, F1=0.802`), Mask **`mAP50 = 0.841`** (`mAP50-95 = 0.511`), **`36.2 FPS` (`27.6 ms/img`)**.
* **RGB Severity (`evaluate_severity.py`, `YOLO26s-cls`, `n=358` test crops):** **`96.37%` within-1-tier accuracy**, **`5.30%` critical `high -> low` safety miss rate**, **`61.45%` exact Top-1** (`Macro-F1 = 0.600`), **Spearman `rho = 0.6198`** vs. measured 3D depth (`n=238`).
* **3D Depth Teacher (`depth_analysis.py`):** `1,050` clean potholes measured (`40` outliers gated); median depth **`32.5 mm`**, median plane noise **`3.7 mm RMSE`**.
* **Unseen Wet Dashcam Stress Test (`videos/sample_video.mp4`, `375` frames):** **`58` unique potholes** confirmed (`30 P1, 18 P2, 10 P3`; `36 high, 11 medium, 11 low`; `17.0 FPS` E2E at `960 px`, `22.6–25.1 FPS` active road).
* **Prototype Corridor Simulation (`validate_prototype.py`):** **`100%` (12/12)** pothole recall, **`1.33`** tracks/pothole, **`75.0%`** voted severity (**`91.7%`** within-1), **Priority Spearman `0.7672`**, **`75%`** top-4 overlap, **`25.1 FPS` E2E**.
* **Live 3D Geo-Pipeline (`tools/sim_phone_client.py --second-pass --conf 0.18`):** **`87.0 ms`** mean E2E ingest-to-map latency (**`99.4 ms` p95**; **`85.7 ms`** server proc) at **`5.6 FPS`** with injected drop recovery; **`71` observations merged -> `18` unique potholes (`53` duplicates merged, `74.6%` dedupe)** over `0.284 km`; **`521.6 MB/h`** ingest stream (and **`~31.4 MB/h`** deduplicated crop+metadata sync vs `1,375.0 MB/h` raw video).
* **5,000-Pothole Map Scalability & Automated Suite:** SQLite spatial lookup **`0.02 ms`**, full list **`78.3 ms`**, `pydeck` JSON spec **`362.9 ms`**; **`31 / 31` unit & integration tests passing** (`python -m unittest discover -s tests -v`) + Playwright headless Chrome WebGL E2E verified (`0` page errors).
* **Python 3.14 Compatibility:** Verified `pydeck==0.9.3`, `qrcode==8.2`, `cryptography==51.0.1`, and `playwright==1.65.3` on **Python 3.14.0** with zero incompatibilities.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for block diagrams, sequence flow, interface schemas, hardware BOM, feasibility roadmap, and honest domain-gap analysis, and [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) for the complete file-wise implementation report.

---

## Project Layout
```text
pothole_project/
  data/raw/         <- PothRGBD, MWPD, VOC & Pothole_Image_Segmentation_Datasets
  data/combined/    <- multi-weather polygon merge (4,623 train imgs)
  data/severity/    <- balanced RGB severity crops + metadata.csv
  data/geo/         <- potholes.sqlite persistent spatial GeoDB + crops
  videos/           <- test videos (includes sample_video.mp4)
  weights/          <- pothole_seg_best.pt (YOLO26s-seg), severity_best.pt (YOLO26s-cls)
  runs/             <- training logs, eval plots, prototype_sim, video inference outputs
  src/              <- pipeline, BoT-SORT YAML configs, Web UI, Mobile UI, Offline Map UI
  tools/            <- sim_phone_client.py headless capture & stress verifier
  tests/            <- 31 automated unit & integration tests
  docs/             <- ARCHITECTURE.md, PROJECT_REPORT.md, screenshots
```

## Setup & Execution (Windows + VS Code + RTX 2050 / 3050)

### 1. Create virtual environment & install PyTorch (CUDA first) + dependencies
```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python src/check_gpu.py
```

### 2. Run the full offline training & validation pipeline
```powershell
python src/prepare_dataset.py        # leak-free session + 15s buffered block split
python src/depth_analysis.py         # 3D metric plane fit + quality gates -> depth_summary.png
python src/merge_datasets.py         # combine PothRGBD + MWPD + VOC + Roboflow polygons
python src/make_severity_dataset.py  # RGB crops + metadata.csv
python src/train.py --combined --model yolo26s-seg.pt  # YOLO26s-seg -> weights/pothole_seg_best.pt
python src/train_severity.py         # RGB severity classifier -> weights/severity_best.pt
python src/evaluate.py --data data/combined/dataset.yaml --split test
python src/evaluate_severity.py      # held-out severity metrics + Spearman
python src/validate_prototype.py     # end-to-end held-out corridor sim -> runs/prototype_sim/
python -m unittest discover -s tests -v
```

### 3. Live 3D Map & White AI Studio (Phone & Webcam — Recommended)
Launch the interactive 3D map & drag-and-drop studio:
```powershell
# Localhost dashboard (or double-click launch_app.bat):
python src/app.py --open

# LAN Wi-Fi + Auto-HTTPS for real phones (prints LAN URLs and terminal QR code):
python src/app.py --host 0.0.0.0 --port 8000 --https --open
launch_app.bat --host 0.0.0.0 --port 8000 --https
```

![Live White Frosted AI Studio Dashboard](docs/img/studio_dashboard.png)

*Additional verified captures:* [3D Pydeck Columns (`map_3d_columns.png`)](docs/img/map_3d_columns.png) | [Phone HTTPS Capture (`mobile_capture.png`)](docs/img/mobile_capture.png) | [Printable Work-Order Report (`work_order_report.png`)](docs/img/work_order_report.png)

#### Input Sources & Detection Modes
1. **Phone Camera (`/mobile`):** Click **Connect Phone (QR)** on the desktop dashboard (`/`), scan the QR code, accept the self-signed SAN certificate (`data/certs/`) once, and tap **START SCAN**. Streams rear-camera frames (`800 px` wide JPEG `q=0.7`, `5–8 fps`, throttling to `2 fps` on low battery) with high-accuracy GPS (`watchPosition`), Wake Lock, and `inFlight` drop-frame guard.
   - **Tunnel alternative (no self-signed warning / restricted LAN):** keep `src/app.py` running locally on HTTP (`--port 8000`) and expose HTTPS via Cloudflare or ngrok:
     ```powershell
     cloudflared tunnel --url http://127.0.0.1:8000
     # OR:
     ngrok http 8000
     ```
2. **Whole-Window Video Upload (`Drag & Drop`):** Drag any `.mp4`/`.avi`/`.mov`/`.mkv`/`.webm` anywhere over the browser window to view **Original Input Video** side-by-side with **Real-Time AI Segmentation** and feed optional `.csv`/`.gpx` GNSS coordinates (or toggle simulated route fallback, explicitly labeled **`SIMULATED GPS`**).
3. **Laptop Webcam (`Webcam` tab):** Choose **(1)** Browser geolocation, **(2)** Click-on-map start point + **Simulated Drive** polyline at adjustable speed (`1–20 m/s`), or **(3)** Static map point. Test mode: point your webcam at `videos/sample_video.mp4` playing on screen.
4. **Detection Sensitivity Presets (Settings):** Defaults to **`High Recall (960px, Balanced)`** (`conf=0.18`, `imgsz=960`, `min_frames=2`, `ROI=15%` dashcam / `0%` webcam), with one-click switching to **`Max Sensitivity (1280px, All Tiny)`** (`conf=0.14`, `1 fr`), **`Fast Stream (640px)`**, or **`Strict`**.
5. **3D Map Controls (`/map` & Exports):** Server-side `pydeck` layers (`ColumnLayer`, 10 s pulsing `ScatterplotLayer`, `HeatmapLayer`/`HexagonLayer`, `PathLayer`, heading `IconLayer`, `P1` `TextLayer`) using token-free Carto Light/Dark styles (`MAPBOX_API_KEY` enables satellite tiles). Click any ranked table row or 3D column to fly-to the pothole and view its thumbnail (`/api/crop/<id>.jpg`). Export via **GeoJSON**, **CSV**, or **Printable Work-Order Report** (`/api/work-order.html`).

#### Headless Phone Simulator Verification
```powershell
python src/app.py --port 8000
python tools/sim_phone_client.py --url http://127.0.0.1:8000 --second-pass --conf 0.18
```

### 4. CLI Real-Time Inference on Video or Webcam
```powershell
# Default High-Recall Dashcam / Road Video (YOLO26s-seg 960px + BoT-SORT GMC):
python src/infer_video.py --source videos/sample_video.mp4 --roi-top 0.15 --no-show --name sample_demo

# Close-range road video with GNSS log:
python src/infer_video.py --source videos/my_road.mp4 --road-class highway --gps-csv videos/gps.csv --name survey1

# Live webcam:
python src/infer_video.py --source 0 --name webcam
```
Outputs under `runs/infer/<name>/`: `annotated.mp4`, `detections.csv`, `priority_report.csv`, `priority_report.geojson`, `summary.json`, `crops/`.

## Honest Limitations & Geo-Referencing Approximations
1. **Flat-ground monocular projection (`src/geo_ref.py`):** Projects distance ahead via pinhole geometry `d = h / tan(pitch + alpha)` clamped to `2–25 m`; steep hills or unknown phone tilt introduce metre-level offset — suitable for municipal maintenance triage rather than survey-grade GIS.
2. **Consumer GPS noise & heading gaps:** Rejects fixes `> 30 m` accuracy, smooths accepted points with EMA (`alpha = 0.45`), falls back to direct vehicle coordinates (`geo_quality = "low"`) when heading is unavailable below `1 m/s`, and widens the `5 m` merge radius up to `15 m` for dual low-accuracy passes.
3. **Self-signed HTTPS on LAN (`/mobile`):** Prompts a one-time security approval per mobile device unless `cloudflared`/`ngrok` or a trusted local CA (`mkcert`) is used.
4. **Night glare & licensing:** Extreme night headlamp glare or heavy wiper sweep was underrepresented in public datasets and is scoped under Phase 4 local fleet collection (`docs/ARCHITECTURE.md`); Ultralytics YOLO carries `AGPL-3.0`.

## Script Reference
| Script / Config | Purpose |
|---|---|
| `src/check_gpu.py` | Verify CUDA / PyTorch / Ultralytics |
| `src/prepare_dataset.py` | Leak-free split, YOLO layout, `dataset.yaml`, `manifest.csv` |
| `src/download_datasets.py` | Stage MWPD & VOC severity datasets |
| `src/merge_datasets.py` | Combine PothRGBD + MWPD + VOC + Roboflow polygons + negatives |
| `src/depth_analysis.py` | 3D metric plane fit, quality gates, `depth_summary.png` |
| `src/make_severity_dataset.py` | Severity crops + `metadata.csv` |
| `src/train.py` / `src/train_severity.py` | Train `YOLO26s-seg` & `YOLO26s-cls` |
| `src/evaluate.py` / `src/evaluate_severity.py` | Held-out mAP, FPS, severity confusion matrix & Spearman |
| `src/validate_prototype.py` | Synthetic held-out corridor simulation (`runs/prototype_sim/`) |
| `src/botsort_pothole.yaml` / `src/bytetrack_pothole.yaml` | Optical-flow GMC & low-threshold tracker configs |
| `src/infer_video.py` | Lossless video/webcam segmentation, tracking, severity, GeoJSON |
| `src/geo_ref.py` / `src/geo_db.py` | Pinhole geo-offset, `GpsFilter`, spatially indexed SQLite GeoDB |
| `src/ingest.py` / `src/map_layers.py` / `src/ssl_utils.py` | 1-slot session queue, server-side `pydeck` layers, SAN TLS & QR |
| `src/app.py` / `src/web_ui.html` / `src/mobile_ui.html` / `src/static/map.html` | Multi-source HTTPS/HTTP server, white frosted SPA, `/mobile`, offline `/map` |
| `tools/sim_phone_client.py` | Headless two-pass phone simulator + drop/retry verifier |
| `src/export.py` / `src/priority.py` | ONNX / TensorRT export & priority `P1/P2/P3` formula |
