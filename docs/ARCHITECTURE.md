# Solution Architecture, Technical Deep Dive, Feasibility & Validation

**Problem Statement:** Post-monsoon road damage (potholes, raveling craters, water-filled depressions) causes severe road-safety hazards and recurring vehicle repair costs.  
**Business Outcome:** **Safe journeys for people** by turning ordinary dashcams, inspection phones, and road videos into an automated, severity-ranked (`P1 / P2 / P3`), spatially deduplicated **repair prioritization queue and live 3D GIS map**.

---

## 1. Problem Understanding & Stakeholder Pain Points

| Stakeholder | Concrete Monsoon Pain Points | How This System Resolves It |
|---|---|---|
| **Commuters & Two-Wheeler Riders** | Water-filled potholes mask depth at night or in glare, causing abrupt braking, rim impacts, loss of control, and rear-end swerving collisions. | Surfaces **severity-ranked (`P1 >= 70`)** deep/wide arterial hazards within seconds so dangerous corridors are repaired before crashes happen. |
| **Vehicle & Fleet Owners** | Tire blowouts, bent rims, broken struts/tie-rods, suspension wear, and corridor congestion inflate household and logistics operating costs. | Accelerates proactive patching of high-exposure commuter routes and supplies visual crop + coordinate evidence. |
| **Municipal PWD / Highway Engineers** | Manual drives miss defects (~50% manual consistency) or double-count across passes; reactive hotlines mix minor lanes ahead of critical arterials and lack geo-tagged work orders. | Automates polygon segmentation, cross-pass spatial merging (`5 m` radius), exposure weighting, and one-click **GeoJSON / CSV / Printable Work-Order** dispatch. |

---

## 2. End-to-End Solution Architecture & Data Flow

### System Block Diagram (Training + Live Edge Studio + Municipal Work Orders)

```mermaid
flowchart LR
  subgraph Sources["1. Four Live & Offline Input Sources"]
    PH["Mobile Phone (/mobile HTTPS + QR)<br/>800 px JPEG (5-8 fps) + GPS + Wake Lock"]
    WC["Laptop Webcam (:0)<br/>Browser GPS / Drawn Route SIMULATED / Static"]
    VID["Video Upload (.mp4/.mov + GNSS CSV/GPX)<br/>Whole-window Drag & Drop Studio"]
    SCR["Verification Simulator / Screen Test<br/>sim_phone_client.py or Webcam-on-Screen"]
  end

  subgraph Core["2. Single-GPU Inference & Geo Pipeline (src/app.py + src/ingest.py)"]
    Q["Per-Session 1-Slot Frame Queue<br/>(drops stale frames cleanly)"] --> DET["YOLO26s-seg Prediction (960 px default)<br/>conf=0.18, iou=0.55, ROI 15%/0%"]
    DET --> TRK["BoT-SORT + Optical-Flow GMC<br/>(src/botsort_pothole.yaml)<br/>Lossless visual draw + per-session isolated IDs"]
    TRK --> SEV["YOLO26s-cls Severity Voting<br/>(224x224 crops + 25% margin -> low/med/high)"]
    SEV --> PRI["Priority Engine (src/priority.py)<br/>Score 0-100 -> P1 (>=70) / P2 (>=45) / P3"]
    PRI --> GEO["Pinhole Flat-Ground Offset (src/geo_ref.py)<br/>d = h / tan(pitch + alpha) clamped 2-25 m<br/>acc <= 30 m gate + EMA smoothing"]
  end

  subgraph Persist["3. Spatially Indexed GeoDB & 3D Map"]
    GEO --> DB["SQLite Spatial GeoDB (src/geo_db.py)<br/>Grid-cell index, 5 m accuracy-weighted merge,<br/>report_id idempotency, ~12 KB crops only"]
    DB --> PYD["Server-Side Pydeck Layers (src/map_layers.py)<br/>ColumnLayer, Pulse Scatter, Heatmap/Hex,<br/>Vehicle Path, Heading Icon, P1 Text"]
    PYD --> UI["White Frosted AI Studio (src/web_ui.html)<br/>Side-by-Side Input/Output + Ranked DB + /map"]
    DB --> EXP["Work-Order Exports:<br/>/api/work-order.html, .geojson, .csv, crops"]
  end

  subgraph Train["4. Offline Depth-Teacher Training (RGB-D Only Here)"]
    RGBD["PothRGBD (1,000 RGB + Depth .npy)"] --> SPLIT["Leak-Free Session & 15s-Buffer Split"]
    SPLIT --> D3D["3D Metric IRLS Road-Plane Fit (3.7 mm RMSE)<br/>Depth Tertiles: low < 24.0 <= med < 39.1 mm <= high"]
    D3D --> TRAINCLS["Train YOLO26s-cls (erasing=0.0 preserves shadow depth cues)"]
    MULTI["Merged Multi-Weather Data (4,623 train imgs:<br/>PothRGBD + MWPD + VOC + Roboflow Polygons)"] --> TRAINSEG["Train YOLO26s-seg"]
  end

  PH --> Q
  WC --> DET
  VID --> DET
  SCR --> Q
  TRAINSEG -. "weights/pothole_seg_best.pt" .-> DET
  TRAINCLS -. "weights/severity_best.pt" .-> SEV
```

### Live Frame-to-Map Sequence & State Isolation

```mermaid
sequenceDiagram
  autonumber
  participant Cam as Phone / Video Source
  participant Srv as ThreadingHTTPServer (app.py)
  participant GPU as Single GPU Worker (infer_video / ingest)
  participant DB as SQLite GeoDB (geo_db.py)
  participant Map as Browser (/map + web_ui.html)

  Cam->>Srv: POST /api/ingest/{sid} (JPEG + X-Lat/Lon/Acc/Heading)
  Srv->>GPU: Enqueue into 1-slot session buffer (evict unpicked frame)
  GPU->>GPU: Swap in session BoT-SORT state -> YOLO26s-seg (960 px) -> BoT-SORT update
  GPU->>GPU: Draw ALL detections visibly; vote YOLO26s-cls on tracked IDs
  GPU->>DB: Project pothole coord (d=h/tan(a)), merge within 5 m, bump rev
  Srv-->>Cam: 200 JSON (X-Proc-Ms, FPS, detections, dropped count)
  Map->>Srv: GET /api/map/state?rev=n (1 Hz while tab visible)
  Srv-->>Map: 204 Not Modified OR Pydeck JSON + KPIs -> setProps (preserves camera)
```

---

## 3. Technical Knowledge & Deep-Dive Engineering Decisions

1. **Cross-Modal 3D Depth-Teacher Distillation (`src/depth_analysis.py`, `src/train_severity.py`):**
   - Depth sensors (`RealSense D415`) are restricted to **offline training**; field cameras run purely on RGB + GNSS.
   - Masks surrounding asphalt in a morphological annulus (`gap = 6 px`, `ring = 30 px`, excluding adjacent potholes), discards `uint16` sentinels (`0` / `>= 65535`) and range outliers (`< 200 mm` or `> 4000 mm`), back-projects into 3D metric coordinates `(X, Y, Z)`, and fits $Z = aX + bY + c$ via 4-iteration IRLS (`k = 2.5 sigma`). This reduces tilted handheld road-plane RMSE down to a **3.7 mm median noise floor** across **1,050 clean potholes**.
   - Classifier training explicitly disables random erasing (`erasing=0.0`, `auto_augment=None`) because dark interior shadow gradients correlate directly with pothole depth (boosting held-out ordinal Spearman correlation to **0.620** and within-1-tier accuracy to **96.4%**, limiting critical `high -> low` safety misses to **5.3%**).
2. **Leak-Free Multi-Dataset Segmentation (`src/prepare_dataset.py`, `src/merge_datasets.py`):**
   - Burst frames separated by seconds cause severe optimistic leakage under naive random splits. `prepare_dataset.py` holds out an entire session day (`2025-02-27`, `232` images) untouched for testing and enforces a **>= 15 s temporal exclusion buffer** (`18 s` actual minimum) between train and validation blocks.
   - `merge_datasets.py` combines **4,623 training images** (`MWPD 2,730 + Roboflow polygon seg 720 + PothRGBD 636 + Pascal VOC 537`), converting box-only labels cleanly into 4-point polygons so `YOLO26s-seg` generalizes across dry daylight, rain reflections, puddles, muddy unpaved roads, and dashcam angles without catastrophic forgetting.
3. **Lossless Visual Detection + Optical-Flow BoT-SORT (`src/infer_video.py`, `src/botsort_pothole.yaml`):**
   - Standard Ultralytics `seg.track()` slices `predictor.results[i] = result[idx]`, hiding new frame-1 detections (`is_activated == False`) and unmatched fast/low-IoU potholes (~33–35% of true raw predictions), while built-in `bytetrack.yaml` hardcodes a `0.25` minimum track threshold.
   - `PotholeSystem._detect_and_track()` splits prediction (`YOLO.predict` at `960 px`, `conf=0.18`) from BoT-SORT (`gmc_method: sparseOptFlow`, `track_high_thresh=0.14`, `match_thresh=0.85`): **100% of detected polygons render visually on frame 1**, while confirmed persistent `track_id`s (`min_frames=2`) feed the GeoDB cleanly without duplicate-ID inflation.
   - Per-session `tracker_state` + `BaseTrack._count` swapping in `src/ingest.py` guarantees concurrent phones/sessions never collide on track IDs.
4. **Monocular Geo-Projection, Filtering & Priority Model (`src/geo_ref.py`, `src/geo_db.py`, `src/priority.py`):**
   - Discards fixes with horizontal accuracy `> 30 m`; applies EMA smoothing (`alpha = 0.45`). Uses device heading or movement bearing above `1.0 m/s` (marking missing heading as `geo_quality = "low"`).
   - Projects distance ahead along heading using pinhole flat-ground geometry: $d = \text{clamp}\!\left(\frac{h}{\tan(\text{pitch} + \alpha)},\, 2\text{ m},\, 25\text{ m}\right)$.
   - Spatially merges cross-pass observations within `MERGE_RADIUS_M = 5.0 m` (auto-widened up to `15 m` when both fixes have accuracy `> 12 m`) via accuracy-weighted running means and grid-cell indexing in SQLite (`data/geo/potholes.sqlite`), keeping idempotent `report_id = "{session_id}:{track_id}"`.
   - Computes transparent maintenance risk scores (`0–100`):
     $$\text{Priority} = 100 \times \left(0.45 \cdot \text{Severity} + 0.20 \cdot \text{Size} + 0.15 \cdot \text{Confidence} + 0.20 \cdot \text{Exposure}\right)$$
     Bands: **`P1 >= 70`** (24–48 h urgent repair), **`P2 >= 45`** (scheduled maintenance), **`P3 < 45`** (routine monitoring).

---

## 4. Interfaces, Software Stack & Hardware Selection

### Implemented Interfaces & Schema
| Interface | Method / Endpoint | Schema / Headers |
|---|---|---|
| Desktop Studio / Mobile / Map UI | `GET /`, `/mobile`, `/map`, `/static/hero-bg.webp`, `/static/vendor/deck-bundle.js` | White frosted glass SPA (`web_ui.html`), HTTPS rear-camera capture (`mobile_ui.html`), offline `pydeck` WebGL bundle (`map.html?theme=light\|dark\|satellite`) |
| Live Mobile Frame Ingest | `POST /api/ingest/<session_id>` | JPEG body + `X-Lat`, `X-Lon`, `X-Acc`, `X-Heading`, `X-Speed`, `X-Ts`, `X-Conf`, `X-Imgsz`, `X-Min-Frames`, `X-Preset`, `X-Road-Class` -> returns `X-Proc-Ms`, `X-Dropped` |
| Video & Preset Jobs | `POST /api/upload`, `POST /api/start`, `POST /api/stop/<id>`, `POST /api/route-upload` | Raw binary video upload, sample/prototype/webcam start, GPX/CSV route staging (`SIMULATED GPS` flagged clearly when synthetic) |
| Live Streams & Media | `GET /stream/<id>`, `GET /api/source-video/<key>`, `GET /api/crop/<pothole_id>.jpg` | `multipart/x-mixed-replace` annotated MJPEG, byte-range `206` original source `<video>`, ~12 KB pothole thumbnail crops (optional `privacy_blur`) |
| 3D Map & Geo Exports | `GET /api/map/state?rev=<n>`, `/api/potholes.geojson`, `/api/potholes.csv`, `/api/work-order.html`, `DELETE /api/potholes?confirm=true` | Revision-gated `204`/`200` `pydeck` JSON spec, RFC 7946 GeoJSON, ranked CSV, printable PWD HTML work-order sheet |
| Persistence Schema | SQLite (`data/geo/potholes.sqlite`, `GeoRepository` swappable to PostGIS) | Tables: `sessions`, `potholes` (grid-cell indexed `lat`/`lon`, voted `severity`, `score`, `band`, `obs_count`, `geo_quality`, `best_crop_path`, `source_session_ids`), `observations`, `vehicle_trail` |

### Hardware & Deployment Tier Selection
| Deployment Tier | Sensor & Hardware Stack | Per-Vehicle Hardware BOM | Performance / Constraints |
|---|---|---|---|
| **Tier A — Zero-CapEx Patrol / Phone Pilot (Implemented)** | Existing Android/iOS smartphone (`getUserMedia` + `watchPosition` on `/mobile` HTTPS) streaming to central GPU workstation (`RTX 2050+`) | **$0 extra** (existing phone + mount; workstation ~$700 one-time) | **~87 ms** E2E latency over LAN/LTE (`521.6 MB/h` active upload; **`31.4 MB/h`** synced reports + crops only); depends on cellular coverage |
| **Tier B — Rugged Municipal Vehicle Kit (Field Fleet Target)** | NVIDIA Jetson Orin Nano (`8 GB`, TensorRT FP16 via `src/export.py`) + 1080p HDR wide-angle dashcam + USB 10 Hz NMEA GNSS puck + 12V DC buck converter | **~$400 – $650 / vehicle** | Offline onboard processing regardless of cell dead-zones; syncs only **~31 MB/h** GeoJSON/crops to central PostGIS when connected |
| **Tier C — Offline Calibration / Training Bench (Implemented)** | Intel RealSense D415 RGB-D + Windows/Linux RTX GPU (`>= 4 GB VRAM`) | **~$350** sensor (shared across entire fleet engineering team) | Captures new local monsoon/asphalt ground-truth depth distributions when adding new road surfaces |

---

## 5. Feasibility, Resource Sizing & Implementation Roadmap

### Roadmap Status (Completed vs. Production Rollout)

| Phase | Deliverables & Engineering Effort | Status | Resource / Risk Notes |
|---|---|---|---|
| **Phase 1 — Leak-Free RGB-D Teacher & Core AI** *(2 eng-weeks)* | `prepare_dataset.py`, 3D IRLS depth fitting (`1,050` potholes), `YOLO26s-seg` + `YOLO26s-cls` severity distillation, `priority.py` | **Completed** | Runs cleanly on 4 GB VRAM (`RTX 2050`); depth sensor needed only here |
| **Phase 2 — Multi-Weather Generalization & Tracking** *(2 eng-weeks)* | Merged `4,623` multi-weather/polygon images, BoT-SORT optical-flow GMC, lossless detection rendering (`58` potholes on wet dashcam) | **Completed** | Zero external API dependencies; pure PyTorch + Ultralytics CUDA |
| **Phase 3 — Live 3D Map, Mobile HTTPS & White AI Studio** *(2 eng-weeks)* | Spatial SQLite GeoDB (`5 m` merge), server `pydeck` 3D map, `/mobile` SAN TLS + QR + Wake Lock, side-by-side white frosted SPA, printable Work-Order HTML | **Completed** | Pure stdlib HTTP/TLS server; `cloudflared`/`ngrok` fallback documented for phones |
| **Phase 4 — Edge Vehicle Packaging & Local Monsoon Calibration** *(3–4 weeks, 2 eng)* | Collect 5–10 h local night/heavy-rain windshield video (`2,000` frames + negatives), TensorRT `.engine` FP16 packaging on Jetson Orin Nano | Planned Field Pilot | Mitigates wiper occlusion, headlight glare, and local aggregate color shift |
| **Phase 5 — Municipal PostGIS + PWD Calibration Audit** *(4–6 weeks, 2 eng + PWD)* | Swap `GeoRepository` from SQLite to PostgreSQL/PostGIS HA, blind-rank 30–50 field potholes with civil engineers, resolve `AGPL-3.0` commercial license | Planned Municipal Rollout | Target blind-ranking Spearman `rho >= 0.80` with civil engineering team |

### Operational Practicality & Risk Mitigation
- **Bandwidth Efficiency:** Streaming only confirmed deduplicated crops (~12 KB) + metadata consumes **`~31.4 MB/h`**, saving **97.7% bandwidth** compared to raw 6 Mbps dashcam video (`1,375 MB/h`), making standard 4G municipal SIM plans viable.
- **Privacy Compliance:** Built-in `privacy_blur` flag allows automatic blurring on saved crop thumbnails when people or license plates appear in frame; raw video frames from live mobile ingest are never stored to disk.
- **Licensing Governance:** Ultralytics YOLO is licensed `AGPL-3.0`; before proprietary commercial SaaS distribution, obtain an Ultralytics Enterprise license or deploy exported ONNX weights (`src/export.py --format onnx`) via an Apache/MIT runtime.

---

## 6. Performance Metrics & Multi-Stage Validation Strategy

### Business KPIs & Technical Benchmarks (All Measured on Current Checkpoints & Code)

| Domain / Metric | Business Outcome Link | Verified Current Measurement | Target / Acceptance Gate | Verification Method |
|---|---|---|---|---|
| **Multi-Weather Segmentation (`YOLO26s-seg`)** | Fewer missed hazards across rain, puddles, shadows & dashcam angles | **Box mAP50 `0.845`** (`P=0.829, R=0.777, F1=0.802`); **Mask mAP50 `0.841`** (`mAP50-95 = 0.511`); **`36.2 FPS` (`27.6 ms`)** | `>= 0.80` Box/Mask mAP50, `>= 20 FPS` | `src/evaluate.py --data data/combined/dataset.yaml --split test` (`n=402` imgs, `694` potholes) |
| **RGB Severity Distillation (`YOLO26s-cls`)** | Prevents deep structural craters from being misrouted as low-priority | **Within-1 `96.37%`**, **Top-1 `61.45%`**, **`high->low` miss rate `5.30%`**, **Spearman `rho = 0.6198`** (`n=238`) | Within-1 `>= 90%`, `high->low <= 10%` | `src/evaluate_severity.py` (`n=358` held-out test crops) |
| **Corridor Tracking Simulation** | Continuous tracking without double-counting along a drive | **`100%` (12/12) recall**, **`1.33` IDs/pothole**, **Voted Sev `75.0%`** (`91.7%` within-1), **Priority Spearman `0.7672`**, **`25.1 FPS` E2E** | Recall `>= 95%`, Spearman `>= 0.75` | `src/validate_prototype.py` on held-out `2025-02-27` corridor |
| **Unseen Wet-Road Dashcam Stress Test** | Real-world flooded pothole recall without GPU stall | **58 confirmed potholes** (`30 P1, 18 P2, 10 P3`) on `sample_video.mp4` (`17.0 FPS` at `960 px`; `22.6–25.1 FPS` active road) | Real-time processing & high recall | `src/infer_video.py --source videos/sample_video.mp4` (`375` frames) |
| **Live 2-Pass Phone Ingest & Geo-Dedupe** | Sub-second hazard map refresh & multi-pass deduplication | **`87.0 ms` mean E2E (`99.4 ms` p95)** at **`5.6 FPS`**; **`71` obs -> `18` unique (`53` merged, `74.6%` dedupe)** over `0.284 km` | `<= 1,500 ms` map latency; auto mid-run reconnect | `tools/sim_phone_client.py --second-pass --conf 0.18` (with injected drop recovery) |
| **5,000-Pothole 3D Map Scalability** | Responsive city-ward triage without browser freeze | SQLite grid lookup **`0.02 ms`**, full query **`78.3 ms`**, `pydeck` JSON build **`362.9 ms`** | Interactive `>= 60 fps` WebGL viewport | `tests/test_benchmark_phase5.py` + Playwright headless Chrome (`0` page errors) |
| **Regression & Integrity Coverage** | Safe iterative updates without breaking APIs or DB invariants | **`31 / 31` tests passing** (`14.09 s`) | `100%` passing after every edit | `python -m unittest discover -s tests -v` |

### 4-Layer Validation Pyramid
1. **Layer 1 — Unit & Contract Tests (`tests/`):** Deterministic verification of 3D IRLS tilted-plane math (`<= 1e-6` plane recovery under `65535` sentinels), `priority_score` clamping/bands, `geo_ref` accuracy gating (`> 30 m`), `geo_db` `5 m` vs `20 m` merge/non-merge & idempotent `report_id`, 1-slot queue stale eviction, TLS certs, and HTTP `/api/*` endpoints.
2. **Layer 2 — Synthetic Prototype Corridor Simulation (`src/validate_prototype.py`):** Evaluates end-to-end tracking, severity voting, GPS interpolation, and priority rank correlation strictly against untouched held-out depth measurements.
3. **Layer 3 — Headless Dual-Pass Mobile & Browser WebGL E2E (`tools/sim_phone_client.py` + Playwright):** Validates dropped-frame backpressure, mid-run connection drop recovery, cross-pass `5 m` spatial deduplication, side-by-side `<video>`/MJPEG rendering, whole-window drag-and-drop, and `pydeck` 3D camera preservation across live updates (`0` JS console errors).
4. **Layer 4 — Next Milestone: Field PWD Audit:** Drive a 5 km urban+rural monsoon corridor twice, compare automated `P1/P2/P3` queues against blind rankings by 2 civil engineers (target Spearman `rho >= 0.80`), and verify missed/duplicate rates under day, dusk, and wet pavement.
