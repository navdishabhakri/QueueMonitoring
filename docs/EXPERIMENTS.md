# Experiments and evaluation

For installation and the professor's video demonstration, see [PROF_README.md](../PROF_README.md).

The current submission uses the supplied retail fine-tuned `best.pt` (SHA-256 `6b99db55d998d2aa8238a2efd3316ee0b3c1f873119555c2530b50f013c1def9`) and the full 299-second retail recording, with two independent lanes and buffered counter confirmation. Its fresh model comparison and demonstration limits are documented in [DEMO_SCRIPT.md](DEMO_SCRIPT.md). The historical results below are preserved.

The detection, transfer-learning, and tracking results below are the original recorded experiments. Tracking tables cover a 90-frame pilot, not complete-sequence benchmarks. The current real-video demonstration is a separate qualitative example with its own configuration and run manifest. Queue simulation results and definitions are documented in [PHASE_8_9_REPORT.md](PHASE_8_9_REPORT.md).

## Project Overview

QueueMonitoring is a computer vision and machine learning project designed to automate pedestrian detection, multi-object tracking and retail queue monitoring using surveillance footage.

The project investigates how domain-specific fine-tuning, inference parameter optimization and occlusion-aware tracking can improve pedestrian detection and tracking in crowded environments.

Rather than simply integrating existing computer vision models, the project focuses on controlled experimentation, quantitative evaluation and robustness analysis.


## Objectives

- Detect pedestrians in crowded surveillance environments.
- Investigate the impact of image resolution and confidence thresholds on detection performance.
- Fine-tune YOLOv8 using retail-specific annotated images.
- Compare ByteTrack and BoT-SORT tracking algorithms.
- Improve tracking consistency during occlusion and temporary detection failures.
- Develop trajectory-based queue monitoring and waiting-time estimation.
- Evaluate the trade-off between model performance and computational efficiency.


## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| Pandas | Dataset exploration and analysis |
| Matplotlib | Data visualization |
| YOLOv8 | Object detection |
| PyTorch | Deep learning |
| Ultralytics | Model inference and training |
| Jupyter Notebook | Experimentation and analysis |
| ByteTrack | Multi-object tracking |
| BoT-SORT | Tracking comparison with camera-motion compensation |
| TrackEval | Official MOT17 tracking evaluation |


## Datasets

### 1. MOT17

MOT17 is a multi-object tracking benchmark containing sequential pedestrian images and ground-truth annotations.

The annotations include:

- Frame number
- Tracking ID
- Bounding-box coordinates
- Bounding-box width and height
- Annotation validity
- Object class
- Visibility ratio

This dataset is used for pedestrian detection, tracking evaluation and occlusion analysis.

Dataset: https://motchallenge.net/data/MOT17/

### 2. Retail Queue-1

Retail Queue-1 is an annotated retail object detection dataset obtained from Roboflow Universe in YOLOv8 format.

The dataset contains retail-specific object classes, including customers, cashiers and owners.

It was used to investigate whether domain-specific fine-tuning improves pedestrian detection in retail environments.

Dataset: https://universe.roboflow.com/2d-floor-planner/retail-queue-1-6rdbp


## System Architecture

```text
Input Surveillance Footage
           |
           v
Image and Video Preprocessing
           |
           v
YOLOv8 Person Detection
           |
           v
Multi-Object Tracking
           |
           v
Occlusion-Aware Track Recovery
           |
           v
Trajectory and Spatial Analysis
           |
           v
Queue Monitoring and Analytics
           |
           v
Visualization and Dashboard
```


## Preliminary Experimental Results

### YOLOv8 Confidence and Resolution Comparison

The pretrained YOLOv8 Nano model was evaluated on the first frame of MOT17-02-FRCNN, containing 22 valid ground-truth pedestrians.

| Model | Image Size | Confidence | Detections | Absolute Counting Error |
|---|---:|---:|---:|---:|
| YOLOv8n | 640 | 0.25 | 7 | 15 |
| YOLOv8n | 1280 | 0.25 | 15 | 7 |
| YOLOv8n | 640 | 0.10 | 22 | 0 |
| YOLOv8n | 1280 | 0.10 | 26 | 4 |
| YOLOv8n | 640 | 0.15 | 12 | 10 |
| YOLOv8n | 1280 | 0.15 | 19 | 3 |

### Preliminary Observations

- Increasing inference resolution from 640 to 1280 increased the number of pedestrian detections.
- Lowering the confidence threshold increased the number of retained predictions.
- At a confidence threshold of 0.15, increasing the resolution reduced the absolute counting error from 10 to 3, representing a 70% reduction on the examined frame.
- Several apparent corresponding detections received higher confidence scores at 1280 resolution.
- Excessively low confidence thresholds may introduce false-positive detections.

A provisional confidence threshold of 0.15 has been selected for further experimentation.

### Phase 4 — MOT17 Formal Evaluation

Pretrained YOLOv8n was tuned on validation sequences (`MOT17-02`, `MOT17-05`, `MOT17-09`, `MOT17-10`, every 10th frame), selecting `imgsz=1280, conf=0.25` (val Precision `0.7403`, Recall `0.5064`, F1 `0.6014`, mAP@50 `0.5602`, mAP@50–95 `0.2986`). Validation recall scaled with visibility from `0.151` (`0.00–0.25`) to `0.820` (`0.75–1.00`).

Held-out evaluation (`imgsz=1280, conf=0.25`):

| Sequence | Precision | Recall | F1 | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|---:|
| MOT17-04-FRCNN | 0.8666 | 0.5671 | 0.6856 | 0.6319 | 0.3583 |
| MOT17-11-FRCNN | 0.7222 | 0.6505 | 0.6844 | 0.6681 | 0.4576 |
| MOT17-13-FRCNN | 0.8631 | 0.4787 | 0.6158 | 0.6274 | 0.2911 |
| **OVERALL** | **0.8394** | **0.5635** | **0.6743** | **0.6306** | **0.3601** |

### Phase 5 — RetailQueue Transfer Learning

RetailQueue contained mixed box (`803`) and polygon (`1649`) labels across `5` static camera views leaked across the original splits. After converting human classes (`cashier`, `customer`, `owner`) to a single `person` box class, deduplicating (`556 -> 371`), and splitting strictly by camera cluster (`train: C2, C3, C4`; `val: C0`; `test: C1`), YOLOv8n was fine-tuned with a frozen backbone (`freeze=10`, early-stopped at epoch 9):

| Dataset | Model | Precision | Recall | F1 | mAP@50 | mAP@50–95 |
|---|---|---:|---:|---:|---:|---:|
| RetailQueue Val (Camera C0) | Pretrained YOLOv8n | 0.6002 | 0.4367 | 0.5055 | 0.3826 | 0.1192 |
| RetailQueue Val (Camera C0) | Fine-tuned YOLOv8n | 0.7147 | 0.6900 | 0.7021 | 0.7032 | 0.2258 |
| RetailQueue Unseen Test (Camera C1) | Pretrained YOLOv8n | 0.7582 | 0.6984 | 0.7271 | 0.7003 | 0.3181 |
| RetailQueue Unseen Test (Camera C1) | Fine-tuned YOLOv8n | 0.7785 | 0.7605 | 0.7694 | 0.7155 | 0.3020 |
| MOT17 Unseen Held-Out | Pretrained YOLOv8n | 0.8437 | 0.5614 | 0.6742 | 0.6310 | 0.3603 |
| MOT17 Unseen Held-Out | Fine-tuned YOLOv8n | 0.6468 | 0.4296 | 0.5163 | 0.4284 | 0.2036 |

### Phases 6 and 7 — Tracking and Robustness Pilot

The first 90 consecutive frames of `MOT17-02-FRCNN` were processed with pretrained YOLOv8n at `imgsz=640`, detector confidence `0.01`, and fixed tracker thresholds. These are execution pilots, separate from the complete-sequence, 1280-resolution configurations.

| Tracker | HOTA | IDF1 | MOTA | Identity Switches |
|---|---:|---:|---:|---:|
| ByteTrack | 0.3522 | 0.3388 | 0.1531 | 6 |
| BoT-SORT (without appearance ReID) | 0.3610 | 0.3518 | 0.1471 | 5 |

Phase 7 ran 42 comparisons: two trackers, three variants, and seven scenarios (clean, detection gaps of 1/5/15/30 frames, intensity scaling to 0.4, and 9×9 Gaussian blur). Longer native buffers and trajectory recovery had mixed effects. Recovery did not improve the pilot's 30-frame-gap same-identity recovery rate: ByteTrack preserved 2 of 6 eligible identities and BoT-SORT preserved 2 of 5 across all three variants. Only one natural occlusion event per configuration had a pre-occlusion match, so natural-occlusion recovery rates have very limited support.

Results: [Phase 6 metrics](../outputs/phase6_smoke/tracking_metrics.csv), [Phase 7 metrics](../outputs/phase7_smoke/tracking_metrics.csv), [recovery event summary](../outputs/phase7_smoke/recovery_summary.csv), and [robustness comparison](../outputs/phase7_smoke/robustness_comparison.png).


## Evaluation Metrics

| Component | Metrics |
|---|---|
| Object detection | Precision, recall, F1-score, mAP |
| Object tracking | HOTA, IDF1, MOTA, identity switches |
| Pedestrian counting | Mean Absolute Error (MAE) |
| Computational performance | Inference latency, FPS |
| Robustness | Performance degradation and identity recovery |


## Current Limitations

- RetailQueue contains only 5 static camera views; retail fine-tuning improves unseen indoor retail recall/mAP@50 but reduces cross-domain MOT17 accuracy.
- Complete-sequence validation and held-out tracking evaluations are pending; checked-in tracking results cover a 90-frame pilot only.
- Trajectory stitching can merge nearby people or fail after camera motion and direction changes; the pilot shows mixed effects.
- Synthetic global detection outages, darkness, and Gaussian blur do not reproduce every real-world occlusion or lighting condition.
- Higher inference resolutions may increase computational latency.
- Existing datasets do not provide complete retail queue membership or waiting-time annotations.
- Queue analytics are demonstrated on the checkout sample and evaluated on controlled simulated trajectories; real customer waiting-time accuracy is not established.


## Academic Context

Developed as part of the SEA710 course at Seneca Polytechnic, Honours Bachelor of Engineering in Software Engineering.

## Reproduce additional experiments

From the project root, use the virtual-environment Python shown in the main README.

```powershell
# Recorded tracking pilot (the full datasets are required).
.\.venv\Scripts\python.exe -m queue_monitoring.experiments --config configs/phase6.json --sequences MOT17-02-FRCNN --max-frames 90 --imgsz 640 --output outputs/reproduced_phase6
.\.venv\Scripts\python.exe -m queue_monitoring.experiments --config configs/phase7.json --sequences MOT17-02-FRCNN --max-frames 90 --imgsz 640 --output outputs/reproduced_phase7

# One held-out queue simulation; remaining conditions are in configs/experiments/.
.\.venv\Scripts\python.exe -m queue_analytics experiment --config configs/experiments/heldout_baseline.yaml --out outputs/reproduced_queue --figures

# Optional simulation dashboard.
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py

# Dataset exploration, detection evaluation, and retail training notebooks.
.\.venv\Scripts\python.exe -m jupyter notebook
```

MOT17: download the dataset from <https://motchallenge.net/data/MOT17/> and use `datasets/MOT17/train/`. Use one detector-suffix copy per scene; the experiments use FRCNN directories. Retail Queue-1 version 7: <https://universe.roboflow.com/2d-floor-planner/retail-queue-1-6rdbp>; place its images, labels, and `data.yaml` under `datasets/RetailQueue/`. Dataset metadata is retained in the submission archive, but the large raw datasets are omitted from that archive. They are not needed for the video demo.

The uploaded fine-tuned `best.pt` is included and is now the default for the retail demo. It loads under the pinned runtime. The transfer notebook's stored outputs record Ultralytics 8.4.220, while the packaged runtime pins 8.3.253. Historical numbers are preserved; fresh measurements on a rebuilt 48-image camera sample are recorded separately in `outputs/checkpoint_comparison/`.

The optional Docker image runs the Streamlit analytics dashboard, not the desktop popup. Its lightweight test command is `python scripts/run_tests.py --ignore=tests/test_tracking.py`; the complete tracking suite requires the full installation. A Docker build is not part of the verified Windows demo.

## Sample-video attribution

The current demo uses the full `cr.mp4` recording from Srijan-Singh-2503/queue-monitoring-system, revision `1f6daafdd8eb8adfe60dc7d256c3247d298f9879`. Exact source URLs and SHA-256 are in `datasets/demo/source.json` and the video module. A separate footage licence is not established. The earlier 11-second sample used the same camera and is no longer the active demo.

## Final verification

Earlier clean-install verification covered the initial short demo and its 70 tests. The current two-lane implementation passes 82 tests and six unittest subtests, including boundary jitter, counter confirmation and exit grace, independent lanes, confidence filtering, rendering, and saved playback. The full extended recording was processed with the uploaded model: all 4,485 frames are preserved at 15 FPS. It produces five inferred counter visits, with no claim that those counts or observed waits are ground-truth accurate. The submission includes the selected raw video, checkpoint, and annotated result for offline replay after dependency installation.

## AI assistance acknowledgement

OpenAI ChatGPT/Codex assisted with the real-video command and popup workflow, queue/input-validation fixes, regression tests, dependency and packaging cleanup, README and documentation edits, and the report draft and figures. These additions build on the group's existing notebooks, detector/tracker experiments, and queue implementation. Any earlier AI assistance in the original project should also be identified in the group's final report.
