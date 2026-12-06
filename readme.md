# QueueMonitoring — Intelligent Retail Queue Analytics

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
| ByteTrack | Planned multi-object tracking |
| BoT-SORT | Planned tracking comparison |
| TrackEval | Planned tracking evaluation |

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

It will be used to investigate whether domain-specific fine-tuning improves pedestrian detection in retail environments.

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

## Implementation Progress

### Phase 1 — Dataset Exploration

- [x] Download MOT17 and Retail Queue-1 datasets.
- [x] Explore dataset structures and annotation formats.
- [x] Parse MOT17 ground-truth annotations using Pandas.
- [x] Filter valid pedestrian annotations.
- [x] Calculate unique pedestrian counts.
- [x] Analyze pedestrian counts across frames.
- [x] Analyze visibility distribution and low-visibility annotations.
- [x] Explore RetailQueue dataset splits and class information.

### Phase 2 — OpenCV and NumPy

- [x] Read images as NumPy arrays.
- [x] Inspect image dimensions and pixel data types.
- [x] Convert BGR images to RGB.
- [x] Visualize images using Matplotlib.
- [x] Convert bounding-box coordinates between XYWH and XYXY formats.
- [x] Draw ground-truth pedestrian bounding boxes.
- [x] Display ground-truth tracking IDs.
- [x] Implement a reusable annotation visualization function.
- [x] Process consecutive video frames.
- [x] Generate ground-truth annotated videos.
- [x] Implement H.264 conversion for video playback compatibility.

### Phase 3 — YOLOv8 Inference

- [x] Load pretrained YOLOv8 Nano weights.
- [x] Perform single-frame pedestrian detection.
- [x] Filter predictions by person class.
- [x] Extract bounding-box coordinates and confidence scores.
- [x] Convert prediction tensors into Pandas DataFrames.
- [x] Experiment with confidence thresholds.
- [x] Compare 640 and 1280 inference resolutions.
- [x] Implement visual comparison against ground truth.
- [x] Implement multi-frame inference and video generation.
- [x] Implement preliminary counting error and latency analysis.

Multi-frame benchmark outputs require execution and verification.

### Phase 4 — Model Evaluation

- [x] Implement Intersection over Union (IoU).
- [x] Match predicted bounding boxes with ground-truth annotations.
- [x] Calculate true positives, false positives and false negatives.
- [x] Calculate precision, recall and F1-score.
- [x] Evaluate mAP@50 and mAP@50–95.
- [x] Compare performance across visibility levels.
- [x] Optimize inference parameters using validation sequences.
- [x] Evaluate the selected configuration on held-out sequences.

### Phase 5 — Transfer Learning

- [x] Inspect RetailQueue annotation quality.
- [x] Check for duplicate images and potential data leakage.
- [x] Map relevant human object classes into a unified person class.
- [x] Prepare the dataset for YOLOv8 training.
- [x] Fine-tune pretrained YOLOv8 weights.
- [x] Analyze training and validation losses.
- [x] Compare pretrained and fine-tuned model performance.
- [x] Evaluate generalization on unseen data.

### Phase 6 — Multi-Object Tracking

- [ ] Integrate ByteTrack.
- [ ] Integrate BoT-SORT.
- [ ] Maintain consistent pedestrian identities across frames.
- [ ] Extract and visualize pedestrian trajectories.
- [ ] Evaluate tracking using HOTA, IDF1 and MOTA.
- [ ] Compare identity switches and processing speed.

### Phase 7 — Robustness Engineering

- [ ] Investigate tracking failures under natural occlusion.
- [ ] Simulate temporary detection failures.
- [ ] Evaluate tracking recovery across different detection-gap durations.
- [ ] Develop short-term trajectory-based recovery logic.
- [ ] Evaluate robustness under low lighting and image blur.
- [ ] Compare standard and improved tracking configurations.

### Phase 8 — Queue Analytics

- [x] Define polygon-based queue regions.
- [x] Extract pedestrian movement speed and direction.
- [x] Implement rule-based waiting-customer and passerby classification.
- [x] Develop a temporal customer state machine.
- [x] Estimate queue length and customer waiting time.
- [x] Implement queue abandonment detection.
- [x] Validate queue logic using controlled simulated trajectories.

### Phase 9 — Portfolio and Deployment

- [x] Develop an interactive analytics dashboard (`app/dashboard.py`).
- [x] Refactor notebook experiments into reusable Python modules (`src/queue_analytics/`).
- [x] Implement unit and integration tests (`tests/`).
- [x] Implement configuration management (`configs/default.yaml`).
- [x] Add reproducible experiment configurations (`configs/experiments/`).
- [x] Containerize the application using Docker (`Dockerfile`).
- [x] Document experimental results and limitations (`docs/PHASE_8_9_REPORT.md`).
- [ ] Create a final demonstration video (script: `docs/DEMO_SCRIPT.md`).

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

### Phase 8 — Simulated Validation Results (mean of 10 seeds)

| Experiment | Outcome accuracy | Wait-time MAE (s) | Queue-length MAE |
|---|---:|---:|---:|
| Baseline | 1.000 | 0.25 | 0.026 |
| Short detection dropouts | 1.000 | 0.36 | 0.037 |
| Busy queue + noisy boxes | 1.000 | 0.31 | 0.041 |
| Stricter waiting definition (6 s) | 0.996 | 1.02 | 0.104 |
| Long detection dropouts (2.5–4 s) | 0.885 | 3.44 | 0.158 |

Validated on simulated trajectories only; no real waiting-time ground truth exists. See `docs/PHASE_8_9_REPORT.md`.

### Usage

```bash
pip install -r requirements.txt
python scripts/run_tests.py                       # or: pytest
streamlit run app/dashboard.py                    # dashboard
PYTHONPATH=src python -m queue_analytics analyze --tracks tracks.txt --config configs/default.yaml
./scripts/run_all_experiments.sh                  # reproduce all validation results
docker build -t queue-analytics . && docker run -p 8501:8501 queue-analytics
```

## Evaluation Metrics

| Component | Metrics |
|---|---|
| Object detection | Precision, recall, F1-score, mAP |
| Object tracking | HOTA, IDF1, MOTA, identity switches |
| Pedestrian counting | Mean Absolute Error (MAE) |
| Computational performance | Inference latency, FPS |
| Robustness | Performance degradation and identity recovery |

## Project Structure

```text
QueueMonitoring/
├── datasets/
│   ├── MOT17/
│   └── RetailQueue/
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_model_evaluation.ipynb
│   └── 03_transfer_learning.ipynb
├── outputs/
│   ├── ground_truth_demo.mp4
│   ├── ground_truth_h264.mp4
│   ├── resolution_comparison.png
│   ├── yolo_640.mp4
│   ├── yolo_1280.mp4
│   ├── baseline_metrics.csv
│   ├── resolution_summary.csv
│   └── baseline_count_comparison.png
├── src/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

The structure includes current and planned files.

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install numpy pandas matplotlib opencv-python scipy jupyter ipykernel pyyaml ultralytics imageio-ffmpeg
```

Download the datasets from their respective sources and place them inside the `datasets` directory.

Open the Jupyter notebook in VS Code, select the virtual environment as the kernel and execute the cells sequentially.

## Current Limitations

- RetailQueue contains only 5 static camera views; retail fine-tuning improves unseen indoor retail recall/mAP@50 but reduces cross-domain MOT17 accuracy.
- Formal tracking evaluations (ByteTrack / BoT-SORT) are pending.
- Higher inference resolutions may increase computational latency.
- Existing datasets do not provide complete retail queue membership or waiting-time annotations.
- Queue analytics will therefore be demonstrated using available footage and controlled simulated trajectories rather than validated against real-world customer waiting-time ground truth.

## Project Status

**In active development.**

Phases 1–5 (dataset exploration, OpenCV preprocessing, YOLOv8 inference, formal MOT17 evaluation, and RetailQueue transfer learning) are complete.

The next milestone is multi-object tracking (Phase 6).

## Academic Context

Developed as part of the SEA710 course at Seneca Polytechnic, Honours Bachelor of Engineering in Software Engineering.
