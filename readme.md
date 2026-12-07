# QueueMonitoring — Intelligent Retail Queue Analytics

## Run the checkout video demo (Windows)

After installing `requirements.txt` into `.venv`, run this from the repository root:

```powershell
.\.venv\Scripts\python.exe -m queue_analytics video
```

The command downloads a verified checkout sample and YOLOv8n weights if missing,
detects and tracks people, analyses the configured checkout lane, and opens the
actual footage with boxes, IDs, waiting timers, queue length and outcome statistics.
Press **Space** to pause/resume, **R** to replay, or **Q/Esc** to close. The last
frame stays open so the results can be inspected. Repeat runs reuse verified tracks.

The first run analyses the recording before playback. Statistics use the project's
offline queue rules; service is inferred from time at the counter, and waiting times
cover the observed portion of the clip. The sample is approximately **11 seconds,
1280×720, 15 FPS**, focused on register 2. It uses the standard **3-second minimum
wait**, with detector NMS IoU 0.5 to suppress duplicate boxes on the partially
occluded customer. It illustrates a customer waiting and
moving to the counter; it is not a benchmark or an abandonment test.

Source: [Retail.mp4, uploaded by Obinna Iheanachor](https://github.com/ObinnaIheanachor/Smart-Queue-Monitoring-System/blob/47885fe20ca923c938053e6cb27f3280f0d31853/original_videos/Retail.mp4),
also linked by [Roboflow's retail queue tutorial](https://roboflow.com/blog/monitor-retail-queues).
The upstream repository labels its software MIT; a separate footage licence is not
stated. The download source, revision and SHA-256 are retained in `datasets/demo/source.json`.

Outputs are saved under `outputs/video_demo/`: `annotated.mp4`, `tracks.csv`,
`customer_records.csv`, `queue_timeline.csv`, `summary.json`, and the run manifest.
Use `--no-window` to generate the files without opening a desktop window. To force
new detection/tracking, use `--force`.

For another video, supply its path and redraw its queue/service regions in a
separate configuration; the sample's regions are camera-specific:

```powershell
.\.venv\Scripts\python.exe -m queue_analytics video --video path\to\video.mp4 --config configs\your_camera.yaml
```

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

- [x] Integrate ByteTrack.
- [x] Integrate BoT-SORT.
- [x] Maintain pedestrian identities across consecutive frames.
- [x] Extract and visualize pedestrian trajectories.
- [x] Evaluate tracking using HOTA, IDF1 and MOTA.
- [x] Compare identity switches and processing speed.

### Phase 7 — Robustness Engineering

- [x] Investigate tracking failures under natural occlusion.
- [x] Simulate temporary detection failures.
- [x] Evaluate tracking recovery across different detection-gap durations.
- [x] Develop short-term trajectory-based recovery logic.
- [x] Evaluate robustness under low lighting and image blur.
- [x] Compare standard, buffered-only and trajectory-recovery configurations.

Phases 6 and 7 are implemented and verified on a 90-frame MOT17 pilot. Complete validation and held-out tracking benchmarks remain pending; the pilot does not establish general performance or robustness gains.

### Phase 8 — Queue Analytics

- [ ] Define polygon-based queue regions.
- [ ] Extract pedestrian movement speed and direction.
- [ ] Implement rule-based waiting-customer and passerby classification.
- [ ] Develop a temporal customer state machine.
- [ ] Estimate queue length and customer waiting time.
- [ ] Implement queue abandonment detection.
- [ ] Validate queue logic using controlled simulated trajectories.

### Phase 9 — Portfolio and Deployment

- [ ] Develop an interactive analytics dashboard.
- [ ] Refactor notebook experiments into reusable Python modules.
- [ ] Implement unit and integration tests.
- [ ] Implement configuration management.
- [ ] Add reproducible experiment configurations.
- [ ] Containerize the application using Docker.
- [ ] Document experimental results and limitations.
- [ ] Create a final demonstration video.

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

Results: [Phase 6 metrics](outputs/phase6_smoke/tracking_metrics.csv), [Phase 7 metrics](outputs/phase7_smoke/tracking_metrics.csv), [recovery event summary](outputs/phase7_smoke/recovery_summary.csv), and [robustness comparison](outputs/phase7_smoke/robustness_comparison.png).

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
│   ├── 03_transfer_learning.ipynb
│   ├── 04_multi_object_tracking.ipynb
│   └── 05_robustness_engineering.ipynb
├── outputs/
│   ├── ground_truth_demo.mp4
│   ├── ground_truth_h264.mp4
│   ├── resolution_comparison.png
│   ├── yolo_640.mp4
│   ├── yolo_1280.mp4
│   ├── baseline_metrics.csv
│   ├── resolution_summary.csv
│   └── baseline_count_comparison.png
├── configs/                   # Tracker YAMLs and phase 6/7 experiment JSON
├── src/queue_monitoring/      # Tracking, recovery, evaluation, and visualization
├── tests/                    # Behavioral and real-tracker integration checks
├── pyproject.toml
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

Install the project and notebook dependencies (Python 3.10 or newer):

```bash
python -m pip install -r requirements.txt
```

Download the datasets from their respective sources and place them inside the `datasets` directory.

Open the Jupyter notebook in VS Code, select the virtual environment as the kernel and execute the cells sequentially.

On Windows, create the environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Install the PyTorch build appropriate for your CPU or CUDA environment before installing the project when a specific build is needed. The first experiment downloads `yolov8n.pt` unless those weights already exist in the repository root.

### Run Phases 6 and 7

The notebooks [04_multi_object_tracking.ipynb](notebooks/04_multi_object_tracking.ipynb) and [05_robustness_engineering.ipynb](notebooks/05_robustness_engineering.ipynb) explain the protocol and inspect exported results. The same experiments run from the repository root:

```bash
python -m queue_monitoring.experiments --config configs/phase6.json
python -m queue_monitoring.experiments --config configs/phase7.json
```

The default configurations process complete validation sequences (02, 05, 09, 10) at resolution 1280. To reproduce the checked-in pilots:

```bash
python -m queue_monitoring.experiments --config configs/phase6.json --sequences MOT17-02-FRCNN --max-frames 90 --imgsz 640 --output outputs/phase6_smoke --video
python -m queue_monitoring.experiments --config configs/phase7.json --sequences MOT17-02-FRCNN --max-frames 90 --imgsz 640 --output outputs/phase7_smoke
```

`--max-frames` selects a consecutive prefix. Phase 7 requires enough frames to finish the longest configured gap and observe its recovery. Use `--device 0` for a compatible CUDA device. After fixing settings using validation footage, use `--sequences MOT17-04-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN` with a separate output directory for held-out evaluation. Do not evaluate multiple detector suffixes for the same scene.

Experiments export official MOT-format tracks, footpoint trajectory CSVs, visibility and recovery diagnostics, comparison plots, and manifests containing effective configurations, sequence lengths, package versions, and the detector weight hash. Optional videos draw observed boxes, IDs, and recent trajectories. Raw tracks, detection caches, generated videos, and bulky phase 7 trajectory intermediates are ignored by Git and regenerated by the commands above.

Both trackers share identical cached detections; low-score detections remain available for second-stage association. BoT-SORT uses sparse optical-flow camera compensation without appearance ReID. Official TrackEval performs MOT17 distractor preprocessing and combines sequence metrics correctly. Internal boxes use zero-based XYXY coordinates; MOT exports restore one-based origins.

Robustness variants are `standard` (30-frame native buffer at 30 FPS), `buffered` (60-frame buffer), and `improved` (60-frame buffer plus bounded, online constant-velocity identity stitching). Native buffers scale with sequence FPS. Recovery uses only past observations, applies one-to-one overlap/distance/size gating, and emits observed boxes. Global detection outages advance tracker state on every frame. Low-light and blur experiments rerun inference on transformed images.

Recovery diagnostics count every bracketed GT event and report how many had a pre-gap match. Same-identity recovery rates divide by those eligible events, including failed recoveries; zero eligible events gives an undefined rate. Natural events are annotated visibility runs below 0.3. These framewise IoU diagnostics are separate from official CLEAR identity-switch counts.

`tracker_fps` measures association and camera compensation; `compute_fps` adds warmed detector inference and recovery. Cached detector timings are reused. Image I/O, transforms, exports, and evaluation are excluded, so these values are compute estimates rather than live-camera throughput. Machine-specific timing differences are expected when rerunning.

Run the behavioral and integration checks:

```bash
python -m unittest discover -s tests -v
```

## Current Limitations

- RetailQueue contains only 5 static camera views; retail fine-tuning improves unseen indoor retail recall/mAP@50 but reduces cross-domain MOT17 accuracy.
- Complete-sequence validation and held-out tracking evaluations are pending; checked-in tracking results cover a 90-frame pilot only.
- Trajectory stitching can merge nearby people or fail after camera motion and direction changes; the pilot shows mixed effects.
- Synthetic global detection outages, darkness, and Gaussian blur do not reproduce every real-world occlusion or lighting condition.
- Higher inference resolutions may increase computational latency.
- Existing datasets do not provide complete retail queue membership or waiting-time annotations.
- Queue analytics will therefore be demonstrated using available footage and controlled simulated trajectories rather than validated against real-world customer waiting-time ground truth.

## Project Status

**In active development.**

Phases 1–5 (dataset exploration, OpenCV preprocessing, YOLOv8 inference, formal MOT17 evaluation, and RetailQueue transfer learning) are complete. Phases 6–7 (multi-object tracking and robustness engineering) are implemented, tested, and verified on a short MOT17 pilot. Complete tracking benchmarks remain pending.

The next implementation milestone is queue analytics (Phase 8).

## Academic Context

Developed as part of the SEA710 course at Seneca Polytechnic, Honours Bachelor of Engineering in Software Engineering.
