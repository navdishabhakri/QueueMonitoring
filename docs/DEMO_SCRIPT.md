# Presentation walkthrough

Use `PROF_README.md` for setup. The current demonstration uses only the full 299-second retail recording and the uploaded `best.pt`.

```powershell
.\.venv\Scripts\python.exe -m queue_analytics demo
```

For immediate playback of the saved results:

```powershell
.\.venv\Scripts\python.exe -m queue_analytics demo --play-only
```

Space pauses, R replays, Q/Esc closes, and `--loop` repeats the recording. The annotated video and per-lane CSVs are in `outputs/retail_demo/`.

1. Explain the pipeline: fine-tuned YOLOv8n detects people, ByteTrack maintains track IDs, and lane regions plus temporal rules estimate queue activity.
2. Point out the separate blue waiting areas, amber counter boundaries, and green inner counter regions for lane 2 and the right-hand checkout.
3. A person near a boundary is labelled NEAR COUNTER. AT COUNTER requires two seconds of stationary observations inside the smaller core. After confirmation, the outer region and exit grace prevent flickering. Cashier positions behind the counters are outside the monitored customer regions.
4. Around source time 115 seconds, the man in the white shirt/yellow shorts is NEAR COUNTER in lane 2; the right lane has a separate confirmed counter presence. This is the boundary case that prompted the change.
5. Track admission requires three consecutive scores of at least 0.85. Lower-score continuation remains usable after admission. This reduces the custom detector's static-object false alarms; it can also omit uncertain or occluded people. Only admitted tracks in the marked customer regions are drawn and counted.
6. Current presence is distinct from cumulative counter visits. The full output contains five inferred visits (two in lane 2, three in the right lane). These are algorithm outputs, not annotated accuracy measurements or verified transactions. Waits cover only the observed recording.
7. Show `customer_records.csv`, `lane_timelines.csv`, and `zone_observations.csv`. The run manifest records the model hash, source hash, settings, and limits.
8. Run `.\.venv\Scripts\python.exe -m pytest tests -q` for the automated checks. Detection accuracy on labelled retail images is separate from tracking and waiting-time accuracy on this video.

## Uploaded checkpoint comparison

The uploaded `best.pt` loads under the pinned runtime and has one `person` class. Its metadata matches the stored retail run (YOLOv8n, 25 requested epochs, freeze 10, seed 42, image size 640, original Ultralytics 8.4.220). SHA-256: `6b99db55d998d2aa8238a2efd3316ee0b3c1f873119555c2530b50f013c1def9`.

A fresh comparison uses the reconstructed camera-C1 sample, identical for both models:

| Metric | Stock YOLOv8n | Uploaded best.pt |
| --- | ---: | ---: |
| Precision | 0.7471 | 0.7786 |
| Recall | 0.6958 | 0.7556 |
| F1 | 0.7205 | 0.7669 |
| mAP50 | 0.6980 | 0.7154 |
| mAP50-95 | 0.3230 | 0.3009 |

The current reconstruction yields 48 images / 225 boxes; the archived Mac experiment used 51 / 238. Preserve the archived results as a separate experiment. These current scores were measured with image size 640 and the same Ultralytics validation procedure for both checkpoints; P/R use the maximum-F1 operating point.

The uploaded model improves F1 and mAP50 on that labelled retail sample but has lower mAP50-95. Eight selected demo-video frames were also compared at the same image size 1280, confidence 0.25, and NMS IoU 0.5. It detects a right-lane customer missed by the stock model and also creates extra boxes on chairs, fixtures, and bags. This visual check has no video ground-truth labels and does not establish improved video accuracy.

Results and the unfiltered visual comparison are in `outputs/checkpoint_comparison/`. Reproduce the check with `python scripts/compare_retail_weights.py` when the raw RetailQueue dataset is available. This script validates existing weights and does not train.

## Video source

The full recording is [cr.mp4 from Srijan-Singh-2503/queue-monitoring-system](https://github.com/Srijan-Singh-2503/queue-monitoring-system/blob/1f6daafdd8eb8adfe60dc7d256c3247d298f9879/sample_videos/cr.mp4), pinned to commit `1f6daafdd8eb8adfe60dc7d256c3247d298f9879`. It is 1280x720, 15 FPS, 4,485 frames. The raw file, source attribution, and hash are retained in `datasets/demo/`. A separate footage reuse licence is not established.

The recording contains occlusion and changing IDs. A person may be missed or assigned a new ID, and positional queue exits do not establish abandonment intent. Neither the model comparison nor the synthetic queue scores validates real-video waiting times.
