<!-- Replace the "Phase 8 — Simulated Validation Results" table in readme.md with this one, and add the video lines. -->

### Phase 8 — Simulated Validation Results (held-out seeds 100–119, 20 runs per scenario)

| Experiment | Outcome accuracy | Wait-time MAE (s) | Queue-length MAE |
|---|---:|---:|---:|
| Baseline | 1.000 | 0.28 | 0.033 |
| Short detection dropouts | 1.000 | 0.32 | 0.038 |
| Busy queue + noisy boxes | 1.000 | 0.37 | 0.053 |
| Long detection dropouts (2.5–4 s) | 0.869 | 2.48 | 0.148 |

Validated on simulated trajectories only; no real waiting-time ground truth exists. See `docs/PHASE_8_9_REPORT.md`.

### Annotated output video

Every tracked ID is boxed and labelled with its state and wait timer, with a live queue roster (join order),
running KPIs and an event log:

```bash
# synthetic demo
PYTHONPATH=src python -m queue_analytics render --simulate --seed 100 --out outputs/queue_analytics/queue_demo.mp4
# real tracker output on a video file or a MOT17 frames folder (redraw the zones in the config first)
PYTHONPATH=src python -m queue_analytics render --tracks tracks.txt --video datasets/MOT17/train/MOT17-04-FRCNN/img1 --fps 30
```

Also: change "31 tests" to "36 tests" anywhere it appears; `pip install -r requirements.txt` now installs the whole project.
