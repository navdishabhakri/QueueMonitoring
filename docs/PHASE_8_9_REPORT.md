# Phase 8 & 9 — Queue Analytics, Packaging and Deployment

## 1. What was built

`src/queue_analytics/` turns **tracker output** (MOT format: `frame, track_id, x, y, w, h, conf`) into
customer-level queue analytics. It sits after Phase 6/7 in the pipeline:

```
ByteTrack / BoT-SORT tracks ──► foot point ──► zone membership ──► speed & direction
        ──► rule-based motion labels ──► temporal state machine ──► customer records
        ──► queue length over time, waiting time, abandonment, dashboard
```

| Module | Responsibility |
|---|---|
| `config.py` | Typed defaults, YAML overrides, validation (unknown keys are rejected) |
| `io.py` | Load/save MOT tracks (also reads MOT17 `gt.txt` style files) |
| `zones.py` | Polygon queue and service regions (vectorised ray-casting point-in-polygon) |
| `kinematics.py` | Smoothed foot point, speed (px/s and body-heights/s), heading, direction toward the counter |
| `classifier.py` | Rule-based frame labels: stationary / approaching / receding / lateral |
| `state_machine.py` | Per-customer temporal state machine and outcome records |
| `analytics.py` | End-to-end pipeline, queue-length timeline, summary statistics |
| `simulation.py` | Controlled trajectories with known ground truth (+ missed-detection injection) |
| `validation.py` | Compares analytics output with simulated ground truth |
| `experiments.py`, `cli.py` | Reproducible YAML-driven experiments and command line |
| `render.py` | Annotated output video: every tracked ID with its state, wait timer, queue roster and event log |
| `app/dashboard.py` | Streamlit dashboard |

## 2. Method

**Foot point and zones.** The reference point of a person is the bottom-centre of the box (where they
touch the floor), smoothed with a short moving average. Two pixel polygons are configured per camera: the
*queue zone* and the *service zone* (counter).

**Speed in body-heights per second.** Pixel speed depends on distance from the camera. Dividing by the
box height gives a roughly scale-free quantity: walking ≈ 0.8 body-heights/s, waiting/shuffling
< 0.25. One threshold therefore works across the frame (it is still an approximation under strong perspective).

**Waiting vs passerby (rules).** A person is *waiting-like* when stationary inside the queue zone, and
*passing-like* when moving at walking speed. Direction (cosine between motion and the vector to the counter)
is computed and exposed as a feature (`approaching` / `receding` / `lateral`).

**Temporal state machine** (one per track visit):

```
OUTSIDE ─enter zone─► ENTERING ─slow ≥ min_wait_s in queue zone─► WAITING
ENTERING ─leave zones─► PASSERBY
ENTERING/WAITING ─slow ≥ service_min_s in service zone─► SERVED
WAITING ─leave zones, never served─► ABANDONED
track vanishes inside zones ─► LOST        still waiting at end of data ─► IN_QUEUE
```

Design decisions worth defending in the presentation:

* **Hysteresis.** A short burst of walking (a step forward when the queue advances) does not reset a wait;
  it must last `break_s` (1.2 s). Confirmation of a wait is measured on *actual slow evidence* (first to last
  slow frame), so the grace period cannot inflate a short stop into a wait. (This was a real bug found
  during testing: a 2.2 s stop was being counted as > 3 s.)
* **Exit debounce.** Someone must be seen outside all zones for `exit_grace_s` to count as having left, so
  boundary jitter does not create fake exits.
* **Abandonment requires being seen leaving.** If a track simply disappears inside the zone, the visit is
  reported as `lost` (probable tracker failure) rather than as an abandonment. This keeps tracking errors
  from inflating the abandonment rate and links directly to Phase 7 (track recovery).
* **Waiting time** = start of the confirming slow run → last slow frame in the queue zone. Time spent walking
  to the counter is not waiting.
* **Queue length** at frame *t* = number of customers whose waiting interval contains *t*.
* **Service** requires being *stationary* at the counter, so walking through the service zone is not a sale.

## 3. Validation on controlled simulated trajectories

The tables and checked-in outputs were regenerated with the current queue implementation. Zero-duration direct service does not count as a waiting customer; short final detection gaps are censored, and returning customers can create another visit.

No real waiting-time labels exist for MOT17 or RetailQueue, so (as stated in the README) the logic is
validated on simulated scenes where the true outcome and waiting time of each person are known. The simulator
has a FIFO queue with a single server, walk-in, queue advancing, abandonment from mid-queue, walk-up customers,
brief stoppers (stand < 3 s), people crossing the zone, people outside the zone, box jitter and injected
missed detections. Results are averaged over 20 held-out seeds (26 people per seed, 36 in the busy scenario) and, separately, 10 development seeds.

**Held-out seeds 100–119** (20 runs per scenario, never used while developing; headline results):

| Experiment (`configs/experiments/`) | Outcome accuracy | Abandoned recall | Passerby accuracy | Wait MAE (s) | Queue-length MAE | Queue-length exact frames |
|---|---:|---:|---:|---:|---:|---:|
| `heldout_baseline` | 1.000 | 1.000 | 1.000 | 0.28 | 0.032 | 96.9 % |
| `heldout_dropout` | 1.000 | 1.000 | 1.000 | 0.32 | 0.036 | 96.4 % |
| `heldout_busy_noisy` | 1.000 | 1.000 | 1.000 | 0.37 | 0.052 | 95.0 % |
| `heldout_long_dropout` | 0.869 | 0.618 | 0.681 | 2.48 | 0.146 | 86.9 % |

**Development seeds 0–9** (10 runs per scenario; used while building and for sensitivity sweeps):

| Experiment (`configs/experiments/`) | Outcome accuracy | Abandoned recall | Passerby accuracy | Wait MAE (s) | Queue-length MAE | Queue-length exact frames |
|---|---:|---:|---:|---:|---:|---:|
| `sim_baseline` | 1.000 | 1.000 | 1.000 | 0.25 | 0.027 | 97.4 % |
| `sim_dropout` (0.2–0.6 s gaps) | 1.000 | 1.000 | 1.000 | 0.26 | 0.029 | 97.1 % |
| `sim_busy_noisy` (24 customers, 4 px jitter, gaps) | 1.000 | 1.000 | 1.000 | 0.29 | 0.041 | 96.0 % |
| `sim_strict_waiting` (`min_wait_s` = 6) | 0.996 | 0.917 | 1.000 | 1.01 | 0.111 | 89.1 % |
| `sim_long_dropout` (2.5–4 s gaps) | 0.888 | 0.583 | 0.762 | 3.36 | 0.172 | 84.6 % |

Reproduce with `./scripts/run_all_experiments.sh` (writes CSV/JSON/PNG to `outputs/queue_analytics/`).

**Reading the results**

* Short missed detections (typical of occlusion) are absorbed completely by the gap handling.
* Gaps longer than `lost_timeout_s` split a person into several visits; accuracy drops and waiting times are
  under-estimated. With *no* real abandoners in the scene, long gaps still produced **zero false
  abandonments** (unit-tested) — they appear as `lost` visits instead. This is the quantitative argument for
  Phase 7's track-recovery logic: better tracking directly improves queue analytics.
* The remaining waiting-time error in the clean runs comes from waits shorter than `min_wait_s`
  (a wait of 2.8 s, for instance, is reported as 0). This is a deliberate trade-off of the definition of "waiting";
  `sim_strict_waiting` shows the sensitivity to it.

## 4. Limitations (state these honestly)

1. **Validation is synthetic.** The simulator and the rules were designed by the same people, and thresholds
   (0.25 body-heights/s, 3 s) were chosen with it in view. Perfect scores on the clean scenarios show the
   *logic is internally consistent*, **not** that it will be 100 % accurate on real footage.
2. **No real waiting-time ground truth** exists for the datasets; real-world accuracy is unvalidated.
3. **Zones are drawn by hand per camera**; they are not learned.
4. **Perspective.** Body-height normalisation helps but does not remove perspective effects; extreme
   camera angles may need a per-zone threshold.
5. **Single-server, single-queue geometry.** Multiple counters, curved or merged queues need extra zones.
6. **ID switches** from the tracker fragment a person into several visits; these appear as `lost`/`passerby`
   and bias wait times downward.
7. **Offline smoothing** uses a centred window (looks a few frames ahead). A live deployment would use a
   trailing window.
8. Waits shorter than `min_wait_s` are counted as zero.

## 5. Running the integrated video demo

The native video workflow is implemented in `src/queue_analytics/video.py`. Follow [the main README](../readme.md) to install and run it. It downloads the pinned checkout sample and pretrained detector, runs YOLOv8n and ByteTrack, analyses lane 2, and opens annotated playback. `configs/retail_demo.yaml` contains the camera-specific regions; FPS comes from the video metadata.

```powershell
.\.venv\Scripts\python.exe -m queue_analytics video
# Save the annotated video and CSV/JSON outputs without a desktop window:
.\.venv\Scripts\python.exe -m queue_analytics video --no-window
```

The sample yields two inferred counter visits, a peak waiting queue of one, and approximately 4.1 seconds of observed waiting for the customer who queues. The other customer is already at the counter at the start. This is a qualitative integration demonstration, not a waiting-time accuracy benchmark.

For a different camera, redraw the regions and pass `--video` and `--config`. Existing MOT-format tracks can also be analysed using `python -m queue_analytics analyze --tracks tracks.txt --config camera.yaml --fps 30`.

## 6. Verification and deliverables

- The complete test command is `python -m pytest tests -q`; `python scripts/run_tests.py -q` runs the same suite, including class-based tracking tests and fixture-based video tests.
- Regressions cover returning customers, finite input validation, clip-end censoring, direct service with zero waiting, video timing, cache invalidation, and popup controls.
- The optional Streamlit dashboard runs with `python -m streamlit run app/dashboard.py` and starts in simulation mode.
- The Docker definition runs the dashboard with lightweight analytics dependencies. Its test command excludes `tests/test_tracking.py`, which requires the full detector/tracker environment. The Windows desktop demo is the primary verified demonstration.
- The repository includes configs, saved results, source attribution, notebooks, and [a presentation walkthrough](DEMO_SCRIPT.md).

Evaluation selects one outcome per simulated track by a fixed priority and computes waiting-time MAE only for correctly classified served/abandoned actors. Queue error is measured on the common frame range. Report these qualifications alongside the headline metrics.
