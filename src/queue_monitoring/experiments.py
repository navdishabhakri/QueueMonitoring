"""Run reproducible phase 6/7 experiments from JSON or the command line."""
from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import yaml

from .data import Sequence, load_ground_truth, write_mot
from .evaluation import (EVENT_FIELDS, evaluate_mot, gap_events, match_ground_truth,
                         measure_recovery, natural_occlusions, summarize_recovery,
                         visibility_diagnostics, write_csv)
from .recovery import RecoveryConfig
from .tracking import DetectionConfig, DetectionGap, Detector, ImageCondition, run_tracker
from .visualization import export_trajectories, plot_comparison, plot_robustness, plot_trajectories, render_video

ROOT = Path(__file__).resolve().parents[2]


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def run_experiment(config: dict) -> list[dict]:
    phase = config["phase"]
    if phase not in (6, 7):
        raise ValueError("phase must be 6 or 7")
    names = config["sequences"]
    if not names or len({"-".join(n.split("-")[:2]) for n in names}) != len(names):
        raise ValueError("Select unique MOT17 scenes; detector suffixes duplicate the same footage")
    sequences = [Sequence.load(project_path(config["mot_root"])/name, config.get("max_frames")) for name in names]
    detector_values = dict(config.get("detector", {}))
    detector_values["weights"] = str(project_path(detector_values.get("weights", "yolov8n.pt")))
    detector_config = DetectionConfig(**detector_values)
    # Retain the low-score detections required by ByteTrack's second association.
    tracker_paths = {name: project_path(path) for name, path in config["trackers"].items()}
    if not tracker_paths:
        raise ValueError("At least one tracker is required")
    tracker_configs = {name: yaml.safe_load(path.read_text()) for name, path in tracker_paths.items()}
    for name, tracker_config in tracker_configs.items():
        if detector_config.confidence > tracker_config["track_low_thresh"]:
            raise ValueError(f"Detector confidence suppresses the low-score association for {name}")
    output = project_path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "config": config, "python": platform.python_version(),
                "platform": platform.platform(), "tracker_configs": tracker_configs,
                "sequence_lengths": {s.name: s.length for s in sequences},
                "versions": {p: version(p) for p in ("ultralytics", "torch", "torchvision", "trackeval", "numpy", "scipy", "opencv-python")},
                "timing_note": "compute_fps uses warmed detector inference plus tracking/recovery. Cached inference times are reused; image I/O, transforms, exports, and evaluation are excluded."}
    manifest_path = output/"manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    detector = Detector(detector_config)
    manifest["weights_sha256"] = detector.weights_sha256
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    scenarios = [("clean", ImageCondition(), DetectionGap())]
    if phase == 7:
        for duration in config.get("gap_durations", [1, 5, 15, 30]):
            if duration < 1:
                raise ValueError("gap_durations must be positive")
            gap = DetectionGap(duration, config.get("gap_first_frame", 31), config.get("gap_period", 120))
            if not all(gap.intervals(s.length) for s in sequences):
                raise ValueError("Every gap scenario needs a complete gap and a post-gap frame; increase max_frames")
            scenarios.append((f"gap_{duration:02d}", ImageCondition(), gap))
        for condition_config in config.get("image_conditions", [
                {"name": "low_light", "brightness": 0.4}, {"name": "blur", "blur_kernel": 9}]):
            condition = ImageCondition(**condition_config)
            scenarios.append((condition.name, condition, DetectionGap()))
    if len({name for name, _, _ in scenarios}) != len(scenarios):
        raise ValueError("Scenario names must be unique")
    variants = ["standard"] if phase == 6 else config.get("variants", ["standard", "buffered", "improved"])
    if not variants or any(v not in ("standard", "buffered", "improved") for v in variants):
        raise ValueError("Variants must be standard, buffered, or improved")
    recovery_config = RecoveryConfig(**config.get("recovery", {}))
    all_metrics, all_diagnostics = [], []
    for scenario_name, condition, gap in scenarios:
        scenario_dir = output/scenario_name
        tracker_root = scenario_dir/"trackers"
        timing, natural, artificial = {}, {}, {}
        tracker_names = []
        for sequence in sequences:
            print(f"Collecting {scenario_name}: {sequence.name} ({sequence.length} consecutive frames)", flush=True)
            detections = detector.collect(sequence, condition, project_path(config.get("cache_dir", "outputs/detection_cache")))
            ground_truth = load_ground_truth(sequence)
            for name, tracker_config in tracker_configs.items():
                for variant in variants:
                    label = name if phase == 6 else f"{name}_{variant}"
                    if label not in tracker_names:
                        tracker_names.append(label)
                    effective = dict(tracker_config)
                    if variant in ("buffered", "improved"):
                        effective["track_buffer"] = config.get("improved_track_buffer", 60)
                    config_path = scenario_dir/"configs"/f"{label}.yaml"
                    config_path.parent.mkdir(parents=True, exist_ok=True)
                    config_path.write_text(yaml.safe_dump(effective), encoding="utf-8")
                    print(f"  Tracking {label}", flush=True)
                    run = run_tracker(sequence, detections, config_path, condition, gap,
                                      recovery_config if variant == "improved" else None)
                    write_mot(tracker_root/label/"data"/f"{sequence.name}.txt", run.tracks)
                    exports = scenario_dir/"trajectories"/label
                    export_trajectories(exports/f"{sequence.name}.csv", run.tracks, sequence.fps)
                    if config.get("plots", True) and scenario_name == "clean":
                        plot_trajectories(exports/f"{sequence.name}.png", sequence, run.tracks)
                    if config.get("video", False) and scenario_name == "clean":
                        render_video(exports/f"{sequence.name}.mp4", sequence, run.tracks, condition)
                    timing[(label, sequence.name)] = run.timing
                    assignments = match_ground_truth(ground_truth, run.tracks)
                    visibility = visibility_diagnostics(ground_truth, assignments)
                    write_csv(exports/f"{sequence.name}_visibility.csv", visibility)
                    natural_rows = measure_recovery(natural_occlusions(ground_truth), assignments, sequence.length,
                                                    config.get("recovery_window", 30))
                    gap_rows = measure_recovery(gap_events(ground_truth, gap.intervals(sequence.length)), assignments,
                                                sequence.length, config.get("recovery_window", 30))
                    write_csv(exports/f"{sequence.name}_natural_occlusions.csv", natural_rows, EVENT_FIELDS)
                    write_csv(exports/f"{sequence.name}_gap_recovery.csv", gap_rows, EVENT_FIELDS)
                    for kind, rows, aggregate in [("natural", natural_rows, natural), ("artificial", gap_rows, artificial)]:
                        aggregate.setdefault(label, []).extend(rows)
                        all_diagnostics.append({"scenario": scenario_name, "tracker": label, "sequence": sequence.name,
                                                "event_type": kind, **summarize_recovery(rows)})
        metrics = evaluate_mot(sequences, tracker_root, tracker_names, scenario_dir)
        for row in metrics:
            label, sequence_name = row["tracker"], row["sequence"]
            if sequence_name == "COMBINED":
                values = [timing[(label, s.name)] for s in sequences]
                stats = {key: sum(v[key] for v in values) for key in values[0] if not key.endswith("fps")}
                stats["tracker_fps"] = stats["frames"]/max(stats["tracker_seconds"], 1e-9)
                stats["compute_fps"] = stats["frames"]/max(stats["detector_seconds"]+stats["tracker_seconds"], 1e-9)
                for kind, aggregate in [("natural", natural), ("artificial", artificial)]:
                    all_diagnostics.append({"scenario": scenario_name, "tracker": label, "sequence": "COMBINED",
                                            "event_type": kind, **summarize_recovery(aggregate[label])})
            else:
                stats = timing[(label, sequence_name)]
            row.update(stats)
            all_metrics.append({"scenario": scenario_name, **row})
        write_csv(scenario_dir/"tracking_metrics.csv", metrics)
        if config.get("plots", True):
            plot_comparison(scenario_dir/"tracking_comparison.png", metrics)
    write_csv(output/"tracking_metrics.csv", all_metrics)
    write_csv(output/"recovery_summary.csv", all_diagnostics)
    if phase == 7 and config.get("plots", True):
        plot_robustness(output, all_metrics, all_diagnostics)
    manifest["status"] = "complete"
    manifest["recovery"] = asdict(recovery_config) if phase == 7 else None
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Results: {output}", flush=True)
    return all_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs"/"phase6.json")
    parser.add_argument("--max-frames", type=int, help="Evaluate a consecutive prefix, not a sampled sequence")
    parser.add_argument("--sequences", nargs="+")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device")
    parser.add_argument("--output")
    parser.add_argument("--video", action="store_true", help="Export annotated videos for the clean scenario")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("max_frames", "sequences", "output"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    for key in ("imgsz", "device"):
        if getattr(args, key) is not None:
            config.setdefault("detector", {})[key] = getattr(args, key)
    if args.video:
        config["video"] = True
    run_experiment(config)


if __name__ == "__main__":
    main()
