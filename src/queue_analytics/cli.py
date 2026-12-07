"""Command line interface.

  python -m queue_analytics analyze    --tracks tracks.txt --config configs/default.yaml --out outputs/queue_analytics
  python -m queue_analytics experiment --config configs/experiments/sim_baseline.yaml     --out outputs/queue_analytics
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from .analytics import analyze_tracks
from .config import load_config
from .experiments import load_experiment, run_experiment, save_experiment_outputs
from .io import load_tracks
from .plots import plot_queue_timeline, plot_trajectories
from .simulation import ScenarioConfig, apply_dropouts, simulate
from .render import render_video
from .validation import evaluate_against_ground_truth
from .zones import Zones


def _save_result(res, out: Path, stem: str, gt_queue=None, frame_size=(1280, 720)) -> None:
    fps = res.config.fps
    out.mkdir(parents=True, exist_ok=True)
    res.records.to_csv(out / f"{stem}_records.csv", index=False)
    res.queue_timeline.to_csv(out / f"{stem}_queue_timeline.csv", index=False)
    with open(out / f"{stem}_summary.json", "w") as fh:
        json.dump(res.summary, fh, indent=2)
    plot_queue_timeline(res.queue_timeline, gt_queue, fps).savefig(out / f"{stem}_queue_timeline.png", dpi=150)
    plot_trajectories(res.features, res.records, Zones.from_config(res.config.zones),
                      frame_size).savefig(out / f"{stem}_trajectories.png", dpi=150)


def cmd_analyze(args) -> None:
    cfg = load_config(args.config)
    if args.fps:
        cfg.fps = args.fps
    res = analyze_tracks(load_tracks(args.tracks), cfg)
    _save_result(res, Path(args.out), Path(args.tracks).stem)
    print(json.dumps(res.summary, indent=2))


def cmd_experiment(args) -> None:
    exp = load_experiment(args.config)
    df = run_experiment(exp)
    save_experiment_outputs(df, args.out)
    print(df.drop(columns=["experiment"]).round(3).to_string(index=False))
    print("\nMEAN:\n" + df.mean(numeric_only=True).round(3).to_string())
    if args.figures:                      # one representative run with plots
        seed = exp.get("seeds", [0])[0]
        sc = dict(exp.get("scenario", {}) or {})
        for k in ("service_time_range", "patience_range", "stopper_pause_range"):
            if k in sc:
                sc[k] = tuple(sc[k])
        sim = simulate(ScenarioConfig(seed=seed, **sc))
        drop = exp.get("dropout", {}) or {}
        tr = apply_dropouts(sim.tracks, drop.get("rate_per_s", 0.0),
                            tuple(drop.get("len_range_s", (0.2, 0.6))), sim.config.fps, seed)
        cfg = load_config(overrides=exp.get("analytics"))
        cfg.fps = sim.config.fps
        res = analyze_tracks(tr, cfg)
        _save_result(res, Path(args.out), exp.get("name", "experiment"), sim.queue_length_gt)
        m = evaluate_against_ground_truth(res, sim, cfg.fps)
        m["confusion"].to_csv(Path(args.out) / f"{exp.get('name', 'experiment')}_confusion.csv")


def cmd_render(args) -> None:
    cfg = load_config(args.config)
    if args.fps:
        cfg.fps = args.fps
    if args.simulate:
        sim = simulate(ScenarioConfig(seed=args.seed))
        tracks, frame_size = sim.tracks, (1280, 720)
    else:
        if not args.tracks:
            raise SystemExit("render needs --tracks FILE (or --simulate for a synthetic demo)")
        tracks, frame_size = load_tracks(args.tracks), (1280, 720)
    res = analyze_tracks(tracks, cfg)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    info = render_video(res, out, source=args.video, frame_size=frame_size, start_frame=args.start_frame,
                        end_frame=args.end_frame, trail=args.trail, scale=args.scale, progress=True)
    print(f"Wrote {out}  ({info['frames']} frames, {info['size'][0]}x{info['size'][1]}, {info['codec']})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="queue_analytics", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="run queue analytics on a MOT-format tracks file")
    a.add_argument("--tracks", required=True)
    a.add_argument("--config", default="configs/default.yaml")
    a.add_argument("--fps", type=float, default=None)
    a.add_argument("--out", default="outputs/queue_analytics")
    a.set_defaults(func=cmd_analyze)
    e = sub.add_parser("experiment", help="run a simulated validation experiment")
    e.add_argument("--config", required=True)
    e.add_argument("--out", default="outputs/queue_analytics")
    e.add_argument("--figures", action="store_true", help="also save plots for the first seed")
    e.set_defaults(func=cmd_experiment)
    r = sub.add_parser("render", help="write an annotated video: IDs, states, wait timers, queue roster")
    r.add_argument("--tracks", help="MOT-format tracks file (omit with --simulate)")
    r.add_argument("--video", help="source video file OR folder of frames (e.g. MOT17 .../img1); omit for a plain canvas")
    r.add_argument("--simulate", action="store_true", help="render a simulated scene instead of --tracks")
    r.add_argument("--seed", type=int, default=100)
    r.add_argument("--config", default="configs/default.yaml")
    r.add_argument("--fps", type=float, default=None)
    r.add_argument("--start-frame", type=int, default=None)
    r.add_argument("--end-frame", type=int, default=None)
    r.add_argument("--trail", type=int, default=45, help="trail length in frames")
    r.add_argument("--scale", type=float, default=1.0, help="e.g. 0.5 for a smaller file")
    r.add_argument("--out", default="outputs/queue_analytics/queue_demo.mp4")
    r.set_defaults(func=cmd_render)
    from .video import DEMO_CONFIG, DEMO_VIDEO, DEMO_WEIGHTS, ROOT, cmd_video
    v = sub.add_parser("video", help="detect, track, analyse, and open a real video with queue statistics")
    v.add_argument("--video", type=Path, default=DEMO_VIDEO, help="default: downloadable checkout sample")
    v.add_argument("--config", type=Path, default=DEMO_CONFIG, help="camera-specific queue/service polygons")
    v.add_argument("--weights", type=Path, default=DEMO_WEIGHTS)
    v.add_argument("--tracker", type=Path, default=ROOT / "configs/bytetrack.yaml")
    v.add_argument("--imgsz", type=int, default=1280)
    v.add_argument("--conf", type=float, default=0.01, help="keep low-score candidates for tracker association")
    v.add_argument("--nms-iou", type=float, default=0.5, help="suppress overlapping duplicate person detections")
    v.add_argument("--device", default="cpu")
    v.add_argument("--out", type=Path, default=ROOT / "outputs/retail_demo")
    v.add_argument("--max-frames", type=int, default=None)
    v.add_argument("--force", action="store_true", help="recompute person tracks instead of using a verified cache")
    v.add_argument("--no-window", action="store_true", help="save outputs without opening the desktop player")
    v.set_defaults(func=cmd_video)
    from .demo import DEMO_OUT, cmd_demo
    d = sub.add_parser("demo", help="analyse the extended retail recording with both checkout lanes")
    d.add_argument("--weights", type=Path, default=DEMO_WEIGHTS)
    d.add_argument("--tracker", type=Path, default=ROOT / "configs/bytetrack.yaml")
    d.add_argument("--imgsz", type=int, default=1280)
    d.add_argument("--conf", type=float, default=0.01)
    d.add_argument("--nms-iou", type=float, default=0.5)
    d.add_argument("--device", default="cpu")
    d.add_argument("--out", type=Path, default=DEMO_OUT)
    d.add_argument("--max-frames", type=int, default=None, help="optional short processing check")
    d.add_argument("--force", action="store_true", help="recompute person tracks")
    playback = d.add_mutually_exclusive_group()
    playback.add_argument("--no-window", action="store_true", help="analyse the retail video without opening the player")
    playback.add_argument("--play-only", action="store_true", help="play saved results immediately, without analysis or downloads")
    d.add_argument("--loop", action="store_true", help="repeat the extended retail video")
    d.set_defaults(func=cmd_demo)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
