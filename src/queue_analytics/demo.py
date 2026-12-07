"""Single extended retail recording, analysed with two independent checkout lanes."""
from __future__ import annotations

import json
from pathlib import Path

from .video import (DEMO_CONFIG, DEMO_SOURCE, DEMO_VIDEO, ROOT, ensure_demo_assets,
                    file_sha256, play_playlist, process_video)

DEMO_OUT = ROOT / "outputs/retail_demo"


def play_saved_demo(out: Path, loop: bool = False) -> None:
    manifest_path = out / "demo.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("No saved retail demo. Run python -m queue_analytics demo once to prepare it.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    annotated = out / "annotated.mp4"
    if not annotated.is_file() or file_sha256(annotated) != manifest["annotated_sha256"]:
        raise ValueError("Missing or changed annotated video. Run demo without --play-only.")
    print(f"Playing saved analysis using {manifest['weights_file']} (no new inference).", flush=True)
    play_playlist([annotated], ["Retail extended - both checkout lanes"], loop=loop)


def cmd_demo(args) -> None:
    out = Path(args.out).resolve()
    if args.play_only:
        play_saved_demo(out, loop=args.loop)
        return
    weights = Path(args.weights).resolve()
    ensure_demo_assets(DEMO_VIDEO, weights)
    print(f"Detector weights: {weights}", flush=True)
    annotated, summary = process_video(DEMO_VIDEO, DEMO_CONFIG, out, weights,
                                       Path(args.tracker), args.imgsz, args.conf, args.device,
                                       max_frames=args.max_frames, force=args.force, nms_iou=args.nms_iou)
    manifest = {"source": DEMO_SOURCE, "weights_file": weights.name,
                "weights_sha256": file_sha256(weights), "annotated_sha256": file_sha256(annotated),
                "summary": summary}
    (out / "demo.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if not args.no_window:
        play_saved_demo(out, loop=args.loop)
