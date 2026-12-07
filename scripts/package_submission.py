"""Package source, the selected retail demo, its checkpoint, and experiment evidence."""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = ("readme.md", "PROF_README.md", "pyproject.toml", "requirements.txt", "requirements-queue.txt",
              "Dockerfile", ".dockerignore", ".gitignore", "best.pt")
SOURCE_DIRS = ("app", "configs", "docs", "notebooks", "scripts", "src", "tests")
EXCLUDE_PARTS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", "detection_cache",
                 "evaluation_gt", "trackers"}


def generated_path(path: Path) -> bool:
    return any(part in EXCLUDE_PARTS or part.endswith((".egg-info", ".dist-info"))
               for part in path.parts)


def submission_files(root: Path) -> list[Path]:
    selected = {root / name for name in ROOT_FILES if (root / name).is_file()}
    for directory in SOURCE_DIRS:
        for path in (root / directory).rglob("*"):
            if (path.is_file() and not generated_path(path.relative_to(root))
                    and path.suffix not in {".pyc", ".pyo", ".pt", ".part"}):
                selected.add(path)
    for path in (root / "outputs").rglob("*"):
        relative = path.relative_to(root)
        if not path.is_file() or generated_path(relative):
            continue
        if relative.parts[1] in {"video_demo", "video_playlist", "retail_baseline"}:
            continue
        if "configs" in relative.parts or path.name == "tracking_cache.json":
            continue
        demo_video = relative.as_posix() == "outputs/retail_demo/annotated.mp4"
        comparison_image = relative.parts[1] == "checkpoint_comparison" and path.suffix == ".jpg"
        if path.suffix in {".csv", ".json", ".png"} or demo_video or comparison_image:
            selected.add(path)
    metadata = ("datasets/RetailQueue/data.yaml", "datasets/RetailQueue/README.dataset.txt",
                "datasets/RetailQueue/README.roboflow.txt", "datasets/demo/source.json",
                "datasets/demo/retail_extended.mp4")
    selected.update(root / p for p in metadata if (root / p).is_file())
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/QueueMonitoring-Submission.zip")
    args = parser.parse_args()
    files = submission_files(ROOT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, "QueueMonitoring/" + path.relative_to(ROOT).as_posix())
    print(f"Created {args.out} ({len(files)} files, {args.out.stat().st_size / 1048576:.1f} MiB)")


if __name__ == "__main__":
    main()
