"""Recheck the uploaded checkpoint on the original held-out camera and demo frames."""
from __future__ import annotations

import collections
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
from queue_analytics.video import file_sha256


def prepare_test_camera() -> tuple[Path, int, int]:
    """Reproduce notebook 03's deduplication and camera-C1 selection; never train."""
    records = []
    raw = ROOT / "datasets/RetailQueue"
    for split in ("train", "valid", "test"):
        for image in sorted((raw / split / "images").glob("*")):
            gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            small = cv2.resize(gray, (9, 8))
            records.append((image, raw / split / "labels" / (image.stem + ".txt"),
                            (small[:, 1:] > small[:, :-1]).flatten()))
    hashes = np.array([record[2] for record in records], dtype=np.int16)
    distances = np.abs(hashes[:, None, :] - hashes[None, :, :]).sum(axis=-1)
    _, clusters = connected_components(distances <= 15, directed=False)
    prepared = ROOT / ".cache/checkpoint_evaluation/retail_camera_c1"
    images, labels = prepared / "test/images", prepared / "test/labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    seen, selected, boxes_count = set(), [], 0
    for (image, label, dhash), cluster in zip(records, clusters):
        key = (int(cluster), dhash.tobytes())
        if key in seen:
            continue
        seen.add(key)
        if cluster != 1:
            continue
        converted = []
        for line in label.read_text().splitlines() if label.exists() else []:
            values = list(map(float, line.split()))
            if not values or int(values[0]) not in {0, 3, 6}:
                continue
            coordinates = values[1:]
            if len(coordinates) == 4:
                cx, cy, width, height = coordinates
            else:
                xs, ys = coordinates[::2], coordinates[1::2]
                x1, x2 = max(0, min(xs)), min(1, max(xs))
                y1, y2 = max(0, min(ys)), min(1, max(ys))
                cx, cy, width, height = (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1
            if width > .001 and height > .001:
                converted.append(f"0 {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}")
        shutil.copyfile(image, images / image.name)
        (labels / label.name).write_text("\n".join(converted), encoding="utf-8")
        selected.append(str(image.relative_to(ROOT)))
        boxes_count += len(converted)
    selected_images = [str(images / Path(name).name) for name in selected]
    (prepared / "test.txt").write_text("\n".join(selected_images), encoding="utf-8")
    data = prepared / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(prepared), "train": "test.txt",
                                    "val": "test.txt", "test": "test.txt",
                                    "nc": 1, "names": ["person"]}), encoding="utf-8")
    (prepared / "selection.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    return data, len(selected), boxes_count


def main():
    from ultralytics import YOLO

    out = ROOT / "outputs/checkpoint_comparison"
    out.mkdir(parents=True, exist_ok=True)
    data, image_count, box_count = prepare_test_camera()
    rows, previews, predictions = [], collections.defaultdict(list), []
    times = [0, 15, 60, 115, 135, 155, 210, 260]
    for label, filename in (("stock", "yolov8n.pt"), ("fine_tuned", "best.pt")):
        print(f"Evaluating {label} on rebuilt camera C1 ({image_count} images / {box_count} boxes)", flush=True)
        model = YOLO(str(ROOT / filename))
        metrics = model.val(data=str(data), split="test", classes=[0], imgsz=640,
                            device="cpu", batch=8, workers=0, plots=False,
                            project=str(ROOT / ".cache/checkpoint_evaluation"),
                            name=label, exist_ok=True, verbose=False)
        precision, recall = float(metrics.box.mp), float(metrics.box.mr)
        rows.append({"dataset": "RetailQueue held-out camera C1", "model": label,
                     "images": image_count, "person_boxes": box_count, "precision": precision, "recall": recall,
                     "f1": 2*precision*recall/max(precision+recall, 1e-9),
                     "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
                     "weights_sha256": file_sha256(ROOT / filename)})
        cap = cv2.VideoCapture(str(ROOT / "datasets/demo/retail_extended.mp4"))
        try:
            for second in times:
                cap.set(cv2.CAP_PROP_POS_MSEC, second*1000)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot read comparison frame at {second}s")
                result = model.predict(frame, imgsz=1280, conf=.25, iou=.5,
                                       classes=[0], device="cpu", verbose=False)[0]
                boxes = result.boxes.data.cpu().numpy()
                predictions.append({"model": label, "second": second, "boxes": boxes.tolist()})
                if second in (0, 115, 210, 260):
                    preview = cv2.resize(result.plot(labels=False), (640, 360))
                    header = np.full((30, 640, 3), 25, dtype=np.uint8)
                    cv2.putText(header, f"{label}  |  source t={second}s  |  confidence >= 0.25",
                                (10, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
                    previews[second].append(cv2.vconcat([header, preview]))
        finally:
            cap.release()
    pd.DataFrame(rows).to_csv(out / "heldout_camera_comparison.csv", index=False)
    cv2.imwrite(str(out / "video_comparison.jpg"), cv2.vconcat([cv2.hconcat(previews[t]) for t in sorted(previews)]))
    metadata = {"checkpoint_sha256": file_sha256(ROOT / "best.pt"),
                "versions": {p: version(p) for p in ("ultralytics", "torch", "numpy", "opencv-python")},
                "heldout_protocol": "Notebook 03 camera C1, dHash<=15 connected components; exact perceptual dedup; cashier/customer/owner -> person. Ultralytics default validation thresholds; P/R at maximum F1.",
                "reproduction_note": f"Current OpenCV deduplication selected {image_count} images / {box_count} boxes; the archived Mac run used 51 / 238. Both models use the identical rebuilt sample in this comparison. Do not overwrite or equate the archived scores.",
                "selected_images": json.loads((data.parent / "selection.json").read_text(encoding="utf-8")),
                "video_protocol": "Eight selected frames, same 1280 image size, confidence .25, NMS IoU .5; visual check only, no video ground-truth boxes or wait labels.",
                "video_predictions": predictions, "heldout_results": rows}
    (out / "comparison.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).drop(columns="weights_sha256").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
