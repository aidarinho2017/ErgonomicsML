"""Extract YOLO pose sequences from the public SAFELIFT videos."""

import argparse
import json
import re
from pathlib import Path

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

from features import FEATURE_NAMES, aggregate_sequence, extract_frame_features


def number(value):
    return float(value) if isinstance(value, (int, float)) else None


def lifting_index(annotation, load_kg=10.0):
    """Simplified RNLE LI with neutral frequency/coupling multipliers."""
    start, end = annotation["action_start"], annotation["action_end"]

    def position(item):
        horizontal = number(item.get("hand_distance_horizontal_from_mid_ankles_cm"))
        if horizontal is None:
            horizontal = number(item.get("box_distance_horizontal_from_mid_ankles_cm"))
        return horizontal, number(item.get("hand_vertical_distance_from_floor_cm"))

    (h1, v1), (h2, v2) = position(start), position(end)
    if None in (h1, v1, h2, v2):
        return None
    distance = max(abs(v2 - v1), 25.0)

    def recommended_weight(horizontal, vertical, asymmetry):
        hm = min(1.0, 25.0 / max(horizontal, 25.0))
        vm = max(0.0, 1.0 - 0.003 * abs(vertical - 75.0))
        dm = min(1.0, 0.82 + 4.5 / distance)
        am = max(0.0, 1.0 - 0.0032 * number(asymmetry or 0))
        return 23.0 * hm * vm * dm * am

    rwls = [
        recommended_weight(h1, v1, start.get("angle_of_asymmetry_degree", 0)),
        recommended_weight(h2, v2, end.get("angle_of_asymmetry_degree", 0)),
    ]
    return max(load_kg / value for value in rwls if value > 0)


def participant_id(filename):
    match = re.match(r"[A-Za-z]+", Path(filename).stem)
    return match.group(0).lower() if match else Path(filename).stem


def video_features(path, annotation, pose_model, device, sample_fps=5):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(fps / sample_fps))
    start = int(annotation["action_start"]["video_second"] * fps)
    end = int(annotation["action_end"]["video_second"] * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    sequence, frame_index = [], start
    while frame_index <= end:
        ok, frame = cap.read()
        if not ok:
            break
        if (frame_index - start) % step == 0:
            result = pose_model.predict(frame, device=device, imgsz=640, conf=0.35, verbose=False)[0]
            if result.keypoints is not None and len(result.keypoints.data) == 1:
                features = extract_frame_features(result.keypoints.data[0].cpu().numpy())
                if features is not None:
                    sequence.append(features)
        frame_index += 1
    cap.release()
    return aggregate_sequence(sequence), len(sequence)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/safelift"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/safelift_features.csv"))
    parser.add_argument("--weights", default="yolo11n-pose.pt")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--li-threshold", type=float, default=1.2,
                        help="Research target for elevated lifting geometry (not a clinical cutoff)")
    args = parser.parse_args()

    annotations = json.loads((args.data / "annotations.json").read_text())
    by_name = {}
    for path in (args.data / "videos").rglob("*.mp4"):
        # Environment 4 archives add this suffix although annotations do not.
        annotation_name = path.name.replace("_anonymized.mp4", ".mp4")
        by_name.setdefault(annotation_name, []).append(path)

    model = YOLO(args.weights)
    device = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for annotation in annotations[: args.limit]:
        li = lifting_index(annotation)
        if li is None:
            continue
        for path in by_name.get(annotation["video"], []):
            features, valid_frames = video_features(path, annotation, model, device)
            if features is None:
                continue
            row = dict(zip(FEATURE_NAMES, features))
            row.update(video_id=str(path.relative_to(args.data)),
                       participant_id=participant_id(annotation["video"]),
                       label=int(li >= args.li_threshold), lifting_index=li,
                       valid_frames=valid_frames, source="SAFELIFT")
            rows.append(row)
            print(f"{len(rows):3d} {path.name}: label={row['label']} frames={valid_frames}")

    if not rows:
        raise RuntimeError("No usable videos found; check SAFELIFT files and YOLO detections")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Saved {len(rows)} sequences to {args.output}")


if __name__ == "__main__":
    main()
