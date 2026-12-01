from collections.abc import Sequence

import numpy as np


FRAME_FEATURE_NAMES = [
    "left_knee", "right_knee", "left_hip", "right_hip",
    "left_elbow", "right_elbow", "left_torso", "right_torso",
]
STATS = ["mean", "std", "min", "max", "range", "velocity"]
FEATURE_NAMES = [f"{name}_{stat}" for name in FRAME_FEATURE_NAMES for stat in STATS]


def calculate_angle(a, b, c):
    a, b, c = np.asarray(a)[:2], np.asarray(b)[:2], np.asarray(c)[:2]
    ba, bc = a - b, c - b
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator < 1e-8:
        return np.nan
    return np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denominator, -1, 1)))


def torso_angle(shoulder, hip):
    return calculate_angle(shoulder, hip, hip[:2] + np.array([0, -100]))


def extract_frame_features(keypoints, min_conf=0.5):
    """Return eight view-dependent joint angles from one COCO-17 pose."""
    keypoints = np.asarray(keypoints)
    if keypoints.shape != (17, 3):
        return None
    required = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    if np.any(keypoints[required, 2] < min_conf):
        return None
    values = np.array([
        calculate_angle(keypoints[11], keypoints[13], keypoints[15]),
        calculate_angle(keypoints[12], keypoints[14], keypoints[16]),
        calculate_angle(keypoints[5], keypoints[11], keypoints[13]),
        calculate_angle(keypoints[6], keypoints[12], keypoints[14]),
        calculate_angle(keypoints[5], keypoints[7], keypoints[9]),
        calculate_angle(keypoints[6], keypoints[8], keypoints[10]),
        torso_angle(keypoints[5], keypoints[11]),
        torso_angle(keypoints[6], keypoints[12]),
    ], dtype=np.float32)
    return values if np.all(np.isfinite(values)) else None


def aggregate_sequence(frames: Sequence):
    """Aggregate a pose sequence while retaining motion magnitude over time."""
    values = np.asarray(frames, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 3 or values.shape[1] != len(FRAME_FEATURE_NAMES):
        return None
    velocity = np.mean(np.abs(np.diff(values, axis=0)), axis=0)
    stats = np.column_stack((
        values.mean(0), values.std(0), values.min(0), values.max(0),
        np.ptp(values, axis=0), velocity,
    ))
    result = stats.reshape(-1).astype(np.float32)
    return result if np.all(np.isfinite(result)) else None


# Compatibility for the original manual collector.
extract_features = extract_frame_features
