import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from features import FEATURE_NAMES, aggregate_sequence, calculate_angle, extract_frame_features
from prepare_dataset import lifting_index, participant_id
from web_app import create_app


def test_angles_and_sequence_shape():
    assert calculate_angle([0, 0], [0, 1], [1, 1]) == 90
    sequence = np.arange(8 * 4, dtype=float).reshape(4, 8)
    result = aggregate_sequence(sequence)
    assert result.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(result).all()


def test_missing_keypoint_is_rejected():
    keypoints = np.ones((17, 3), dtype=float)
    keypoints[:, 2] = 0.9
    keypoints[15, 2] = 0.1
    assert extract_frame_features(keypoints) is None


def test_label_and_participant_parsing():
    annotation = {
        "action_start": {"box_distance_horizontal_from_mid_ankles_cm": 25,
                         "hand_vertical_distance_from_floor_cm": 75,
                         "angle_of_asymmetry_degree": 0},
        "action_end": {"box_distance_horizontal_from_mid_ankles_cm": 25,
                       "hand_vertical_distance_from_floor_cm": 100,
                       "angle_of_asymmetry_degree": 0},
    }
    assert 0 < lifting_index(annotation) < 1
    assert participant_id("gd_0006.mp4") == "gd"
    assert participant_id("A. TERRA-CARRIOLA LAT 1.mp4") == "a"


def test_web_page_and_frame_validation():
    client = create_app().test_client()
    page = client.get("/")
    assert page.status_code == 200
    assert b"Enable Camera" in page.data
    assert client.post("/analyze").status_code == 400
