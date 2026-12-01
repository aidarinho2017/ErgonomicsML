# ErgoGuard AI

ErgoGuard is a local research prototype that uses a laptop webcam, YOLO Pose and a small
machine-learning classifier to flag lifting motions whose geometry resembles the higher-risk
examples in its training data. It draws the detected skeleton and shows a red warning only when
the prediction is sufficiently confident.

> This is not a medical device or an injury predictor. A monocular webcam cannot measure load,
> spinal loading, grip quality or fatigue. The output is a screening prompt, not an ergonomic or
> clinical assessment.

## Architecture

```text
webcam/video -> YOLO11n Pose -> joint angles -> 20-frame temporal window
             -> mean/std/min/max/range/velocity -> selected classifier -> UI
```

The eight per-frame measurements are left/right knee, hip, elbow and torso inclination angles.
Frames are rejected if required keypoints have confidence below 0.5. Prediction pauses when the
full body is missing, more than one person is visible, fewer than ten valid frames are available,
or classifier confidence is below 0.70.

The implementation deliberately stays small:

- `src/features.py` is the shared feature definition used by preparation and live inference.
- `src/prepare_dataset.py` extracts pose sequences from real SAFELIFT videos.
- `src/train.py` creates participant-disjoint splits, compares three models and saves the winner.
- `src/web_app.py` and `frontend/index.html` provide the local browser interface.
- `src/inference.py` remains available as the native OpenCV interface.
- `notebooks/ergoguard_experiments.ipynb` contains the saved exploration and comparison output.

## Dataset and label

Experiments use the open [SAFELIFT dataset](https://zenodo.org/records/18243098), published in
2026 under CC BY-NC-SA 4.0. It contains controlled lifting videos in four environments and
annotations for horizontal hand distance, vertical position and displacement. The download is
about 511 MB.

This repository computes a simplified Revised NIOSH Lifting Equation index from those annotations,
assuming a **10 kg load**, neutral frequency and neutral coupling. It uses **LI >= 1.2** as an
*elevated-geometry research target*. The 1.2 threshold is not an official safety boundary; it was
chosen because the official LI >= 1 threshold leaves only two negative participants in the usable
pose subset, making leakage-free train/validation/test evaluation impossible.

After annotation and pose-quality filtering, the saved experiment has 108 sequences from 12
participants: 62 elevated and 46 lower-index sequences. Of 182 source videos, 108 entered the
experiment; the rest lacked the geometry required for a label or a complete usable pose sequence.
Dataset labels are calculated from task geometry rather than expert visual ratings, environments
and labels are confounded for some participants, and the sample is too small to establish broad
webcam generalization.

## Actual model comparison

Random seed: 42. Splits are by participant, never by frame or video. Six people are used for
training, three for model selection, and three untouched people (`a`, `rd`, `ss`) for the final
test. The test set is evaluated only for the selected model.

| Model | Split | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Random Forest | validation | 0.290 | 0.276 | 0.889 | 0.421 |
| Logistic Regression | validation | 0.355 | 0.310 | 1.000 | **0.474** |
| PyTorch MLP | validation | 0.323 | 0.269 | 0.778 | 0.400 |
| Logistic Regression | held-out test | 0.769 | 0.857 | 0.750 | 0.800 |

Logistic Regression is saved as `models/best_model.joblib`. Its weak validation F1 and much higher
test F1 show substantial participant/environment variance. The test result should not be read as a
stable estimate of field performance. The machine-readable results are in `results/experiment.json`.

## Installation

Python 3.11 and Linux are recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The checked-in YOLO pose weights are used locally. PyTorch automatically uses CUDA when available;
verify the RTX 4050 with:

```bash
python check_gpu.py
```

If the CUDA build installed by `requirements.txt` does not match the local driver, install the
appropriate PyTorch wheel from the [official selector](https://pytorch.org/get-started/locally/).

## Run

The trained model and processed features are already present, so the application can be started
directly:

```bash
python src/web_app.py
```

Open **http://localhost:8000**, click **Enable Camera**, and allow camera access in the browser.
The first confident unsafe classification immediately shows a red warning and plays a short tone;
a three-second cooldown prevents continuous noise. Camera frames stay on the local machine and are
sent only to the local ErgoGuard process. Stop the server with `Ctrl+C`.

### Docker: one-command start

On a Linux desktop with Docker Compose and the NVIDIA Container Toolkit installed:

```bash
./run.sh
```

The first run builds the image and starts the browser application at **http://localhost:8000**.
Camera and audio access are handled by the browser; the container only runs pose analysis and uses
the NVIDIA GPU.

To stop, press `Ctrl+C`. Subsequent starts reuse Docker's build cache.

To reproduce the full experiment:

```bash
python src/download_dataset.py
python src/prepare_dataset.py
python src/train.py
python -m pytest -q
jupyter notebook notebooks/ergoguard_experiments.ipynb
```

`download_dataset.py` verifies published MD5 checksums. Raw archives and extracted videos are
ignored by Git. Training overwrites the selected model, metadata and result files deterministically
for the same software/hardware stack.

## Collecting better local data

`src/collect_data.py` remains available for recording consented, participant-tagged webcam angle
samples. A meaningful next evaluation requires more people, both classes for each environment and
camera view, expert-reviewed labels, and external testing on the intended laptop placement. Do not
mix frames from the same person across splits.

## Attribution

SAFELIFT: G. Dibenedetto et al., *Safety-Aware Feedback for Ergonomic Lifting & Injury-Free Tasks*,
IUI 2026, [DOI 10.1145/3742413.3789143](https://doi.org/10.1145/3742413.3789143).
