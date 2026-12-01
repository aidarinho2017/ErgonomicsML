<div align="center">

# ErgoGuard AI

**Local, real-time lifting posture feedback with YOLO Pose and machine learning.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://github.com/aidarinho2017/ErgonomicsML/actions/workflows/ci.yml/badge.svg)](https://github.com/aidarinho2017/ErgonomicsML/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Runs locally](https://img.shields.io/badge/inference-local_only-70d7ff)](#privacy)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#model-results) · [Contributing](CONTRIBUTING.md)

</div>

ErgoGuard is an open-source research prototype that watches a lifting movement through a laptop
webcam, extracts a human skeleton with YOLO Pose, and flags patterns that resemble the
higher-risk examples in its training data. It runs locally and provides immediate visual and
audio feedback in a minimal browser interface.

> [!IMPORTANT]
> ErgoGuard is not a medical device or an injury predictor. A monocular camera cannot measure
> load, spinal forces, grip quality, fatigue, or individual capacity. Treat its output as a
> research screening prompt—not as ergonomic or clinical advice.

## Highlights

- Real-time skeleton overlay from a standard webcam
- Joint-angle and temporal movement features, not raw images, for classification
- Random Forest, Logistic Regression, and a custom PyTorch MLP compared on participant-disjoint splits
- Explicit handling for missing keypoints, multiple people, and uncertain predictions
- Immediate red warning and browser audio cue for a confident elevated-pattern prediction
- Local browser app with optional CUDA acceleration and one-command Docker startup
- Reproducible dataset preparation, training, saved metrics, and an executed experiment notebook

## Quick start

### Local Python

Python 3.11+ and Linux are recommended.

```bash
git clone https://github.com/aidarinho2017/ErgonomicsML.git
cd ErgonomicsML
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/web_app.py
```

Open [http://localhost:8000](http://localhost:8000), select **Enable Camera**, and allow camera
access. Keep one full body visible from the side for the clearest pose estimate. Stop the server
with `Ctrl+C`.

### Docker

With Docker Compose and the NVIDIA Container Toolkit installed:

```bash
./run.sh
```

Then open [http://localhost:8000](http://localhost:8000). Camera and audio are handled by the
browser; the container runs pose estimation and classification. The current Compose configuration
expects an NVIDIA GPU. Local Python inference falls back to CPU automatically.

## How it works

```text
Browser webcam
      │
      ▼
YOLO11n Pose ──► keypoint quality checks
      │
      ▼
8 joint measurements per frame
(left/right knee, hip, elbow, and torso inclination)
      │
      ▼
20-frame window ──► mean / std / min / max / range / velocity
      │
      ▼
Selected classifier ──► safe / uncertain / elevated-pattern warning
```

Required keypoints below `0.5` confidence are rejected. Prediction pauses when the full body is
missing, more than one person is visible, fewer than ten valid frames have been collected, or
classifier confidence is below `0.70`. The first confident elevated-pattern result triggers the
warning; audio has a three-second cooldown.

## Model results

The saved experiment uses seed `42` and splits by participant—never by frame or video. Six people
are used for training, three for validation/model selection, and three untouched people (`a`,
`rd`, `ss`) for the final test. Only the selected model is evaluated on the test split.

| Model | Split | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Random Forest | Validation | 0.290 | 0.276 | 0.889 | 0.421 |
| Logistic Regression | Validation | 0.355 | 0.310 | 1.000 | **0.474** |
| PyTorch MLP | Validation | 0.323 | 0.269 | 0.778 | 0.400 |
| Logistic Regression | Held-out test | 0.769 | 0.857 | 0.750 | 0.800 |

Logistic Regression is saved as `models/best_model.joblib`. Its weak validation F1 and much
higher test F1 reveal substantial participant/environment variance. The test score is not a
stable estimate of field performance. Exact outputs are in [`results/experiment.json`](results/experiment.json)
and [`results/model_comparison.csv`](results/model_comparison.csv).

## Dataset

Experiments use the real-world [SAFELIFT dataset](https://zenodo.org/records/18243098), published
under CC BY-NC-SA 4.0. It contains controlled lifting videos in four environments and annotations
for hand distance, vertical position, and displacement. The download is approximately 511 MB.

This project derives a simplified Revised NIOSH Lifting Equation index from those annotations,
assuming a 10 kg load, neutral frequency, and neutral coupling. `LI >= 1.2` is used as an
*elevated-geometry research target*. It is not an official safety boundary; it preserves enough
participant diversity for leakage-resistant splitting in this small usable subset.

After label and pose-quality filtering, the saved experiment contains 108 sequences from 12
participants: 62 elevated and 46 lower-index sequences. Of 182 source videos, 108 were usable.
Dataset labels come from task geometry rather than expert visual ratings, and some environments
and labels are confounded by participant.

## Reproduce the experiment

```bash
python src/download_dataset.py
python src/prepare_dataset.py
python src/train.py
python -m pytest -q
jupyter notebook notebooks/ergoguard_experiments.ipynb
```

The downloader verifies published MD5 checksums. Raw archives and extracted videos are ignored by
Git. Training deterministically replaces the selected model, metadata, and result files for the
same software and hardware stack. Verify GPU availability with `python check_gpu.py`. If PyTorch
does not match your driver, use the [official PyTorch installer](https://pytorch.org/get-started/locally/).

## Repository structure

```text
frontend/       Browser interface
models/         Selected model and inference metadata
notebooks/      Executed exploration and model-comparison notebook
results/        Saved machine-readable experiment results
src/            Feature extraction, training, inference, and dataset tools
tests/          Pipeline and web-interface tests
```

Key entry points: `src/web_app.py` serves live analysis, `src/features.py` defines shared features,
`src/prepare_dataset.py` processes SAFELIFT, and `src/train.py` evaluates and saves models. The
native OpenCV interface remains available at `src/inference.py`.

## Privacy

Webcam frames are sent only from your browser to the ErgoGuard process running on your own
machine. The application contains no analytics, accounts, cloud inference, or external AI API.
Frames are processed in memory and are not saved by the web app.

## Limitations

- Small, controlled dataset with only 12 usable participants
- Labels are simplified geometry targets, not expert-reviewed technique assessments
- Sensitivity to camera angle, occlusion, loose clothing, and incomplete body visibility
- No knowledge of lifted weight, repetition frequency, fatigue, pain, or personal capacity
- No medical, occupational-safety, or ergonomic validation

Do not test with a heavy object or intentionally place yourself in an unsafe position. Use an
empty box and stop if a movement causes discomfort.

## Contributing

Bug reports, dataset improvements, documentation fixes, and carefully evaluated model changes are
welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request and follow the
[Code of Conduct](CODE_OF_CONDUCT.md). Report security concerns using [`SECURITY.md`](SECURITY.md),
not a public issue.

## License and attribution

ErgoGuard is licensed under the [GNU Affero General Public License v3.0](LICENSE). Ultralytics YOLO
is used under AGPL-3.0. The SAFELIFT dataset is separately licensed under CC BY-NC-SA 4.0.

SAFELIFT: G. Dibenedetto et al., *Safety-Aware Feedback for Ergonomic Lifting & Injury-Free Tasks*,
IUI 2026, [DOI 10.1145/3742413.3789143](https://doi.org/10.1145/3742413.3789143).
