
import cv2
import torch
import pandas as pd
import time
import uuid

from pathlib import Path
from collections import Counter
from ultralytics import YOLO
from features import extract_features, FRAME_FEATURE_NAMES


model = YOLO("yolo11n-pose.pt")
device = 0 if torch.cuda.is_available() else "cpu"

cap = cv2.VideoCapture(0)

person_id = input("Participant ID: ")

data = []
counts = Counter()

label = "standing"
recording = False
recording_id = None
last_sample = 0

labels = {
    ord("1"): "standing",
    ord("2"): "squat",
    ord("3"): "stoop"
}

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    result = model.predict(
        frame,
        device=device,
        verbose=False
    )[0]

    annotated = result.plot()

    features = None

    if result.keypoints is not None:

        people = result.keypoints.data.cpu().numpy()

        if len(people) == 1:
            features = extract_features(people[0])

    now = time.monotonic()

    # Collect at most five samples per second
    if recording and features is not None:
        if now - last_sample >= 0.2:

            row = dict(zip(FRAME_FEATURE_NAMES, features))

            row["label"] = label
            row["person_id"] = person_id
            row["recording_id"] = recording_id

            data.append(row)
            counts[label] += 1

            last_sample = now

    status = "RECORDING" if recording else "PAUSED"
    quality = "OK" if features is not None else "Missing joints"

    cv2.putText(
        annotated,
        f"{label} | {status} | {quality}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0) if recording else (255, 255, 255),
        2
    )

    cv2.putText(
        annotated,
        f"Samples: {dict(counts)}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("Collect Training Data", annotated)

    key = cv2.waitKey(1) & 0xFF

    if key in labels:
        label = labels[key]
        recording = False

    elif key == ord("r"):
        recording = not recording

        if recording:
            recording_id = uuid.uuid4().hex

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

path = Path("data/raw/postures.csv")
path.parent.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(data)

if not df.empty:

    df.to_csv(
        path,
        mode="a",
        header=not path.exists(),
        index=False
    )

    print("Saved samples:", len(df))
    print(df["label"].value_counts())

else:
    print("No samples collected.")
