"""Minimal local ErgoGuard webcam application."""

import json
import atexit
import shutil
import subprocess
import tempfile
import time
import wave
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from ultralytics import YOLO

from features import aggregate_sequence, extract_frame_features
from model import PostureNet


class AudioAlert:
    def __init__(self):
        self.player = shutil.which("pw-play") or shutil.which("aplay")
        self.path = None
        if self.player:
            handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            handle.close()
            self.path = Path(handle.name)
            samples = (np.sin(2 * np.pi * 880 * np.arange(0.18 * 44100) / 44100) * 16000).astype(np.int16)
            with wave.open(str(self.path), "wb") as output:
                output.setparams((1, 2, 44100, len(samples), "NONE", "not compressed"))
                output.writeframes(samples.tobytes())
            atexit.register(lambda: self.path.unlink(missing_ok=True))
        else:
            print("Audio warning unavailable: install pipewire-bin or alsa-utils")

    def play(self):
        if self.player:
            command = [self.player, str(self.path)]
            if Path(self.player).name == "aplay":
                command.insert(1, "-q")
            subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class Predictor:
    def __init__(self, model_dir="models"):
        model_dir = Path(model_dir)
        self.metadata = json.loads((model_dir / "metadata.json").read_text())
        artifact = model_dir / self.metadata["artifact"]
        if artifact.suffix == ".joblib":
            self.model = joblib.load(artifact)
            self.kind = "sklearn"
        else:
            checkpoint = torch.load(artifact, map_location="cpu", weights_only=True)
            self.model = PostureNet(checkpoint["input_size"])
            self.model.load_state_dict(checkpoint["state_dict"])
            self.model.eval()
            self.mean = checkpoint["mean"]
            self.scale = checkpoint["scale"]
            self.kind = "torch"

    def probability(self, features):
        row = np.asarray(features, dtype=np.float32).reshape(1, -1)
        if self.kind == "sklearn":
            return float(self.model.predict_proba(row)[0, 1])
        row = (row - self.mean) / self.scale
        with torch.no_grad():
            return float(torch.sigmoid(self.model(torch.tensor(row, dtype=torch.float32)))[0])


def main():
    predictor = Predictor()
    audio = AudioAlert()
    pose = YOLO("yolo11n-pose.pt")
    device = 0 if torch.cuda.is_available() else "cpu"
    camera, enabled = None, False
    sequence = deque(maxlen=20)
    missing_frames = 0
    last_alert = float("-inf")
    button = (330, 650, 630, 705)

    def toggle(event, x, y, _flags, _param):
        nonlocal camera, enabled
        if event != cv2.EVENT_LBUTTONUP or not (button[0] <= x <= button[2] and button[1] <= y <= button[3]):
            return
        if enabled:
            camera.release()
            camera, enabled = None, False
            sequence.clear()
        else:
            candidate = cv2.VideoCapture(0)
            if candidate.isOpened():
                camera, enabled = candidate, True
            else:
                candidate.release()

    window = "ErgoGuard AI"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, toggle)
    while True:
        canvas = np.zeros((720, 960, 3), dtype=np.uint8)
        status, color = "Camera disabled", (255, 255, 255)
        warning = False
        if enabled:
            ok, frame = camera.read()
            if not ok:
                camera.release()
                camera, enabled = None, False
                status = "Camera unavailable"
            else:
                result = pose.predict(frame, device=device, imgsz=640, conf=0.35, verbose=False)[0]
                annotated = result.plot(boxes=False)
                people = result.keypoints.data.cpu().numpy() if result.keypoints is not None else []
                features = extract_frame_features(people[0]) if len(people) == 1 else None
                if features is None:
                    missing_frames += 1
                    status = "Position one full body in view"
                    color = (180, 220, 255)
                    if missing_frames >= 10:
                        sequence.clear()
                else:
                    missing_frames = 0
                    sequence.append(features)
                    temporal = aggregate_sequence(sequence)
                    if temporal is None or len(sequence) < 10:
                        status = "Observing movement..."
                    else:
                        unsafe_probability = predictor.probability(temporal)
                        confidence = max(unsafe_probability, 1 - unsafe_probability)
                        if confidence < predictor.metadata["uncertainty_threshold"]:
                            status = f"Uncertain ({confidence:.0%}) - adjust camera position"
                            color = (180, 220, 255)
                        elif unsafe_probability >= predictor.metadata["decision_threshold"]:
                            status = f"WARNING: Potentially unsafe lifting pattern ({unsafe_probability:.0%})"
                            color, warning = (0, 0, 255), True
                        else:
                            status = f"No unsafe pattern detected ({1 - unsafe_probability:.0%})"
                            color = (255, 255, 255)
                height, width = annotated.shape[:2]
                scale = min(960 / width, 600 / height)
                preview = cv2.resize(annotated, (round(width * scale), round(height * scale)))
                x, y = (960 - preview.shape[1]) // 2, (600 - preview.shape[0]) // 2
                canvas[y:y + preview.shape[0], x:x + preview.shape[1]] = preview

        now = time.monotonic()
        if warning and now - last_alert >= 3:
            audio.play()
            last_alert = now

        cv2.putText(canvas, status, (30, 635), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.rectangle(canvas, button[:2], button[2:], (255, 210, 120), 2)
        label = "Disable Camera" if enabled else "Enable Camera"
        cv2.putText(canvas, label, (button[0] + 45, button[1] + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            audio.play()
        if key in (ord("q"), 27):
            break

    if camera is not None:
        camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
