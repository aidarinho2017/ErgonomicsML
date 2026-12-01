"""Local browser interface for ErgoGuard."""

import base64
import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from ultralytics import YOLO

from features import aggregate_sequence, extract_frame_features
from inference import Predictor


class Analyzer:
    def __init__(self):
        self.predictor = Predictor()
        self.pose = YOLO("yolo11n-pose.pt")
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.sequence = deque(maxlen=20)
        self.missing_frames = 0
        self.lock = threading.Lock()

    def reset(self):
        with self.lock:
            self.sequence.clear()
            self.missing_frames = 0

    def process(self, frame):
        with self.lock:
            result = self.pose.predict(
                frame, device=self.device, imgsz=640, conf=0.35, verbose=False
            )[0]
            annotated = result.plot(boxes=False)
            people = result.keypoints.data.cpu().numpy() if result.keypoints is not None else []
            features = extract_frame_features(people[0]) if len(people) == 1 else None

            if features is None:
                self.missing_frames += 1
                if self.missing_frames >= 10:
                    self.sequence.clear()
                status = "Keep one full body visible in the frame"
                state = "waiting"
            else:
                self.missing_frames = 0
                self.sequence.append(features)
                temporal = aggregate_sequence(self.sequence)
                if temporal is None or len(self.sequence) < 10:
                    status = "Observing your movement..."
                    state = "observing"
                else:
                    unsafe = self.predictor.probability(temporal)
                    confidence = max(unsafe, 1 - unsafe)
                    if confidence < self.predictor.metadata["uncertainty_threshold"]:
                        status = "Prediction uncertain — adjust your camera position"
                        state = "waiting"
                    elif unsafe >= self.predictor.metadata["decision_threshold"]:
                        status = f"Potentially unsafe lifting pattern — {unsafe:.0%} confidence"
                        state = "unsafe"
                    else:
                        status = f"No unsafe pattern detected — {1 - unsafe:.0%} confidence"
                        state = "safe"

            ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                raise RuntimeError("Could not encode the analyzed frame")
            image = base64.b64encode(encoded).decode("ascii")
            return {"status": status, "state": state, "image": f"data:image/jpeg;base64,{image}"}


def create_app(analyzer=None):
    app = Flask(__name__, static_folder=None)
    frontend = Path(__file__).parents[1] / "frontend"
    current_analyzer = analyzer

    def get_analyzer():
        nonlocal current_analyzer
        if current_analyzer is None:
            current_analyzer = Analyzer()
        return current_analyzer

    @app.get("/")
    def index():
        return send_from_directory(frontend, "index.html")

    @app.post("/analyze")
    def analyze():
        uploaded = request.files.get("frame")
        if uploaded is None:
            return jsonify(error="A camera frame is required"), 400
        frame = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify(error="The camera frame could not be decoded"), 400
        return jsonify(get_analyzer().process(frame))

    @app.post("/reset")
    def reset():
        get_analyzer().reset()
        return ("", 204)

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=8000, threaded=False)
