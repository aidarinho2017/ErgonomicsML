import cv2
import torch
from features import extract_features
from ultralytics import YOLO

# Load pretrained pose estimation model
model = YOLO("yolo11n-pose.pt")

# Select GPU if available
device = 0 if torch.cuda.is_available() else "cpu"

# Open webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    # Neural network inference
    results = model.predict(
        frame,
        device=device,
        imgsz=640,
        conf=0.5,
        verbose=False
    )

    result = results[0]

    if result.keypoints is not None:

        people = result.keypoints.data.cpu().numpy()

        if len(people) == 1:

            features = extract_features(people[0])

            if features is not None:
                print(features.round(1))

    # Draw skeletons and bounding boxes
    annotated_frame = result.plot()

    cv2.imshow("ErgoGuard AI", annotated_frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
