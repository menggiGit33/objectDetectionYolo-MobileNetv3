import cv2
import torch
import numpy as np
from ultralytics import YOLO
from torchvision import transforms
from classifier.model import MobileNetV3_DWSpatial

# ========================
# CONFIG
# ========================
VIDEO_PATH = "traffic_test.mp4"
YOLO_MODEL_PATH = "detector/best.pt"
CLS_MODEL_PATH = "classifier/mobilenetv3_best.pth"
LABEL_PATH = "labels.txt"
OUT_VIDEO = "Car_retrieved.mp4"

IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ========================
# LOAD LABELS
# ========================
with open(LABEL_PATH) as f:
    LABELS = [l.strip() for l in f.readlines()]

# ========================
# LOAD MODELS
# ========================
yolo = YOLO(YOLO_MODEL_PATH)

classifier = MobileNetV3_DWSpatial(num_classes=len(LABELS))
classifier.load_state_dict(torch.load(CLS_MODEL_PATH, map_location=DEVICE))
classifier.to(DEVICE)
classifier.eval()

# ========================
# TRANSFORM
# ========================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ========================
# VIDEO IO
# ========================
cap = cv2.VideoCapture(VIDEO_PATH)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUT_VIDEO, fourcc, fps, (w, h))

# ========================
# INFERENCE LOOP
# ========================
with torch.no_grad():
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo(frame, conf=0.4, device=DEVICE)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                img = transform(crop).unsqueeze(0).to(DEVICE)
                pred = classifier(img)
                cls_id = pred.argmax(1).item()
                label = LABELS[cls_id]

                # Draw
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2
                )

        out.write(frame)

cap.release()
out.release()
cv2.destroyAllWindows()
print("Inference finished → output.mp4")