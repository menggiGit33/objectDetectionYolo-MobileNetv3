
from detector.model import build_model
from detector.config import (
    DATA_YAML,
    IMGSZ,
    BATCH,
    EPOCHS,
    DEVICE,
    PRETRAINED_WEIGHTS,
    PROJECT_NAME,
    EXPERIMENT_NAME
)

def train_yolo():
    print("🚗 Starting YOLO Car Detection Training")

    model = build_model(PRETRAINED_WEIGHTS)

    model.train(
        data=DATA_YAML,
        imgsz=IMGSZ,
        epochs=EPOCHS,
        batch=BATCH,
        device=DEVICE,
        project=PROJECT_NAME,
        name=EXPERIMENT_NAME,
        exist_ok=True
    )

    print("✅ Training completed")

if __name__ == "__main__":
    train_yolo()
