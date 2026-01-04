
from ultralytics import YOLO

def build_model(weights: str):

    model = YOLO(weights)
    return model
