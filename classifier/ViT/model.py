from transformers import ViTImageProcessor, ViTForImageClassification
import torch


def load_vit_model(
    model_name: str = "classifier\ViT\vit_best\vit_model.pth",
    num_labels: int = 8,
    device: str | None = None
):
    """
    Load ViT processor and classification model.

    Args:
        model_name (str): HuggingFace model name
        num_labels (int): number of output classes
        device (str): 'cuda' or 'cpu'. Auto-detect if None.

    Returns:
        processor, model
    """

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = ViTImageProcessor.from_pretrained(model_name)

    model = ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        ignore_mismatched_sizes=True
    )

    model.to(device)

    return processor, model


if __name__ == "__main__":
    processor, model = load_vit_model()

    print("ViT loaded successfully")
    print("Num labels:", model.config.num_labels)
    print("Device:", next(model.parameters()).device)
