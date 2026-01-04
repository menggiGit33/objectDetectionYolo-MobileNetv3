import time
import torch
from tqdm.auto import tqdm
from transformers import ViTImageProcessor, ViTForImageClassification


def train(
    model,
    processor,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    epochs=20,
    patience=5,
    min_delta=1e-4,
    save_dir="vit_best",
):
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    early_stop_counter = 0
    best_epoch = 0

    for epoch in range(epochs):
        start_time = time.time()

        # ===================== TRAIN =====================
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{epochs} [TRAIN]",
            leave=False,
        )

        for images, labels in train_bar:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(pixel_values=images)
            loss = criterion(outputs.logits, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            preds = outputs.logits.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

            train_bar.set_postfix(
                loss=f"{train_loss / (train_bar.n + 1):.4f}",
                acc=f"{100 * train_correct / train_total:.2f}%",
            )

        train_loss /= len(train_loader)
        train_acc = train_correct / train_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        # ===================== VALIDATION =====================
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        val_bar = tqdm(
            val_loader,
            desc=f"Epoch {epoch + 1}/{epochs} [VAL]",
            leave=False,
        )

        with torch.no_grad():
            for images, labels in val_bar:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(pixel_values=images)
                loss = criterion(outputs.logits, labels)

                val_loss += loss.item()
                preds = outputs.logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

                val_bar.set_postfix(
                    loss=f"{val_loss / (val_bar.n + 1):.4f}",
                    acc=f"{100 * val_correct / val_total:.2f}%",
                )

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # ===================== EARLY STOP (VAL LOSS) =====================
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            early_stop_counter = 0
            print(f"✓ Val loss improved to {val_loss:.4f}")
        else:
            early_stop_counter += 1

        # ===================== BEST MODEL (VAL ACC) =====================
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1

            model.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)

        # ===================== LOG =====================
        epoch_time = time.time() - start_time
        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc * 100:.2f}% | "
            f"Time: {epoch_time:.1f}s"
        )

        if early_stop_counter >= patience:
            print(f"\n🛑 Early stopping triggered at epoch {epoch + 1}")
            break

    print(f"\n✅ Best Val Acc: {best_val_acc * 100:.2f}% at epoch {best_epoch}")
    return history


if __name__ == "__main__":
    # ===== Example bootstrap (you already have these elsewhere) =====
    model_name = "WinKawaks/vit-small-patch16-224"
    num_labels = 8

    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = ViTImageProcessor.from_pretrained(model_name)
    model = ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    ).to(device)

    #
