"""Train a research-only rib-fracture classifier using authorized VinDr-CXR files.

Expected extracted layout:
    <data-dir>/Train/*.dicom
    <data-dir>/Test/*.dicom
    <data-dir>/Annotations/annotations_train.csv
    <data-dir>/Annotations/annotations_test.csv

The annotation CSVs must come from the matching official PhysioNet release.
"""
import argparse
import csv
import random
import re
from pathlib import Path

import numpy as np
import pydicom
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import image_model as im

OUTPUT_PATH = im.BASE_DIR / "models" / "rib_fracture_model.pt"
CLASSES = ["NO_RIB_FRACTURE", "RIB_FRACTURE"]
IMAGE_EXTENSIONS = {".dcm", ".dicom", ".jpg", ".jpeg", ".png"}


def _find_child(parent: Path, name: str) -> Path:
    for child in parent.iterdir():
        if child.is_dir() and child.name.lower() == name.lower():
            return child
    raise FileNotFoundError(f"Expected folder '{name}' inside {parent}")


def _read_fracture_ids(annotation_path: Path) -> set[str]:
    with annotation_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"No CSV header found in {annotation_path}")
        fields = {field.strip().lower(): field for field in reader.fieldnames}
        image_field = fields.get("image_id") or fields.get("_image_id")
        class_field = fields.get("class_name") or fields.get("_class_name")
        if image_field is None or class_field is None:
            raise ValueError(
                f"{annotation_path} must contain image_id and class_name columns"
            )
        return {
            str(row[image_field]).strip().lower()
            for row in reader
            if row.get(class_field)
            and re.sub(r"[^a-z]+", " ", row[class_field].lower()).strip() == "rib fracture"
        }


def _index_images(folder: Path, fracture_ids: set[str]) -> list[tuple[Path, int]]:
    files = sorted(
        (path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.as_posix().lower(),
    )
    if not files:
        raise ValueError(f"No supported X-ray files found in {folder}")

    records_by_id: dict[str, tuple[Path, int]] = {}
    for path in files:
        image_id = path.stem.lower()
        label = int(image_id in fracture_ids)
        previous = records_by_id.get(image_id)
        if previous is None or path.suffix.lower() in {".dcm", ".dicom"}:
            records_by_id[image_id] = (path, label)
    records = list(records_by_id.values())
    if len({label for _, label in records}) < 2:
        raise ValueError(
            f"Both rib-fracture and no-rib-fracture labels are required in {folder}"
        )
    return records


def _load_image(path: Path) -> Image.Image:
    if path.suffix.lower() not in {".dcm", ".dicom"}:
        with Image.open(path) as image:
            return image.convert("RGB")

    dicom = pydicom.dcmread(path)
    pixels = np.asarray(dicom.pixel_array, dtype=np.float32)
    if pixels.ndim > 2:
        pixels = pixels[0]
    pixels = pixels * float(getattr(dicom, "RescaleSlope", 1)) + float(
        getattr(dicom, "RescaleIntercept", 0)
    )
    low, high = np.percentile(pixels, (0.5, 99.5))
    if high <= low:
        raise ValueError(f"Image has no usable intensity range: {path}")
    pixels = np.clip((pixels - low) / (high - low), 0, 1)
    if getattr(dicom, "PhotometricInterpretation", "") == "MONOCHROME1":
        pixels = 1 - pixels
    grayscale = (pixels * 255).astype(np.uint8)
    return Image.fromarray(grayscale).convert("RGB")


class VinDrDataset(Dataset):
    def __init__(self, records: list[tuple[Path, int]], transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label = self.records[index]
        image = _load_image(path)
        return self.transform(image), torch.tensor(label, dtype=torch.long)


def _evaluate(model, loader, device):
    model.eval()
    targets, probabilities = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            targets.extend(labels.tolist())

    predictions = [int(probability >= 0.5) for probability in probabilities]
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    return {
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "confusion_matrix": matrix.tolist(),
        "samples": len(targets),
    }


def train(data_dir: Path, epochs: int, batch_size: int, workers: int, seed: int):
    if not data_dir.is_absolute():
        data_dir = im.BASE_DIR / data_dir
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    annotations = _find_child(data_dir, "Annotations")
    train_images = _find_child(data_dir, "Train")
    test_images = _find_child(data_dir, "Test")
    train_records = _index_images(
        train_images, _read_fracture_ids(annotations / "annotations_train.csv")
    )
    test_records = _index_images(
        test_images, _read_fracture_ids(annotations / "annotations_test.csv")
    )
    train_labels = [label for _, label in train_records]
    fit_records, val_records = train_test_split(
        train_records,
        test_size=0.15,
        random_state=seed,
        stratify=train_labels,
    )
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = im.TF
    train_loader = DataLoader(
        VinDrDataset(fit_records, train_transform),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
    )
    val_loader = DataLoader(
        VinDrDataset(val_records, eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )
    test_loader = DataLoader(
        VinDrDataset(test_records, eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )

    device = im.DEVICE
    model = im.build_model(len(CLASSES)).to(device)
    fit_labels = [label for _, label in fit_records]
    class_counts = np.bincount(fit_labels, minlength=len(CLASSES))
    class_weights = torch.tensor(
        len(train_labels) / (len(CLASSES) * class_counts),
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    best_score = -1.0
    best_state = None

    print(
        f"Training samples: {len(fit_records)}; validation samples: {len(val_records)}; "
        f"official test samples: {len(test_records)}"
    )
    print(
        f"Training class counts: no fracture={int(class_counts[0])}, "
        f"rib fracture={int(class_counts[1])}; device={device}"
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)

        validation = _evaluate(model, val_loader, device)
        average_loss = total_loss / len(fit_records)
        print(
            f"epoch {epoch + 1}/{epochs}: loss={average_loss:.4f}, "
            f"validation balanced accuracy={validation['balanced_accuracy']:.3f}, "
            f"validation ROC-AUC={validation['roc_auc']:.3f}"
        )
        if validation["roc_auc"] > best_score:
            best_score = validation["roc_auc"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint")
    model.load_state_dict(best_state)
    test_metrics = _evaluate(model, test_loader, device)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "classes": CLASSES,
        "source": "VinDr-CXR (credentialed PhysioNet dataset)",
        "validation_best_roc_auc": best_score,
        "official_test_metrics": test_metrics,
    }, OUTPUT_PATH)
    print(f"Official test metrics: {test_metrics}")
    print(f"Saved research model to {OUTPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args.data_dir, args.epochs, args.batch_size, args.workers, args.seed)
