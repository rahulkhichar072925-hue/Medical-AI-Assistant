"""Medical image classification (chest X-ray etc.) with transfer learning + Grad-CAM.

Train:  python image_model.py --data data/xray --epochs 5
Layout: data/xray/train/<class_name>/*.jpg   and   data/xray/val/<class_name>/*.jpg
        (e.g. Kaggle "Chest X-Ray Images (Pneumonia)": NORMAL / PNEUMONIA)
The same pipeline works for any image modality (CT slices, skin lesions, ECG chart images)
-- just train on a different folder and save to a different model file.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets, models, transforms

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "xray_model.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_model(num_classes, pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    m = models.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def train(data_dir, epochs=5, lr=1e-4, batch_size=32):
    data_dir = Path(data_dir)
    if not data_dir.is_absolute():
        data_dir = BASE_DIR / data_dir
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training data folder not found: {train_dir}")
    if not val_dir.is_dir():
        raise FileNotFoundError(f"Validation data folder not found: {val_dir}")
    aug = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomRotation(8), TF])
    tr = datasets.ImageFolder(str(train_dir), transform=aug)
    va = datasets.ImageFolder(str(val_dir), transform=TF)
    tl = torch.utils.data.DataLoader(tr, batch_size=batch_size, shuffle=True)
    vl = torch.utils.data.DataLoader(va, batch_size=batch_size)
    model = build_model(len(tr.classes)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in vl:
                p = model(x.to(DEVICE)).argmax(1).cpu()
                correct += (p == y).sum().item()
                total += len(y)
        print(f"epoch {ep + 1}/{epochs}  val acc = {correct / total:.3f}")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": tr.classes}, MODEL_PATH)
    print("saved", MODEL_PATH)


def load(model_path=MODEL_PATH):
    model_path = Path(model_path)
    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path
    if not model_path.exists():
        return None
    ck = torch.load(model_path, map_location=DEVICE)
    m = build_model(len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(DEVICE).eval(), ck["classes"]


class GradCAM:
    def __init__(self, model, layer):
        self.acts = self.grads = None
        def save_activations(*args):
            self.acts = args[2]

        def save_gradients(*args):
            self.grads = args[2][0]

        layer.register_forward_hook(save_activations)
        layer.register_full_backward_hook(save_gradients)
        self.model = model

    def __call__(self, x, idx):
        self.model.zero_grad()
        out = self.model(x)
        out[0, idx].backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1, keepdim=True))
        cam = nn.functional.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()


def predict(pil_img, loaded_model=None):
    """Returns (list[(class, prob)], heatmap_overlay PIL image). Raises if no trained model."""
    loaded = loaded_model if loaded_model is not None else load()
    if loaded is None:
        raise FileNotFoundError("No trained image model found. Run: python image_model.py --data data/xray")
    model, classes = loaded
    img = pil_img.convert("RGB")
    x = TF(img).unsqueeze(0).to(DEVICE)
    x.requires_grad_(True)
    cam_engine = GradCAM(model, model.layer4[-1])
    with torch.enable_grad():
        probs = torch.softmax(model(x), 1)[0]
        idx = int(probs.argmax())
        cam = cam_engine(x, idx)
    from matplotlib import cm
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
    base = np.array(img.resize((224, 224)))
    overlay = Image.fromarray((0.6 * base + 0.4 * heat).astype(np.uint8))
    ranked = sorted(zip(classes, probs.detach().cpu().tolist()), key=lambda t: -t[1])
    return ranked, overlay


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/xray")
    ap.add_argument("--epochs", type=int, default=5)
    a = ap.parse_args()
    train(a.data, a.epochs)
