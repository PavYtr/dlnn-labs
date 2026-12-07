import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

from models import make_model


def fashion_mnist(root, train, transform):
    FashionMNIST.mirrors = [
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
    ]
    return FashionMNIST(root, train=train, transform=transform, download=True)


@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    model.eval()
    loss, correct, count = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss += cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(1) == labels).sum().item()
        count += len(labels)
    return loss / count, correct / count


def load_final(base):
    metadata = json.loads((base / "results/selection.json").read_text())
    model = make_model(metadata["config"])
    model.load_state_dict(torch.load(base / "final_model.pt", map_location="cpu", weights_only=True))
    return model.eval(), metadata


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, metadata = load_final(base)
    dataset = fashion_mnist(base / "data", train=False, transform=ToTensor())
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0, drop_last=False)
    loss, accuracy = evaluate(model, loader)
    print(f"{metadata['config']}: test loss={loss:.6f}, test accuracy={accuracy:.4%}")
