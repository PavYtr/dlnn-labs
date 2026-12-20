import csv
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import FashionMNIST

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
CACHE = ROOT / "data"
REV = "457c7aea80b608b44786bd3193556c727028bd6d"
URL = f"https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/resolve/{REV}/pytorch_model.bin"
transform = T.Compose([
    T.Grayscale(3),
    T.Resize((248, 248), T.InterpolationMode.BICUBIC),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def samples(train):
    data = ROOT.parent / "lab2/data"
    if not (data / "FashionMNIST/raw").exists():
        data = CACHE
    ds = FashionMNIST(data, train=train, transform=transform, download=data == CACHE)
    rng = np.random.default_rng(4101 if train else 4102)
    labels = ds.targets.numpy()
    indices = np.stack([rng.permutation(np.flatnonzero(labels == c)) for c in range(10)])
    return ds, indices


def models():
    torch.manual_seed(4103)
    c = timm.create_model("deit_tiny_patch16_224", num_classes=0)
    weights = torch.hub.load_state_dict_from_url(
        URL, model_dir=str(CACHE), file_name=f"deit_{REV[:7]}.bin",
        map_location="cpu", weights_only=True,
    )
    a = deepcopy(c)
    a.load_state_dict({k: v for k, v in weights.items() if not k.startswith("head.")})
    b = deepcopy(a)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))

    torch.manual_seed(4104)
    head = nn.Linear(192, 10)
    for model in (a, b, c):
        model.requires_grad_(False)
        model.head = deepcopy(head)
        assert all(torch.equal(x, y) for x, y in zip(model.head.parameters(), head.parameters()))
    b.blocks[-1].requires_grad_(True)
    return {"A": a, "B": b, "C": c}


def parts(model):
    layers = {"head": model.head}
    if model.blocks[-1].norm1.weight.requires_grad:
        layers["blocks.11"] = model.blocks[-1]
    return layers


def optimizer(model):
    params = [p for layer in parts(model).values() for p in layer.parameters()]
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    actual = [p for group in opt.param_groups for p in group["params"]]
    assert len(actual) == len(set(actual))
    assert set(actual) == {p for p in model.parameters() if p.requires_grad}
    return opt


def self_check(original, x, y):
    model = deepcopy(original).eval()
    layers = parts(model)
    for layer in layers.values():
        layer.train()
    opt = optimizer(model)
    seen = {}

    def capture_norm(module, inputs, output):
        seen["tokens"] = output.detach()

    def capture_head(module, inputs):
        seen["input"] = inputs[0].detach()

    model.norm.register_forward_hook(capture_norm)
    model.head.register_forward_pre_hook(capture_head)
    logits = model(x)
    tokens = seen["tokens"]
    cls_diff = (seen["input"] - tokens[:, 0]).abs().max().item()
    patch_diff = (tokens[:, 0] - tokens[:, 1]).abs().max().item()
    assert cls_diff == 0 and patch_diff > 0
    assert x.shape == (10, 3, 224, 224) and logits.shape == (10, 10)

    nn.functional.cross_entropy(logits, y).backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
        else:
            assert p.grad is None
    nonzero = {k: any(p.grad.any() for p in layer.parameters()) for k, layer in layers.items()}
    assert all(nonzero.values())
    opt.step()
    before = dict(original.named_parameters())
    changed = [k for k, p in model.named_parameters() if not torch.equal(p, before[k])]
    assert all(before[k].requires_grad for k in changed)
    assert all(any(k.startswith(name + ".") for k in changed) for name in layers)
    return dict(batch=list(x.shape), logits=list(logits.shape), head_cls=cls_diff,
                cls_patch=patch_diff, nonzero_grad=nonzero, changed=changed,
                frozen_unchanged=True, frozen_grad_absent=True, trainable_grad_finite=True)


def epoch(model, loader, opt=None):
    model.eval()
    if opt:
        for layer in parts(model).values():
            layer.train()
    total_loss = correct = count = 0
    with torch.set_grad_enabled(opt is not None):
        for x, y in loader:
            if opt:
                opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if opt:
                loss.backward()
                opt.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count, correct


def fit(name, model, train, val, orders, log):
    opt = optimizer(model)
    best = -1
    seconds = 0
    for i, order in enumerate(orders, 1):
        loader = DataLoader(train, batch_size=32, sampler=order)
        start = perf_counter()
        loss, acc, _ = epoch(model, loader, opt)
        elapsed = perf_counter() - start
        seconds += elapsed
        val_loss, val_acc, correct = epoch(model, val)
        log.writerow([name, i, loss, acc, val_loss, val_acc, correct, elapsed])
        print(f"{name} {i}  train {acc:.1%}  val {correct}/300  {elapsed:.2f} s")
        if correct > best:
            best, chosen = correct, i
            torch.save(model.state_dict(), OUT / f"{name}.pt")
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(epoch=chosen, val_accuracy=best / 300, trainable=params, seconds=seconds)


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n")


def main():
    torch.set_num_threads(5)
    OUT.mkdir(exist_ok=True)
    ds, idx = samples(train=True)
    train = Subset(ds, idx[:, :100].ravel().tolist())
    val = Subset(ds, idx[:, 100:130].ravel().tolist())
    assert set(train.indices).isdisjoint(val.indices)
    generator = torch.Generator().manual_seed(4105)
    orders = [torch.randperm(1000, generator=generator).tolist() for _ in range(5)]

    runs = models()
    x, y = next(iter(DataLoader(train, batch_size=10, sampler=range(0, 1000, 100))))
    assert y.tolist() == list(range(10))
    checks = {name: self_check(model, x, y) for name, model in runs.items()}
    save("checks.json", checks)
    for name, check in checks.items():
        print(name, check["batch"], "->", check["logits"], check["head_cls"], check["cls_patch"])

    validation = DataLoader(val, batch_size=32)
    with (OUT / "epochs.csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["mode", "epoch", "train_loss", "train_accuracy", "val_loss",
                      "val_accuracy", "val_correct", "train_seconds"])
        results = {k: fit(k, m, train, validation, orders, log) for k, m in runs.items()}

    for name, model in runs.items():
        model.load_state_dict(torch.load(OUT / f"{name}.pt", weights_only=True))
    ds, idx = samples(train=False)
    test = Subset(ds, idx[:, :100].ravel().tolist())
    save("indices.json", {"official_train": {"train": train.indices, "validation": val.indices},
                          "official_test": {"test": test.indices}})
    for name, model in runs.items():
        loss, acc, correct = epoch(model, DataLoader(test, batch_size=32))
        results[name].update(test_loss=loss, test_accuracy=acc, test_correct=correct)
        print(name, results[name])
    save("results.json", results)


if __name__ == "__main__":
    main()
