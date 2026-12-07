from torch import nn


def stem(batch_norm=True):
    layers = []
    for inputs, outputs in ((1, 16), (16, 32)):
        layers.extend([
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs) if batch_norm else nn.Identity(),
            nn.ReLU(),
            nn.MaxPool2d(2),
        ])
    return nn.Sequential(*layers)


class Block(nn.Module):
    def __init__(self, shortcut):
        super().__init__()
        self.shortcut = shortcut
        self.branch = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
        )

    def forward(self, x):
        branch = self.branch(x)
        return (branch + x if self.shortcut else branch).relu()


def make_model(code):
    if code == "A":
        return nn.Sequential(
            nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10),
        )
    if code in ("B", "C", "D"):
        return nn.Sequential(
            stem(batch_norm=code != "B"), nn.Flatten(),
            nn.Linear(1568, 64), nn.ReLU(), nn.Linear(64, 10),
        )
    if code in ("E", "F"):
        return nn.Sequential(
            stem(), *(Block(shortcut=code == "F") for _ in range(6)),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10),
        )
    raise ValueError(f"Неизвестная конфигурация: {code}")
