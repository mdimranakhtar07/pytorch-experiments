"""
AMP (automatic mixed precision) training on MNIST.
Roughly 2x speedup on GPU, essentially no accuracy hit.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([transforms.ToTensor()])
    tr = datasets.MNIST("data", train=True, download=True, transform=tf)
    dl = DataLoader(tr, batch_size=256, shuffle=True, num_workers=2)

    model = MLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = GradScaler(enabled=(device == "cuda"))

    model.train()
    for epoch in range(2):
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with autocast(enabled=(device == "cuda")):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        print(f"epoch {epoch+1}  last loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
