"""
LR range test: exponentially ramp LR, record loss. Pick LR where loss is still
decreasing just before it blows up.
Based on Leslie Smith, "Cyclical Learning Rates for Training Neural Networks".
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def lr_find(model, dl, opt, start_lr=1e-7, end_lr=1.0, num_iter=200, device="cpu"):
    factor = (end_lr / start_lr) ** (1 / num_iter)
    lrs, losses = [], []
    lr = start_lr
    it = iter(dl)
    model.train()

    for i in range(num_iter):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl)
            x, y = next(it)
        x, y = x.to(device), y.to(device)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()

        lrs.append(lr)
        losses.append(loss.item())
        lr *= factor
        if loss.item() > 4 * min(losses):
            break
    return lrs, losses


def main():
    torch.manual_seed(0)
    X = torch.randn(2000, 20)
    y = (X.sum(dim=1) > 0).long()
    dl = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)

    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2))
    opt = torch.optim.SGD(model.parameters(), lr=1e-7)
    lrs, losses = lr_find(model, dl, opt)

    for lr, l in zip(lrs[::20], losses[::20]):
        print(f"lr={lr:.2e}  loss={l:.4f}")


if __name__ == "__main__":
    main()
