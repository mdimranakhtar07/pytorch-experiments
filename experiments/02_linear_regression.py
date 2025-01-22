"""
Linear regression from scratch in PyTorch — no nn.Module, no optim.
Goal: see the training loop at its lowest level.
"""
import torch


def make_data(n=200, noise=0.1):
    torch.manual_seed(0)
    X = torch.linspace(-1, 1, n).unsqueeze(1)
    y = 2 * X + 1 + noise * torch.randn_like(X)
    return X, y


def main():
    X, y = make_data()
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    lr = 0.1

    for epoch in range(300):
        y_hat = X * w + b
        loss = ((y_hat - y) ** 2).mean()
        loss.backward()

        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
            w.grad.zero_()
            b.grad.zero_()

        if epoch % 50 == 0:
            print(f"epoch {epoch:3d}  loss {loss.item():.4f}  w {w.item():.3f}  b {b.item():.3f}")

    print(f"final: w={w.item():.3f}  b={b.item():.3f}  (true: w=2.0, b=1.0)")


if __name__ == "__main__":
    main()
