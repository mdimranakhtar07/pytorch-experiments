"""
Autograd from the ground up.

Goal: verify that PyTorch's autograd matches manual gradients for a simple
function, so I actually understand what `.backward()` is computing.

f(x, y) = x^2 * y + y + 2
df/dx = 2xy
df/dy = x^2 + 1
"""
import torch


def f(x, y):
    return x ** 2 * y + y + 2


def main():
    x = torch.tensor(3.0, requires_grad=True)
    y = torch.tensor(4.0, requires_grad=True)
    z = f(x, y)
    z.backward()

    assert torch.isclose(x.grad, torch.tensor(2 * 3.0 * 4.0))
    assert torch.isclose(y.grad, torch.tensor(3.0 ** 2 + 1))
    print(f"dz/dx = {x.grad.item()} (expected {2 * 3.0 * 4.0})")
    print(f"dz/dy = {y.grad.item()} (expected {3.0 ** 2 + 1})")


if __name__ == "__main__":
    main()
