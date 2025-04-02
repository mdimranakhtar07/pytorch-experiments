"""
Custom Dataset + DataLoader.
Minimal example: wrap a list of (input, label) pairs generated in memory.
Main thing: __len__ and __getitem__.
"""
import torch
from torch.utils.data import Dataset, DataLoader


class ToyDataset(Dataset):
    def __init__(self, n: int = 1000, d: int = 10):
        torch.manual_seed(0)
        self.X = torch.randn(n, d)
        self.y = (self.X.sum(dim=1) > 0).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.X[i], self.y[i]


def main():
    ds = ToyDataset()
    dl = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)
    print(f"len: {len(ds)}")
    for xb, yb in dl:
        print("batch shapes:", xb.shape, yb.shape, "label balance:", yb.float().mean().item())
        break


if __name__ == "__main__":
    main()
