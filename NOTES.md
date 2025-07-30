# Things I keep relearning in PyTorch

- **`model.train()` vs `model.eval()`** — matters for Dropout and BatchNorm. Forgetting `.eval()` before validation silently inflates variance.
- **`opt.zero_grad()`** — gradients accumulate by default. Forget this once, spend an hour debugging.
- **`with torch.no_grad():`** around eval / inference. 2x speedup and saves memory.
- **`.to(device)`** needs to happen on **both** the model and every tensor. An obscure error usually means one tensor is on CPU while the rest are on GPU.
- **`num_workers > 0`** on a DataLoader is a free 2-4x speedup on anything non-trivial.
- **`torch.manual_seed`** is not enough — also set `numpy.random.seed` and, on GPU, `torch.cuda.manual_seed_all`. And `cudnn.deterministic = True` if you really need bit-exact.
- **BatchNorm hates batch size = 1**. Evaluating single samples → dumb variance. Use `.eval()` or switch to GroupNorm.

## Debugging checklist
1. Is loss actually going down at all in the first 10 steps? If no, LR is wrong or data is broken.
2. Can the model overfit a batch of 2 samples to ~0 loss? If no, the model is broken.
3. Are input shapes what you expect? `print(x.shape)` at every layer once.
4. Are labels what you expect? Print 5 at random.
