# pytorch-experiments

Self-contained PyTorch scripts I wrote while learning deep learning. Each script in `experiments/` is runnable on CPU (small models / small data).

## Experiments
1. `01_autograd.py` — understanding autograd by hand
2. `02_linear_regression.py` — linear regression from scratch in PyTorch
3. `03_mlp_mnist.py` — MLP on MNIST
4. `04_cnn_cifar10.py` — small CNN on CIFAR-10
5. `05_rnn_charnames.py` — char-RNN for name classification
6. `06_custom_dataset.py` — building a custom Dataset + DataLoader
7. `07_mixed_precision.py` — AMP training
8. `08_lr_finder.py` — LR range test (Leslie Smith's method)

## Run
```
pip install -r requirements.txt
python experiments/03_mlp_mnist.py
```
