"""
Char-RNN for name classification (which language is this name from?).
Tiny model, still works. Teaches me how RNNs process sequences one char at a time.
"""
import string
import torch
import torch.nn as nn
import torch.nn.functional as F


ALL_LETTERS = string.ascii_letters + " .,;'"
N_LETTERS = len(ALL_LETTERS)


def letter_to_index(l: str) -> int:
    return ALL_LETTERS.index(l)


def line_to_tensor(line: str) -> torch.Tensor:
    t = torch.zeros(len(line), 1, N_LETTERS)
    for i, c in enumerate(line):
        t[i][0][letter_to_index(c)] = 1
    return t


class CharRNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.i2h = nn.Linear(input_size + hidden_size, hidden_size)
        self.i2o = nn.Linear(input_size + hidden_size, output_size)

    def forward(self, x, hidden):
        combined = torch.cat((x, hidden), 1)
        hidden = torch.tanh(self.i2h(combined))
        out = self.i2o(combined)
        return out, hidden

    def init_hidden(self):
        return torch.zeros(1, self.hidden_size)


def main():
    # placeholder: in real training we'd load a names dataset
    model = CharRNN(N_LETTERS, 128, 18)
    print("model:", sum(p.numel() for p in model.parameters()), "params")
    hidden = model.init_hidden()
    t = line_to_tensor("Hinton")
    for i in range(t.size(0)):
        out, hidden = model(t[i], hidden)
    print("logits for 'Hinton':", out.detach())


if __name__ == "__main__":
    main()
