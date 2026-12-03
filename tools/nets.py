"""Model architectures, shared by train.py and infer.py (model.pt stores only weights + the arch name)."""
import torch
import torch.nn as nn


class GRUNet(nn.Module):
    def __init__(self, f_in, n_cls, hidden=64, drop=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(f_in, hidden), nn.ReLU(), nn.Dropout(drop))
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(4 * hidden, n_cls))

    def forward(self, x):                                # (B, T, F)
        h, _ = self.gru(self.inp(x))
        return self.head(torch.cat([h.mean(1), h.amax(1)], -1))


class CNNNet(nn.Module):
    def __init__(self, f_in, n_cls, ch=64, drop=0.3):
        super().__init__()
        blk = lambda i, o, d: nn.Sequential(nn.Conv1d(i, o, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(o),  # noqa: E731
                                            nn.ReLU(), nn.Dropout(drop))
        self.net = nn.Sequential(blk(f_in, ch, 1), blk(ch, ch, 2), blk(ch, ch, 4))
        self.head = nn.Linear(2 * ch, n_cls)

    def forward(self, x):
        h = self.net(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(2), h.amax(2)], -1))


ARCHS = {"gru": GRUNet, "cnn": CNNNet}
