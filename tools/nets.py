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


N_COORD = 102                                            # preprocess F=104: 51 points x (x, y), then left / right present
HANDS = (slice(18, 60), slice(60, 102))                  # left / right hand coords (after the 9 pose points)
VEL_SCALE = 5.0                                          # frame deltas are ~1/T of the positions: bring them to a similar range


class VelNet(nn.Module):
    """Any net above with velocity input: x (B, T, F) -> cat[x, masked frame deltas of the 102 coords].
    A hand's delta is 0 unless that hand is present in both frames (a hand appearing / disappearing is not motion).
    Added 2026-12-21: signer CV (5 folds x 5 seeds, same epochs) balanced acc GRU 0.841 -> 0.912; raise-and-hold
    rejected (app rule, 0.4) 0.505 -> 0.910 (up in every fold). The model.pt input stays F=104: deltas are made here."""
    def __init__(self, inner, f_in, n_cls):
        super().__init__()
        self.net = inner(f_in + N_COORD, n_cls)

    def forward(self, x):                                # (B, T, F)
        c = x[:, :, :N_COORD]
        d = torch.zeros_like(c)
        d[:, 1:] = c[:, 1:] - c[:, :-1]
        pres = x[:, :, N_COORD:N_COORD + 2]
        both = torch.zeros_like(pres)
        both[:, 1:] = pres[:, 1:] * pres[:, :-1]
        for h, sl in enumerate(HANDS):
            d[:, :, sl] = d[:, :, sl] * both[:, :, h:h + 1]
        return self.net(torch.cat([x, d * VEL_SCALE], -1))


ARCHS = {"gru": GRUNet, "cnn": CNNNet,
         "gru_vel": lambda f_in, n_cls: VelNet(GRUNet, f_in, n_cls),
         "cnn_vel": lambda f_in, n_cls: VelNet(CNNNet, f_in, n_cls)}
