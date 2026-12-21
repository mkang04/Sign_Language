"""nets.VelNet: velocity input (masked frame deltas) for the ASL models.

    .venv\\Scripts\\python.exe -m unittest tools.test_nets
"""
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nets as N  # noqa: E402


class Captured(torch.nn.Module):
    """Stands in for the inner net: keeps what VelNet passes to it."""
    def __init__(self, f_in, n_cls):
        super().__init__()
        self.f_in, self.n_cls, self.seen = f_in, n_cls, None

    def forward(self, x):
        self.seen = x
        return torch.zeros(x.shape[0], self.n_cls)


def clip(t=6):
    x = torch.zeros(1, t, 104)
    x[0, :, :102] = torch.arange(t, dtype=torch.float32)[:, None]   # every coord moves +1 per frame
    x[0, :, 102:] = 1.0                                              # both hands present
    return x


class VelNetTests(unittest.TestCase):
    def run_vel(self, x):
        net = N.VelNet(Captured, 104, 6)
        net(x)
        return net.net.f_in, net.net.seen[0, :, 104:] / N.VEL_SCALE    # inner input size, deltas

    def test_input_is_the_clip_plus_one_delta_per_coord(self):
        f_in, d = self.run_vel(clip())
        self.assertEqual(f_in, 104 + 102)
        self.assertTrue(torch.all(d[0] == 0))                       # no delta for the first frame
        self.assertTrue(torch.allclose(d[1:], torch.ones(5, 102)))

    def test_a_hand_appearing_or_disappearing_is_not_motion(self):
        x = clip()
        x[0, 2, 102] = 0.0                                          # left hand missing in frame 2
        x[0, 2, 18:60] = 0.0
        _, d = self.run_vel(x)
        pose, left, right = d[:, :18], d[:, 18:60], d[:, 60:102]   # delta columns follow the coord order
        self.assertTrue(torch.all(left[2] == 0) and torch.all(left[3] == 0))   # gone, and back again
        self.assertTrue(torch.all(left[4] == 1))
        self.assertTrue(torch.all(right[2:4] == 1))                 # the other hand is unaffected
        self.assertTrue(torch.all(pose[2:4] == 1))

    def test_registered_archs_run_on_preprocessed_input(self):
        x = torch.randn(3, 32, 104)
        for arch in ("gru_vel", "cnn_vel"):
            self.assertEqual(tuple(N.ARCHS[arch](104, 6)(x).shape), (3, 6))


if __name__ == "__main__":
    unittest.main()
