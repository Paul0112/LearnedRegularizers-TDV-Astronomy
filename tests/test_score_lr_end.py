"""score_training_iterations: the lr decays geometrically from lr to lr_end (default lr/10), on CPU."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tdv.adabelief import AdaBelief
from tdv.model import TDV
from tdv.parameter_learning_wrapper import ParameterLearningWrapper
from tdv.score_training import score_training_iterations


def _run(lr_end):
    torch.manual_seed(0)
    reg = ParameterLearningWrapper(TDV(in_channels=1, num_features=8, multiplier=1, num_mb=1, num_scales=2,
                                       zero_mean=True), device="cpu", scale_init=1.0)
    data = [torch.rand(2, 1, 16, 16) for _ in range(2)]
    seen = []
    orig = AdaBelief.step

    def spy(self, *a, **k):
        seen.append(self.param_groups[0]["lr"])
        return orig(self, *a, **k)

    AdaBelief.step = spy
    try:
        score_training_iterations(reg, data, data[:1], 4, sigma_range=(0.05, 0.15), sigma_val=[0.1],
                                  lr=5e-4, lr_end=lr_end, device="cpu")
    finally:
        AdaBelief.step = orig
    return seen, reg


def test_lr_end():
    seen, reg = _run(1e-4)
    assert abs(seen[0] - 5e-4) < 1e-12 * 5e-4 and abs(seen[-1] - 1e-4) < 1e-12 * 1e-4, seen
    assert abs(reg.scale.item() - 1.0) < 0.1  # scale_init is used
    seen_default, _ = _run(None)
    assert abs(seen_default[-1] - 5e-5) < 1e-12 * 5e-5  # default: lr/10


if __name__ == "__main__":
    test_lr_end()
    print("OK test_lr_end")
