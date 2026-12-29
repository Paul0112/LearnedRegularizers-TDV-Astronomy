"""The metrics sent to W&B (with a fake run, on CPU): alpha/scale, weights, gradients, val per sigma."""
import os
import sys

import torch
from deepinv.optim import L2
from deepinv.physics import Denoising

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tdv.bilevel_training import bilevel_training
from tdv.model import TDV
from tdv.parameter_learning_wrapper import ParameterLearningWrapper
from tdv.score_training import score_training_iterations


class FakeRun:
    def __init__(self):
        self.rows = []

    def log(self, metrics, step):
        self.rows.append(dict(metrics))


def model():
    torch.manual_seed(0)
    return ParameterLearningWrapper(TDV(in_channels=1, num_features=8, multiplier=1, num_mb=1, num_scales=2,
                                        zero_mean=True, k1_norm="spectral_joint"), device="cpu", scale_init=1.0)


def keys(run):
    return set().union(*run.rows)


def test_metrics():
    data = [torch.rand(2, 1, 16, 16) for _ in range(2)]
    run = FakeRun()
    score_training_iterations(model(), data, data[:1], 10, sigma_range=(0.05, 0.15), sigma_val=[0.1],
                              lr=5e-4, lr_end=1e-4, device="cpu", log_every=5, wandb_run=run)
    k = keys(run)
    for need in ("params/alpha", "params/scale", "params/exp_scale", "params/weight_norm", "params/k1_joint_gain",
                 "grad/norm", "grad/alpha", "grad/scale", "val/psnr_sigma25.5"):
        assert need in k, (need, k)

    run = FakeRun()
    bilevel_training(model(), Denoising(), L2(sigma=1.0), 1.0, data, data[:1], mode="JFB", lower_level_max_iter=8,
                     device="cpu", lr=1e-3, stages=[(2, 1e-3, False), (4, 1e-3, False), (6, 1e-4, False)],
                     val_every_iterations=2, sigma_range=(0.05, 0.15), sigma_val=[0.1], wandb_run=run)
    k = keys(run)
    for need in ("params/alpha", "params/rel_update", "params/k1_joint_gain", "grad/norm", "grad/scale",
                 "val/psnr_sigma25.5", "train/loss"):
        assert need in k, (need, k)
    g = [r["params/k1_joint_gain"] for r in run.rows if "params/k1_joint_gain" in r]
    assert all(x <= 1 + 1e-3 for x in g), g


if __name__ == "__main__":
    test_metrics()
    print("OK test_metrics")
