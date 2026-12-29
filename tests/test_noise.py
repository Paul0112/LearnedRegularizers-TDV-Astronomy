"""tdv/noise.py: the noise has the sizes and the correlation it says, in 2D and 3D, and training uses it."""
import sys
from pathlib import Path

import torch
from deepinv.optim import L2
from deepinv.physics import Denoising

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdv import noise
from tdv.bilevel_training import bilevel_training
from tdv.model import TDV
from tdv.parameter_learning_wrapper import ParameterLearningWrapper
from tdv.score_training import score_training_iterations

RANGE = (10 / 255, 40 / 255)
SHAPES = ((64, 1, 128, 128), (24, 1, 48, 48, 48))


def lag(v, k):
    return float((v[..., k:] * v[..., :-k]).mean() / (v * v).mean())


def test_smooth_noise():
    for shape in SHAPES:
        torch.manual_seed(0)
        v = noise.smooth_noise(torch.zeros(shape), 3.0)
        assert abs(float(v.var()) - 1) < 0.05
        assert abs(lag(v, 5) - 0.4994) < 0.05  # exp(-d^2 / (4 w^2)) at d = 5


def test_sigma_map():
    for n, *shape in SHAPES:
        torch.manual_seed(0)
        s = noise.sigma_map(torch.zeros(8 * n, *shape), RANGE)
        assert RANGE[0] * 0.999 <= float(s.min()) and float(s.max()) <= RANGE[1] * 1.001
        assert abs(float((s ** 2).mean() ** 0.5) / noise.rms(RANGE, True) - 1) < 0.05
        assert abs(float((s < 20 / 255).float().mean()) - 0.5) < 0.08  # log-uniform: half below sqrt(10 * 40)
        inside = s.log().flatten(1).std(1).median()  # the reflection and the small cubes lower it a little
        assert 0.18 < float(inside) < 0.32, inside


def test_zone_noise():
    for shape in SHAPES:
        torch.manual_seed(0)
        e = noise.zone_noise(torch.zeros(shape), RANGE)
        assert abs(float(e.std()) / noise.rms(RANGE, True) - 1) < 0.1
        assert abs(lag(e, 1) - noise.CORRELATED) < 0.06 and abs(lag(e, 16)) < 0.05


def test_training_uses_it():
    for dim in (2, 3):
        extra = dict(dim=3, pad_mode="symmetric") if dim == 3 else {}
        data = [torch.rand(2, 1, *[16] * dim)]
        ends, losses = [], []
        for zones in (True, False):
            for phase in ("tweedie", "bilevel"):
                torch.manual_seed(0)
                reg = ParameterLearningWrapper(TDV(in_channels=1, num_features=4, multiplier=1, num_mb=1, num_scales=2, zero_mean=True,
                                                   k1_norm="spectral_joint", **extra), device="cpu", scale_init=1.0)
                if phase == "tweedie":
                    score_training_iterations(reg, data, data, 2, sigma_range=RANGE, zones=zones, lr=1e-3, device="cpu")
                else:
                    _, loss, *_ = bilevel_training(reg, Denoising(), L2(sigma=1.0), 1.0, data, data, mode="JFB", lower_level_max_iter=3, device="cpu",
                                     lr=1e-3, epochs=1, validation_epochs=1, sigma_range=RANGE, sigma_val=[0.1], zones=zones)
                    losses += loss
                ends.append(torch.cat([p.detach().flatten() for p in reg.parameters()]))
        assert not torch.equal(ends[0], ends[2]) and losses[0] != losses[1]  # by zones against white
        assert all(e.isfinite().all() for e in ends)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
