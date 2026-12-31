"""A tiny CPU run checks that P-L2 reaches all three phases on RGB tensors."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdv.bilevel_training import bilevel_training
from tdv.model import TDV
from tdv.noise import poisson_observation
from tdv.operators import get_operator
from tdv.parameter_learning_wrapper import ParameterLearningWrapper
from tdv.score_training import score_training_iterations


def test_rgb_pl2():
    torch.manual_seed(123)
    data = [torch.rand(2, 3, 16, 16)]
    model = TDV(in_channels=3, num_features=4, num_mb=1, num_scales=2, k1_norm="spectral_joint")
    reg = ParameterLearningWrapper(model, device="cpu", scale_init=1.0)
    physics, fidelity = get_operator("Denoising", "cpu")
    x = data[0].clone().requires_grad_()
    y = poisson_observation(x.detach(), (5, 100))
    grad = torch.autograd.grad(fidelity(x, y, physics).sum(), x)[0]
    assert torch.equal(grad, x - y) and torch.equal(grad, fidelity.grad(x, y, physics))
    opts = dict(device="cpu", peak_range=(5, 100), peak_val=[5, 50], lr=1e-4)
    before = model.K1.weight.detach().clone()
    score_training_iterations(reg, data, data, 2, channels_last=True, bf16=True, **opts)
    assert not torch.equal(before, model.K1.weight)
    for mode in ("IFT", "JFB"):
        model.requires_grad_(mode == "JFB")
        before = model.K1.weight.detach().clone()
        alpha = reg.alpha.detach().clone()
        _, loss, val, *_ = bilevel_training(
            reg, physics, fidelity, 1., data, data, mode=mode, epochs=1, validation_epochs=1,
            channels_last=mode == "JFB", reg=mode == "JFB", lower_level_max_iter=15, **opts
        )
        assert len(loss) == len(val) == 1 and torch.isfinite(torch.tensor(loss + val)).all()
        assert torch.equal(before, model.K1.weight) == (mode == "IFT")
        assert not torch.equal(alpha, reg.alpha)
        assert all(torch.isfinite(p).all() for p in reg.parameters())


if __name__ == "__main__":
    test_rgb_pl2()
