"""K1 norm of the TDV: the default (l2, the authors') is unchanged bit for bit, and the analytic
gradient with the joint spectral norm (our checkpoints) matches autograd."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from priors.tdv.model import TDV
from priors.tdv.conv import joint_gain
from priors.parameter_learning_wrapper import ParameterLearningWrapper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "weights/bilevel_Denoising/TDV_bilevel_JFB_for_Denoising_blind10-40_seed0_r2.pt")


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_default_bit_identical():
    torch.manual_seed(0)
    m = TDV(zero_mean=True).double()
    w = m.K1.weight
    w = w - w.mean(dim=(1, 2, 3), keepdim=True)
    ref = w / torch.sum(w ** 2, dim=(1, 2, 3), keepdim=True).sqrt().clip(min=1)
    assert torch.equal(m.K1.get_weight(), ref)
    assert m.K1.bound_norm is True


def test_grad_matches_autograd():
    torch.manual_seed(1)
    regs = []
    if not os.path.isfile(CKPT):
        print(f"note: {CKPT} not found, checking the random model only")
    else:  # a trained checkpoint (joint spectral norm)
        m = ParameterLearningWrapper(TDV(in_channels=1, num_features=32, multiplier=1, num_mb=3, num_scales=3,
                                         zero_mean=True, k1_norm="spectral_joint"), device="cpu").double()
        m.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
        regs.append(m.regularizer)
    # a randomly initialised model with a K1 gain > 1
    r2 = TDV(zero_mean=True, k1_norm="spectral_joint").double()
    r2.K1.weight.data *= 20
    assert joint_gain(r2.K1.weight.double()).item() > 1
    regs.append(r2)
    for r in regs:
        x = torch.rand(2, 1, 64, 64, dtype=torch.float64, requires_grad=True)
        ga = torch.autograd.grad(r.g(x).sum(), x)[0]
        assert rel(r.grad(x.detach()), ga) < 1e-8


if __name__ == "__main__":  # pytest is not installed in the venv
    test_default_bit_identical()
    test_grad_matches_autograd()
    print("ALL PASSED")
