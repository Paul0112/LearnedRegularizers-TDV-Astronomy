"""CPU tests of the bf16 solver, the staged bilevel training and wandb_min.
Run: .venv/bin/python tests/test_bf16_train.py   (or pytest)."""
import os
import sys

import torch

torch.set_num_threads(8)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tdv import wandb_min
import tdv.bilevel_training as bt
from tdv.bilevel_training import bilevel_training, lr_at
from tdv.model import TDV
from tdv.nmAPG import reconstruct_nmAPG
from tdv.operators import get_operator
from tdv.parameter_learning_wrapper import ParameterLearningWrapper

CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights/bilevel_Denoising/TDV_bilevel_JFB_for_Denoising.pt")


def model():
    reg = ParameterLearningWrapper(TDV(in_channels=1, num_features=32, multiplier=1, num_mb=3, num_scales=3, zero_mean=True), device="cpu")
    reg.load_state_dict(torch.load(CKPT, map_location="cpu"))
    return reg


def image(n=1, size=32):
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    x = ((xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.1).float() * 0.6 + 0.2 * xx
    x = x.expand(n, 1, size, size).contiguous()
    return x, x + 0.1 * torch.randn(x.shape, generator=g)


def solve(reg, y, **kw):
    physics, df = get_operator("Denoising", "cpu")
    return reconstruct_nmAPG(y, physics, df, reg, 1.0, 0.1, 300, 1e-3, x_init=y, return_stats=True, **kw)


def test_bf16_false_bit_identical():
    reg = model()
    _, y = image(1)
    a, sa = solve(reg, y)
    b, sb = solve(reg, y, bf16=False)
    assert torch.equal(a, b) and torch.equal(sa["L"], sb["L"]) and sa["steps"] == sb["steps"]


def test_bf16_converges():
    reg = model()
    x, y = image(1)
    a, sa = solve(reg, y)
    b, sb = solve(reg, y, bf16=True)
    d = ((a - b).norm() / a.norm()).item()
    print(f"  bf16 vs fp32: rel. distance {d:.2e}, steps {sa['steps'] + 1} vs {sb['steps'] + 1}, converged {sb['converged'].tolist()}")
    assert torch.isfinite(b).all() and d < 0.05 and b.dtype == y.dtype


def test_lr_schedule():
    lrs = [lr_at(i, 0.005, 5000, 25000) for i in range(25000)]
    assert all(v == 0.005 for v in lrs[:5001])
    assert abs(lrs[-1] - 0.0005) < 1e-12
    assert all(a >= b for a, b in zip(lrs, lrs[1:])) and lrs[5001] < 0.005


def _train(val_every, lower_lr_from=None):
    torch.manual_seed(0)
    physics, df = get_operator("Denoising", "cpu")
    data = torch.rand(4, 1, 24, 24)
    train = torch.utils.data.DataLoader(data, batch_size=2, shuffle=True)
    val = torch.utils.data.DataLoader(data[:2], batch_size=1)
    stages = [(1, 1e-3, True), (2, 1e-3, False), (3, 1e-4, False)]  # a/b/c, one iteration each
    _, ltr, lval, _, _ = bilevel_training(
        model(), physics, df, 1.0, train, val, mode="JFB", lower_level_max_iter=8, device="cpu", lr=1e-3,
        stages=stages, lower_lr_from=lower_lr_from, val_every_iterations=val_every, sigma_range=(0.05, 0.15),
        sigma_val=[0.1],
    )
    return ltr, lval, torch.rand(1)


def test_fork_rng_and_iteration_stop():
    # validation after every iteration vs only at the start and the end: same training stream
    la, va, ra = _train(1)
    lb, vb, rb = _train(1000)
    assert la == lb and torch.equal(ra, rb), "validation consumed the training RNG"
    assert len(va) == 4 and len(vb) == 2  # start + 3 iterations (cut in the middle of the second epoch); start + end
    _train(1000, lower_lr_from=2)


def test_validation_solver():
    # the validation uses its own tolerance and TF32, not those of the stage
    seen, solve = [], bt.reconstruct_nmAPG
    bt.reconstruct_nmAPG = lambda *a, **k: seen.append((k.get("return_stats", False), a[7], k.get("bf16", False))) or solve(*a, **k)
    try:
        physics, df = get_operator("Denoising", "cpu")
        data = [torch.rand(1, 1, 16, 16)]
        bilevel_training(model(), physics, df, 1.0, data, data, mode="JFB", lower_level_max_iter=3, device="cpu", lr=1e-3,
                         stages=[(1, 1e-2, True)], val_every_iterations=1, lower_level_tol_val=1e-3)
    finally:
        bt.reconstruct_nmAPG = solve
    assert seen == [(False, 1e-3, False), (True, 1e-2, True), (False, 1e-3, False)], seen


def test_wandb_min():
    # the venv may have wandb: block the import to simulate its absence
    saved = sys.modules.get("wandb", False)
    sys.modules["wandb"] = None
    try:
        assert wandb_min.open_run({"a": 1}, "auto") is None
    finally:
        if saved is False:
            del sys.modules["wandb"]
        else:
            sys.modules["wandb"] = saved
    assert wandb_min.open_run({}, "no") is None
    wandb_min.log(None, {"a": 1}, 0)
    wandb_min.close(None)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
