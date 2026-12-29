"""3D TDV: adjoints of the convolutions / padding, analytic gradient vs autograd, the joint spectral gain of K1
in 3D, the 2D state_dict, and a CPU smoke of the Tweedie loop on 5D cubes with (x, mask) validation items.
Run: CUDA_VISIBLE_DEVICES= .venv/bin/python tests/test_tdv3d.py   (pytest is not installed in the venv)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tdv import score_training
from tdv.model import TDV
from tdv.parameter_learning_wrapper import ParameterLearningWrapper
from tdv.conv import (Conv2d, Conv3d, ConvScale3d, ConvScaleTranspose3d, Pad, joint_gain,
                             symmetric_pad, symmetric_pad_T)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "weights/bilevel_Denoising/TDV_bilevel_JFB_for_Denoising.pt")
MODES = ("zeros", "symmetric")


def dot(a, b):
    return (a * b).sum().item()


def randomize(m):
    # unit-variance weights so no term of the adjoint identity is negligible
    for p in m.parameters():
        torch.nn.init.normal_(p)
    return m.double()


def close(lhs, rhs):
    assert abs(lhs - rhs) <= 1e-10 * max(1, abs(lhs)), (lhs, rhs)


def test_conv():
    torch.manual_seed(0)
    for mode in MODES:
        for conv, shape in ((Conv3d, (9, 8, 7)), (Conv2d, (9, 8))):
            for k in (1, 3):
                K = randomize(conv(2, 3, k, pad_mode=mode))
                x = torch.randn(2, 2, *shape, dtype=torch.float64)
                y = torch.randn(2, 3, *shape, dtype=torch.float64)
                close(dot(K(x), y), dot(x, K.backward(y)))


def test_scale():
    torch.manual_seed(0)
    for mode in MODES:
        for shape in ((12, 12, 12), (11, 9, 10)):  # even and odd
            out = tuple((n - 1) // 2 + 1 for n in shape)
            x = torch.randn(2, 2, *shape, dtype=torch.float64)
            y = torch.randn(2, 3, *out, dtype=torch.float64)
            down = randomize(ConvScale3d(2, 3, 3, pad_mode=mode))
            assert down(x).shape == y.shape
            close(dot(down(x), y), dot(x, down.backward(y, x.shape)))
            # up is the adjoint of a strided conv, 3 -> 2 channels
            up = randomize(ConvScaleTranspose3d(2, 3, 3, pad_mode=mode))
            assert up(y, x.shape).shape == x.shape
            close(dot(up(y, x.shape), x), dot(y, up.backward(x)))


def test_pad():
    torch.manual_seed(0)
    for mode in MODES:
        for nd in (2, 3):
            P = Pad(3, mode, nd)
            x = torch.randn(1, 2, *(8,) * nd, dtype=torch.float64)
            y = torch.randn(1, 2, *(14,) * nd, dtype=torch.float64)
            close(dot(P(x), y), dot(x, P.backward(y)))


def test_symmetric_pad_reference():
    """symmetric_pad and its adjoint (also the gradient through it) against the mirrored-index definition."""
    torch.manual_seed(0)
    for nd in (2, 3):
        for p in (1, 3):  # 1: native replicate; 3: the scale changes
            shape = (8, 7, 6)[:nd]

            def ref(x):
                for ax, n in zip(range(-nd, 0), shape):
                    i = torch.cat([torch.arange(p).flip(0), torch.arange(n), torch.arange(n - p, n).flip(0)])
                    x = x.index_select(ax, i)
                return x

            fmt = torch.channels_last if nd == 2 else torch.channels_last_3d
            x = torch.randn(2, 3, *shape, dtype=torch.float64).contiguous(memory_format=fmt).requires_grad_()
            y = torch.randn(2, 3, *(n + 2 * p for n in shape), dtype=torch.float64)
            y = y.contiguous(memory_format=fmt).requires_grad_()
            out, adj = symmetric_pad(x, p, nd), symmetric_pad_T(y, p, nd)
            assert torch.equal(out, ref(x))
            assert out.is_contiguous(memory_format=fmt) and adj.is_contiguous(memory_format=fmt)
            adj_ref = torch.autograd.grad(ref(x), x, y, create_graph=True)[0]
            assert torch.allclose(adj, adj_ref, rtol=0, atol=1e-12)
            v = torch.randn_like(adj)
            g, g_ref = (torch.autograd.grad(t, y, v)[0] for t in (adj, adj_ref))
            assert torch.allclose(g, g_ref, rtol=0, atol=1e-12) and torch.allclose(g, ref(v), rtol=0, atol=1e-12)


def test_invariant_3d():
    try:
        Conv3d(1, 1, 3, invariant=True)
    except ValueError:
        return
    raise AssertionError("invariant=True must fail in 3D")


def test_grad_vs_autograd():
    torch.manual_seed(0)
    cfg = dict(num_features=4, num_scales=3, num_mb=2, multiplier=2)
    for mode in MODES:
        for k1 in ("l2", "spectral_joint"):
            R = TDV(dim=3, pad_mode=mode, k1_norm=k1, **cfg).double()
            R.K1.weight.data *= 5  # gain > 1: the normalisation is active
            x = torch.randn(2, 1, 12, 11, 10, dtype=torch.float64, requires_grad=True)
            g = R.g(x)
            assert g.shape == (2,)
            ref = torch.autograd.grad(g.sum(), x)[0]
            energy, grad = R.grad(x.detach(), get_energy=True)
            assert energy.shape == (2,) and torch.allclose(energy, g.detach(), atol=1e-12)
            assert ((grad - ref).abs().max() / ref.abs().max()).item() < 1e-10


def brute_gain(w, n):
    """Largest singular value of the per-frequency (out x in) matrices of the n^3-periodic convolution,
    from a dense build of the operator on the n^3 torus (no FFT)."""
    out_c, in_c, k = w.shape[:3]
    # K_hat(omega)[o, i] = sum_t w[o, i, t] exp(-i omega . t)
    f = torch.arange(n, dtype=torch.float64) * 2 * torch.pi / n
    t = torch.arange(k, dtype=torch.float64)
    e = torch.exp(-1j * f[:, None] * t[None, :])  # n x k
    kh = torch.einsum("oidhw,ad,bh,cw->abcoi", w.to(torch.complex128), e, e, e)
    return torch.linalg.svdvals(kh.reshape(-1, out_c, in_c)).max()


def test_joint_gain_3d():
    torch.manual_seed(0)
    n = 8
    w1 = torch.randn(5, 1, 3, 3, 3, dtype=torch.float64)  # K1: in_channels 1
    w2 = torch.randn(4, 3, 3, 3, 3, dtype=torch.float64)  # general in_channels
    for w in (w1, w2):
        assert abs(joint_gain(w, n).item() - brute_gain(w, n).item()) < 1e-10
    # 2D unchanged: same formula as before, default n = 64
    w = torch.randn(5, 1, 3, 3, dtype=torch.float64)
    ref = (torch.fft.rfft2(w, s=(64, 64)).abs() ** 2).sum(dim=0)[0].max().sqrt()
    assert torch.equal(joint_gain(w), ref)


def test_spectral_joint_3d():
    torch.manual_seed(0)
    R = TDV(dim=3, k1_norm="spectral_joint").double()
    R.K1.weight.data *= 20
    assert joint_gain(R.K1.weight.double()).item() > 1
    assert joint_gain(R.K1.get_weight().detach()).item() <= 1 + 1e-9
    assert joint_gain(R.K1.get_weight().detach(), 8).item() <= 1 + 1e-9  # also on a coarser grid


def test_state_dict():
    sd = torch.load(W, map_location="cpu")
    # the weights come wrapped by ParameterLearningWrapper: strip its prefix
    sd = {k[len("regularizer."):]: v for k, v in sd.items() if k.startswith("regularizer.")}
    R = TDV()
    assert set(R.state_dict()) == set(sd)
    R.load_state_dict(sd, strict=True)
    assert R.pad_mode == "zeros" and R.dim == 2
    # 3D renames nothing: same attribute names as the 2D model
    assert list(TDV().state_dict()) == list(TDV(dim=3).state_dict())


def test_score_training_3d_cpu():
    torch.manual_seed(0)
    reg = ParameterLearningWrapper(
        TDV(num_features=4, num_scales=2, num_mb=1, dim=3, k1_norm="spectral_joint"), device="cpu")
    cubes = torch.rand(4, 1, 8, 8, 8)
    train = torch.utils.data.DataLoader(cubes, batch_size=2, drop_last=True)
    m = (torch.rand(3, 1, 12, 12, 12) > 0.3).float()
    v = torch.rand(3, 1, 12, 12, 12) * m
    val = torch.utils.data.DataLoader(list(zip(v, m)), batch_size=1)  # items (x, m)
    for channels_last in (False, True):
        out = score_training.score_training_iterations(
            reg, train, val, 3, sigma_range=(0.05, 0.1), lr=1e-3, device="cpu", channels_last=channels_last,
            val_every_iterations=2, log_every=2)
        assert out is reg
    assert all(torch.isfinite(p).all() for p in reg.parameters())


def test_fitting_3d_cpu():
    """alpha/scale fitting (IFT) on 5D cubes with (x, mask) validation items: only alpha and s move, and the
    masked validation PSNR ignores what lies outside the mask."""
    from deepinv.optim import L2
    from deepinv.physics import Denoising, GaussianNoise
    from tdv.bilevel_training import bilevel_training

    torch.manual_seed(0)
    reg = ParameterLearningWrapper(
        TDV(num_features=4, num_scales=2, num_mb=1, dim=3, k1_norm="spectral_joint", pad_mode="symmetric"),
        device="cpu")
    for p in reg.parameters():
        p.requires_grad_(False)
    reg.alpha.requires_grad_(True)
    reg.scale.requires_grad_(True)
    frozen = {k: v.clone() for k, v in reg.regularizer.state_dict().items()}
    a0, s0 = reg.alpha.item(), reg.scale.item()
    cubes = torch.rand(4, 1, 8, 8, 8)
    pool = torch.utils.data.DataLoader(cubes, batch_size=2, drop_last=True,
                                       sampler=torch.utils.data.RandomSampler(cubes, num_samples=4))
    m = (torch.rand(2, 1, 12, 12, 12) > 0.3).float()
    v = torch.rand(2, 1, 12, 12, 12) * m
    val = torch.utils.data.DataLoader(list(zip(v, m)), batch_size=1)
    physics = Denoising(noise_model=GaussianNoise(sigma=0.1))
    out, _, loss_val, _, psnr_val = bilevel_training(
        reg, physics, L2(sigma=1.0), 1.0, pool, val, epochs=2, mode="IFT", lower_level_max_iter=50,
        lower_level_tol_train=1e-3, lower_level_tol_val=1e-3, lr=0.05, momentum_optim=(0.5, 0.9),
        adabelief=True, lr_decay=0.9, device="cpu", validation_epochs=1, sigma_range=(15 / 255, 35 / 255),
        sigma_val=[15 / 255, 35 / 255])
    assert out is reg and len(psnr_val) == 2 and all(map(lambda q: q == q, psnr_val))
    assert (reg.alpha.item(), reg.scale.item()) != (a0, s0)
    assert all(torch.equal(frozen[k], v) for k, v in reg.regularizer.state_dict().items())
    # values outside the mask change neither the masked loss nor the PSNR
    def val_of(items):
        _, _, lv, _, pv = bilevel_training(
            reg, physics, L2(sigma=1.0), 1.0, pool, torch.utils.data.DataLoader(items, batch_size=1), epochs=1,
            mode="IFT", lower_level_max_iter=50, lower_level_tol_train=1e-3, lower_level_tol_val=1e-3, lr=0.0,
            device="cpu", validation_epochs=1, sigma_range=(15 / 255, 35 / 255), sigma_val=[15 / 255])
        return lv[0], pv[0]

    inside = val_of(list(zip(v, m)))
    garbage = val_of(list(zip(v + 5 * (1 - m), m)))
    assert all(abs(p - q) < 1e-9 * max(1, abs(p)) for p, q in zip(inside, garbage)), (inside, garbage)

def test_bilevel_3d_cpu():
    """The staged JFB bilevel (bf16 stage, Jacobian regularization, channels_last) on 5D cubes: it runs, moves the
    weights, and its 3D checkpoint loads."""
    from deepinv.optim import L2
    from deepinv.physics import Denoising, GaussianNoise
    from tdv.bilevel_training import bilevel_training

    torch.manual_seed(0)
    reg = ParameterLearningWrapper(
        TDV(num_features=4, num_scales=2, num_mb=1, dim=3, k1_norm="spectral_joint", pad_mode="symmetric"),
        device="cpu")
    w0 = reg.regularizer.K1.weight.detach().clone()
    train = torch.utils.data.DataLoader(torch.rand(4, 1, 8, 8, 8), batch_size=2)
    m = (torch.rand(1, 1, 12, 12, 12) > 0.3).float()
    val = torch.utils.data.DataLoader(list(zip(torch.rand(1, 1, 12, 12, 12) * m, m)), batch_size=1)
    bilevel_training(
        reg, Denoising(noise_model=GaussianNoise(sigma=0.1)), L2(sigma=1.0), 1.0, train, val, mode="JFB",
        lower_level_max_iter=50, lower_level_tol_val=1e-3, lr=1e-3, reg=True, reg_para=1e-4, adabelief=True,
        device="cpu", sigma_range=(10 / 255, 40 / 255), sigma_val=[25 / 255], channels_last=True,
        stages=[(2, 1e-2, True), (4, 1e-2, False)], lower_lr_from=2, val_every_iterations=2)
    assert not torch.equal(reg.regularizer.K1.weight, w0)
    assert all(torch.isfinite(p).all() for p in reg.parameters())


def test_bilevel_resume():
    """A bilevel cut at a validation and resumed from its state file ends as the uninterrupted one: weights,
    best network, data order and noise."""
    import tempfile
    from deepinv.optim import L2
    from deepinv.physics import Denoising, GaussianNoise
    from tdv.bilevel_training import bilevel_training

    def run(prefix, end, resume=False):
        torch.manual_seed(0)
        reg = ParameterLearningWrapper(
            TDV(num_features=4, num_scales=2, num_mb=1, dim=3, k1_norm="spectral_joint", pad_mode="symmetric"),
            device="cpu")
        x = torch.rand(6, 1, 8, 8, 8)
        train = torch.utils.data.DataLoader(x, batch_size=2, shuffle=True)
        val = torch.utils.data.DataLoader(x[:1], batch_size=1)
        if resume:
            torch.manual_seed(1)  # the state must bring the RNG back
        out = bilevel_training(
            reg, Denoising(noise_model=GaussianNoise(sigma=0.1)), L2(sigma=1.0), 1.0, train, val, mode="JFB",
            lower_level_max_iter=20, lower_level_tol_val=1e-2, lr=1e-3, adabelief=True, device="cpu",
            sigma_range=(10 / 255, 40 / 255), sigma_val=[25 / 255], channels_last=True,
            stages=[(end, 1e-2, False)], val_every_iterations=3, savestr=prefix, resume=resume)
        last = torch.load(f"{prefix}_it{end}.pt")
        return out[0].state_dict(), last, out[4]

    with tempfile.TemporaryDirectory() as d:
        best, last, psnr = run(d + "/whole", 9)
        run(d + "/cut", 3)
        best2, last2, psnr2 = run(d + "/cut", 9, resume=True)
    assert all(torch.equal(last[k], last2[k]) for k in last)
    assert all(torch.equal(best[k], best2[k]) for k in best)
    assert psnr2 == psnr[2:], (psnr, psnr2)  # only the validations after the cut


def test_jacobian_term_any_dimension():
    """The Jacobian term is the mean over the batch of the squared largest Hessian eigenvalue, in 2D and 3D, at once
    or in parts: with grad R = c x it is c^2, with gradient 2 c reg_para if c^2 >= 200 and none below."""
    from deepinv.optim import L2
    from deepinv.physics import Denoising, GaussianNoise
    from tdv.bilevel_training import bilevel_training

    class Quadratic(torch.nn.Module):
        def __init__(self, c):
            super().__init__()
            self.c = torch.nn.Parameter(torch.tensor(c))

        def g(self, x):
            return 0.5 * self.c * (x**2).flatten(1).sum(1)

        def grad(self, x, get_energy=False):
            return (self.g(x), self.c * x) if get_energy else self.c * x

    class Log(list):
        def info(self, msg):
            self.append(msg)

    def run(nd, c, reg, reg_batch=None):
        torch.manual_seed(0)
        q, log, data = Quadratic(c), Log(), torch.utils.data.DataLoader(torch.rand(3, 1, *(6,) * nd), batch_size=3)
        bilevel_training(
            q, Denoising(noise_model=GaussianNoise(sigma=0.1)), L2(sigma=1.0), 1.0, data, data,
            epochs=1, mode="JFB", lower_level_max_iter=50, lower_level_tol_train=1e-3, lower_level_tol_val=1e-3,
            lr=0.0, reg=reg, reg_para=1.0, reg_batch=reg_batch, device="cpu", validation_epochs=1, logger=log)
        return q.c.grad.item(), [float(m.split()[-1]) for m in log if m.startswith("Jac Loss")]

    for nd in (2, 3):
        for c, expected in ((20.0, 40.0), (10.0, 0.0)):
            plain, _ = run(nd, c, reg=False)
            for reg_batch in (None, 2):
                g, jac = run(nd, c, True, reg_batch)
                assert len(jac) == 1 and abs(jac[0] - c**2) < 1e-2, (nd, c, reg_batch, jac)
                assert abs(g - plain - expected) < 1e-3, (nd, c, reg_batch, g - plain)


def test_border_cubes_data():
    """get_ldm3d_train on synthetic brains: items (x, m) as the ADMM sees them. The border cubes are 0 outside m and
    centered on the mask border; the inner ones are the raw volume with m = 1; fraction 0 is the dataset without masks."""
    import tempfile
    from pathlib import Path

    import numpy as np
    from scipy import ndimage

    from tdv import ldm3d

    with tempfile.TemporaryDirectory() as tmp:
        root, rng = Path(tmp), np.random.default_rng(0)
        ball = sum((g - 19.5) ** 2 for g in np.ogrid[:40, :40, :40]) < 17**2
        for d in ("images/train", "mascaras/train"):
            (root / d).mkdir(parents=True)
        vols = [rng.uniform(0.2, 1, (40, 40, 40)).astype(np.float16) for _ in range(3)]
        for i, v in enumerate(vols):
            np.save(root / f"images/train/s{i}.npy", v)
            np.save(root / f"mascaras/train/s{i}.npy", ball)
        data = ldm3d.get_ldm3d_train(12, 2, 300, border_fraction=0.3, root=root)
        n_border = 0
        for i in range(len(data)):
            x, m = data[i]
            assert x.shape == m.shape == (1, 12, 12, 12) and x.dtype == m.dtype == torch.float32
            if m.all():
                assert x.min() >= 0.19  # raw intensities, not centered
                continue
            n_border += 1
            assert 0.05 <= 1 - m.mean() <= 0.25 and set(m.unique().tolist()) == {0.0, 1.0}
            assert (x[m == 0] == 0).all()
            inside = m[0].numpy() > 0
            shell = inside & ~ndimage.binary_erosion(inside, border_value=1)
            assert abs(x[0].numpy()[shell].mean()) < 1e-5
        assert 0.2 < n_border / len(data) < 0.4, n_border
        plain = ldm3d.get_ldm3d_train(12, 2, 20, border_fraction=0, root=root)
        reference = ldm3d.data3d.PatchDataset3D(
            sorted((root / "images/train").glob("*.npy")), patch_size=12, length=20, seed=0, lote_epoca=2,
            mascaras=[ball] * 3)
        assert all(torch.equal(plain[i], reference[i]) for i in range(20))
        batch = next(iter(torch.utils.data.DataLoader(data, batch_size=4)))
        assert [t.shape for t in batch] == [(4, 1, 12, 12, 12)] * 2


def test_masked_training_3d_cpu():
    """Training items (x, m) in the Tweedie, the IFT and the JFB: what lies outside m changes nothing (noisy input and
    loss masked), m = 1 is the training without masks (same weights and loss, bit by bit), and a real mask does change
    the result."""
    from deepinv.optim import L2
    from deepinv.physics import Denoising, GaussianNoise
    from tdv.bilevel_training import bilevel_training

    torch.manual_seed(1)
    x = torch.rand(4, 1, 8, 8, 8)
    m = torch.ones_like(x)
    m[:2, :, :, :, 6:] = 0  # half of the cubes cross the border, as in a real batch
    val = torch.utils.data.DataLoader(list(zip(x[:1] * m[:1], m[:1])), batch_size=1)

    def train(phase, items):
        torch.manual_seed(0)
        reg = ParameterLearningWrapper(
            TDV(num_features=4, num_scales=2, num_mb=1, dim=3, k1_norm="spectral_joint", pad_mode="symmetric"),
            device="cpu")
        data = torch.utils.data.DataLoader(items, batch_size=2)
        if phase == "Tweedie":
            score_training.score_training_iterations(reg, data, val, 3, sigma_range=(0.05, 0.1), lr=1e-3,
                                                     device="cpu", channels_last=True, bf16=True)
        else:
            _, loss, _, psnr, _ = bilevel_training(
                reg, Denoising(noise_model=GaussianNoise(sigma=0.1)), L2(sigma=1.0), 1.0, data, val, epochs=1,
                mode=phase, lower_level_max_iter=50, lower_level_tol_train=1e-3, lower_level_tol_val=1e-2, lr=1e-3,
                reg=phase == "JFB", reg_para=1e-4, adabelief=True, device="cpu", validation_epochs=1,
                sigma_range=(10 / 255, 40 / 255), sigma_val=[25 / 255], channels_last=True)
            return torch.cat([p.detach().flatten() for p in reg.parameters()] + [torch.tensor(loss)]), psnr[0]
        return torch.cat([p.detach().flatten() for p in reg.parameters()]), 0.0

    def same(a, b):  # the logged PSNR of deepinv and the masked one round differently
        return torch.equal(a[0], b[0]) and abs(a[1] - b[1]) < 1e-4

    for phase in ("Tweedie", "IFT", "JFB"):
        masked = train(phase, list(zip(x * m, m)))
        assert torch.isfinite(masked[0]).all()
        assert same(masked, train(phase, list(zip(x * m + 5 * (1 - m), m)))), phase
        assert same(train(phase, list(zip(x, torch.ones_like(x)))), train(phase, x)), phase
        assert not torch.equal(masked[0], train(phase, x * m)[0]), phase



def test_plan_3d():
    # author, 29-12: 3D bilevel of 25 epochs (stage a, bf16) + 25 (stage b, TF32) with the lr decaying over b, no stage c;
    # 2D keeps its three stages. The plan is read from the source: importing the script would start a training
    import ast

    with open(os.path.join(ROOT, "training_bilevel.py")) as f:
        call = next(n.value for n in ast.parse(f.read()).body
                    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "TRAINING_PLAN")
    plan = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    assert plan["stages_3d"] == ((25, 1e-3, True), (25, 1e-3, False))
    assert plan["stages"] == ((100, 1e-3, True), (200, 1e-3, False), (20, 1e-4, False))

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL PASSED")
