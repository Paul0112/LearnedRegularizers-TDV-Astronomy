"""The ADMM inside the training (qsm_tdv3d.evaluador and bilevel_training), on CPU with a small subject."""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from deepinv.optim import L2
from deepinv.physics import Denoising

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qsm_tdv2d
import qsm_tdv3d
from ddr import qsm3d
from tdv.bilevel_training import bilevel_training
from tdv.model import TDV
from tdv.parameter_learning_wrapper import ParameterLearningWrapper


def model(dim):
    torch.manual_seed(0)
    extra = dict(dim=3, pad_mode="symmetric") if dim == 3 else {}
    return ParameterLearningWrapper(TDV(in_channels=1, num_features=4, multiplier=1, num_mb=1, num_scales=2, zero_mean=True,
                                        k1_norm="spectral_joint", **extra), device="cpu", scale_init=1.0)


def subject():
    r, n = np.random.default_rng(0), 16
    k = np.stack(np.meshgrid(*[np.fft.fftfreq(n)] * 3, indexing="ij"))
    k2 = (k ** 2).sum(0)
    k2[0, 0, 0] = 1
    kernel = 1 / 3 - k[2] ** 2 / k2
    kernel[0, 0, 0] = 0
    chi = r.normal(0, 0.03, (n,) * 3).astype(np.float32)
    phase = np.fft.ifftn(kernel * np.fft.fftn(chi)).real + r.normal(0, 0.01, chi.shape)
    return qsm3d.prepara_datos(phase, kernel, r.uniform(0.5, 1.5, chi.shape), chi, np.ones(chi.shape, bool))


def with_fakes(fn, mu=0.01):
    changes = [(qsm_tdv2d, "load_subject", lambda s: subject()), (qsm_tdv2d, "mu_from_phase", lambda *a: mu),
               (qsm_tdv2d, "ADMM_ITER", 3)]
    before = [(o, n, getattr(o, n)) for o, n, _ in changes]
    try:
        for o, n, f in changes:
            setattr(o, n, f)
        return fn()
    finally:
        for o, n, f in before:
            setattr(o, n, f)


def test_evaluation_leaves_the_network_as_it_was():
    for dim in (2, 3):
        red = model(dim).train()
        before = {k: v.clone() for k, v in red.state_dict().items()}
        row = with_fakes(lambda: qsm_tdv3d.evaluador(dim == 3)(red))
        assert set(row) == {f"qsm/{m}_{s}" for m in ("nrmse", "nrmse_min", "xsim") for s in ("cosmos", "sim2")}
        assert all(math.isfinite(v) for v in row.values()), row
        assert red.training and all(torch.equal(v, before[k]) for k, v in red.state_dict().items())


def test_3d_evaluation_equals_the_admm_script():
    # the same alpha, mu / lambda and lambda * R as qsm_tdv3d.py, with one step of nmAPG
    red, datos = model(3), subject()
    row = with_fakes(lambda: qsm_tdv3d.evaluador(True)(red))
    red.alpha.data += math.log(qsm_tdv3d.LAM)
    r = qsm_tdv3d.corre(qsm_tdv3d.denoiser_3d(red.eval(), 1, 1e-2, []), datos, "cosmos", qsm_tdv2d.OTHER_3D[0],
                        0.01 / qsm_tdv3d.LAM, 3, "cpu")
    assert row["qsm/nrmse_cosmos"] == r["nrmse_final"]


def test_evaluation_uses_the_alpha_and_mu_of_the_scripts():
    # the same for every network, whatever noise it is trained with: between two networks only the network changes
    before, asked = qsm_tdv2d.mu_from_phase, []
    qsm_tdv2d.mu_from_phase = lambda datos, nonlinear, alpha, sigma: asked.append((alpha, sigma)) or 0.01
    load, qsm_tdv2d.load_subject = qsm_tdv2d.load_subject, lambda s: subject()
    try:
        for is3d in (False, True):
            asked.clear()
            qsm_tdv3d.evaluador(is3d)
            if is3d:
                qsm_tdv3d.alpha_y_mu("new.pt", "cosmos", None, None, qsm_tdv3d.LAM, None)
            else:
                qsm_tdv2d.network_defaults("new.pt", "cosmos", None, True, qsm_tdv2d.OTHER_2D)
            assert len(asked) == 3 and len(set(asked)) == 1, asked
    finally:
        qsm_tdv2d.mu_from_phase, qsm_tdv2d.load_subject = before, load


def test_a_failed_admm_does_not_stop_the_training():
    red = model(3)
    row = with_fakes(lambda: qsm_tdv3d.evaluador(True)(red), mu=math.nan)
    assert math.isnan(row["qsm/nrmse_cosmos"]), row


def train(evaluate_qsm, savestr=None, every=1):
    data = [torch.rand(2, 1, 16, 16, generator=torch.Generator().manual_seed(i)) for i in range(2)]
    reg = model(2)
    bilevel_training(reg, Denoising(), L2(sigma=1.0), 1.0, data, data[:1], mode="JFB", lower_level_max_iter=8, device="cpu",
                     lr=1e-3, stages=[(4, 1e-3, False), (8, 1e-3, False)], val_every_iterations=8, sigma_range=(0.05, 0.15),
                     sigma_val=[0.1], evaluate_qsm=evaluate_qsm, qsm_every_epochs=every, savestr=savestr)
    return reg.state_dict()


def test_training_does_not_change_and_every_epoch_is_evaluated():
    calls = []
    with tempfile.TemporaryDirectory() as d:
        def run():
            evalua = qsm_tdv3d.evaluador(False)
            return train(lambda reg: calls.append(1) or evalua(reg), savestr=d + "/net")
        a = with_fakes(run)
        assert {f.name for f in Path(d).glob("net_it*.pt")} == {f"net_it{i}.pt" for i in (0, 2, 4, 6, 8)}
    b = train(None)
    assert len(calls) == 5  # the start and the 4 epochs
    assert all(torch.equal(a[k], b[k]) for k in a)
    calls.clear()
    train(lambda reg: calls.append(1) or {"qsm/x": 0.0}, every=2)
    assert len(calls) == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
