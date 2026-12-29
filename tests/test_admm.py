"""CPU tests of ddr/qsm3d.py against known answers: the ADMM (linear and non-linear), the weights and the metrics."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddr import qsm3d


def dipole(n):
    k = np.stack(np.meshgrid(*[np.fft.fftfreq(n)] * 3, indexing="ij"))
    k2 = (k ** 2).sum(0)
    D = 1 / 3 - k[2] ** 2 / np.where(k2 == 0, 1, k2)
    D.flat[0] = 0
    return D


def subject(n=16):
    # random chi in a ball, magnitude not constant, field with noise
    r = np.random.default_rng(0)
    M = sum((g - (n - 1) / 2) ** 2 for g in np.ogrid[:n, :n, :n]) < (0.4 * n) ** 2
    chi, D = 0.05 * r.normal(size=(n,) * 3) * M, dipole(n)
    phase = np.real(np.fft.ifftn(D * np.fft.fftn(chi))) + 0.005 * r.normal(size=(n,) * 3)
    return qsm3d.prepara_datos(phase, D, r.uniform(0.5, 1.5, (n,) * 3), chi, M)


def check_stationary(model):
    """With the denoiser v -> v / 2, the prox of |.|^2 / 2, the ADMM solves a problem with a known gradient:
    linear D W^2 (D x - phase) + mu x, non-linear D W^2 sin(D x - phase) + mu x (radians, W^2 with max 1).
    It has to be 0 inside the mask."""
    datos, mu, target, inputs = subject(), 0.05, 0.5, []
    M, D = datos["mascara"], datos["kernel"].astype(np.float64)

    def denoiser(v):
        inputs.append(v.numpy().copy())
        return v / 2

    scale = 1.0 if model == "lineal" else qsm3d.FASE_POR_PPM_COSMOS
    r = qsm3d.admm_wtdv([denoiser], datos, mu=mu, mu2=0.5, target_std=target, max_iter=400, tol=-np.inf,
                        device="cpu", datos_modelo=model, fase_por_ppm=scale)
    x, phase = r["chi"].astype(np.float64) * scale, datos["phase"].astype(np.float64) * scale
    W2 = datos["W2"].astype(np.float64)
    if model == "nolineal":
        W2 = W2 / W2.max()

    def Dt(v):
        return np.real(np.fft.ifftn(D * np.fft.fftn(v)))

    e = Dt(x) - phase
    grad = Dt(W2 * (e if model == "lineal" else np.sin(e))) + mu * x
    assert np.linalg.norm(grad[M]) < 1e-3 * np.linalg.norm(Dt(W2 * phase)[M])
    assert (r["chi"][~M] == 0).all() and all((v[~M] == 0).all() for v in inputs)
    # alpha takes chi_0 (ppm) to the target
    assert abs(inputs[0][M].std(ddof=1) / target - 1) < 1e-4
    assert abs(r["alpha"] * r["chi0"][M].std(ddof=1) / target - 1) < 1e-4


def test_linear_admm_solves_its_problem():
    check_stationary("lineal")


def test_nonlinear_admm_solves_its_problem():
    check_stationary("nolineal")


def test_weights():
    # W^2 = (magnitude / its mean in the mask)^2, 0 outside
    m = np.arange(1.0, 28.0).reshape(3, 3, 3)
    M = m > 7
    W2 = qsm3d.prepara_datos(m, m, m, m, M)["W2"]
    assert np.allclose(W2, (m / m[M].mean()) ** 2 * M, rtol=1e-6)


def test_nrmse():
    # 10 % of error inside the mask; what lies outside does not count
    gt = np.random.default_rng(0).normal(size=(6, 7, 8))
    M = np.zeros(gt.shape, bool)
    M[1:4, 2:5, 3:6] = True
    assert abs(qsm3d.nrmse_pct(np.where(M, 1.1 * gt, 50), gt, M) - 10) < 1e-9


def test_xsim():
    # against the formula by hand, c1 = 0.01^2 and c2 = 0.001^2
    M = np.zeros((20,) * 3, bool)
    M[6:14, 6:14, 6:14] = True
    one = np.ones(M.shape)
    r = np.random.default_rng(0).normal(0, 0.05, M.shape)
    assert abs(qsm3d.xsim(r, r, M) - 1) < 1e-9
    assert abs(qsm3d.xsim(np.where(M, r, 50), r, M) - 1) < 1e-9  # outside the mask does not count
    full = np.ones(M.shape, bool)
    # constants: no variance, only the term of the means
    a, b, c1, c2 = 0.02, 0.01, 1e-4, 1e-6
    assert abs(qsm3d.xsim(a * one, b * one, full) - (2 * a * b + c1) / (a * a + b * b + c1)) < 1e-6
    # a checkerboard of amplitude 0.001 against 0: mean ~ 0 and variance c2, half
    board = 1e-3 * (-1.0) ** np.indices(M.shape).sum(0)
    assert abs(qsm3d.xsim(0 * one, board, full) - 0.5) < 0.01


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
