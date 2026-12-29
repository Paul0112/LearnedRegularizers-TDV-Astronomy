"""CPU tests of qsm_tdv3d.py: the denoiser, the network it loads and what its options do."""
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import qsm_tdv2d
import qsm_tdv3d as q3
import tdv.nmAPG
from ddr import qsm3d

W = ROOT / "weights/bilevel_Denoising3D/TDV_bilevel_JFB_for_Denoising3D_blind10-40_3d_seed0_r2_ep25.pt"


def identity(y, *a, **k):
    return y.clone(), {"steps": 0, "converged": torch.ones(len(y), dtype=torch.bool)}


def test_denoiser_keeps_every_voxel_in_place():
    v = torch.zeros(20, 24, 28)
    v[8:12, 9:14, 10:16] = 1 + torch.rand(4, 5, 6, generator=torch.Generator().manual_seed(0))
    solve, sizes = q3.reconstruct_nmAPG, []
    q3.reconstruct_nmAPG = lambda y, *a, **k: sizes.append(tuple(y.shape)) or identity(y)
    try:
        assert torch.allclose(q3.denoiser_3d(None, 2, 1e-2, [], margen=3)(v), v)
    finally:
        q3.reconstruct_nmAPG = solve
    assert sizes == [(1, 1, 10, 11, 12)]


def test_clipping_hides_from_the_network_what_it_never_saw():
    # with clipping the network sees v within [-1, 1] and the excess comes back untouched; without it, all of v
    v = torch.zeros(12, 12, 12)
    v[4:8, 4:8, 4:8], v[5, 5, 5], v[6, 6, 6] = 0.3, -6.0, 2.5
    solve, seen = q3.reconstruct_nmAPG, []
    half = lambda y, *a, **k: seen.append(y.clone()) or (y / 2, identity(y)[1])
    q3.reconstruct_nmAPG = half
    try:
        on, off = q3.denoiser_3d(None, 1, 1e-2, [])(v), q3.denoiser_3d(None, 1, 1e-2, [], clipping=False)(v)
    finally:
        q3.reconstruct_nmAPG = solve
    assert seen[0].min() == -1 and seen[0].max() == 1 and seen[1].min() == -6
    assert torch.allclose(on, v.clamp(-1, 1) / 2 + (v - v.clamp(-1, 1))) and torch.equal(off, v / 2)


def test_network_as_trained():
    # the weights load with any norm of K1 and any padding: both have to be those of training_bilevel.py
    red = q3.carga_red(W, "cpu").regularizer
    assert (red.dim, red.pad_mode, red.K1.bound_norm) == (3, "symmetric", "spectral_joint"), (
        red.dim, red.pad_mode, red.K1.bound_norm)


def test_options_reach_the_admm():
    # --alpha and --mu are the ADMM's and --lam multiplies R; without --tope, one step of nmAPG per iteration
    r = np.random.default_rng(0)
    chi = r.normal(0, 0.03, (12, 12, 12)).astype(np.float32)
    datos = qsm3d.prepara_datos(chi, np.full(chi.shape, 0.3), r.uniform(0.5, 1.5, chi.shape), chi,
                                np.ones(chi.shape, bool))
    x = torch.rand(1, 1, 8, 8, 8, generator=torch.Generator().manual_seed(0))
    seen, steps, runs, admm = [], [], [], qsm3d.admm_wtdv

    def solve(y, physics, data_fidelity, regularizer, lamda, step_size, max_iter, *a, **k):
        seen.append(regularizer)
        steps.append(max_iter)
        return identity(y)

    changes = [(tdv.nmAPG, "reconstruct_nmAPG", solve), (qsm_tdv2d, "load_subject", lambda s: datos),
               (qsm3d, "admm_wtdv", lambda *a, **k: runs.append(admm(*a, **k)) or runs[-1]),
               (sys, "argv", ["qsm_tdv3d.py", "--weights", str(W), "--subject", "cosmos", "--alpha", "2.45", "--mu", "0.02",
                              "--lam", "0.5", "--iters", "3"])]
    before, cwd = [(o, n, getattr(o, n)) for o, n, _ in changes], os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        try:
            for o, n, f in changes:
                setattr(o, n, f)
            os.chdir(d)  # it writes resultados/ and reconstrucciones/ in the current folder
            runpy.run_path(str(ROOT / "qsm_tdv3d.py"), run_name="__main__")
            row = json.loads(q3.SALIDA.read_text())
            saved = np.load(q3.archivo_chi(W, "cosmos", 2.45, 0.02, 0.5, 3))["chi"]
        finally:
            os.chdir(cwd)
            for o, n, f in before:
                setattr(o, n, f)
    assert abs(runs[-1]["alpha"] / 2.45 - 1) < 1e-4 and runs[-1]["mu"] == 0.02 and len(row["trayectoria"]) == 3
    assert np.array_equal(saved, runs[-1]["chi"])
    assert set(steps) == {1}, steps
    with torch.no_grad():
        assert abs((seen[0].g(x) / q3.carga_red(W, "cpu").g(x)).item() / 0.5 - 1) < 1e-4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
