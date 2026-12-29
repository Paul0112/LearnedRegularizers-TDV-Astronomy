"""
CPU tests of the QSM wrapper (qsm_tdv2d.py). Run from the repository root:

    CUDA_VISIBLE_DEVICES="" taskset -c 16-31 .venv/bin/python tests/test_qsm_tdv2d.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import qsm_tdv2d as q
from tdv.model import k1_norm_for

WEIGHTS = ROOT / "weights/bilevel_Denoising/TDV_bilevel_JFB_for_Denoising.pt"
torch.set_num_threads(8)


def volume():
    """40 x 40 x 6 volume: disc mask in the middle slices (1..4), empty slices 0 and 5."""
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(40), torch.arange(40), indexing="ij")
    disc = ((yy - 20) ** 2 + (xx - 20) ** 2) < 12 ** 2
    mask = torch.zeros(40, 40, 6, dtype=torch.bool)
    mask[:, :, 1:5] = disc[:, :, None]
    return (0.5 + 0.3 * torch.randn(40, 40, 6, generator=g)).clamp(min=0) * mask, mask


def test_denoiser_empty_slices_determinism_and_log():
    # slices without brain stay 0, two fresh denoisers agree exactly, the log has one entry per call
    v, _ = volume()
    log = []
    d = q.variational_denoiser(q.load_tdv(str(WEIGHTS), "cpu"), 25, 1e-3, log)
    out1 = d(v)
    d(v)  # warm-started second call
    out2 = q.variational_denoiser(q.load_tdv(str(WEIGHTS), "cpu"), 25, 1e-3, [])(v)
    assert out1.shape == v.shape
    assert torch.count_nonzero(out1[:, :, 0]) == 0 and torch.count_nonzero(out1[:, :, 5]) == 0
    assert out1[:, :, 1:5].abs().sum() > 0
    assert torch.equal(out1, out2)
    assert len(log) == 2 and all(e["iters"] >= 1 for e in log)
    assert set(log[0]) == {"iters", "converged"}


def test_k1_norm_from_file_name():
    for name, k1 in ((None, "l2"), ("weights/TDV_bilevel_JFB_for_Denoising.pt", "l2"),
                     ("TDV_bilevel_JFB_for_Denoising_blind15-35_seed0_r2.pt", "spectral_joint"),
                     ("x_for_Denoising.pt.bak", "spectral_joint")):
        assert k1_norm_for(name) == k1
    seen = []

    class Stop(Exception):
        pass

    def fake_tdv(**kw):
        seen.append(kw["k1_norm"])
        raise Stop

    real, q.TDV = q.TDV, fake_tdv
    try:
        for name, k1 in (("weights/TDV_bilevel_JFB_for_Denoising.pt", "l2"),
                         ("TDV_bilevel_JFB_for_Denoising_blind15-35_seed0.pt", "spectral_joint"),
                         ("x_for_Denoising.pt.bak", "spectral_joint")):
            try:
                q.load_tdv(name, "cpu")
            except Stop:
                pass
            assert seen[-1] == k1
    finally:
        q.TDV = real


def test_mu_rule():
    W2 = np.ones((4, 4, 2), dtype=np.float32)
    W2[0, 0, 0] = 5.0          # inside the mask
    W2[3, 3, 1] = 100.0        # outside the mask: counts only for the non-linear normalization
    mask = np.zeros(W2.shape, dtype=bool)
    mask[:2, :2, :] = True     # 8 voxels, one of them 5, the rest 1 -> mean 12/8
    datos = {"W2": W2, "mascara": mask}
    assert abs(q.mu_rule(datos, False) - q.MU_TILDE * 12 / 8) < 1e-12
    assert abs(q.mu_rule(datos, True) - q.MU_TILDE * 12 / 8 / 100) < 1e-12


def test_mu_from_phase():
    # a dipole field plus white error of known variance: mu = (alpha / sigma)^2 * mean(W^2 * error^2)
    n = 48
    k = np.stack(np.meshgrid(*[np.fft.fftfreq(n)] * 3, indexing="ij"))
    k2 = (k ** 2).sum(0)
    D = 1 / 3 - k[2] ** 2 / np.where(k2 == 0, 1, k2)
    D.flat[0] = 0
    r = np.random.default_rng(0)
    chi = np.real(np.fft.ifftn(np.fft.fftn(r.normal(size=(n,) * 3)) * np.exp(-k2 * 200)))
    field = np.real(np.fft.ifftn(D * np.fft.fftn(0.03 * chi / chi.std())))
    noise = r.normal(size=(n,) * 3)
    for std in (0.004, 0.008):
        datos = {"mascara": np.ones((n,) * 3, bool), "kernel": D, "W2": np.full((n,) * 3, 4.0), "phase": field + std * noise}
        mu = q.mu_from_phase(datos, False, 3.0, 0.1)
        assert abs(mu / ((3.0 / 0.1) ** 2 * 4 * std ** 2) - 1) < 0.15, (std, mu)
        assert np.isclose(q.mu_from_phase(datos, True, 3.0, 0.1), mu / 4)  # the non-linear term uses W^2 / max


def test_default_mode_takes_alpha_from_the_network_and_mu_from_the_phase():
    from argparse import Namespace
    assert Path(q.DEFAULT_WEIGHTS).name in q.NETWORKS
    before = q.mu_from_phase, q.mu_rule
    q.mu_from_phase, q.mu_rule = lambda d, nl, alpha, sigma: ("phase", alpha, sigma), lambda d, nl: "fixed"
    try:
        def pick(weights=q.DEFAULT_WEIGHTS, **kw):
            a = dict(weights=weights, mu=None, search=False, targets=None, alphas=None)
            return q.pick_alpha_mu(Namespace(**{**a, **kw}), None, True)
        for name, (alpha, sigma) in q.NETWORKS.items():
            assert pick("x/" + name) == (str(alpha), ("phase", alpha, sigma))
            assert pick("x/" + name, mu=0.1) == (str(alpha), 0.1)
        assert pick(search=True) == pick(targets="0.04") == (None, "fixed")
        assert pick(alphas="3") == ("3", "fixed") and pick(alphas="3", mu=0.1) == ("3", 0.1)
        try:
            pick("x/another.pt")
        except SystemExit:
            pass
        else:
            raise AssertionError("a network that is not in NETWORKS must not run with the constants of another")
    finally:
        q.mu_from_phase, q.mu_rule = before


def test_3d_takes_the_same_defaults():
    # --weights and --subject are enough if the network is in NETWORKS; another one has to give --alpha
    import qsm_tdv3d as q3
    before = q.NETWORKS, q.mu_from_phase, q.mu_rule
    q.NETWORKS, q.mu_from_phase, q.mu_rule = {"r.pt": (1.5, 0.1)}, lambda d, nl, al, s: al + s, lambda d, nl: "fixed"
    try:
        assert q3.alpha_y_mu("x/r.pt", None, None, 0.125, None) == (1.5, 1.6 / 0.125)  # lam * mu is the formula
        assert q3.alpha_y_mu("x/r.pt", None, 0.2, 0.125, None) == (1.5, 0.2)
        assert q3.alpha_y_mu("x/otra.pt", 2.0, None, 0.125, None) == (2.0, "fixed")
        try:
            q3.alpha_y_mu("x/otra.pt", None, None, 0.125, None)
        except SystemExit:
            pass
        else:
            raise AssertionError("a network that is not in NETWORKS must ask for --alpha")
    finally:
        q.NETWORKS, q.mu_from_phase, q.mu_rule = before


def test_mu2_rule():
    # non-linear: 1.5 * the median inside the mask of W^2 with max 1 (the max counts outside the mask too); linear: 1
    W2 = np.ones((4, 4, 2), dtype=np.float32)
    W2[0, 0, 0] = 5.0
    W2[3, 3, 1] = 100.0
    mask = np.zeros(W2.shape, dtype=bool)
    mask[:2, :2, :] = True
    datos = {"W2": W2, "mascara": mask}
    assert abs(q.mu2_rule(datos, True) - 1.5 / 100) < 1e-12
    assert q.mu2_rule(datos, False) == 1.0


def test_fast_admm_in_both_models():
    # author, 29-12: always the fast ADMM (it replaces the cap of 10 steps of 23-12)
    assert q.NMAPG_MAX_ITER == {"linear": 2, "nonlinear": 2} and q.NMAPG_MAX_LS == 1


def test_max_ls_caps_the_energies():
    # a condition that never holds (an energy that grows at every call): max_ls trials per line search; the default is 150
    from tdv.nmAPG import nmAPG

    def energies(**kw):
        n = [0]

        def f(x, y, sigma):
            n[0] += 1
            return torch.full((x.shape[0],), float(n[0]))

        nmAPG(torch.ones(1, 1, 4, 4), torch.zeros(1, 1, 4, 4), f, lambda x, y, s: x, lambda x, y, s: (f(x, y, s), x),
              max_iter=1, **kw)
        return n[0]

    assert energies(max_ls=1) == 4  # c, the one with the gradient and one per line search
    assert energies() == 2 + 2 * 150


def test_outputs_under_one_folder():
    # metrics go under RESULTS and the reconstructions under CHI_DIR/<subject>/<network>, 2D and 3D alike;
    # git ignores both folders
    import qsm_tdv3d as q3
    assert q.OUTPUT.parent == q3.SALIDA.parent == q.RESULTS
    assert q.CHI_DIR == Path("reconstrucciones")
    assert q.chi_folder(q.CHI_DIR, "sim2", "red|a") == Path("reconstrucciones/sim2/red/a")
    assert q3.archivo_chi("w/red.pt", "cosmos", 2.45, 0.00056147, 0.125, 100) == Path(
        "reconstrucciones/cosmos/red/a2.45_mu0.0005615_lam0.125_it100.npz")
    ignored = (ROOT / ".gitignore").read_text().splitlines()
    assert f"{q.RESULTS}/" in ignored and f"{q.CHI_DIR}/" in ignored


def test_rows_reused_only_with_the_same_nmapg_cap():
    # a row is reused only if it was made with the nmAPG cap now in force; rows without the field
    # (made before it was recorded) are not reused
    row = {"max_iter": 300, "nrmse_pct": 30.0, "nrmse_trajectory_pct": [40.0] * 99 + [35.0] + [30.0] * 200,
           "nmapg_max_iter": 10}
    assert q.reusable_nrmse(row, 300, True, 10) == 30.0
    assert q.reusable_nrmse(row, 100, True, 10) == 35.0  # a longer non-linear run, at iteration 100
    assert q.reusable_nrmse(row, 100, False, 10) is None  # linear: only the same length
    assert q.reusable_nrmse(row, 300, True, 1000) is None
    old = {k: v for k, v in row.items() if k != "nmapg_max_iter"}
    assert q.reusable_nrmse(old, 300, True, 10) is None


def test_100_iterations_without_early_stop_nonlinear_by_default():
    # both data models run the 100 iterations: the linear one used to stop after two NRMSE rises, a transient in Sim2
    rng = np.random.default_rng(0)
    chi = rng.normal(0, 0.03, (16, 16, 16)).astype(np.float32)
    datos = q.qsm3d.prepara_datos(chi, np.full(chi.shape, 0.3), np.ones(chi.shape), chi, np.ones(chi.shape, bool))
    calls, admm = [], q.qsm3d.admm_wtdv

    def spy(denoisers, datos, **kw):
        calls.append(kw)
        return admm(denoisers, datos, **{**kw, "max_iter": min(kw["max_iter"], 2)})

    changes = [(q, "load_tdv", lambda *a: None), (q, "load_subject", lambda s: datos), (q.qsm3d, "admm_wtdv", spy),
               (q, "variational_denoiser", lambda r, m, t, log: lambda v: log.append({"iters": 1, "converged": True}) or v)]
    before = [(o, n, getattr(o, n)) for o, n, _ in changes]
    argv = sys.argv
    try:
        for o, n, f in changes:
            setattr(o, n, f)
        for extra in ([], ["--data_model", "linear"]):
            calls.clear()
            with tempfile.TemporaryDirectory() as d:
                sys.argv = ["qsm_tdv2d.py", "--subject", "cosmos", "--targets", "0.04", "--output", f"{d}/x.jsonl",
                            "--save_chi", d, *extra]
                q.main()
            assert calls[-1]["max_iter"] == 100 and not calls[-1].get("subidas_para_cortar")
            assert calls[-1].get("datos_modelo", "lineal") == ("lineal" if extra else "nolineal")
    finally:
        sys.argv = argv
        for o, n, f in before:
            setattr(o, n, f)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if name == "test_denoiser_empty_slices_determinism_and_log" and not WEIGHTS.exists():
                print(f"SKIP {name}: paper checkpoint missing")
                continue
            fn()
            print(f"OK {name}")
