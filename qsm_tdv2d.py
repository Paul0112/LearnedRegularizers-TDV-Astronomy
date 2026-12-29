"""
QSM with a 2D TDV regularizer of this repository as the prior of the plug-and-play ADMM of
`ddr/qsm3d.py` (`admm_wtdv`, copied from Training-TDV), on the simulated subjects COSMOS and Sim2.

The proximal step of the ADMM is the variational denoiser of the chapter, applied slice by slice
along the third axis (the axial slices of Training-TDV's 2D priors) and solved with nmAPG:

    z = argmin_x 1/2 ||x - v||^2 + R(x)      (lambda = 1, one problem per slice)

where v = alpha * M * (chi + s) is the ADMM iterate brought to the regularizer's scale by
alpha = target / std(chi_0 in the mask) (as in Training-TDV). nmAPG runs at tol 1e-2, warm-started
from the previous ADMM iteration's minimizer of the same slice, with at most 2 steps, a single trial per
line search and the network in bf16 (author, 29-12: always the fast ADMM; see the constants).

Default: --weights and --subject are enough, alpha and mu come from `network_defaults` (provisional values). The other modes: --search (the target with the lowest NRMSE against the reference, see `search`), --targets (grid),
--alphas (grid of fixed alphas), with mu from `mu_rule`. Every point appends one JSON line to --output; points already there
(same label, subject, data model, mu and nmAPG cap) are reused, so a run resumes where it stopped. The reported
points (the search's best, every --targets/--alphas point) save chi*M to --save_chi as .npz.

    CUDA_VISIBLE_DEVICES=1 taskset -c 16-31 .venv/bin/python qsm_tdv2d.py
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from deepinv.optim import L2
from deepinv.physics import Denoising

from ddr import qsm3d
from tdv.model import TDV, k1_norm_for
from tdv.nmAPG import reconstruct_nmAPG
from tdv.parameter_learning_wrapper import ParameterLearningWrapper
from ver_chi import guarda_figura, titulo_de

# qsm_cosmos and qsm_sim2_me are read from here (TDV_DATASET: another data folder)
DATASET = Path(os.environ.get("TDV_DATASET", Path(__file__).resolve().parent / "datasets"))
# git ignores both folders: RESULTS has one JSON line per reconstruction (OUTPUT) and CHI_DIR the reported chi
# and its figure, as <subject>/<network>/*.npz and .png. qsm_tdv3d.py writes next to them.
RESULTS = Path("resultados")
OUTPUT = RESULTS / "qsm_2d.jsonl"
CHI_DIR = Path("reconstrucciones")

# One mu for every subject and data model: mu = MU_TILDE * mean of the W^2 the ADMM uses over its
# mask. For Sim2 linear the best mu measured against the ground truth is 0.0232 (mu~ ~ 0.022), from
# Training-TDV's grid on the simulated Sim2.
MU_TILDE = 0.008
# PROVISIONAL (author, 29-12): --weights and --subject are enough for any network, with values that did reasonably well;
# the final ones are pending. NRMSE % / XSIM, non-linear, COSMOS and Sim2.
BLIND = 700 ** 0.5 / 255  # training noise of the blind networks: the root mean square of sigma uniform in [10, 40]
# Per network, (alpha, training noise); mu comes from each subject's phase (`mu_from_phase`).
NETWORKS = {
    # 27.21 / 0.832 and 32.46 / 0.845
    "TDV_bilevel_JFB_for_Denoising_blind10-40_seed0_r2.pt": (3.46, BLIND),
    # lam 0.125 and clipping: 29.29 / 0.816 and 33.23 / 0.828
    "TDV_bilevel_JFB_for_Denoising3D_blind10-40_3d_seed0_r2_ep25.pt": (5.64, BLIND),
}
# The authors' network: `mu_from_phase` does not work there (Sim2 33.53 / 0.824), so its mu is written per subject, over
# the mean of W^2. 26.82 / 0.828 and 31.22 / 0.867, chosen looking at the reference.
AUTHORS = "TDV_bilevel_JFB_for_Denoising.pt"
AUTHORS_ALPHA, AUTHORS_MU = 3.46, {"cosmos": 0.008, "sim2": 0.016}
# Any other network: the values of ours, and a notice on the screen.
OTHER_2D, OTHER_3D = (3.46, BLIND), (5.64, BLIND)
# In 3D the formula of mu keeps the alpha it was measured with: with 5.64 it would give 11 times this mu, and in Sim2 4 times
# already diverges. The alpha of the ADMM is higher so that the clipping (qsm_tdv3d.py) acts from 0.18 ppm.
MU_ALPHA_3D = 1.73
FASE = {"cosmos": qsm3d.FASE_POR_PPM_COSMOS, "sim2": qsm3d.FASE_POR_PPM_SIM2}
# ADMM iterations, always all of them. Non-linear, from 100 to 120 the NRMSE only falls 0.02 in COSMOS and up to 0.14 in
# Sim2. No stop when the NRMSE rises: in linear Sim2 it rises at the start and then falls to the end.
ADMM_ITER = 100
CROP_MARGIN = 16
NMAPG_STEP = 1e-1
NMAPG_TOL = 1e-2
# The fast ADMM (29-12, authors' network). Non-linear: COSMOS 26.82 % / 0.828 in 92 s against 26.91 % / 0.828 in
# 540 s; Sim2 31.22 % / 0.867 in 170 s against 31.18 % / 0.868 in 1 609 s. Linear: COSMOS 26.82 % / 0.828 in 78 s
# against 263 s.
# - nmAPG steps per call: 2, 3, 5 and 10 give the same image, 1 is worse (28.53 / 0.803) and 80 oscillates.
# - Line search: one trial. Near convergence the descent it asks for is below the rounding of the energy and it
#   retries up to 150 times: ~250 energies per ADMM iteration instead of ~7.
NMAPG_MAX_ITER = {"linear": 2, "nonlinear": 2}
NMAPG_MAX_LS = 1
# Target search to +-1 % NRMSE: steps of sqrt(2) in the target, the vertex of a parabola in
# log(target) only if it predicts > SEARCH_GAIN_PP
SEARCH_STEP = 2.0 ** 0.5
SEARCH_GAIN_PP = 0.5
DEFAULT_WEIGHTS = "weights/bilevel_Denoising/TDV_bilevel_JFB_for_Denoising_blind10-40_seed0_r2.pt"
# Start of the target search: 0.03 * sqrt(2), Training-TDV's default target (the std of the
# denoiser's input in the mask)
DEFAULT_TARGET = 0.03 * 2 ** 0.5


def chi_folder(root, subject, label):
    return root.joinpath(subject, *label.split("|"))


def load_subject(name):
    if name == "cosmos":
        return qsm3d.carga_cosmos(DATASET / "qsm_cosmos", mascara="desafio")
    if name == "sim2":
        return qsm3d.carga_sim2(DATASET / "qsm_sim2_me")
    raise ValueError(name)


def load_tdv(path, device):
    # same configuration as variational_reconstruction.py
    reg = TDV(in_channels=1, num_features=32, multiplier=1, num_mb=3, num_scales=3,
              zero_mean=True, k1_norm=k1_norm_for(path)).to(device)
    regularizer = ParameterLearningWrapper(reg, device=device)
    regularizer.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    regularizer.eval()
    # NHWC convolutions: ~16 % faster per evaluation, same arithmetic up to the conv algorithm
    return regularizer.to(memory_format=torch.channels_last)


def mu_rule(datos, nonlinear):
    """MU_TILDE * mean over the ADMM mask of the W^2 the ADMM uses (admm_wtdv normalizes it to
    max 1 for the non-linear data term)."""
    W2 = datos["W2"].astype(np.float64)
    if nonlinear:
        W2 = W2 / W2.max()
    return MU_TILDE * float(W2[datos["mascara"].astype(bool)].mean())


def phase_error(datos):
    """Mean over the mask of W^2 * error^2 (ppm^2), the error of the phase, without the reference. A dipole field has
    almost no energy in the cone where the dipole vanishes; white error puts there the cone's share of k-space. So the
    energy of W * phase in the cone, minus what a dipole field leaks into it (measured on a quick Tikhonov
    reconstruction), gives the error. In vivo the error is not white."""
    M, D = datos["mascara"].astype(bool), datos["kernel"].astype(np.float64)
    W2, phase = datos["W2"].astype(np.float64), datos["phase"].astype(np.float64)
    W = np.sqrt(W2)
    cone = np.abs(D) < qsm3d.UMBRAL_CONO
    white = cone.mean()
    cone.flat[0] = False  # k = 0: the mean is not dipolar

    def share(v):  # of the energy of v, in the cone
        E = np.abs(np.fft.fftn(v)) ** 2
        E.flat[0] = 0
        return E[cone].sum() / E.sum()

    chi = np.real(np.fft.ifftn(D * np.fft.fftn(W2 * M * phase) / (D * D + 0.008)))
    leak = share(W * M * np.real(np.fft.ifftn(D * np.fft.fftn(M * chi))))
    error = (share(W * M * phase) - leak) / (white - leak) * float(((W * phase)[M] ** 2).mean())
    if error <= 0:
        raise ValueError("no error left in the cone after the leak: give mu with --mu")
    return error


def mu_from_phase(datos, nonlinear, alpha, sigma):
    """mu = (alpha / sigma)^2 * mean(W^2 * error^2), sigma the noise the network was trained with. The network minimizes
    1/2 ||x - y||^2 + R(x) at noise sigma, so R / sigma^2 is a negative log-prior; the ADMM minimizes the data term plus
    mu / alpha^2 * R(alpha * chi), and this mu makes it the MAP estimate for that error. W as the ADMM uses it (max 1
    in the non-linear data term)."""
    scale = float(datos["W2"].max()) if nonlinear else 1.0
    return (alpha / sigma) ** 2 * phase_error(datos) / scale


def network_defaults(weights, subject, datos, nonlinear, other, mu_alpha=None):
    """(alpha, mu) with nothing but the network and the subject; `other` is the (alpha, noise) of a network without its own
    and `mu_alpha`, the alpha of the formula of mu when it is not the one of the ADMM (3D)."""
    name = Path(weights).name
    if name == AUTHORS:
        return AUTHORS_ALPHA, mu_rule(datos, nonlinear) / MU_TILDE * AUTHORS_MU[subject]
    if name not in NETWORKS:
        print(f"NOTICE: {name} has no alpha of its own yet; using that of another network, {other[0]:g} (provisional)", flush=True)
    alpha, sigma = NETWORKS.get(name, other)
    return alpha, mu_from_phase(datos, nonlinear, mu_alpha or alpha, sigma)


def pick_alpha_mu(a, subject, datos, nonlinear):
    """(alphas, mu). By default `network_defaults`; with --search, --targets or --alphas, `mu_rule`. --mu overrides either."""
    if a.search or a.targets is not None or a.alphas is not None:
        return a.alphas, a.mu if a.mu is not None else mu_rule(datos, nonlinear)
    alpha, mu = network_defaults(a.weights, subject, datos, nonlinear, OTHER_2D)
    return str(alpha), a.mu if a.mu is not None else mu


def mu2_rule(datos, nonlinear):
    """Weight of the data split. It does not move the fixed points, only how fast they are reached. Non-linear: 1.5 *
    median of W^2 (max 1) in the mask, 0.10 in COSMOS and 0.23 in Sim2; with 1 COSMOS needs 4 times the
    iterations, and in Sim2 0.1 diverges. Linear: 1, already about the median of its W^2 (mean ~1)."""
    if not nonlinear:
        return qsm3d.MU2
    W2 = datos["W2"].astype(np.float64)
    return 1.5 * float(np.median(W2[datos["mascara"].astype(bool)] / W2.max()))


def variational_denoiser(regularizer, max_iter, tol, log):
    """v [Z, Y, X] -> argmin 1/2||x - v||^2 + R(x), slice by slice along X, with nmAPG started from
    the previous call's minimizer. `log` gets one dict per call (nmAPG iterations, all converged)."""
    physics, data_fidelity = Denoising(), L2(sigma=1.0)
    state = {"z": None, "ids": None}

    def denoiser(v):
        y_all = v.permute(2, 0, 1)[:, None].contiguous()
        # v is masked: slices without brain are exactly 0 (nmAPG's relative residual would be
        # 0/0 there) and the ADMM multiplies the output by the mask, so they stay 0. Each slice
        # is cropped to the brain's bounding box plus CROP_MARGIN pixels (zeros outside).
        nz = y_all[:, 0].abs() > 0
        ids = torch.nonzero(nz.flatten(1).any(1)).flatten()
        if state["ids"] is None:
            state["ids"] = ids
            box = []
            for dim in (1, 2):
                idx = torch.nonzero(nz.any(dim=3 - dim).any(0)).flatten()
                lo = max(int(idx[0]) - CROP_MARGIN, 0)
                hi = min(int(idx[-1]) + 1 + CROP_MARGIN, nz.shape[dim])
                box.append(slice(lo, hi))
            state["box"] = box
        assert torch.equal(ids, state["ids"]), "the set of brain slices changed"
        b0, b1 = state["box"]
        assert nz[:, b0, b1].sum() == nz.sum(), "non-zero pixels outside the crop box"
        y = y_all[ids][:, :, b0, b1].contiguous(memory_format=torch.channels_last)
        x0 = y if state["z"] is None else state["z"]
        with torch.no_grad():
            z, st = reconstruct_nmAPG(y, physics, data_fidelity, regularizer, 1.0, NMAPG_STEP,
                                      max_iter, tol, x_init=x0, return_stats=True, bf16=True, max_ls=NMAPG_MAX_LS)
        log.append({"iters": int(st["steps"]) + 1, "converged": bool(st["converged"].all())})
        state["z"] = z
        out = torch.zeros_like(y_all)
        out[ids, :, b0, b1] = z
        return out[:, 0].permute(1, 2, 0).contiguous()

    return denoiser


def reusable_nrmse(row, iters, nonlinear, nmapg_cap):
    """NRMSE at `iters` ADMM iterations from a row already there, or None: the row must have been made
    with the nmAPG cap now in force (rows without the field are not reused), and with `iters`
    iterations (non-linear: or more, read off its trajectory)."""
    if row.get("nmapg_max_iter") != nmapg_cap:
        return None
    if row["max_iter"] == iters:
        return row["nrmse_pct"]
    if nonlinear and row["max_iter"] > iters:
        return row["nrmse_trajectory_pct"][iters - 1]
    return None


def run_subject(a, regularizer, subject, device):
    datos = load_subject(subject)
    nonlinear = a.data_model == "nonlinear"
    alphas, mu = pick_alpha_mu(a, subject, datos, nonlinear)
    # datos_modelo and fase_por_ppm are Training-TDV's names ("nolineal" is its value)
    extra_admm = {"datos_modelo": "nolineal", "fase_por_ppm": FASE[subject]} if nonlinear else {}
    extra_admm["mu2"] = mu2_rule(datos, nonlinear)

    def key(target):
        return f"{target:.6g}", f"{mu:.6g}"

    done = {}  # (target, mu) -> rows of this label, subject and data model
    if a.output.is_file():
        for line in a.output.read_text().splitlines():
            row = json.loads(line)
            if row["label"] == a.label and row["subject"] == subject and row["data_model"] == a.data_model:
                done.setdefault((f"{row['target']:.6g}", f"{row['mu']:.6g}"), []).append(row)
    chi_dir = None if a.save_chi is None else chi_folder(a.save_chi, subject, a.label)

    def chi_file(target):
        return chi_dir / f"{a.data_model}_t{target:.6g}_mu{mu:.4g}.npz"

    def known(target):
        for row in done.get(key(target), []):
            v = reusable_nrmse(row, ADMM_ITER, nonlinear, NMAPG_MAX_ITER[a.data_model])
            if v is not None:
                return v
        return None

    def alpha_identity(target, mu, **kw):
        # the ADMM's alpha for `target`: one iteration with the identity as denoiser
        return qsm3d.admm_wtdv([lambda v: v], datos, mu=mu, target_std=target, max_iter=1,
                               tol=-math.inf, device=device, **kw)["alpha"]

    def evaluate(target, save=False):
        v = known(target)
        need_chi = save and chi_dir is not None and not chi_file(target).is_file()
        if v is not None and not need_chi:
            if save and chi_dir is not None:
                print("already there:", chi_file(target).with_suffix(".png"), flush=True)
            return v if math.isfinite(v) else math.inf
        admm_target = target
        if nonlinear:
            # same alpha as the linear ADMM at `target`; alpha is linear in the target, so a
            # unit-target run gives the conversion factor
            a_lin = alpha_identity(target, mu_rule(datos, False))
            admm_target = a_lin / alpha_identity(1.0, mu, **extra_admm)
        calls = []
        den = variational_denoiser(regularizer, NMAPG_MAX_ITER[a.data_model], NMAPG_TOL, calls)
        t0 = time.perf_counter()
        r = qsm3d.admm_wtdv([den], datos, mu=mu, target_std=admm_target, max_iter=ADMM_ITER,
                            device=device, tol=-math.inf, **extra_admm)
        seconds = time.perf_counter() - t0
        m = qsm3d.metricas_chi(r["chi"], datos)
        row = {
            "label": a.label, "weights": a.weights, "subject": subject, "target": target,
            "mu": mu, "mu2": extra_admm["mu2"], "alpha": r["alpha"], "stop_reason": r["motivo"],
            "data_model": a.data_model, "admm_target": admm_target, "max_iter": ADMM_ITER,
            "nmapg_max_iter": NMAPG_MAX_ITER[a.data_model],
            "iterations": r["iteraciones"], "it_min": r["it_min"],
            "nrmse_pct": r["nrmse_final"], "nrmse_min_pct": r["nrmse_min"],
            "xsim": float(m["xsim"]), "hfen_pct": float(m["hfen_pct"]),
            "nmapg_iters_mean": float(np.mean([c["iters"] for c in calls])),
            "nmapg_unconverged_calls": sum(not c["converged"] for c in calls),
            "seconds": seconds, "nrmse_trajectory_pct": [float(x) for x in r["nrmse"]],
            "x_update_trajectory_pct": [float(x) for x in r["x_update"]],
        }
        with a.output.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if save and chi_dir is not None:
            chi_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(chi_file(target), chi=r["chi"].astype(np.float32), target=target, mu=mu,
                                alpha=r["alpha"], lam=1.0, seconds=seconds, nrmse_pct=row["nrmse_pct"], xsim=row["xsim"],
                                weights=a.weights)
            print("figure:", guarda_figura(r["chi"], datos, chi_file(target), titulo_de(chi_file(target), m),
                                           r["alpha"], mu, 1.0, seconds), flush=True)
        print(f"{a.label} {subject} {a.data_model} target={target:g} mu={mu:g} | NRMSE "
              f"{row['nrmse_pct']:.2f} % (t={r['it_min']}, {r['motivo']}) XSIM {row['xsim']:.4f} "
              f"HFEN {row['hfen_pct']:.2f} % | nmAPG {row['nmapg_iters_mean']:.1f} mean iterations, "
              f"{row['nmapg_unconverged_calls']} unconverged calls | {seconds:.0f} s", flush=True)
        done.setdefault(key(target), []).append(row)
        return row["nrmse_pct"] if math.isfinite(row["nrmse_pct"]) else math.inf

    if alphas is not None:
        # alpha is linear in the target: the target that gives each fixed alpha in this subject
        # (chi_0 depends on mu: linear uses the run's mu, so the alpha is exact with --mu too)
        a_unit = alpha_identity(1.0, mu_rule(datos, False) if nonlinear else mu)
        for al in alphas.split(","):
            evaluate(float(al) / a_unit, save=True)
        return
    if a.targets is not None:
        for t in a.targets.split(","):
            evaluate(float(t), save=True)
        return
    t = search(evaluate, a.search_start)
    best = evaluate(t, save=True)
    print(f"BEST {a.label} {subject} target={t:.6g} NRMSE {best:.2f} %", flush=True)


def search(f, t0):
    """Minimum of f over the target, to +-1 % NRMSE: f at t0 and t0 * SEARCH_STEP**(+-1); walk while
    the best is at an end; then, if the parabola through the best and its two neighbours (in
    log(target)) predicts a gain > SEARCH_GAIN_PP, evaluate its vertex. 3-5 evaluations near t0."""
    k = {0: f(t0), 1: f(t0 * SEARCH_STEP), -1: f(t0 / SEARCH_STEP)}
    while True:
        b = min(k, key=k.get)
        if b == max(k):
            k[b + 1] = f(t0 * SEARCH_STEP ** (b + 1))
        elif b == min(k):
            k[b - 1] = f(t0 * SEARCH_STEP ** (b - 1))
        else:
            break
    fm, f0, fp = k[b - 1], k[b], k[b + 1]
    curv = fm - 2 * f0 + fp
    t = t0 * SEARCH_STEP ** b
    if math.isfinite(curv) and curv > 0:
        x = 0.5 * (fm - fp) / curv  # vertex, in steps from b (|x| <= 1/2)
        pred = f0 - (fp - fm) ** 2 / (8 * curv)
        if f0 - pred > SEARCH_GAIN_PP and f(t * SEARCH_STEP ** x) < f0:
            t = t * SEARCH_STEP ** x
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--label", default=None, help="default: the weights' file name without .pt")
    p.add_argument("--subject", default="cosmos,sim2", help="comma-separated: cosmos, sim2")
    p.add_argument("--data_model", choices=("linear", "nonlinear"), default="nonlinear",
                   help="nonlinear: FANSI's nlTV data term (radians); targets are then "
                        "*linear-equivalent*: each is converted to the non-linear target that gives "
                        "the same alpha (denoiser input scale) as the linear ADMM at that target")
    p.add_argument("--targets", default=None, help="comma-separated targets, no search")
    p.add_argument("--alphas", default=None,
                   help="comma-separated fixed alphas (the scale from ppm to the network's input, "
                        "the same for every subject), no search; each becomes the linear target "
                        "that gives that alpha in this subject")
    p.add_argument("--search", action="store_true",
                   help="search the target with the lowest NRMSE against the reference")
    p.add_argument("--search_start", type=float, default=DEFAULT_TARGET, help="start target of --search")
    p.add_argument("--mu", type=float, default=None, help="override the mu rule")
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--save_chi", type=Path, default=CHI_DIR,
                   help="directory for the reported chi (<subject>/<label split at |>/*.npz)")
    a = p.parse_args()
    if sum((a.search, a.targets is not None, a.alphas is not None)) > 1:
        p.error("--search, --targets and --alphas exclude each other")
    a.label = a.label or Path(a.weights).stem

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True  # faster, not bit-reproducible
    regularizer = load_tdv(a.weights, device)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    for subject in a.subject.split(","):
        run_subject(a, regularizer, subject, device)


if __name__ == "__main__":
    main()
