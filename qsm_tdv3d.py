"""ADMM no lineal de QSM con el TDV 3D de denoiser: un solo problema, el volumen entero (caja del cerebro
+ 16 vóxeles). Igual a qsm_tdv2d.py salvo eso: el mismo ADMM rápido (tope 2, un intento por búsqueda, bf16,
μ₂ por mu2_rule), μ por mu_rule. α fijo.
COSMOS, época 25: 29.26 % / 0.819 en 228 s y 120 vueltas, contra 29.30 % / 0.820 en 2 039 s de antes.

    CUDA_VISIBLE_DEVICES=1 taskset -c 16-31 .venv/bin/python qsm_tdv3d.py --pesos X.pt --sujeto cosmos \
        --alpha 2.45 --lam 0.125
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import qsm_tdv2d
from ddr import qsm3d
from deepinv.optim import L2
from deepinv.physics import Denoising
from tdv.model import TDV
from tdv.nmAPG import reconstruct_nmAPG
from tdv.parameter_learning_wrapper import ParameterLearningWrapper
from ver_chi import guarda_figura, titulo_de

MARGEN = 16
# Una línea JSON por reconstrucción, junto a las del 2D; la χ va a qsm_tdv2d.CHI_DIR
SALIDA = qsm_tdv2d.RESULTS / "qsm_3d.jsonl"


def archivo_chi(pesos, sujeto, alpha, mu_tilde, lam, iters):
    lam = "" if lam == 1 else f"_lam{lam:g}"
    return (qsm_tdv2d.chi_folder(qsm_tdv2d.CHI_DIR, sujeto, Path(pesos).stem)
            / f"a{alpha:g}_mut{mu_tilde:g}{lam}_it{iters}.npz")


def carga_red(pesos, device):
    """La configuración 3D de training_bilevel.py."""
    red = TDV(in_channels=1, num_features=32, multiplier=1, num_mb=3, num_scales=3, zero_mean=True,
              k1_norm="spectral_joint", dim=3, pad_mode="symmetric").to(device)
    red = ParameterLearningWrapper(red, device=device)
    red.load_state_dict(torch.load(pesos, map_location=device, weights_only=True))
    return red.eval().to(memory_format=torch.channels_last_3d)


def denoiser_3d(red, tope, tol, log, margen=MARGEN):
    """v [Z, Y, X] -> argmin ½‖x − v‖² + R(x) sobre la caja de v ≠ 0 + margen, desde la salida anterior."""
    fisica, dato = Denoising(), L2(sigma=1.0)
    est = {"z": None, "caja": None}

    def denoiser(v):
        if est["caja"] is None:
            i = torch.nonzero(v)
            est["caja"] = tuple(slice(max(int(a) - margen, 0), min(int(b) + 1 + margen, n))
                                for a, b, n in zip(i.min(0).values, i.max(0).values, v.shape))
        y = v[est["caja"]][None, None].contiguous(memory_format=torch.channels_last_3d)
        with torch.no_grad():
            z, st = reconstruct_nmAPG(y, fisica, dato, red, 1.0, qsm_tdv2d.NMAPG_STEP, tope, tol,
                                      x_init=y if est["z"] is None else est["z"], return_stats=True,
                                      bf16=True, max_ls=qsm_tdv2d.NMAPG_MAX_LS)
        log.append({"iters": int(st["steps"]) + 1, "converged": bool(st["converged"].all())})
        est["z"] = z
        out = torch.zeros_like(v)
        out[est["caja"]] = z[0, 0]
        return out
    return denoiser


def corre(den, sujeto, alpha, mu_tilde, iters, device, al_iterar=None):
    datos = qsm_tdv2d.load_subject(sujeto)
    extra = {"datos_modelo": "nolineal", "fase_por_ppm": qsm_tdv2d.FASE[sujeto], "device": device, "tol": -math.inf,
             "mu2": qsm_tdv2d.mu2_rule(datos, True)}
    mu = qsm_tdv2d.mu_rule(datos, True) * mu_tilde / qsm_tdv2d.MU_TILDE
    # alpha es lineal en el target: el alpha de target 1 da el target que hace falta
    uno = qsm3d.admm_wtdv([lambda v: v], datos, mu=mu, target_std=1.0, max_iter=1, **extra)["alpha"]
    return datos, mu, qsm3d.admm_wtdv([den], datos, mu=mu, target_std=alpha / uno, max_iter=iters,
                                      subidas_para_cortar=None, al_iterar=al_iterar, **extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pesos", required=True)
    p.add_argument("--sujeto", choices=("cosmos", "sim2"), required=True)
    p.add_argument("--alpha", type=float, required=True, help="ppm -> entrada de la red")
    p.add_argument("--mu_tilde", type=float, default=0.008)
    p.add_argument("--lam", type=float, default=1.0, help="multiplica R; lo que cuenta es lam·mu_tilde")
    p.add_argument("--iters", type=int, default=qsm_tdv2d.ADMM_ITER)
    p.add_argument("--tope", type=int, default=qsm_tdv2d.NMAPG_MAX_ITER["nonlinear"],
                   help="pasos de nmAPG por vuelta; con lam 0.125 basta 1 (COSMOS: 29.15 / 0.820 en 123 s)")
    p.add_argument("--salida", type=Path, default=SALIDA)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    log = []
    red = carga_red(a.pesos, device)
    red.alpha.data += math.log(a.lam)  # R̃ = e^(alpha − 2s)·R(e^s x)
    den = denoiser_3d(red, a.tope, 1e-2, log)
    t0 = time.time()
    marca = {}

    def al_iterar(t, xu, nrmse):
        marca[t] = time.time()
        if t % 25 == 0:
            print(f"{a.sujeto} it {t} NRMSE {nrmse:.2f} x_update {xu:.2f} | {time.time() - t0:.0f} s", flush=True)

    datos, mu, r = corre(den, a.sujeto, a.alpha, a.mu_tilde, a.iters, device, al_iterar)
    m = qsm3d.metricas_chi(r["chi"], datos)
    fila = dict(vars(a), salida=str(a.salida), mu=mu, final=r["nrmse_final"], minimo=r["nrmse_min"], it_min=r["it_min"],
                xsim=float(m["xsim"]), hfen=float(m["hfen_pct"]),
                x_update_mediana20=float(np.median(r["x_update"][-20:])),
                nmapg_media=float(np.mean([c["iters"] for c in log])), seg=time.time() - t0,
                seg_por_it=(marca[a.iters - 1] - marca[1]) / max(a.iters - 2, 1),
                gib=torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None)
    print(json.dumps(fila), flush=True)
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    with a.salida.open("a") as f:
        f.write(json.dumps({**fila, "trayectoria": [float(x) for x in r["nrmse"]],
                            "x_update": [float(x) for x in r["x_update"]]}) + "\n")
    if a.iters >= 100:
        archivo = archivo_chi(a.pesos, a.sujeto, a.alpha, a.mu_tilde, a.lam, a.iters)
        archivo.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(archivo, chi=r["chi"].astype(np.float32))
        print("figura:", guarda_figura(r["chi"], datos, archivo, titulo_de(archivo, m)), flush=True)
