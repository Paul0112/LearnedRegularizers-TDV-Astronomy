"""ADMM no lineal de QSM con el TDV 3D de denoiser: un solo problema, el volumen entero (caja del cerebro
+ 16 vóxeles). Igual a qsm_tdv2d.py salvo eso y los pasos de nmAPG por vuelta (TOPE): el mismo ADMM rápido (un
intento por búsqueda, bf16, μ₂ por mu2_rule). α sale de la red (qsm_tdv2d.NETWORKS) y μ, de la fase del sujeto (mu_from_phase).
Con --clipping (por defecto) la red no ve los valores extremos: ver denoiser_3d.

    CUDA_VISIBLE_DEVICES=1 taskset -c 16-31 .venv/bin/python qsm_tdv3d.py --weights RED_3D.pt --subject cosmos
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
# λ multiplica R y μ se divide por λ: el producto es el de la fórmula, pero el reparto importa (COSMOS, época 25, α 1.73,
# casi el mismo producto: 29.13 % / 0.821 con 0.125 y 31.70 % / 0.799 con 1)
LAM = 0.125
# Pasos de nmAPG por vuelta. Con 2 tarda casi el doble y no mejora: época 25, COSMOS (α 2.45, 120 vueltas) 29.26 / 0.819
# contra 29.15 / 0.820 con 1; Sim2 (α 1.73) 36.97 / 0.795 contra 36.18 / 0.793. En 2D 1 empeora
TOPE = 1
# Una línea JSON por reconstrucción, junto a las del 2D; la χ va a qsm_tdv2d.CHI_DIR
SALIDA = qsm_tdv2d.RESULTS / "qsm_3d.jsonl"
PESOS = "weights/bilevel_Denoising3D/TDV_bilevel_JFB_for_Denoising3D_blind10-40_3d_seed0_r2_ep25.pt"


def alpha_y_mu(pesos, sujeto, alpha, mu, lam, datos):
    """Sin --alpha, los de qsm_tdv2d.network_defaults, con μ dividido por λ. Con --alpha, μ por mu_rule. --mu reemplaza a cualquiera."""
    if alpha is not None:
        return alpha, mu if mu is not None else qsm_tdv2d.mu_rule(datos, True)
    alpha, por_defecto = qsm_tdv2d.network_defaults(pesos, sujeto, datos, True, qsm_tdv2d.OTHER_3D, qsm_tdv2d.MU_ALPHA_3D)
    return alpha, mu if mu is not None else por_defecto / lam


def archivo_chi(pesos, sujeto, alpha, mu, lam, iters, clipping=True):
    lam = "" if lam == 1 else f"_lam{lam:g}"
    sin = "" if clipping else "_noclip"
    return (qsm_tdv2d.chi_folder(qsm_tdv2d.CHI_DIR, sujeto, Path(pesos).stem)
            / f"a{alpha:g}_mu{mu:.4g}{lam}_it{iters}{sin}.npz")


def carga_red(pesos, device):
    """La configuración 3D de training_bilevel.py."""
    red = TDV(in_channels=1, num_features=32, multiplier=1, num_mb=3, num_scales=3, zero_mean=True,
              k1_norm="spectral_joint", dim=3, pad_mode="symmetric").to(device)
    red = ParameterLearningWrapper(red, device=device)
    red.load_state_dict(torch.load(pesos, map_location=device, weights_only=True))
    return red.eval().to(memory_format=torch.channels_last_3d)


def denoiser_3d(red, tope, tol, log, margen=MARGEN, clipping=True):
    """v [Z, Y, X] -> argmin ½‖x − v‖² + R(x) sobre la caja de v ≠ 0 + margen, desde la salida anterior.

    Con `clipping` la red ve v entre −1 y 1, el rango de los T1 con que se entrenó, y lo que se pasa vuelve sin tocar. Sin
    eso aplasta la calcificación de Sim2 y el error se reparte alrededor: 36.07 / 0.822 contra 33.23 / 0.828 (época 25, α 5.64)."""
    fisica, dato = Denoising(), L2(sigma=1.0)
    est = {"z": None, "caja": None}

    def denoiser(v):
        if est["caja"] is None:
            i = torch.nonzero(v)
            est["caja"] = tuple(slice(max(int(a) - margen, 0), min(int(b) + 1 + margen, n))
                                for a, b, n in zip(i.min(0).values, i.max(0).values, v.shape))
        visto = v.clamp(-1, 1) if clipping else v
        y = visto[est["caja"]][None, None].contiguous(memory_format=torch.channels_last_3d)
        with torch.no_grad():
            z, st = reconstruct_nmAPG(y, fisica, dato, red, 1.0, qsm_tdv2d.NMAPG_STEP, tope, tol,
                                      x_init=y if est["z"] is None else est["z"], return_stats=True,
                                      bf16=True, max_ls=qsm_tdv2d.NMAPG_MAX_LS)
        log.append({"iters": int(st["steps"]) + 1, "converged": bool(st["converged"].all())})
        est["z"] = z
        out = torch.zeros_like(v)
        out[est["caja"]] = z[0, 0]
        return out + (v - visto)
    return denoiser


def corre(den, datos, sujeto, alpha, mu, iters, device, al_iterar=None):
    extra = {"datos_modelo": "nolineal", "fase_por_ppm": qsm_tdv2d.FASE[sujeto], "device": device, "tol": -math.inf,
             "mu2": qsm_tdv2d.mu2_rule(datos, True)}
    # alpha es lineal en el target: el alpha de target 1 da el target que hace falta
    uno = qsm3d.admm_wtdv([lambda v: v], datos, mu=mu, target_std=1.0, max_iter=1, **extra)["alpha"]
    return qsm3d.admm_wtdv([den], datos, mu=mu, target_std=alpha / uno, max_iter=iters,
                           subidas_para_cortar=None, al_iterar=al_iterar, **extra)


def evaluador(is3d, sigma):
    """Para training_bilevel.py: devuelve red -> NRMSE y XSIM en COSMOS y Sim2 con el ADMM no lineal de siempre. α y μ
    no cambian entre épocas (sigma: el ruido de entrenamiento, media cuadrática), así que sólo cambia la red."""
    alpha, lam = (qsm_tdv2d.OTHER_3D[0], LAM) if is3d else (qsm_tdv2d.OTHER_2D[0], 1.0)
    sujetos = {s: qsm_tdv2d.load_subject(s) for s in qsm_tdv2d.FASE}
    mu = {s: qsm_tdv2d.mu_from_phase(d, True, qsm_tdv2d.MU_ALPHA_3D if is3d else alpha, sigma) / lam for s, d in sujetos.items()}
    tope = TOPE if is3d else qsm_tdv2d.NMAPG_MAX_ITER["nonlinear"]

    def evalua(red):
        device, entrenando, peso = red.alpha.device, red.training, red.alpha.detach().clone()
        red.eval()
        red.alpha.data += math.log(lam)  # como en el ADMM 3D; al final vuelve el valor exacto
        torch.cuda.empty_cache()  # sin GPU no hace nada
        fila = {}
        for s, datos in sujetos.items():
            den = (denoiser_3d(red, tope, qsm_tdv2d.NMAPG_TOL, []) if is3d else
                   qsm_tdv2d.variational_denoiser(red, tope, qsm_tdv2d.NMAPG_TOL, []))
            r = corre(den, datos, s, alpha, mu[s], qsm_tdv2d.ADMM_ITER, device)
            fila[f"qsm/nrmse_{s}"] = float(r["nrmse_final"])
            fila[f"qsm/nrmse_min_{s}"] = float(r["nrmse_min"])  # el mejor del camino: si es menor, el ADMM derivó
            fila[f"qsm/xsim_{s}"] = float(qsm3d.metricas_chi(r["chi"], datos)["xsim"])
        red.alpha.data.copy_(peso)
        red.train(entrenando)
        torch.cuda.empty_cache()
        return fila
    return evalua


def corre_sujeto(a, red, sujeto, device):
    datos = qsm_tdv2d.load_subject(sujeto)
    alpha, mu = alpha_y_mu(a.weights, sujeto, a.alpha, a.mu, a.lam, datos)
    log, marca, t0 = [], {}, time.time()

    def al_iterar(t, xu, nrmse):
        marca[t] = time.time()
        if t % 25 == 0:
            print(f"{sujeto} it {t} NRMSE {nrmse:.2f} x_update {xu:.2f} | {time.time() - t0:.0f} s", flush=True)

    r = corre(denoiser_3d(red, a.tope, 1e-2, log, clipping=a.clipping), datos, sujeto, alpha, mu, a.iters, device, al_iterar)
    segundos = time.time() - t0
    m = qsm3d.metricas_chi(r["chi"], datos)
    fila = dict(vars(a), output=str(a.output), subject=sujeto, alpha=alpha, mu=mu, mu2=qsm_tdv2d.mu2_rule(datos, True),
                final=r["nrmse_final"], minimo=r["nrmse_min"], it_min=r["it_min"],
                xsim=float(m["xsim"]), hfen=float(m["hfen_pct"]),
                x_update_mediana20=float(np.median(r["x_update"][-20:])),
                nmapg_media=float(np.mean([c["iters"] for c in log])), seg=segundos,
                seg_por_it=(marca[a.iters - 1] - marca[1]) / max(a.iters - 2, 1),
                gib=torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None)
    print(json.dumps(fila), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("a") as f:
        f.write(json.dumps({**fila, "trayectoria": [float(x) for x in r["nrmse"]],
                            "x_update": [float(x) for x in r["x_update"]]}) + "\n")
    archivo = archivo_chi(a.weights, sujeto, alpha, mu, a.lam, a.iters, a.clipping)
    archivo.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(archivo, chi=r["chi"].astype(np.float32), alpha=alpha, mu=mu, lam=a.lam, seconds=segundos)
    print("figura:", guarda_figura(r["chi"], datos, archivo, titulo_de(archivo, m), alpha, mu, a.lam, segundos), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=PESOS)
    p.add_argument("--subject", default="cosmos,sim2", help="separados por coma: cosmos, sim2")
    p.add_argument("--alpha", type=float, default=None, help="ppm -> entrada de la red; por defecto, el de la red")
    p.add_argument("--mu", type=float, default=None, help="por defecto, desde la fase del sujeto")
    p.add_argument("--lam", type=float, default=LAM, help="multiplica R")
    p.add_argument("--iters", type=int, default=qsm_tdv2d.ADMM_ITER)
    p.add_argument("--tope", type=int, default=TOPE, help="pasos de nmAPG por vuelta")
    p.add_argument("--clipping", action=argparse.BooleanOptionalAction, default=True,
                   help="la red ve la entrada entre -1 y 1 y el exceso pasa sin tocar; --no-clipping lo apaga")
    p.add_argument("--output", type=Path, default=SALIDA)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    red = carga_red(a.weights, device)
    red.alpha.data += math.log(a.lam)  # R̃ = e^(alpha − 2s)·R(e^s x)
    for sujeto in a.subject.split(","):
        corre_sujeto(a, red, sujeto, device)
