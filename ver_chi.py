"""Dibuja reconstrucciones: los tres cortes centrales de χ, la referencia y su diferencia, en la misma escala.
qsm_tdv2d.py y qsm_tdv3d.py lo llaman al terminar; a mano, para .npz que ya existen:

    python ver_chi.py reconstrucciones/cosmos/*/*.npz

El PNG queda junto al .npz, con el mismo nombre.
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

RANGO = (-0.1, 0.1)  # ppm
SUJETOS = ("cosmos", "sim2")


def cortes(vol):
    """Sagital, coronal y axial centrales, orientados como en las figuras de CIB-UC-QSM/TDV."""
    D, H, W = vol.shape
    return vol[D // 2].T[::-1], vol[:, H // 2].T[::-1], vol[:, :, W // 2].T


def pie_de(alpha, mu, lam, seconds=None):
    return f"α {alpha:.4g} · μ {mu:.4g} · λ {lam:.4g}" + ("" if seconds is None else f" · {seconds:.0f} s")


def guarda_figura(chi, datos, npz, titulo, alpha=None, mu=None, lam=1.0, seconds=None):
    """El PNG de `npz`. `datos` es el sujeto de load_subject: su χ es la referencia. Al pie, α, μ, λ y lo que tardó el ADMM."""
    M = datos["mascara_eval"]
    filas = {"reconstrucción": chi * M, "referencia": datos["chi"] * M, "diferencia": (chi - datos["chi"]) * M}
    fig = Figure(figsize=(12, 12.6), layout="constrained")
    FigureCanvasAgg(fig)
    ejes = fig.subplots(3, 3)
    for fila, (nombre, vol) in zip(ejes, filas.items()):
        for eje, corte in zip(fila, cortes(vol)):
            im = eje.imshow(corte, cmap="gray", vmin=RANGO[0], vmax=RANGO[1])
            eje.set(xticks=[], yticks=[])
        fila[0].set_ylabel(nombre, fontsize=14)
    fig.colorbar(im, ax=ejes, shrink=0.5, label="ppm")
    fig.suptitle(titulo, fontsize=13)
    if alpha is not None:
        fig.supxlabel(pie_de(alpha, mu, lam, seconds), fontsize=11)
    png = Path(npz).with_suffix(".png")
    fig.savefig(png, dpi=130)
    return png


def titulo_de(npz, m):
    return f"{npz.parent.name}\n{npz.stem} · NRMSE {m['nrmse_pct']:.2f} % · XSIM {m['xsim']:.3f}"


def sujeto_de(npz):
    for parte in reversed(npz.parts[:-1]):
        if parte in SUJETOS:
            return parte
    raise ValueError(f"{npz}: la ruta no pasa por una carpeta {' ni '.join(SUJETOS)}")


if __name__ == "__main__":
    import qsm_tdv2d
    from ddr import qsm3d

    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sujetos = {}
    for npz in map(Path, sys.argv[1:]):
        s = sujeto_de(npz)
        if s not in sujetos:
            sujetos[s] = qsm_tdv2d.load_subject(s)
        z = np.load(npz)
        chi = z["chi"]
        usados = {k: float(z[k]) for k in ("alpha", "mu", "lam", "seconds") if k in z.files}  # los .npz viejos no los traen todos
        print(guarda_figura(chi, sujetos[s], npz, titulo_de(npz, qsm3d.metricas_chi(chi, sujetos[s])), **usados))
