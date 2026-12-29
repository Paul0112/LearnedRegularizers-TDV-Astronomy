"""The PNG that goes with each reconstruction. CPU; exits 0 if everything passes."""
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ver_chi


def test_guarda_figura():
    # next to the .npz, with the same name; volumes that are not cubes work and the inputs are not modified
    g = np.random.default_rng(0)
    gt = g.normal(0, 0.05, (12, 16, 14)).astype(np.float32)
    datos = {"chi": gt, "mascara_eval": np.ones(gt.shape, bool)}
    chi = gt + 0.01
    copia = chi.copy()
    with tempfile.TemporaryDirectory() as d:
        png = ver_chi.guarda_figura(chi, datos, Path(d) / "a2.45_it100.npz", "titulo", 2.45, 0.000502, 0.125, 92.3)
        assert png == Path(d) / "a2.45_it100.png"
        assert Image.open(png).size[0] > 500
    assert np.array_equal(chi, copia)


def test_pie():
    assert ver_chi.pie_de(1.73, 0.000502, 0.125) == "α 1.73 · μ 0.000502 · λ 0.125"
    assert ver_chi.pie_de(1.73, 0.000502, 0.125, 228.4) == "α 1.73 · μ 0.000502 · λ 0.125 · 228 s"


def test_sujeto_de_la_ruta():
    assert ver_chi.sujeto_de(Path("reconstrucciones/sim2/red_cosmos/a.npz")) == "sim2"
    try:
        ver_chi.sujeto_de(Path("otra/red/a.npz"))
    except ValueError:
        return
    raise AssertionError("a path without subject has to fail")


if __name__ == "__main__":
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            f()
            print("ok", nombre)
