"""BSD68: las 68 fotos con que `variational_reconstruction.py` evalúa la red como denoiser. Son 68 de las 100 de `val` de
BSDS500; el entrenamiento 2D no las ve, usa `train` y `test`. Se bajan una por una (5 MB) y se comprueba que son esas:

    python datasets/bsd68.py
"""
import hashlib
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DIRECTORIO = Path(os.environ.get("TDV_DATASET", Path(__file__).resolve().parent)) / "BSD68"
URL = "https://raw.githubusercontent.com/BIDS/BSDS500/a04b7c6c3a9f0ace74bf205c72a43d32e1c72722/BSDS500/data/images/val/{}.jpg"
HUELLA = "eeb614f5b98c7c4e8fb84e18cfd830f90eaa129baee55805f97ce80b3dbf1426"  # las que estuvieron en git hasta el 29-12-2026
NOMBRES = """101085 101087 102061 103070 105025 106024 108005 108070 108082 109053 119082 12084 123074 126007 130026 134035
14037 143090 145086 147091 148026 148089 157055 159008 160068 16077 163085 167062 167083 170057 175032 175043 182053 189080
19021 196073 197017 208001 210088 21077 216081 219090 220075 223061 227092 229036 236037 24077 241004 241048 253027 253055
260058 271035 285079 291000 295087 296007 296059 299086 300091 302008 304034 304074 306005 3096 33039 351093""".split()


def huella(fotos):
    return hashlib.sha256(b"".join(f"{n}.jpg".encode() + fotos[n] for n in NOMBRES)).hexdigest()


def baja(nombre):
    with urllib.request.urlopen(URL.format(nombre), timeout=60) as r:
        return r.read()


def descarga(destino=DIRECTORIO):
    """Escribe las 68 sólo si llegaron todas y son las de siempre."""
    with ThreadPoolExecutor(8) as hilos:
        fotos = dict(zip(NOMBRES, hilos.map(baja, NOMBRES)))
    if huella(fotos) != HUELLA:
        raise SystemExit("lo descargado no es BSD68: no se escribe nada")
    destino.mkdir(parents=True, exist_ok=True)
    for nombre, foto in fotos.items():
        (destino / f"{nombre}.jpg").write_bytes(foto)
    print(f"{len(fotos)} imágenes en {destino}")


if __name__ == "__main__":
    descarga()
