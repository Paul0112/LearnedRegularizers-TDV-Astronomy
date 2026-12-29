# Datos

Sólo este archivo y los scripts están en git. Copiados de
[Training-TDV](https://github.com/CIB-UC-QSM/Training-TDV) (`datasets/`, commit `ecbc48a`) el 29-12-2026.

| Carpeta | Qué es | Tamaño | Cómo se rehace |
|---|---|---|---|
| `ldm100k3d/` | 8 938 volúmenes T1 sintéticos de entrenamiento y 12 de evaluación, con sus máscaras de cerebro. **No es susceptibilidad** | 134 GB | `cache_ldm100k3d.py` y `mascaras_ldm100k3d.py`, desde LDM_100k (`--rawdata`, obligatorio) |
| `shi2022/` | in vivo: 8 sujetos multiorientación (Shi et al., *NeuroImage* 261:119522, 2022) | 7.1 GB | `shi2022.py descarga`, `arma`, `verifica` |
| `BSD68/` | 68 fotos de BSDS500 (`val`) para evaluar la red 2D como denoiser | 5 MB | `bsd68.py` |
| `qsm_cosmos/` | el sujeto del challenge 2016, con fase **simulada** desde su χ COSMOS | 46 MB | ver el README de Training-TDV |
| `qsm_sim2_me/` | Sim2 del QSM Challenge 2.0, **simulado**, con ajuste multieco | 344 MB | `datasets/arma_sim2_me.py` de Training-TDV |

## ldm100k3d

- `images/<split>/sub-XXXXXX.npy`: float16 en [0, 1], cabeza entera con cráneo, recortada a la caja del tejido.
- `mascaras/<split>/sub-XXXXXX.npy`: bool, la misma forma: deepbet ∩ HD-BET.
- `mascaras-nifti/`: la máscara de cada herramienta, el paso intermedio.
- `lista_eval.txt` y `lista_train_{1000,2000,8000}.txt`: los sujetos elegidos. Sin `train_list`, `tdv/ldm3d.py` usa todos los que tienen máscara.
- El detalle (selección, normalización, comandos) está en su propio `README.md`, que viaja con los datos y está en git en Training-TDV.

## Susceptibilidad in vivo

El lector devuelve las claves de `qsm3d.carga_cosmos` (fase en ppm, dipolo, W², χ COSMOS, máscara) más
`chi_sti` (χ33), `voxel_mm` y `b0_t`. Desde la raíz del repo:

```python
from datasets.shi2022 import carga_shi2022
d = carga_shi2022(sujeto=1)   # 1 a 8; margen=16 recorta a la caja del cerebro
```

- `shi2022/sujetoN.npz` es lo que se usa; `crudo/` y `procesado/` son los originales descargados.
- Los scripts que leen NIfTI o HDF5 necesitan paquetes que no están en `pyproject.toml`: `uv run --with nibabel --with h5py python …`.

## Licencias (revisadas el 29-12-2026)

- **Sim2:** CC BY 4.0 ([Zenodo 4559541](https://zenodo.org/records/4559541)): se puede usar y redistribuir, citando.
- **Shi 2022:** descarga pública en OSF ([yfms7](https://osf.io/yfms7/), [y6rc3](https://osf.io/y6rc3/)), sin licencia declarada. Los autores lo publican
  para entrenar y comparar redes de QSM. No redistribuirlo sin preguntarles.
- **COSMOS:** viene del challenge 2016 por FANSI-toolbox, que tampoco declara licencia en GitLab. Igual: citar y no redistribuir.
