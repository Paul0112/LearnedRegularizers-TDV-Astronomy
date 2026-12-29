# Estructura del repo

```
training_bilevel.py            entrena: Tweedie, ajuste de α y s, bilevel
qsm_tdv2d.py, qsm_tdv3d.py     reconstruyen QSM con la red 2D y con la 3D
ver_chi.py                     dibuja las χ reconstruidas (.png)
variational_reconstruction.py  evalúa la red como denoiser en BSD68
pyproject.toml, uv.lock        el entorno: dependencias y sus versiones exactas (uv)
tdv/          la red, el solver y el entrenamiento (del repo original, sólo TDV)
ddr/          el ADMM de QSM y los cubos 3D (copia recortada de Training-TDV)
lanzadores/   los .sh que lanzan los entrenamientos en el servidor
tdv/noise.py  el ruido de entrenamiento, por zonas y correlacionado
tests/        un archivo por tema; cada uno se corre solo, en CPU
weights/      los pesos que están en git
datasets/     BSD68, los scripts que preparan los demás datos y, fuera de git, esos datos
resultados/   métricas y logs de las corridas; no está en git
reconstrucciones/  las χ del ADMM, en cosmos/ y sim2/, una carpeta por red; no está en git
```

Dónde va cada cosa:

- Lo que se corre, en la raíz. Lo que esos guiones importan, en `tdv/` o en `ddr/`.
- `ddr/` sigue aparte porque es copia de otro repo: un arreglo se trae comparando archivo contra archivo.
- Una corrida escribe en `resultados/`; las χ van a `reconstrucciones/<sujeto>/<red>/` y los pesos a `weights/`.

## Qué cambió el 29-12-2026

| Antes | Ahora | Por qué |
|---|---|---|
| `priors/tdv/`, `priors/`, `evaluation/`, `operators/`, `training_methods/`, `training_methods/utils/` y el código de `dataset/` | `tdv/`, un archivo por módulo | Eran siete carpetas de uno o dos archivos: la forma del repo original, que tenía muchos regularizadores |
| `operators/settings.py` | `tdv/operators.py` | El nombre dice lo que tiene |
| `get_dataset` en `dataset/__init__.py` | al final de `tdv/datasets.py` | Queda junto a las clases que usa |
| `entrenamiento_final/lanza.sh`, `entrenamiento_3d/lanza_{pretrain,bilevel}.sh` | `lanzadores/lanza_2d.sh`, `lanza_3d_pretrain.sh`, `lanza_3d_bilevel.sh` | Una sola carpeta para los `.sh` |
| `RECIPE` en `training_bilevel.py` más `hyperparameters/` | `TRAINING_PLAN`, la pauta de entrenamiento, al comienzo de `training_bilevel.py` | Los lr y el Jacobiano vivían en otro archivo |
| `resultados_qsm/`, `reconstrucciones_qsm/`, `admm_3d.jsonl`, `admm_3d_chi/`, `log_training_*.log` en la raíz, `savings/`, logs en `entrenamiento_*/` | `resultados/`: `qsm_2d.jsonl`, `qsm_3d.jsonl`, `logs/`, `denoising/`; las χ, en `reconstrucciones/<sujeto>/<red>/` | Métricas y logs en un lugar; las χ, por sujeto |
| `dataset/` | `datasets/` | Junto a BSD68 van ahora los demás datos y sus lectores |
| `environment.yaml` (conda) | `pyproject.toml` y `uv.lock` | El entorno real ya era de uv y no estaba declarado; ahora `uv sync` instala las versiones probadas |

Los imports cambian en consecuencia, por ejemplo `from tdv.model import TDV` y `from tdv.nmAPG import reconstruct_nmAPG`.

## Qué no cambió

- El contenido de los archivos movidos, salvo sus líneas de `import`.
- `ddr/`, los pesos y sus nombres.
- Los valores de la pauta de entrenamiento: las llamadas a los entrenadores son las mismas que antes.
- W&B sigue escribiendo en su carpeta `wandb/`; en su configuración las claves pasaron de `recipe/…` a `plan/…`.
