# TDV variacional para QSM

Fork de [LearnedRegularizers](https://github.com/johertrich/LearnedRegularizers) (Hertrich et al., [capítulo](https://doi.org/10.1016/bs.hna.2026.04.001))
que conserva sólo el regularizador TDV y su entrenamiento, y le agrega TDV 3D, entrenamiento ciego al nivel de ruido y el
ADMM *plug-and-play* para QSM. Los otros regularizadores, sus pesos y el experimento de CT están en el repo original.

## Instalación

```
conda env create --file=environment.yaml
```

Python 3.13 o más nuevo (lo pide `ddr/data3d.py`). `wandb` es opcional.

## Datos

BSDS500 (entrenamiento 2D) se descarga solo y BSD68 está en el repo. Los demás no están en git: se leen de
`$TRAINING_TDV/datasets/` (por defecto `~/Documents/Training-TDV/datasets/`) y los scripts que los preparan están en
[Training-TDV](https://github.com/CIB-UC-QSM/Training-TDV).

| Carpeta | Uso |
|---|---|
| `ldm100k3d/` | entrenamiento 3D: volúmenes T1 y máscaras de cerebro |
| `qsm_cosmos/`, `qsm_sim2_me/` | sujetos COSMOS y Sim2 del ADMM |

## Entrenar

`training_bilevel.py` corre tres fases seguidas: Tweedie (pre-entrenamiento), ajuste de α y s, y bilevel.
La pauta de entrenamiento (qué entrena cada fase, por cuánto y con qué lr) es `TRAINING_PLAN`, al comienzo del archivo.

```
# 2D: parches de 128² de BSDS500
CUDA_VISIBLE_DEVICES=0 python training_bilevel.py --seed 1

# 3D: cubos de 48³, el 30 % cruzando el borde del cerebro
CUDA_VISIBLE_DEVICES=0 python training_bilevel.py --problem Denoising3D
```

No sobrescribe: si una salida ya existe en `weights/`, se detiene (la red 2D incluida es la semilla 0).

- `--sigma_min 10 --sigma_max 40`: ruido ciego, σ uniforme por muestra (sobre 255); `--noise fixed`: el ruido fijo de los autores.
- `--border_fraction 0.3`: fracción de cubos de borde (3D).
- `--load_pretrain True`, `--load_parameter_fitting True`: parten de una fase ya hecha.
- `--resume True`: sigue un bilevel cortado desde su última validación.

## Reconstruir QSM

```
# 2D, corte a corte; sin --targets busca el mejor target contra la referencia
CUDA_VISIBLE_DEVICES=0 python qsm_tdv2d.py --subject cosmos --targets 0.06

# 3D, el volumen entero, término de datos no lineal (α y lam son constantes de la red: éstas, las de la época 25)
CUDA_VISIBLE_DEVICES=0 python qsm_tdv3d.py --pesos RED_3D.pt --sujeto cosmos --alpha 2.45 --lam 0.125
```

## Evaluar el denoiser en BSD68

```
python variational_reconstruction.py --evaluation_mode JFB
python variational_reconstruction.py --sigma 25 --weights weights/bilevel_Denoising/TDV_bilevel_JFB_for_Denoising_blind10-40_seed0_r2.pt
```

## Pesos (`weights/`)

- `TDV_bilevel_{JFB,IFT}_for_Denoising.pt` y `TDV_fitted_parameters_with_IFT_for_Denoising.pt`: los de los autores.
- `TDV_bilevel_JFB_for_Denoising_blind10-40_seed0_r2.pt`: nuestra red 2D final, la que usa `qsm_tdv2d.py`.
- `weights/bilevel_Denoising3D/`: redes 3D (ruido ciego σ 10–40). QSM en COSMOS, no lineal, cada una en su mejor fuerza (NRMSE / XSIM;
  un sujeto y una semilla):

| Archivo (`TDV_bilevel_JFB_for_Denoising3D_blind10-40_3d_…`) | Red | COSMOS |
|---|---|---|
| `seed0_r2_ep25.pt` | época 25, sin cubos de borde; la mejor | 29.26 % / 0.819 |
| `seed0_r2_ep50.pt` | época 50, sin cubos de borde | 30.33 % / 0.810 |
| `border30_seed0_r2_ep50.pt` | sigue la 25 con 30 % de cubos de borde hasta la 50 | 29.50 % / 0.817 |

## Dónde está cada cosa

- `priors/tdv/`: la red, 2D y 3D. `evaluation/nmAPG.py`: el solver. `training_methods/`: Tweedie y bilevel.
- `ddr/`: el ADMM, los sujetos, las métricas (`qsm3d.py`) y los cubos 3D (`data3d.py`), copiados de Training-TDV (`ecbc48a`).
- `contexto.md`: qué se probó y qué no funcionó. `AGENTS.md`: reglas para agentes. `tests/`: cada archivo se corre con `python tests/<archivo>.py`, en CPU.

## Cita

```
@incollection{LearnedRegularizers,
      title={Learning Regularization Functionals for Inverse Problems: A Comparative Study}, 
      author={Johannes Hertrich and Hok Shing Wong and Alexander Denker and Stanislas Ducotterd and Zhenghan Fang and Markus Haltmeier and Željko Kereta and Erich Kobler and Oscar Leong and Mohammad Sadegh Salehi and Carola-Bibiane Schönlieb and Johannes Schwab and Zakhar Shumaylov and Jeremias Sulam and German Shâma Wache and Martin Zach and Yasi Zhang and Matthias J. Ehrhardt and Sebastian Neumayer},
      series = {Handbook of Numerical Analysis},
      publisher = {Elsevier},
      year = {2026},
      issn = {1570-8659},
      doi = {https://doi.org/10.1016/bs.hna.2026.04.001},
}
```
