# TDV variacional para QSM

Fork de [LearnedRegularizers](https://github.com/johertrich/LearnedRegularizers) (Hertrich et al., [capítulo](https://doi.org/10.1016/bs.hna.2026.04.001))
que conserva sólo el regularizador TDV y su entrenamiento, y le agrega TDV 3D, entrenamiento ciego al nivel de ruido y el
ADMM *plug-and-play* para QSM. Los otros regularizadores, sus pesos y el experimento de CT están en el repo original.

## El problema y el método

QSM busca la susceptibilidad χ a partir de la fase medida φ = D∗χ, con D el dipolo. D se anula en un cono de
frecuencias, así que la inversión necesita un regularizador R:

    min_χ  ½‖W(D∗χ − φ)‖² + R(χ)

- **R es una red, el TDV** (Kobler et al.): a una imagen le asigna una energía. Se entrena sólo como *denoiser*, con
  imágenes naturales en 2D y con cubos T1 de cerebro en 3D. Nunca ve susceptibilidad.
- **Se resuelve con ADMM** (`ddr/qsm3d.py`). El paso del prior es un denoising, z = argmin_x ½‖x − v‖² + R(x), que se
  resuelve con unos pocos pasos de nmAPG (`tdv/nmAPG.py`). La red 2D lo hace corte a corte; la 3D, sobre el volumen entero.
- **Término de datos:** el lineal de arriba o el no lineal de FANSI, ½‖W(e^{iD∗χ} − e^{iφ})‖². El principal es el no lineal.

| Símbolo | En el código | Qué es |
|---|---|---|
| α | `--alpha` | Lleva χ, en ppm, a la escala de entrada de la red: v = α·M·χ. Por defecto, el de la red. En 2D, `--targets` lo da como α · desviación estándar de χ₀ en la máscara |
| μ | `--mu` | Peso del prior en el ADMM. Por defecto sale de la red y de la fase del sujeto (abajo, «α y μ»); si se da α a mano o con `--search`, μ = 0.008 · media de W² en la máscara |
| μ₂ | — | Peso del término de datos en el ADMM; sólo cambia la rapidez. No lineal: 1.5 · mediana de W² en la máscara |
| λ | `--lam` (3D) | Multiplica a R. 1 en 2D; en 3D, 0.125 por defecto, y el μ de la fórmula se divide por λ |
| α y s de la red | `alpha` y `scale` en los pesos | Dos escalares aprendidos, R̃(x) = e^(α − 2s)·R(e^s·x). No son el α del ADMM |

### α y μ

1. **Por red:** un α fijo. En la red 2D nuestra, α = 3.46, con χ en ppm.
2. **Por sujeto:** μ = (α / σ)² · media(W² · e²). σ es el ruido con que se entrenó la red (26.5/255 en la nuestra) y e, el error de
   la fase en ppm, que se estima sin referencia con su energía en el cono del dipolo.
3. **ADMM:** recibe ese α y ese μ. Término de datos no lineal, 100 vueltas y 2 pasos de nmAPG por vuelta en 2D, 1 en 3D.
4. **Clipping (3D):** la red ve α·χ limitado a ±1, el rango de los T1 con que se entrenó, y lo que se pasa vuelve sin tocar. Protege
   fuentes fuertes como la calcificación de Sim2. Activado por defecto; `--no-clipping` lo apaga.

**Estos valores son provisorios:** se comportan razonablemente en COSMOS y Sim2, pero falta afinarlos. Están escritos al comienzo de
`qsm_tdv2d.py`:

| Red | α | λ | μ |
|---|---|---|---|
| 2D nuestra | 3.46 | 1 | la fórmula |
| 2D de los autores | 3.46 | 1 | 0.008 · media de W² en COSMOS y 0.016 en Sim2: la fórmula ahí no sirve |
| 3D, época 25 | 5.64 | 0.125 | la fórmula con α = 1.73, dividida por λ: con 5.64 daría 11 veces más y diverge |
| Otra red 2D o 3D | la de la nuestra, 2D o 3D | igual | igual; avisa en pantalla que la red no tiene valores propios |

Los α se eligieron mirando COSMOS (y Sim2 en la 2D nuestra). Nada de esto está probado in vivo.

Las métricas son NRMSE (%, menor es mejor) y XSIM (de 0 a 1, mayor es mejor), siempre juntas.

## Resultados

COSMOS y Sim2 son sujetos simulados con referencia. NRMSE % / XSIM, un sujeto y una semilla por celda.

Común a las tres redes: término de datos no lineal y el ADMM del código (2 pasos de nmAPG por vuelta, 120 vueltas,
μ₂ = 1.5 × mediana de W²: 0.10 en COSMOS y 0.23 en Sim2). El código hace ahora 100
vueltas: cambia ≤ 0.14 puntos de NRMSE. α, μ y λ se eligieron mirando la referencia: son cotas
optimistas. En la fila «por defecto» sólo α, que es el mismo en los dos sujetos.

| Red | α | μ / media de W² | λ | COSMOS | Sim2 |
|---|---|---|---|---|---|
| 2D de los autores (ruido fijo) | 3.46 en COSMOS, 3.39 en Sim2 (target 0.0424) | 0.008 en COSMOS, 0.016 en Sim2 | 1 | 26.82 / 0.828 | 31.22 / 0.867 |
| 2D nuestra (ciega σ 10–40, `…seed0_r2.pt`) | 4.89 en COSMOS, 2.39 en Sim2 (el mejor target de cada sujeto) | 0.008 | 1 | 27.26 / 0.835 | 32.92 / 0.846 |
| 2D nuestra, **por defecto**: μ sin mirar la referencia (100 vueltas) | 3.46 | 0.0036 en COSMOS, 0.0155 en Sim2 | 1 | 27.21 / 0.832 | 32.46 / 0.845 |
| 3D (ciega σ 10–40, época 25) | 2.45 | 0.008 | 0.125 | 29.26 / 0.819 | sin medir |
| 3D época 25, **por defecto**: clipping y μ sin mirar la referencia (1 paso de nmAPG, 100 vueltas) | 5.64 | 0.0071 en COSMOS, 0.0311 en Sim2 | 0.125 | 29.29 / 0.816 | 33.23 / 0.828 |

TV de FANSI (isótropo, no lineal, 300 iteraciones, con sus parámetros en la mejor celda de una rejilla contra la referencia;
medido en Training-TDV): 28.85 / 0.813 en COSMOS y 30.95 / 0.843 en Sim2.

- Las dos redes 2D superan a TV en COSMOS. En Sim2, la de los autores gana en XSIM y pierde 0.3 puntos de NRMSE; la nuestra, por defecto, empata en XSIM y pierde 1.5 puntos.
- La red 3D gana en XSIM y pierde 0.4 puntos de NRMSE en COSMOS; en Sim2 queda 2.3 puntos y 0.015 por debajo de TV.
- **Límite:** con datos in vivo todavía no funciona; el ADMM mejora y después empeora.

Lo que se probó y no sirvió, con sus números, está en [`contexto.md`](contexto.md).

## Instalación

Con [uv](https://docs.astral.sh/uv/):

```
uv sync
source .venv/bin/activate
```

- `uv sync` crea `.venv` con las versiones exactas de `uv.lock`, las mismas con que se probó (torch 2.13.0, deepinv 0.5.0, numpy 2.5.5).
- Sin activar el entorno, cada comando se corre con `uv run python …`.
- Las dependencias están en `pyproject.toml`. Python 3.13 o más nuevo (lo pide `ddr/data3d.py`).
- W&B viene instalado; `--wandb no` lo apaga en el entrenamiento.

## Datos

BSDS500 (entrenamiento 2D) se descarga solo. Los demás van en `datasets/` y no están en git
(~142 GB); `TDV_DATASET` apunta a otra carpeta. Qué trae cada uno y cómo se rehace: [`datasets/README.md`](datasets/README.md).

| Carpeta de `datasets/` | Uso |
|---|---|
| `ldm100k3d/` | entrenamiento 3D: volúmenes T1 y máscaras de cerebro |
| `qsm_cosmos/`, `qsm_sim2_me/` | sujetos simulados COSMOS y Sim2 del ADMM |
| `BSD68/` | 68 fotos para evaluar la red 2D como denoiser: `python datasets/bsd68.py` las baja |
| `shi2022/` | susceptibilidad in vivo: 8 sujetos; se cargan desde Python, `qsm_tdv2d.py` y `qsm_tdv3d.py` no los usan todavía |

## Entrenar

`training_bilevel.py` corre tres fases seguidas:

1. **Tweedie** (pre-entrenamiento, 50 000 pasos): la red aprende a que un paso de gradiente, y − ∇R(y), devuelva la
   imagen limpia. Sólo deja un punto de partida estable.
2. **Ajuste de α y s** (5 épocas): con la red fija, se ajustan sus dos escalares.
3. **Bilevel** (2D: 100 + 200 + 20 épocas; 3D: 25 + 25): se entrena toda la red para que el minimizador de
   ½‖x − y‖² + R(x) se parezca a la imagen limpia.

La pauta de entrenamiento (qué entrena cada fase, por cuánto y con qué lr) es `TRAINING_PLAN`, al comienzo del archivo.

```
# 2D: parches de 128² de BSDS500
CUDA_VISIBLE_DEVICES=0 python training_bilevel.py --seed 1

# 3D: cubos de 48³, el 30 % cruzando el borde del cerebro
CUDA_VISIBLE_DEVICES=0 python training_bilevel.py --problem Denoising3D
```

No sobrescribe: si una salida ya existe en `weights/`, se detiene (la red 2D incluida es la semilla 0).

- **Ruido** (`--noise`, σ sobre 255: de 10 a 40 en 2D y de 15 a 50 en 3D; se cambia con `--sigma_min` y `--sigma_max`; la red nunca sabe el σ):
  - `zones` (por defecto): por zonas y correlacionado, con σ log-uniforme. Imita el error que el denoiser ve en el ADMM; de dónde sale
    cada número está en `tdv/noise.py`. Todavía no hay una red entrenada así.
  - `blind`: blanco, un σ uniforme por muestra. Con éste se entrenaron las redes incluidas.
  - `fixed`: el ruido fijo de los autores.
- La validación usa siempre ruido blanco con σ 15, 25 y 35: el PSNR se compara entre los tres.
- `--border_fraction 0.3`: fracción de cubos de borde (3D).
- `--load_pretrain True`, `--load_parameter_fitting True`: parten de una fase ya hecha.
- **QSM durante el bilevel:** el ADMM no lineal corre en COSMOS y Sim2 al comenzar y cada 5 épocas en 3D (cada 25 en 2D), con α y μ
  fijos (los de la tabla de arriba, iguales para toda red aunque cambie el ruido de entrenamiento). NRMSE y XSIM van al log y a W&B (`qsm/…`), y los pesos de cada evaluación quedan en `weights/` (`…_it<paso>.pt`). Sólo informa:
  la red final se sigue eligiendo por PSNR, que se valida cada 5 épocas en 3D (3 volúmenes, tolerancia 1e-3, TF32) y cada 25 en 2D. Usa `datasets/qsm_cosmos` y `datasets/qsm_sim2_me`.
- `--resume True`: sigue un bilevel cortado desde su última validación.

`lanzadores/lanza_3d.sh` corre el entrenamiento 3D completo, de Tweedie al bilevel. Los `.sh` de `lanzadores/` son los que se usaron para lanzar estos entrenamientos en un servidor de dos GPU (suponen `.venv` y
`systemd-run`). En 3D, con una RTX 5070 Ti de 16 GB, el bilevel llega a la época 25 en unas 5 horas y avanzó 279 épocas en 4 días.

## Reconstruir QSM

Sólo se elige la red y el sujeto (`cosmos` o `sim2`; sin `--subject` corre los dos):

```
CUDA_VISIBLE_DEVICES=0 python qsm_tdv2d.py --weights RED_2D.pt --subject cosmos
CUDA_VISIBLE_DEVICES=0 python qsm_tdv3d.py --weights RED_3D.pt --subject sim2
```

- **El resultado** queda en `reconstrucciones/<sujeto>/<red>/`: la χ en `.npz` y un `.png` con los tres cortes centrales de la
  reconstrucción, la referencia y la diferencia, en ±0.1 ppm, y al pie el α, el μ y el λ usados y los segundos que tardó el ADMM. Para dibujar un `.npz` que ya existe:
  `python ver_chi.py reconstrucciones/cosmos/*/*.npz`.
- **Los parámetros se ponen solos:** α sale de la red; μ, de la red y de la fase del sujeto; μ₂, del sujeto (arriba, «α y μ»).
- **Una red nueva** corre con los valores provisorios de la nuestra y lo avisa. Para buscar los suyos: `--alpha`, o `--search` en 2D, que
  busca el mejor α contra la referencia. Después se agregan a `NETWORKS`, en `qsm_tdv2d.py`.
- **Pesos que sirven:** los `.pt` de este repo. Los `.pth` de TDV y de Training-TDV son otra red y no cargan.
- **Para experimentar:** `--mu`, `--data_model linear` (2D), `--lam` y `--no-clipping` (3D) y las demás opciones están en `--help`.

Una reconstrucción de COSMOS tarda cerca de 1.5 minutos en 2D y en 3D.

## Qué escribe una corrida

Las métricas y los logs van a `resultados/`; las χ, a `reconstrucciones/<sujeto>/<red>/`, con `cosmos/` y `sim2/` como sujetos.
Ninguna de las dos está en git. Los pesos van a `weights/`.

| Archivo | Qué tiene |
|---|---|
| `resultados/qsm_2d.jsonl` | una línea JSON por reconstrucción 2D: `nrmse_pct`, `xsim`, `target`, `alpha`, `mu`, `seconds` y la trayectoria. Una fila que ya existe no se recalcula |
| `resultados/qsm_3d.jsonl` | lo mismo para 3D: `final`, `xsim`, `alpha`, `mu`, `lam`, `seg` y la trayectoria |
| `reconstrucciones/{cosmos,sim2}/<red>/` | las χ reconstruidas, en 2D y en 3D (`.npz`), y su figura (`.png`) |
| `resultados/logs/` | los logs de entrenamiento |
| `resultados/denoising/` | las imágenes de `variational_reconstruction.py --save_results True` |

## Evaluar el denoiser en BSD68

```
python datasets/bsd68.py   # sólo la primera vez: baja las 68 imágenes (5 MB)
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

- Lo que se corre está en la raíz: `training_bilevel.py`, `qsm_tdv2d.py`, `qsm_tdv3d.py`, `ver_chi.py` y `variational_reconstruction.py`.
- `tdv/`: la red, 2D y 3D (`model.py`, `conv.py`), el solver (`nmAPG.py`) y el entrenamiento (`score_training.py`, `bilevel_training.py`).
- `ddr/`: el ADMM, los sujetos, las métricas (`qsm3d.py`) y los cubos 3D (`data3d.py`), copiados de Training-TDV (`ecbc48a`).
- `tests/`: cada archivo se corre con `python tests/<archivo>.py`, en CPU.
- El mapa completo y lo que se reorganizó: [`estructura.md`](estructura.md). Lo ya probado: [`contexto.md`](contexto.md). Reglas para agentes: `AGENTS.md`.

## Referencias

- Kobler, Effland, Kunisch, Pock. *Total Deep Variation: A Stable Regularizer for Inverse Problems.* *IEEE TPAMI* 44(12):9163–9180,
  2022 ([doi:10.1109/TPAMI.2021.3124086](https://doi.org/10.1109/TPAMI.2021.3124086)). El TDV.
- Milovic et al. *Fast Nonlinear Susceptibility Inversion with Variational Regularization.* *Magn. Reson. Med.* 80(2):814–821, 2018.
  FANSI: el término de datos no lineal y TV.
- Milovic et al. *XSIM: A structural similarity index measure optimized for MRI QSM.* *Magn. Reson. Med.* 93(1):411–421, 2025
  ([doi:10.1002/mrm.30271](https://doi.org/10.1002/mrm.30271)).
- Langkammer et al. *Quantitative Susceptibility Mapping: Report from the 2016 Reconstruction Challenge.* *Magn. Reson. Med.*
  79(3):1661–1673, 2018. El sujeto COSMOS.
- QSM Challenge 2.0 Organization Committee. *QSM reconstruction challenge 2.0: Design and report of results.* *Magn. Reson. Med.*
  86(3):1241–1255, 2021. El sujeto Sim2.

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
