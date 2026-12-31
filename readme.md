# TDV 2D para denoising con ruido Poisson

Adaptación de [LearnedRegularizers](https://github.com/johertrich/LearnedRegularizers) de Hertrich et al.
El experimento P-L2 usa imágenes RGB, observaciones Poisson y fidelidad cuadrática.
Para cada parche limpio `x` se sortea un único peak `p` uniforme en [5, 100] que comparten los canales.
La observación es `y = poisson(p * x) / p`, sin recorte. 
La reconstrucción minimiza `0.5 * ||u - y||² + exp(alpha - 2s) * R(exp(s) * u)` con nmAPG.

## Entrenamiento

Desde la raíz, con el entorno de Python del proyecto instalado mediante `uv sync`, ejecutar

```sh
uv run training_bilevel.py --noise poisson --peak_min 5 --peak_max 100 --seed 0 --wandb no
```

Para un peak fijo, usar el mismo mínimo y máximo y elegir la validación con `--peak_val 50`.
Los modos `--noise blind` y `--noise fixed` conservan las referencias gaussianas en gris.

El preentrenamiento supervisado usa 50 000 pasos de predicción residual `y - grad R(y)`.
Después se ajustan alpha y s con IFT durante 5 épocas. El entrenamiento binivel usa JFB por defecto,
con 100, 200 y 20 épocas por etapa. El solver de IFT usa MINRES de DeepInv en GPU y de SciPy en CPU.
El entrenamiento usa parches de 128 × 128, con lotes de 16 durante el preentrenamiento y 8 después.

En validación se usan los mismos conteos para cada evaluación dentro de la fase. El modelo binivel
se elige por PSNR medio en los peaks 5, 20, 50 y 100. Los pesos quedan en `weights/` y los logs en
`resultados/logs/`. Los nombres de P-L2 incluyen `pl2_rgb`, intervalo de peak, semilla y versión.
Usar `--only_pretrain true` para detenerse tras la primera fase, `--load_pretrain true` para reutilizarla
o `--resume true` para reanudar el binivel desde el último estado de validación con los mismos parámetros.

## Evaluación

Descargar las 68 imágenes reservadas y evaluar un checkpoint entrenado con el comando anterior.

```sh
uv run datasets/bsd68.py
uv run variational_reconstruction.py --weights weights/bilevel_Denoising/TDV_bilevel_JFB_for_Denoising_pl2_rgb_p5-100_seed0_r2.pt --peak 5 20 50 100
```

El evaluador lee los canales del checkpoint y reporta el PSNR medio por peak. Para guardar ejemplos,
agregar `--save_results`. Los pesos originales en gris se pueden evaluar con `--sigma 25`.
El detalle de los conjuntos está en [datasets/README.md](datasets/README.md).
