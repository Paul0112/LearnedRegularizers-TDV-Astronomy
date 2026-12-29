# Reglas para agentes

**Objetivo:** un TDV variacional que sirva de *prior* en el ADMM de QSM, que reconstruya mejor que TV en COSMOS y Sim2, en
minutos y sin ajustar parámetros por sujeto.

- Uso, datos, pesos y resultados contra TV: `readme.md`. Dónde va cada cosa: `estructura.md`.
- Lo ya probado y lo que no funcionó: `contexto.md`. Leerlo antes de proponer un cambio; no se repite sin un dato o mecanismo nuevo.

## Evaluar
- Una red se juzga por su QSM, no por el PSNR de denoising.
- Siempre NRMSE y XSIM juntos; pesa algo más el XSIM.
- El término de datos principal es el no lineal. Es el default; el lineal se pide con `--data_model linear`.
- Decir si α y μ se eligieron mirando la referencia: eso es una cota optimista, no un resultado sin ajuste.
- Separar lo medido, lo derivado y lo supuesto. Una causa que no se aisló es una hipótesis.

## Código
- Cambios chicos y directos: funciones antes que clases, sin abstracciones ni banderas de más.
- Pedir visto bueno antes de cambiar la pauta de entrenamiento (`TRAINING_PLAN`), la energía, `nmAPG`, el ADMM, un default o los nombres de los pesos.
- Si cambia un comportamiento, primero el test. Ningún test se afloja para que pase.
- Correr todos los tests después de cada cambio, en CPU; cada uno debe salir 0:
  `for t in tests/test_*.py; do CUDA_VISIBLE_DEVICES="" .venv/bin/python $t || echo "FALLA $t"; done`
- Una corrida escribe sólo en `resultados/`, las χ en `reconstrucciones/<sujeto>/<red>/` y los pesos en `weights/`. Ni `resultados/` ni
  `reconstrucciones/` entran a git.

## Trampas
- Un checkpoint 3D no guarda el padding: cargarlo con `TDV(dim=3, pad_mode="symmetric")`. Con otro carga sin error y es otra red.
- La norma de K1 se deduce del nombre del archivo (`k1_norm_for`): no renombrar los pesos 2D.
- `ddr/` es copia recortada de Training-TDV: un arreglo allá no llega solo acá.

## Corridas
- Se lanzan o se paran sólo si el autor lo pide. Antes: qué pregunta responde, qué única cosa cambia y cuánto cuesta.
- Máquina compartida: mirar `nvidia-smi`, una corrida por GPU y no tocar procesos ajenos.
- No editar el código que usa una corrida viva.

## Git
- Commits cortos. Push sólo si el autor lo pide.
