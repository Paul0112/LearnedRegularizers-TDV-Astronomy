# Reglas para agentes

**Objetivo:** entrenar y evaluar TDV 2D para denoising de imágenes naturales y astronómicas.
El protocolo P-L2 y los comandos están en `readme.md`.

## Evaluar
- Usar las mismas observaciones ruidosas al comparar modelos. Reservar CBSD68 para evaluación.
- Separar lo medido, lo derivado y lo supuesto. Una causa que no se aisló es una hipótesis.

## Código
- Cambios chicos y directos: funciones antes que clases, sin abstracciones ni banderas de más.
- Pedir visto bueno antes de cambiar la pauta de entrenamiento (`TRAINING_PLAN`), la energía, `nmAPG`, un default o los nombres de los pesos.
- Si cambia un comportamiento, primero el test. Ningún test se afloja para que pase.
- Correr todos los tests después de cada cambio, en CPU; cada uno debe salir 0:
  `for t in tests/test_*.py; do CUDA_VISIBLE_DEVICES="" .venv/bin/python $t || echo "FALLA $t"; done`
- Guardar los resultados y logs en `resultados/` y los pesos en `weights/`. Los resultados locales no entran a git.

## Trampas
- La norma de K1 se deduce del nombre del archivo (`k1_norm_for`): no renombrar los pesos 2D.

## Corridas
- Se lanzan o se paran sólo si el autor lo pide. Antes: qué pregunta responde, qué única cosa cambia y cuánto cuesta.
- Máquina compartida: mirar `nvidia-smi`, una corrida por GPU y no tocar procesos ajenos.
- No editar el código que usa una corrida viva.

## Git
- Commits cortos. Push sólo si el autor lo pide.
