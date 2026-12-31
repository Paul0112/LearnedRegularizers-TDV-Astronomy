# Datos de entrenamiento y evaluación

El cargador descarga BSDS500 en `BSDS500/` si falta. Combina las 400 imágenes de `train` y `test`,
ordena las rutas y reserva las últimas 40 para validación interna. Usa las otras 360 para entrenar.
La carpeta `val` de BSDS500 se mantiene fuera de ambas particiones.

El script `python datasets/bsd68.py` descarga y verifica 68 archivos de `val` en `datasets/BSD68/`.
Con `TDV_DATASET` se puede cambiar la carpeta que contiene `BSD68/`.
Las imágenes JPEG se leen en color para CBSD68 o se convierten a gris para BSD68.
