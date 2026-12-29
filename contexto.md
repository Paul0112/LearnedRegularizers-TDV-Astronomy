# Contexto: qué se probó y qué no funcionó

NRMSE % / XSIM. Casi todo es un sujeto y una semilla, con α, μ̃ o la fuerza elegidos mirando la referencia. Actualizado el 29-12-2026.
La línea base (TV y cada red) está en la tabla «Resultados» de `readme.md`.

Salvo que la fila diga otra cosa: ADMM rápido (2 pasos de nmAPG por vuelta; 120 vueltas en no lineal, hoy 100 en el código, y 100 en lineal; μ₂ por
`mu2_rule`), μ̃ = 0.008 y λ = 1; en 2D, target 0.0424 (α 3.46 en COSMOS); en 3D, época 25 con α 2.45 y λ 0.125.
«Tope 10» es el ADMM de antes: 10 pasos de nmAPG y μ₂ = 1, con 300 vueltas en no lineal. «Sin tope»: nmAPG hasta tolerancia 1e-2, 300 vueltas, μ₂ = 1.

| Se probó | Dónde | Qué pasó | Por qué |
|---|---|---|---|
| Elegir la red por PSNR | COSMOS · no lineal · 3D, cada época con su mejor λ | el PSNR sube hasta la época 200; el QSM mejora sólo hasta la 25: 32.24 / 0.781 (época 0), 29.26 / 0.819 (25), 30.69 / 0.808 (200) | se entrena con T1, no con susceptibilidad (hipótesis) |
| Red ciega contra ruido fijo | COSMOS y Sim2 · lineal (tope 10) y no lineal (sin tope) · 2D, mejor target | empatan dentro de ±1 % de NRMSE | — |
| Ruido ciego log-uniforme, σ 0.81–42 | COSMOS / Sim2 · lineal, sin tope · 2D, mejor target; sólo NRMSE | falla: 37.71 / 42.87. Ciega 5–50: 27.14 / 34.85; ruido fijo: 27.15 / 33.94 | no es el rango: con la distribución inversa, el mismo rango da 28.71 / 34.18. El ADMM le muestra a la red σ ≈ 13–37 |
| Ajustar α y s con JFB | entrenamiento 2D, ruido ciego | diverge; se usa IFT | JFB está sesgado en s |
| Cubos de borde (30 %) | COSMOS · no lineal · 3D, época 50 | 29.50 / 0.817 contra 30.33 / 0.810 sin ellos, y no supera a la época 25: no concluyente | la mejora no está en el borde |
| Bilevel 3D largo | entrenamiento 3D | saltos del gradiente en las épocas 119, 126, 243 y 257; se recupera solo | causa sin aislar |
| nmAPG sin tope en el ADMM | COSMOS · no lineal, sin tope · 2D de los autores | oscila: 28.18 / 0.812 en 63 min | subproblema no convexo (medido); que sea la causa, hipótesis |
| Tope de 1 paso | COSMOS · no lineal | en 2D (red de los autores) empeora: 28.53 / 0.803 contra 26.82 / 0.828. En 3D da lo mismo en la mitad del tiempo: 29.15 / 0.820 en 123 s; en Sim2 3D, 36.18 / 0.793 contra 36.97 / 0.795 con 2. **Default del 3D** | — |
| 3D sin clipping | Sim2 · no lineal, tope 1 · 3D época 25, α 5.64 | empeora al iterar: 36.07 / 0.822 contra 33.23 / 0.828 con clipping (COSMOS 29.72 / 0.814 contra 29.29 / 0.816) | la red aplasta la calcificación (41 vóxeles): ahí cae el 70 % del aumento del error. μ₂, tope, μ y λ no lo arreglan |
| Búsqueda de línea con reintentos | COSMOS · no lineal · 2D de los autores y 3D | hasta 150 por paso, sin ganancia | cerca de converger, el descenso pedido es menor que el redondeo |
| μ₂ = 0.1 fijo | no lineal · 2D de los autores | rápido en COSMOS, diverge en Sim2 | depende de W²: por eso `mu2_rule` |
| QSM directo, sin ADMM | COSMOS · no lineal · 2D de los autores | 27.94 / 0.825 contra 26.90 / 0.828 del ADMM con tope 10 | cae en otro punto estacionario |
| TDV 2D en tres ejes | COSMOS · no lineal, tope 10 · 2D de los autores | 26.35 / 0.832 contra 26.90 / 0.828, a 2.2 veces el tiempo | ganancia chica |
| α = 1, o α por el rango de χ₀ | COSMOS y Sim2 · lineal (tope 10) y no lineal (sin tope) · 2D | α = 1 cuesta 12–14 puntos en COSMOS; por el rango, 36.20 / 0.779 y 38.48 / 0.811 | μ no compensa a α |
| El α de la 2D (3.46) en la red 3D | COSMOS · no lineal · 3D | 36.46 / 0.749 | cada red tiene sus constantes |
| Más vueltas o más fuerza | COSMOS · no lineal · 3D | a 300 vueltas, 29.55 / 0.815 (a 120, 29.26 / 0.819); con λ 0.25 y 0.5 a 300 vueltas, 30.88 / 0.807 y 33.67 / 0.778 | — |
| μ desde la fase con una curva ajustada en COSMOS (α 3.46; μ̃ = c·K̂^p, con K̂ el error de la fase sobre el de COSMOS) | COSMOS / Sim2 · no lineal · 2D | red de los autores (0.0077, 0.67): 26.81 / 0.828 y 30.70 / 0.859. Red ciega (0.0046, 0.76), 100 vueltas: 26.62 / 0.838 y 32.49 / 0.849 | funciona, pero hay que ajustarla en cada red con la referencia; se reemplazó por la fórmula del readme, que en la ciega da 27.21 / 0.832 y 32.46 / 0.845 |
| La fórmula de μ con el α que gana en COSMOS | COSMOS / Sim2 · no lineal · 2D, 100 vueltas | ciega, α 4.89: 27.27 / 0.836 y 33.25 / 0.831. Autores, α 6.92: 28.18 / 0.828 y 33.53 / 0.824 | suaviza de más en Sim2: la fórmula crece con el ruido más rápido que lo medido (exponente 1 contra 0.67–0.76) |
| μ̃ fijo en 0.008 y α calculado desde la fase | COSMOS / Sim2 · no lineal · 2D ciega, 100 vueltas | α 6.02 y 1.95: 28.43 / 0.831 y 32.92 / 0.830, peor que con α fijo | usa α ∝ μ̃, que es aproximado |
| λ = 1 en la red 3D, con μ por la fórmula | COSMOS / Sim2 · no lineal · 3D, época 25, α 1.73, 100 vueltas | 31.70 / 0.799 y 52.85 / 0.707. En COSMOS, con λ 0.125 y casi el mismo λ·μ, 29.12 / 0.820 | en 3D importa el reparto entre λ y μ; que sea porque el paso interno se vuelve más difícil es una hipótesis |
| Cortar el lineal tras 2 subidas del NRMSE | Sim2 · lineal · 2D de los autores | 40.00 / 0.803 al cortar en la vuelta 12, 40.08 / 0.852 en la 100 | es un transitorio, no una divergencia: se quitó el corte |
| In vivo | challenge 2016 · no lineal, tope 10 · 2D de los autores, α 3.46 | el ADMM mejora y después empeora con cualquier μ | la forma del error del dato, no el prior; abierto |

El ADMM rápido no está probado in vivo.
